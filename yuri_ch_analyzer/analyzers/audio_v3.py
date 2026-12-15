"""Experimental audio-only selection. Both searches must pass the same repeatability test."""

import subprocess
import tempfile

import numpy as np
from beatbar import audio_scene
from scipy import signal

from . import audio_v2


def _snippets(y, times):
    # At most 32 examples per quarter so faster music gets no extra votes.
    groups = []
    for part in range(4):
        ids = np.flatnonzero((times * 128 // len(y)) == part)
        groups.append(ids[np.linspace(0, len(ids) - 1, min(32, len(ids)), dtype=int)])
    ids = np.concatenate(groups)
    centers = times[ids] * 32
    group = centers * 4 // len(y)
    ix = centers[:, None] + np.arange(-1024, 4096)
    return y[ix], group


def _match(x, template, center):
    # 48 ms reference, +/- 6 ms alignment. Symmetric normalization penalizes
    # unequal energy as well as changes in phase or waveform shape.
    size = len(template)
    region = x[:, center - 192 : center + size + 192]
    dots = signal.fftconvolve(region, template[None, ::-1], mode="valid", axes=1)
    energy = np.cumsum(np.pad(region**2, ((0, 0), (1, 0))), axis=1)
    scores = (
        2 * dots / (energy[:, size:] - energy[:, :-size] + template @ template + 1e-10)
    )
    lag = scores.argmax(axis=1)
    return scores.max(axis=1), region[
        np.arange(len(x))[:, None], lag[:, None] + np.arange(size)
    ]


def score(y, hits, band):
    times = np.array(hits, dtype=np.int64)
    times = times[(times >= 32) & (times * 32 + 4096 < len(y))]
    result = {"score": 0.0, "votes": 0, "support": [0] * 4, "matches": [0] * 4}
    if len(times) < 12:
        return result
    parts, group = _snippets(y, times)
    sos = signal.butter(4, band, fs=32000, btype="bandpass", output="sos")
    x = signal.sosfilt(sos, parts, axis=1).astype("f")
    # Train on alternating quarters. No event can vote for its own template.
    for fold in (0, 1):
        train = x[group % 2 != fold]
        if len(train) < 6:
            continue
        seeds = np.linspace(0, len(train) - 1, min(10, len(train)), dtype=int)

        def fit(seed, train=train):
            quality, aligned = _match(train, train[seed, 640:2176], 640)
            mask = quality >= 0.65
            return mask.sum(), np.median(aligned[mask], axis=0) if mask.any() else None

        count, ref = max(map(fit, seeds), key=lambda a: a[0])
        if count < 4:
            continue
        for q in (fold, fold + 2):
            test = x[group == q]
            if len(test) < 5:
                continue
            scores, _ = _match(test, ref, 640)
            # Compare with the same recording 54 ms later to discount sustained tones.
            control, _ = _match(test, ref, 2368)
            strong = scores >= 0.72
            n = int(strong.sum())
            result["matches"][q] = n
            if n >= 5:
                result["support"][q] = round(
                    float(
                        np.median(scores[strong])
                        * np.sqrt(strong.mean())
                        * (1 - (control >= 0.72).mean())
                    ),
                    4,
                )
    result["votes"] = sum(s >= 0.35 for s in result["support"])
    result["score"] = round(sum(result["support"]) / 4, 4)
    return result


def select(y, spectral, kick):
    times = [round(h["time_s"] * 1000) for h in spectral["candidates"]]
    candidates = {"spectral": times, "kick": kick["hits_ms"]}
    hz = spectral["band_hz"]
    bands = [(60, 1200), (200, 3100), (3100, 8000)]
    if hz:
        bands.append((max(60, hz - 400), hz + 400))
    diagnostics = {}
    for name, hits in candidates.items():
        tests = [dict(score(y, hits, b), band_hz=list(b)) for b in bands]
        best = max(tests, key=lambda r: (r["votes"], r["score"]))
        diagnostics[name] = dict(best, hits=len(hits))
    winner = max(
        diagnostics, key=lambda k: (diagnostics[k]["votes"], diagnostics[k]["score"])
    )
    if diagnostics[winner]["votes"] < 3:
        winner = "none"
    diagnostics["selected"] = winner
    diagnostics["agreement_35ms"] = agreement(times, kick["hits_ms"])
    diagnostics["rejected_subdivisions"] = len(
        spectral.get("rejected_subdivisions", [])
    )
    diagnostics["recovered_pairs_hits"] = kick.get("diagnostics", {}).get(
        "recovered", 0
    )
    return {
        "duration_s": len(y) / 32000,
        "hits_ms": candidates.get(winner, []),
        "diagnostics": diagnostics,
    }


def agreement(first, second):
    """One-to-one overlap for diagnostics only, without fitting a time offset."""
    index = matches = 0
    for t in first:
        while index < len(second) and second[index] < t - 35:
            index += 1
        if index < len(second) and second[index] <= t + 35:
            matches += 1
            index += 1
    return matches


def spectral_pass(y):
    # Resample from one shared clock. Overlap protects the FIR filter edges.
    with tempfile.TemporaryFile() as raw:
        step = 30 * 32000
        for start in range(0, len(y), step):
            left = max(start - 128, 0)
            clip = signal.resample_poly(y[left : start + step + 128], 3, 4)
            trim = (start - left) * 3 // 4
            clip[trim : trim + step * 3 // 4].tofile(raw)
        raw.flush()
        return audio_scene.analyze(np.memmap(raw, dtype="f", mode="r"))


def analyze(y):
    """Evaluate both proposals on the same mono float32 32 kHz signal."""
    if y.ndim != 1 or y.dtype != np.float32 or len(y) < 48 * 32000:
        raise ValueError("Expected at least 48 seconds of 32 kHz mono float32")
    spectral = spectral_pass(y)
    try:
        kick = audio_v2.analyze(y)
    except ValueError as exc:
        if str(exc) != "Unresolved onset timing":
            raise
        kick = {"hits_ms": [], "rejected": str(exc)}
    result = select(y, spectral, kick)
    if "rejected" in kick:
        result["diagnostics"]["kick"]["rejected"] = kick["rejected"]
    return result


def analyze_source(source):
    """Experimental entry point, deliberately outside the published engine registry."""
    with tempfile.TemporaryFile() as pcm:
        result = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(source),
                "-map",
                "0:a:0",
                "-af",
                "aresample=32000:async=1:first_pts=0",
                "-ac",
                "1",
                "-f",
                "f32le",
                "pipe:1",
            ],
            check=False,
            stdout=pcm,
            stderr=subprocess.DEVNULL,
        )
        if result.returncode or not pcm.tell():
            raise ValueError("Audio decode failed")
        return analyze(np.memmap(pcm, dtype="<f4", mode="r"))
