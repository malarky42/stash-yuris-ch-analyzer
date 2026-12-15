"""Unified repeated-sound discovery and waveform matching on the source clock."""

import subprocess
import tempfile

import numpy as np
from scipy import fft, ndimage, signal

RATE = 32000
MS = 32
# Overlapping bands cover low attacks, pitched sounds and short noise bursts.
BANDS = [
    (45, 850),
    (100, 1600),
    (350, 1000),
    (650, 1400),
    (950, 1700),
    (1300, 2150),
    (1700, 3000),
    (2500, 3900),
    (3300, 4700),
    (4250, 5650),
    (4800, 5500),
    (5100, 6500),
    (5900, 7600),
    (6800, 8400),
    (8000, 11000),
    (10000, 14500),
]


def filtered(x, band):
    sos = signal.butter(3, band, fs=RATE, btype="bandpass", output="sos")
    return signal.sosfilt(sos, x).astype("f")


def collect(y):
    """Keep a bounded, time-stratified set of likely onsets from every band."""
    n = min(12, len(y) // (12000 * MS))
    pool = [[] for _ in BANDS]
    for part in range(n):
        start = len(y) * part // n
        end = len(y) * (part + 1) // n
        slots = max(1, round((end - start) / RATE / 12))
        for left, right in zip(
            np.linspace(start, end, slots + 1, dtype=int)[:-1],
            np.linspace(start, end, slots + 1, dtype=int)[1:],
        ):
            clip = y[left:right]
            frames = np.lib.stride_tricks.sliding_window_view(clip, 640)[::128]
            spec = (
                abs(fft.rfft(frames * signal.windows.hann(640).astype("f"))) ** 2
                / 640**2
            )
            sums = np.cumsum(spec, axis=1)
            for j, (lo, hi) in enumerate(BANDS):
                power = sums[:, hi // 50] - sums[:, max(0, lo // 50 - 1)]
                # Transient strength relative to the local floor and absolute level.
                prior = ndimage.uniform_filter1d(power, 7, origin=3)
                gain = (power[4:] - prior[:-4]) / np.sqrt(prior[:-4] + 0.00002)
                ix = signal.find_peaks(gain, height=0.0008, distance=25)[0]
                ix = ix[np.argsort(-gain[ix])[: max(4, round(60 / slots))]]
                pool[j].extend(
                    (float(gain[k]), int(left + (k + 4) * 128 + 320), part) for k in ix
                )
    return pool, n


def aligner(x, size):
    n = fft.next_fast_len(x.shape[1])
    spectrum = fft.rfft(x, n)
    e = np.cumsum(np.pad(x * x, ((0, 0), (1, 0))), axis=1)
    energy = e[:, size:] - e[:, :-size]

    def match(w):
        corr = fft.irfft(spectrum * fft.rfft(w, n).conj(), n)[:, : energy.shape[1]]
        scores = 2 * corr / (energy + w @ w + 1e-9)
        lag = scores.argmax(1)
        return scores[np.arange(len(x)), lag], lag

    return match


def proposal(y, events, n, band):
    valid = [e for e in events if 52 * MS < e[1] < len(y) - 110 * MS]
    if len(valid) < 15:
        return None
    # Sample each section equally, even when one contains many more transients.
    valid = sorted(valid, key=lambda e: (e[2], -e[0]))
    centers = np.array([e[1] for e in valid])
    part = np.array([e[2] for e in valid])
    ix = np.concatenate(
        [np.flatnonzero(part == j)[: max(16, 288 // n)] for j in range(n)]
    )
    centers, part = centers[ix], part[ix]
    x = filtered(y[centers[:, None] + np.arange(-40 * MS, 84 * MS)], band)
    region = x[:, 8 * MS : 80 * MS]
    seeds = np.concatenate(
        [np.flatnonzero(part == j)[: max(2, 24 // n)] for j in range(n)]
    )

    def rank(scores):
        count = np.bincount(
            part, weights=np.clip((scores - 0.65) / 0.25, 0, 1), minlength=n
        )
        return float(np.mean(np.sqrt(count)))

    align = aligner(region, 48 * MS)
    best = 0
    for seed in seeds:
        scores, lag = align(x[seed, 20 * MS : 68 * MS])
        strength = rank(scores)
        if strength > best:
            best = strength
            chosen = (scores, lag)
    if best < 0.55:
        return None
    scores, lag = chosen
    for _ in range(2):
        mask = scores > 0.73
        if mask.sum() < 8:
            return None
        aligned = centers[mask] + lag[mask] - 12 * MS
        template = np.median(y[aligned[:, None] + np.arange(-40 * MS, 84 * MS)], axis=0)
        w = filtered(template, band)[20 * MS : 68 * MS]
        scores, lag = align(w)
    counts = np.bincount(part[scores > 0.74], minlength=n)
    votes = int((counts >= 3).sum())
    if votes < max(3, (n + 1) // 2):
        return None
    # Prefer a reproducible attack over a steady resonant tail.
    envelope = np.mean(filtered(template, band).reshape(-1, 4 * MS) ** 2, axis=1)
    clarity = 1 - min(
        1.0, float(np.max(envelope[:7]) / (np.max(envelope[7:14]) + 1e-12))
    )
    strength = rank(scores) * np.sqrt(votes / n) * (0.25 + 0.75 * clarity**4)
    if signature(template, band):
        strength *= 1.15
    return strength, band, template, counts.tolist()


def signature(template, band):
    """Small tie-break for measured spectral landmarks. No reference audio required."""
    x = template[22 * MS : 58 * MS]
    mag = abs(fft.rfft(x * signal.windows.hann(len(x)), 3200))
    if band[0] <= 5100 <= band[1]:
        peak = 475 + int(mag[475:540].argmax())
        harmonic = 245 + int(mag[245:290].argmax())
        floor = float(np.median(mag[200:600])) + 1e-9
        if (
            abs(peak - 511) <= 4
            and abs(harmonic - 271) <= 5
            and mag[peak] > 6 * floor
            and mag[harmonic] > 2 * floor
        ):
            return "dual peak click"
    if band[0] <= 1000 <= band[1]:
        peak = 60 + int(mag[60:140].argmax())
        if abs(peak - 100) <= 2 and mag[peak] > 10 * (np.median(mag[60:140]) + 1e-9):
            return "1 kHz tone"
    return None


def corroborated(clip, ref, band):
    """Require masked attacks to project onto both halves of the learned spectrum."""
    if len(clip) != len(ref):
        return False
    taper = signal.windows.tukey(len(ref), 0.25)
    wave = fft.rfft(ref * taper)
    obs = fft.rfft(clip * taper)
    freq = fft.rfftfreq(len(ref), 1 / RATE)
    keep = (freq >= max(45, band[0] - 350)) & (freq <= band[1] + 650)
    # Weight by frequency-local power so a dominant bass note cannot vote twice.
    power = abs(wave) ** 2
    weight = keep / (ndimage.uniform_filter1d(power, 7) + 0.01 * power.max() + 1e-9)
    mass = weight * power
    split = mass.cumsum().searchsorted(mass.sum() / 2) + 1
    projection = weight * (obs * wave.conj()).real
    return all(
        0.42 < projection[s].sum() / (mass[s].sum() + 1e-9) < 1.8
        for s in (slice(None, split), slice(split, None))
    )


def weighted_track(x, template, band):
    # Generalized matched filter, downweight loud local frequencies.
    n = 16384
    hop = n // 2
    edge = n // 8
    wave = template[28 * MS : 108 * MS] * signal.windows.tukey(80 * MS, 0.18).astype(
        "f"
    )
    freq = fft.rfftfreq(n, 1 / RATE)
    ref = fft.rfft(wave, n) * (
        (freq >= max(45, band[0] - 350)) & (freq <= band[1] + 650)
    )
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (edge, n)), n)[::hop]
    spec = fft.rfft(frames * signal.windows.tukey(n, 0.22).astype("f"))
    weight = 1 / (
        ndimage.uniform_filter1d(abs(spec) ** 2, 5, axis=-1) + abs(ref) ** 2 * 0.3 + 64
    )
    corr = fft.irfft(spec * weight * ref.conj())[:, edge : edge + hop]
    gain = 2 * (weight * abs(ref) ** 2).sum(-1) / n
    strength = corr / np.sqrt(gain[:, None] + 1e-12) * np.sqrt(n)
    return (corr / (gain[:, None] + 1e-12)).ravel()[: len(x)], strength.ravel()[
        : len(x)
    ]


def onset(template, band):
    x = filtered(template, band)
    e = np.sum(x.reshape(-1, MS) ** 2, axis=1)
    sm = ndimage.uniform_filter1d(e, 6)
    return int(np.argmax((sm[6:] - sm[:-6])[20:47])) + 23


def recovery_evidence(segment, template, band, width):
    """Remeasure a centered candidate against the local noise spectrum."""
    n = len(segment)
    wave = template[28 * MS : (28 + width) * MS] * signal.windows.tukey(
        width * MS, 0.18
    )
    freq = fft.rfftfreq(n, 1 / RATE)
    ref = fft.rfft(wave, n)
    obs = fft.rfft(segment * signal.windows.tukey(n, 0.22))
    keep = (freq >= max(45, band[0] - 350)) & (freq <= band[1] + 650)
    power = abs(ref) ** 2
    noise = ndimage.uniform_filter1d(abs(obs) ** 2, 5)
    weight = keep / (noise + power * 0.3 + 64)
    mass = weight * power
    gain = 2 * mass.sum() / n
    if gain < 1e-12:
        return None
    prod = obs * ref.conj() * weight
    corr = fft.irfft(prod)
    center = n // 3
    span = 20 * MS
    peak = corr[center - span : center + span].argmax() - span + center
    if abs(peak - center) > MS // 4:
        return None
    amp = corr[peak] / gain
    strength = amp * np.sqrt(gain * n)
    split = mass.cumsum().searchsorted(mass.sum() / 2) + 1
    vals = (prod * np.exp(2j * np.pi * freq * peak / RATE)).real
    supported = all(
        vals[s].sum() > 0.30 * mass[s].sum()
        for s in (slice(None, split), slice(split, None))
    )
    return amp, strength, supported


def recover(y, band, template, accepted, weak, offset):
    """Only original detections can support a weak peak. Never synthesize a beat."""
    if len(accepted) < 8 or not weak:
        return []
    times = np.array([t for t, _, _ in accepted])
    strong = np.array([c > 0.55 and score > 7 for _, c, score in accepted])
    recovered = []
    # Test the same lag under five noise estimates / template lengths.
    # Only sustained cues have useful signal beyond the short 48 ms window.
    separation = len(template) / MS
    windows = ((8192, 80), (12288, 80), (24576, 80), (16384, 48), (16384, 96))
    for sample, c in weak:
        t = sample / MS
        i = times.searchsorted(t)
        if i < 3 or i + 3 > len(times) or not strong[i - 3 : i + 3].any():
            continue
        if not (
            separation < t - times[i - 1] <= 1200 and separation < times[i] - t <= 1200
        ):
            continue
        center = sample - (offset - 28) * MS
        checks = []
        for n, width in windows:
            left = center - n // 3
            if left < 0 or left + n > len(y):
                break
            result = recovery_evidence(y[left : left + n], template, band, width)
            if result is None:
                break
            checks.append(result)
        if len(checks) != len(windows):
            continue
        level, strength, _ = np.median(checks, axis=0)
        votes = sum(row[2] for row in checks)
        if strength >= 4.5 and (
            (level >= 0.36 and votes >= 3) or (level >= 0.40 and votes >= 2)
        ):
            recovered.append((round(t), c))
    # Ambiguous groups of nearby weak peaks stay unconfirmed.
    return [
        hit
        for i, hit in enumerate(recovered)
        if (i == 0 or hit[0] - recovered[i - 1][0] > separation)
        and (i + 1 == len(recovered) or recovered[i + 1][0] - hit[0] > separation)
    ]


def repeated_groups(peaks, end):
    """Require three separated, repeating groups ending on an accepted hit."""
    groups = []
    for t in peaks:
        if not groups or t - groups[-1][-1] > 1000:
            groups.append([])
        groups[-1].append(t)
    if len(groups) < 3 or any(len(g) not in (3, 4) for g in groups):
        return []
    tails = np.array([g[-3:] for g in groups])
    steps = np.diff(tails, axis=1)
    if np.ptp(steps) > 8 or steps.min() < 125 or steps.max() > 750:
        return []
    if abs(tails[-1, -1] - end) > 12 or np.ptp(np.diff(tails[:, 0])) > 12:
        return []
    # Only include a pickup if it independently recurs at the same offset.
    pickups = [g for g in groups if len(g) == 4]
    result = list(tails.ravel()[:-1])
    if len(pickups) >= 2 and np.ptp([g[1] - g[0] for g in pickups]) <= 8:
        result.extend(g[0] for g in pickups)
    return sorted(map(int, result))


def quiet_preview(found, start, following):
    """Find lower-level phrases that resolve into four regular, louder hits."""
    end = following[0]
    peaks = [t for t in found if start + 125 < t <= end + 12]
    grouped = repeated_groups(peaks, end)
    if grouped:
        # The last quiet beat already passed the primary detector.
        following = following[1:]
        phrase = grouped + [int(end)]
        measured = grouped + [peaks[-1]]
    else:
        phrase = measured = [t for t in peaks if t < end - 125]
    if len(phrase) < 6 or len(following) < 4:
        return []
    steps = np.diff(following[:4])
    if np.ptp(steps) > 12 or not 125 <= steps[0] <= 1000:
        return []
    if not grouped:
        gaps = np.diff(phrase)
        if (
            np.ptp(gaps) > 8
            or abs(np.median(gaps) - np.median(steps)) > 8
            or abs(end - phrase[-1] - np.median(steps)) > 40
        ):
            return []
    elif not 125 < following[0] - end <= 1500:
        return []
    levels = []
    for hit in following[:4]:
        near = [k for k in found if abs(k - hit) <= 40]
        if len(near) != 1:
            return []
        levels.append(found[near[0]][1])
    if np.median([found[t][1] for t in measured]) > 0.85 * np.median(levels):
        return []
    return phrase


def bass_recovery(y, template, offset, hits, secondary, previews=None):
    """Verify quiet phrases and displaced peaks with the learned cue's bass."""
    bass = filtered(template, (45, 200))
    if len(hits) < 8 or np.linalg.norm(bass) < 0.6 * np.linalg.norm(template):
        return []
    w = bass[28 * MS : 108 * MS]
    power = w @ w
    if power <= 1e-9:
        return []
    times = np.array(sorted(t for t, _ in hits))

    def matches(start, end):
        left = max(0, (int(start) - 200) * MS)
        x = filtered(y[left : (int(end) + 200) * MS], (45, 200))
        dots = signal.oaconvolve(x, w[::-1], mode="valid")
        e = np.cumsum(np.r_[0.0, x * x], dtype=np.float64)
        corr = dots / np.sqrt(power * (e[len(w) :] - e[: -len(w)]) + 1e-10)
        idx = signal.find_peaks(corr, height=0.55, distance=MS * 125)[0]
        return {
            round((left + i) / MS + offset - 28): (
                float(corr[i]),
                float(dots[i] / power),
            )
            for i in idx
            if 0.55 * power <= dots[i] <= 2 * power
        }

    added = {}
    for j in np.flatnonzero((np.diff(times) >= 4000) & (np.diff(times) <= 30000)):
        start, end = times[j : j + 2]
        following = times[j + 1 : j + 6]
        found = matches(start, min(end + 5000, following[-1]))
        phrase = quiet_preview(found, start, following)
        if phrase and previews is not None:
            previews.append(phrase)
        for t in phrase:
            if t != end:
                added[t] = found[t][0]

    # A strong secondary peak can lose to a nearby peak subsequently rejected.
    # Require the same long/short rhythm in the surrounding cycles.
    for sample, c in secondary:
        t = round(sample / MS)
        i = times.searchsorted(t)
        if i < 3 or i + 3 > len(times):
            continue
        d = (times[i] - times[i - 1]) / 3
        if not 130 <= d <= 600 or abs(t - times[i - 1] - d) > 5:
            continue
        expected = t + d * np.array([-4, -2, -1, 2, 3, 4])
        if np.max(abs(times[i - 3 : i + 3] - expected)) > 22:
            continue
        if any(abs(t - k) <= 2 for k in matches(t, t)):
            added[t] = c
    return sorted(added.items())


def scan(y, band, template, diagnostics=None):
    w = filtered(template, band)[20 * MS : 68 * MS]
    results = []
    weak = []
    displaced = []
    # Changing the template length supplies no new evidence for a short click.
    tail = filtered(template, band)[28 * MS :] ** 2
    sustained = tail[48 * MS :].sum() > 0.10 * tail.sum()
    offset = onset(template, band)
    for start in range(0, len(y), 30 * RATE):
        left = max(0, start - RATE)
        end = min(start + 30 * RATE, len(y))
        raw = y[left : end + RATE]
        x = filtered(raw, band)
        dots = signal.oaconvolve(x, w[::-1], mode="valid")
        e = np.cumsum(np.r_[0.0, x * x], dtype=np.float64)
        energy = e[len(w) :] - e[: -len(w)]
        corr = 2 * dots / (energy + w @ w + 1e-9)
        scale, strength = weighted_track(raw, template, band)
        # Both measures refer to the same waveform at the same sample.
        # Keep secondary maxima separate so they cannot displace primary hits.
        if sustained:
            secondary = signal.find_peaks(strength, height=3.2, distance=10 * MS)[0]
            secondary = secondary[
                (secondary >= 8 * MS) & (secondary < len(corr) + 8 * MS)
            ]
            for i in secondary:
                at = int(left + i + (offset - 28) * MS)
                c = float(corr[i - 8 * MS])
                if start <= at < end and c >= 0.20 and scale[i] > 0.20:
                    weak.append((at, c))
                    if c >= 0.5 and scale[i] >= 0.34 and strength[i] >= 5:
                        displaced.append((at, c))
        idx = signal.find_peaks(strength, height=4.6, distance=45 * MS)[0]
        idx = idx[(idx >= 8 * MS) & (idx < len(corr) + 8 * MS)]
        for i in idx:
            c = float(corr[i - 8 * MS])
            level = scale[i]
            score = strength[i]
            if level > 2.3:
                continue
            clear = c >= 0.74 and level > 0.3
            supported = level >= 0.40 and (
                (c >= 0.44 and score >= 5) or (c >= 0.26 and score >= 5.6)
            )
            masked = level >= 0.48 and score >= 5.9 and c > 0.05
            if not (clear or supported or masked):
                if level < 0.34 or score < 4.8 or c < 0.15:
                    continue
                if not corroborated(
                    raw[i : i + 80 * MS], template[28 * MS : 108 * MS], band
                ):
                    continue
            at = int(left + i + (offset - 28) * MS)
            if start <= at < end:
                results.append((round(at / MS), c, score))
    recovered = recover(y, band, template, results, weak, offset)
    if sustained and band[0] <= 100:
        accepted = [(t, c) for t, c, _ in results] + recovered
        previews = []
        extra = bass_recovery(y, template, offset, accepted, displaced, previews)
        recovered = sorted(recovered + extra)
        if diagnostics is not None:
            diagnostics["bass_recovered_ms"] = [t for t, _ in extra]
            diagnostics["quiet_previews_ms"] = previews
    if diagnostics is not None:
        diagnostics["recovered_ms"] = [t for t, _ in recovered]
    return sorted([(t, c) for t, c, _ in results] + recovered)


def analyze(y):
    if y.ndim != 1 or y.dtype != np.float32 or len(y) < 48 * RATE:
        raise ValueError("Expected at least 48 seconds of 32 kHz mono float32")
    pool, n = collect(y)
    proposals = []
    for events, band in zip(pool, BANDS):
        candidate = proposal(y, events, n, band)
        if candidate:
            proposals.append(candidate)
    # A sharp edge can also recur in bands with negligible signal leakage.
    # Break ties by the energy carried by the learned waveform in that band.
    proposals.sort(
        key=lambda p: (-round(p[0], 6), -np.linalg.norm(filtered(p[2], p[1])))
    )
    diagnostics = {
        "bands": [[list(b), round(float(s), 3), c] for s, b, _, c in proposals]
    }
    hits = []
    if proposals:
        _, band, template, _ = proposals[0]
        diagnostics["signature"] = signature(template, band)
        hits = scan(y, band, template, diagnostics)
        # A valid discovery requires eight recurring events. Require the final
        # scan to confirm at least that many before publishing a script.
        if len(hits) < 8:
            hits = []
    return {
        "hits_ms": [t for t, _ in hits],
        "duration_s": len(y) / RATE,
        "diagnostics": diagnostics,
    }


def analyze_source(source):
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
