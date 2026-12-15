"""Discover a recurring sound across one scene, then scan from time zero."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy import signal

from .audio_click import (
    DISTANCE,
    HOP,
    RADIUS,
    RATE,
    contrast,
    detect,
    patches,
    recurring_sounds,
    spectrum,
)


def proposals(spec):
    """Keep several separate frequency regions so one local drum need not win."""
    selected = []
    for sound in sorted(recurring_sounds(spec), key=lambda s: -s.consistency):
        if all(abs(sound.band - other.band) >= 6 for other in selected):
            selected.append(sound)
        if len(selected) == 5:
            break
    return selected


def support(spec, sound):
    row = spec[sound.band]
    peaks = signal.find_peaks(row, distance=DISTANCE)[0]
    peaks = peaks[(peaks >= RADIUS) & (peaks < len(row) - RADIUS)]
    if len(peaks) < 6:
        return 0.0
    examples = contrast(patches(spec, sound.band)[peaks - RADIUS])
    ref = sound.patch
    scores = 2 * (examples @ ref) / ((examples**2).sum(1) + ref @ ref)
    strong = scores[scores >= 0.80]
    return float(np.median(strong)) if len(strong) >= 6 else 0.0


def discover(audio):
    # Reserve the first section for genuine backfill. Never overlap discovery windows.
    duration = len(audio) / RATE
    n = min(10, int(duration // 12) - 1)
    if n < 3:
        raise ValueError("Scene discovery needs at least 48 seconds")
    spacing = duration / (n + 1)
    width = min(18, int(spacing))
    starts = [round(i * spacing, 3) for i in range(1, n + 1)]
    specs = []
    candidates = []
    for i, start in enumerate(starts):
        offset = round(start * RATE)
        spec = spectrum(audio[offset : offset + width * RATE])
        specs.append(spec)
        candidates.extend((i, s) for s in proposals(spec))

    best = None
    rank = (0, 0)
    info = {"starts_s": starts, "window_s": width, "proposals": len(candidates)}
    for origin, sound in candidates:
        scores = [support(spec, sound) for spec in specs]
        passed = [i for i, value in enumerate(scores) if value]
        if origin not in passed or len(passed) < max(3, (n + 1) // 2):
            continue
        if starts[passed[-1]] - starts[passed[0]] < duration * 0.35:
            continue
        # Equal votes per excerpt, irrespective of tempo or event count.
        key = (len(passed), sum(scores))
        if key > rank:
            best, rank = sound, key
            info.update(seed_s=starts[origin], support=[round(v, 4) for v in scores])
    return best, info


def scan(audio, sound, chunk_s=30):
    """Own peaks by center time, with context on both sides of each boundary."""
    step = round(chunk_s * RATE / HOP) * HOP
    pad = RATE // 2
    hits = []
    for start in range(0, len(audio), step):
        left = max(0, start - pad)
        right = min(len(audio), start + step + pad)
        for t, score in detect(spectrum(audio[left:right]), sound):
            at = left + round(t * RATE)
            if start <= at < min(start + step, len(audio)):
                hits.append(
                    {"time_s": round(at / RATE, 6), "similarity": round(score, 4)}
                )
    return hits


def split_weak_subdivisions(hits):
    """Flag a lone weak, off-time subdivision inside a strong steady run."""
    kept, rejected = [], []
    times = [round(h["time_s"] * 1000) for h in hits]
    for i, hit in enumerate(hits):
        if i < 4 or i + 4 >= len(hits) or hit["similarity"] >= 0.75:
            kept.append(hit)
            continue
        neighbors = hits[i - 4 : i] + hits[i + 1 : i + 5]
        # Check three intervals on either side and the gap across the candidate.
        gaps = np.diff(times[i - 4 : i] + times[i + 1 : i + 5])
        period = float(np.median(gaps))
        error = times[i] - (times[i - 1] + times[i + 1]) / 2
        if (
            min(h["similarity"] for h in neighbors) >= 0.90
            and max(abs(gaps - period)) <= 8
            and 10 < abs(error) <= 0.06 * period
        ):
            rejected.append({**hit, "midpoint_error_ms": error})
        else:
            kept.append(hit)
    return kept, rejected


def analyze(audio):
    sound, info = discover(audio)
    hits, rejected = split_weak_subdivisions(scan(audio, sound) if sound else [])
    return {
        "duration_s": len(audio) / RATE,
        "discovery": info,
        "band_hz": sound.band * 50 if sound else None,
        "candidates": hits,
        "rejected_subdivisions": rejected,
    }


def analyze_source(source):
    # Decode once so both passes share the same sample clock even on remote streams.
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
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(RATE),
                "-f",
                "f32le",
                "pipe:1",
            ],
            stdout=pcm,
            stderr=subprocess.PIPE,
            check=False,
        )
        if result.returncode or not pcm.tell():
            raise ValueError("Could not decode the scene audio")
        return analyze(np.memmap(pcm, dtype="<f4", mode="r"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    result = analyze_source(args.source)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
    print(f"{len(result['candidates'])} candidates, band {result['band_hz']} Hz")


if __name__ == "__main__":
    main()
