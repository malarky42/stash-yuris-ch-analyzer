"""Recurring bass kicks. Adapted from CH Scripting Audio Analysis v1."""

import subprocess
import tempfile

import numpy as np

from .detector import RATE, attack_scan, discover, learn, projections, white_scan
from .selection import recover, select


def analyze(y):
    attacks = discover(y)
    try:
        template, _, matches = learn(y, attacks)
    except ValueError:
        return {"duration_s": len(y) / RATE, "hits_ms": []}
    attack = attack_scan(y, template)
    white = white_scan(y, template)
    evidence = projections(y, template, white[:, 0])
    primary, secondary = select(attack, white, evidence)
    base = np.sort(np.r_[attack[primary, 0], white[secondary, 0]])
    added = recover(y, template, np.rint(base).astype(int), white, evidence)
    hits = np.sort(np.rint(np.r_[base, added]).astype(int))
    if len(hits) and (
        np.any(np.diff(hits) <= 1) or hits[0] <= 0 or hits[-1] >= round(len(y) / 32)
    ):
        raise ValueError("Unresolved onset timing")
    return {
        "duration_s": len(y) / RATE,
        "hits_ms": hits.tolist(),
        "diagnostics": {"training_matches": len(matches), "recovered": len(added)},
    }


def analyze_source(source):
    with tempfile.TemporaryFile() as pcm:
        # Respect the first stream's presentation clock, including leading silence.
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
