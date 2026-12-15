"""Selection, review and timing diagnostics for Audio Analysis v1."""

import numpy as np
from scipy import signal

from .detector import P, weighted


def nearest(x, values):
    if not len(values):
        raise ValueError("No matching candidates")
    j = np.searchsorted(values, x).clip(0, len(values) - 1)
    previous = np.maximum(0, j - 1)
    return np.where(abs(values[previous] - x) < abs(values[j] - x), previous, j)


def passes(columns, rules):
    return np.logical_or.reduce(
        [
            np.logical_and.reduce(
                [
                    columns[key] > threshold if key != "joint" else columns[key]
                    for key, threshold in rule.items()
                ]
            )
            for rule in rules
        ]
    )


def select(attack, white, evidence):
    at, mix, low, mid, edge = attack.T
    t, scale, score = white.T
    cfg = P["joint"]
    joint = np.zeros(len(at), dtype=bool)
    if len(t):
        j = nearest(at, t)
        joint = (
            (abs(t[j] - at) <= cfg["distance_ms"])
            & (scale[j] > cfg["scale"])
            & (score[j] > cfg["score"])
        )
    accepted = passes(
        {"joint": joint, "mix": mix, "low": low, "mid": mid, "edge": edge},
        P["attack_rules"],
    )
    anchors = at[accepted]
    cfg = P["secondary"]
    low, mid, edge = evidence.T
    dist = (
        abs(t - anchors[nearest(t, anchors)])
        if len(anchors)
        else np.full(len(t), np.inf)
    )
    secondary = (
        (dist > cfg["distance_ms"])
        & (scale > cfg["scale"])
        & (score > cfg["score"])
        & passes({"low": low, "mid": mid, "edge": edge, "score": score}, cfg["rules"])
    )
    return accepted, secondary


def recheck(y, template, ms):
    wave = template[1200:5040].copy()
    wave[-960:] *= np.linspace(1, 0, 960)
    peaks = []
    for n in P["recovery"]["windows"]:
        center = n // 3
        start = int(ms * 32) - center
        if start < 0 or start + n > len(y):
            return []
        corr, _ = weighted(
            y[start : start + n] * signal.windows.tukey(n, 0.22), wave, 32000, 64
        )
        peak = corr[center - 1600 : center + 1600].argmax() + center - 1600
        peaks.append((start + peak) / 32)
    return peaks


def recover(y, template, base, white, evidence):
    cfg = P["recovery"]
    t, scale, score = white.T
    distance = abs(t - base[nearest(t, base)]) if len(base) else np.full(len(t), np.inf)
    valid = (
        (distance > cfg["distance_ms"])
        & (scale > cfg["scale"])
        & (score > cfg["score"])
        & (evidence[:, 0] > cfg["low"])
    )
    ix = np.flatnonzero(valid)
    slots = np.searchsorted(base, t[ix])
    added = []
    for slot in np.unique(slots):
        ids = ix[slots == slot]
        pair = (
            0 < slot < len(base)
            and len(ids) == 2
            and 50 <= t[ids[1]] - t[ids[0]] < cfg["pair_ms"]
        )
        checks = [recheck(y, template, t[k]) for k in ids]
        stable = pair and all(
            row and max(abs(np.array(row) - t[k])) <= cfg["max_drift_ms"]
            for k, row in zip(ids, checks)
        )
        if stable:
            added.extend(t[ids])
    return np.asarray(added)
