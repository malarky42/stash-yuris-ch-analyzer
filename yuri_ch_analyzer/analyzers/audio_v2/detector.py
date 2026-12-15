"""Source-relative timing. All audio is mono float32 at 32 kHz."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage as nd
from scipy import signal as sg
from scipy.fft import irfft, rfft

P = json.loads(
    Path(__file__).with_name("parameters.json").read_text(encoding="utf-8-sig")
)
RATE = P["sample_rate"]
if RATE != 32000:
    raise ValueError("v1 requires 32 kHz input")


def band(x, spec):
    sos = sg.butter(spec["order"], spec["hz"], fs=RATE, btype="band", output="sos")
    return sg.sosfilt(sos, x)[..., ::4].astype("f")


def norm(w):
    return w / np.sqrt((w * w).sum() + 1e-8)


def matches(x, w):
    c = sg.oaconvolve(x, w[::-1][None, :], mode="valid", axes=-1)
    start = len(w) // 2
    energy = nd.uniform_filter1d(x * x, len(w), axis=-1)[:, start : start + c.shape[1]]
    return c / np.sqrt(np.maximum(energy, 1e-7) * len(w))


def discover(y):
    """Find bass attacks directly on the audio clock, without a beat grid."""
    cfg = P["discovery"]
    peaks = []
    chunk = 30000
    length = len(y) // 32
    width = cfg["rise_ms"]
    for start in range(0, length, chunk):
        left, right = max(0, start - 250), min(length, start + chunk + 250)
        x = band(y[left * 32 : right * 32], P["bands"][0])
        energy = (x.reshape(-1, 8) ** 2).mean(1)
        mean = nd.uniform_filter1d(energy, width)
        pre, post = mean[:-width], mean[width:]
        gain = (post - pre) / (pre + cfg["energy_floor"])
        k = sg.find_peaks(gain, height=cfg["minimum_gain"], distance=cfg["spacing_ms"])[
            0
        ]
        k = k[post[k] > cfg["minimum_power"]]
        at = k + left + width // 2
        peaks.extend(at[(at >= start) & (at < start + chunk)])
    a = np.array(peaks, dtype=int)
    if len(a) > cfg["limit"]:
        a = a[np.linspace(0, len(a) - 1, cfg["limit"], dtype=int)]
    return a


def choose_seed(y, train):
    # Search rapid bass energy rises, then rank by recurrence in other windows.
    subset = train[np.linspace(0, len(train) - 1, min(96, len(train)), dtype=int)]
    samples = y[subset[:, None] * 32 + np.arange(-8000, 7360)]
    x = band(samples, P["bands"][0])
    energy = (x.reshape(len(x), -1, 8) ** 2).mean(2)
    avg = nd.uniform_filter1d(energy, 12, axis=1)
    rise = (avg[:, 36:400] - avg[:, 24:388]) / (avg[:, 24:388] + 0.003)
    starts = rise.argmax(1) + 30
    candidates = (subset + starts - 250) * 32 - round(
        P["learning"]["seed_lead_ms"] * 32
    )
    best = -1
    for index in rise.max(1).argsort()[-24:]:
        seed = int(candidates[index])
        w = norm(band(y[seed - 480 : seed + 2400], P["bands"][0])[120:])
        peaks = matches(x, w).max(1)
        quality = np.mean(peaks**4)
        if quality > best:
            best, selected = quality, seed
    return selected


def learn(y, train, seed=None):
    cfg = P["learning"]
    before, after = cfg["before_ms"] * 32, cfg["after_ms"] * 32
    train = train[(train * 32 >= before + 960) & (train * 32 < len(y) - after - 4800)]
    if len(train) < cfg["minimum_examples"]:
        raise ValueError("Too few audio attacks for training")
    if seed is None:
        seed = choose_seed(y, train)
    if not 480 <= seed <= len(y) - 2400:
        raise ValueError("Seed outside source")
    w = norm(band(y[seed - 480 : seed + 2400], P["bands"][0])[120:])
    starts = []
    for k in range(0, len(train), 128):
        batch = train[k : k + 128]
        x = band(y[batch[:, None] * 32 + np.arange(-before, after)], P["bands"][0])
        c = matches(x, w)
        starts.extend(
            (batch * 32 + c.argmax(1) * 4 - before)[c.max(1) > cfg["min_correlation"]]
        )
    starts = np.unique(starts).astype(int)
    if len(starts) < cfg["minimum_examples"]:
        raise ValueError(
            f"Only {len(starts)} consistent matches. Review the cue before use."
        )
    template = np.median(y[starts[:, None] + np.arange(-960, 4800)], axis=0)
    return template, seed, starts


def attack_scan(y, template):
    cfg = P["attack"]
    weights = [norm(band(template, b)[300 : 300 + 8 * b["ms"]]) for b in P["bands"]]

    def block(start):
        left = max(0, start - RATE // 2)
        x = y[left : start + 31 * RATE]
        values = []
        for spec, w in zip(P["bands"], weights):
            signal = band(x, spec)
            c = sg.oaconvolve(signal, w[::-1], mode="valid")
            offset = len(w) // 2
            e = nd.uniform_filter1d(signal * signal, len(w))[offset : offset + len(c)]
            values.append((c / np.sqrt(np.maximum(e, cfg["energy_floor"]) * len(w)), c))
        size = min(len(c) for _, c in values)
        mix = sum(spec["weight"] * v[0][:size] for spec, v in zip(P["bands"], values))
        k = sg.find_peaks(mix, height=cfg["height"], distance=8 * cfg["distance_ms"])[0]
        at = k / 8 + left / 32
        return np.stack([at, mix[k], *(v[1][k] for v in values)], 1)[
            (at >= start / 32) & (at < start / 32 + 30000)
        ]

    with ThreadPoolExecutor(4) as ex:
        return np.vstack(list(ex.map(block, range(0, len(y), 30 * RATE))))


def weighted(x, w, rate, floor):
    cfg = P["white"]
    freq = np.fft.rfftfreq(x.shape[-1], 1 / rate)
    lo, hi = cfg["hz"]
    wave = rfft(w, x.shape[-1]) * ((freq > lo) & (freq < hi))
    X = rfft(x)
    power = nd.uniform_filter1d(abs(X) ** 2, cfg["smooth_bins"], axis=-1)
    weight = 1 / (power + abs(wave) ** 2 * cfg["template_weight"] + floor)
    corr = irfft(X * weight * wave.conj())
    gain = 2 * (weight * abs(wave) ** 2).sum(-1) / x.shape[-1]
    return corr, gain


def white_scan(y, template):
    cfg = P["white"]
    n, hop, edge = cfg["fft"], cfg["hop"], cfg["edge"]
    w = sg.resample_poly(template, 1, 4)[300:1260]
    w[-240:] *= np.linspace(1, 0, 240)
    taper = np.ones(n, "f")
    taper[:edge] = np.linspace(0, 1, edge)
    taper[-edge:] = taper[:edge][::-1]
    # Retain local maxima only. Keeping both full 8 kHz traces and their
    # concatenations consumed over 900 MB per hour before peak selection.
    chunks = []
    carry = np.empty((2, 0))
    offset = 0
    step = hop * 4 * 400
    for start in range(0, len(y), step):
        a = sg.resample_poly(y[start : start + step + 4 * n], 1, 4)
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(a, (0, n)), n)[::hop][
            :400
        ]
        corr, gain = weighted(frames * taper, w, 8000, cfg["floor"])
        corr = corr[:, edge : edge + hop]
        traces = np.stack(
            [(corr / gain[:, None]).ravel(), (corr / np.sqrt(gain[:, None])).ravel()]
        )
        traces = np.concatenate((carry, traces), axis=1)
        k = sg.find_peaks(traces[1], height=cfg["height"])[0]
        chunks.append(np.stack([k + offset, traces[0, k], traces[1, k]], axis=1))
        # Revisit the endpoint with both neighbors on the next pass.
        offset += traces.shape[1] - 2
        carry = traces[:, -2:].copy()
    peaks = np.concatenate(chunks)
    # Apply the global minimum separation in descending score order.
    times = peaks[:, 0]
    keep = np.ones(len(times), dtype=bool)
    distance = 8 * cfg["distance_ms"]
    for i in peaks[:, 2].argsort()[::-1]:
        if keep[i]:
            lo = times.searchsorted(times[i] - distance, side="right")
            hi = times.searchsorted(times[i] + distance)
            keep[lo:hi] = False
            keep[i] = True
    peaks[:, 0] = (times + edge) / 8
    return peaks[keep & (peaks[:, 0] * 32 < len(y))]


def projections(y, template, times):
    values = []
    for spec in P["bands"]:
        size = spec["ms"] * 8
        w = band(template, spec)[300 : 300 + size]
        values.append((spec, w / np.linalg.norm(w)))
    out = np.empty((len(times), 3))
    for k in range(0, len(times), 192):
        idx = np.rint(times[k : k + 192, None] * 32).astype(int) + np.arange(-640, 2560)
        x = y[idx.clip(0, len(y) - 1)]
        for col, (spec, w) in enumerate(values):
            out[k : k + 192, col] = (band(x, spec)[:, 160 : 160 + len(w)] * w).sum(1)
    return out
