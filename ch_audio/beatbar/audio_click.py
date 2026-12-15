"""Experimental offline detection of repeated short sounds from audio alone."""

import argparse
import json
import subprocess
from dataclasses import dataclass

import numpy as np
from scipy import signal

RATE = 24000
HOP = 48  # 2 ms
RADIUS = 12  # 50 ms patch
BINS = 5  # +/- 250 Hz
DISTANCE = 45  # 90 ms refractory interval


def decode(source, start, duration):
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-ss",
        str(start),
        "-i",
        str(source),
        "-map",
        "0:a:0",
        "-vn",
        "-t",
        str(duration),
        "-ac",
        "1",
        "-ar",
        str(RATE),
        "-f",
        "f32le",
        "pipe:1",
    ]
    result = subprocess.run(command, check=False, capture_output=True)
    if result.returncode or not result.stdout:
        raise ValueError("FFmpeg could not decode the requested audio interval")
    return np.frombuffer(result.stdout, "<f4")


def spectrum(audio):
    if len(audio) < RATE // 10:
        raise ValueError("Need at least 100 ms of audio")
    _, _, z = signal.stft(audio, RATE, nperseg=480, noverlap=480 - HOP)
    return np.abs(z)


@dataclass
class Sound:
    band: int
    patch: np.ndarray
    consistency: float


def patches(spec, band):
    strip = spec[band - BINS : band + BINS + 1]
    # Remove persistent tones and local accompaniment.
    windows = np.lib.stride_tricks.sliding_window_view(strip, 2 * RADIUS + 1, axis=1)
    return windows.transpose(1, 0, 2)


def contrast(windows):
    floor = (windows[:, :, :3].mean(2) + windows[:, :, -3:].mean(2)) / 2
    return np.maximum(windows - floor[:, :, None], 0).reshape(len(windows), -1)


def recurring_sounds(spec):
    """Rank recurring bursts by shape agreement, level stability and isolation."""
    count = max(6, round(spec.shape[1] * HOP / RATE))

    for band in range(10, 161):
        row = spec[band]
        peaks = signal.find_peaks(row, distance=DISTANCE, height=0.001)[0]
        peaks = peaks[(peaks >= RADIUS) & (peaks < len(row) - RADIUS)]
        if len(peaks) < count:
            continue
        seeds = peaks[np.argsort(-row[peaks])[:count]]
        samples = contrast(patches(spec, band)[seeds - RADIUS])
        template = np.median(samples, axis=0)
        power = template @ template
        if power < 1e-6:
            continue
        # Symmetric similarity penalizes both louder and quieter outliers.
        agreement = 2 * (samples @ template) / (power + (samples**2).sum(1))
        isolation = 1 - np.median(row) / np.median(row[seeds])
        score = float(np.median(agreement) * isolation)
        if score >= 0.72:
            yield Sound(band, template, score)


def learn(spec):
    return max(
        recurring_sounds(spec), key=lambda sound: sound.consistency, default=None
    )


def detect(spec, sound):
    """Return local peak times and similarity scores. Never fill missing beats."""
    if sound is None:
        return []
    samples = contrast(patches(spec, sound.band))
    template = sound.patch
    scores = 2 * (samples @ template) / ((samples**2).sum(1) + template @ template)
    peaks = signal.find_peaks(scores, height=0.68, distance=DISTANCE)[0]
    return [(float((i + RADIUS) * HOP / RATE), float(scores[i])) for i in peaks]


HALF = 480
SHIFT = 96


def filter_audio(audio):
    sos = signal.butter(4, [800, 1700], fs=RATE, btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, audio)


def aligned(audio, time, reference):
    center = round(time * RATE)
    segment = audio[center - HALF - SHIFT : center + HALF + SHIFT]
    windows = np.lib.stride_tricks.sliding_window_view(segment, len(reference))
    energy = np.einsum("ij,ij->i", windows, windows)
    score = (windows @ reference) / np.sqrt(energy * (reference @ reference) + 1e-18)
    i = score.argmax()
    return windows[i], float(score[i])


def waveform(audio, hits):
    filtered = filter_audio(audio)
    times = [t for t, _ in hits if 0.03 < t < len(audio) / RATE - 0.03]
    if len(times) < 6:
        raise ValueError("Need six repeated sounds for waveform learning")
    center = round(times[0] * RATE)
    ref = filtered[center - HALF : center + HALF]
    for _ in range(2):
        ref = np.median([aligned(filtered, t, ref)[0] for t in times], axis=0)
    return ref * signal.windows.tukey(len(ref), 0.3)


def scan_waveform(filtered, ref):
    """Normalized matched filter over every sample of a bandpassed recording."""
    energy = np.r_[0.0, np.cumsum(filtered**2)]
    local = energy[len(ref) :] - energy[: -len(ref)]
    corr = signal.fftconvolve(filtered, ref[::-1], mode="valid")
    corr /= np.sqrt(local * (ref @ ref) + 1e-18)
    peaks = signal.find_peaks(corr, height=0.8, distance=DISTANCE * HOP)[0]
    return [(float((i + HALF) / RATE), float(corr[i])) for i in peaks]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--duration", type=float, default=30)
    parser.add_argument("--learn-at", type=float, help="Separate 30 s discovery window")
    parser.add_argument(
        "--waveform",
        action="store_true",
        help="Scan for the learned 800-1700 Hz Flux waveform",
    )
    args = parser.parse_args()
    if (
        (args.learn_at is not None and args.learn_at < 0)
        or args.start < 0
        or not 0.1 <= args.duration <= 120
    ):
        parser.error("Use a nonnegative start and a duration of 0.1 to 120 seconds")
    audio = decode(args.source, args.start, args.duration)
    training_audio = (
        audio if args.learn_at is None else decode(args.source, args.learn_at, 30)
    )
    training = spectrum(training_audio)
    sound = learn(training)
    if args.waveform and sound:
        if not 16 <= sound.band <= 34:
            parser.error(
                "Flux waveform mode needs a training sound in the 800-1700 Hz band"
            )
        ref = waveform(training_audio, detect(training, sound))
        hits = scan_waveform(filter_audio(audio), ref)
    else:
        hits = detect(training if training_audio is audio else spectrum(audio), sound)
    print(
        json.dumps(
            {
                "band_hz": sound.band * 50 if sound else None,
                "consistency": sound.consistency if sound else None,
                "candidates": [
                    {"time_s": round(args.start + t, 6), "similarity": round(s, 4)}
                    for t, s in hits
                    if t < args.duration
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
