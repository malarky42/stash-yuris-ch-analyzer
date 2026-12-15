import numpy as np
from scipy import signal

from beatbar.audio_click import RATE, detect, learn, spectrum


def mix(times, frequency=1900):
    audio = np.random.default_rng(6).normal(0, 0.01, 8 * RATE)
    t = np.arange(int(0.024 * RATE)) / RATE
    burst = (
        0.35 * np.hanning(len(t)) * signal.chirp(t, frequency, 0.024, frequency - 250)
    )
    for at in times:
        i = round(at * RATE)
        audio[i : i + len(t)] += burst
    return spectrum(audio)


def test_repeated_sound_transfers_across_tempo_changes_and_rests():
    model = learn(mix(np.arange(0.2, 7.9, 0.4)))
    assert model is not None
    times = np.array([0.25, 0.7, 1.15, 1.375, 1.6, 5.5, 5.89, 6.28])
    hits = detect(mix(times), model)
    np.testing.assert_allclose([t for t, _ in hits], times + 0.012, atol=0.01)
    assert detect(mix(times, 3600), model) == []


def test_abstention():
    assert learn(spectrum(np.zeros(RATE))) is None
    assert learn(mix([])) is None
    assert detect(mix([]), None) == []


def test_waveform_scan_finds_quieter_repeats():
    from beatbar.audio_click import filter_audio, scan_waveform, waveform

    audio = np.zeros(4 * RATE)
    t = np.arange(576) / RATE
    burst = np.hanning(len(t)) * signal.chirp(t, 1300, 0.024, 1150)
    starts = np.arange(1, 9) * 0.41
    for start in starts:
        i = round(start * RATE)
        audio[i : i + len(t)] = burst
    spec = spectrum(audio)
    ref = waveform(audio, detect(spec, learn(spec)))
    hits = scan_waveform(filter_audio(audio * 0.2), ref)
    np.testing.assert_allclose([t for t, _ in hits], starts + 0.012, atol=0.01)
