import numpy as np
import pytest
from analyzers import audio_v3


def scene(kind):
    y = np.zeros(48 * 32000, dtype="f")
    t = np.arange(4800) / 32000
    if kind == "chirp":
        cue = np.sin(2 * np.pi * (1800 * t - 6000 * t * t)) * np.exp(-50 * t)
    elif kind == "click":
        cue = np.sin(2 * np.pi * 5100 * t) * np.exp(-200 * t)
    else:
        cue = np.exp(-t * 22) * np.sin(
            2 * np.pi * (80 * t + 10 * (1 - np.exp(-40 * t)))
        )
    times = np.arange(480, 47700, 493)
    for ms in times:
        y[ms * 32 : ms * 32 + len(t)] = cue
    return y, times


@pytest.mark.parametrize("kind", ["click", "kick", "chirp"])
def test_repeated_sounds_across_chunk_boundary(kind):
    y, times = scene(kind)
    result = audio_v3.analyze(y)
    np.testing.assert_allclose(result["hits_ms"], times, atol=15, rtol=0)
    assert result["diagnostics"]["bands"]


def test_local_repetition_abstains():
    y, _ = scene("chirp")
    y[24 * 32000 :] = 0
    assert audio_v3.analyze(y)["hits_ms"] == []


def test_silence_abstains():
    assert audio_v3.analyze(np.zeros(48 * 32000, dtype="f"))["hits_ms"] == []


def test_unrelated_noise_abstains():
    y = np.random.default_rng(719).normal(0, 0.08, 48 * 32000).astype("f")
    assert not audio_v3.analyze(y)["hits_ms"]


def test_short_input():
    with pytest.raises(ValueError):
        audio_v3.analyze(np.zeros(47 * 32000, dtype="f"))


@pytest.mark.parametrize("level, expected", [(0, False), (0.35, False), (0.4, True)])
def test_recovery_needs_measured_waveform(level, expected):
    template = np.zeros(124 * 32, dtype="f")
    t = np.arange(89 * 32) / 32000
    template[35 * 32 :] = np.sin(
        2 * np.pi * (100 * t + 8 * (1 - np.exp(-45 * t)))
    ) * np.exp(-20 * t)
    audio = np.zeros(5 * 32000, dtype="f")
    for i in range(1, 10):
        # An off-grid weak onset verifies that recovery cannot snap to 2500 ms.
        left = (i * 500 - 35 + (37 if i == 5 else 0)) * 32
        audio[left : left + len(template)] = template * (level if i == 5 else 1)
    diagnostics = {}
    hits = audio_v3.scan(audio, (100, 1600), template, diagnostics)
    assert len(hits) == 8 + int(expected)
    assert diagnostics["recovered_ms"] == ([2538] if expected else [])


def test_short_click_does_not_enable_weak_peak_recovery(monkeypatch):
    audio, _ = scene("click")
    template = audio[445 * 32 : 569 * 32]

    def fail(*args):
        pytest.fail("a short click cannot confirm its own tail")

    monkeypatch.setattr(audio_v3, "recovery_evidence", fail)
    diagnostics = {}
    audio_v3.scan(audio[: 5 * 32000], (4800, 5500), template, diagnostics)
    assert diagnostics["recovered_ms"] == []


def test_recovery_requires_strong_neighbors():
    template = np.ones(124 * 32, dtype="f")
    hits = [(500 * i, 0.4, 5) for i in range(1, 10) if i != 5]
    weak = [(2500 * 32, 0.55)]
    assert not audio_v3.recover(
        np.zeros(5 * 32000, dtype="f"), (100, 1600), template, hits, weak, 35
    )
