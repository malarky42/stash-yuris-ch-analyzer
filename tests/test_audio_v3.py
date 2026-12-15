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
