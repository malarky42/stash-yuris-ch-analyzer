import numpy as np
import pytest
from analyzers import audio_v3


def samples():
    y = np.zeros(48 * 32000, dtype=np.float32)
    times = list(range(500, 48000, 500))
    rng = np.random.default_rng(47)
    burst = rng.normal(size=900) * np.hanning(900)
    for t in times:
        y[t * 32 : t * 32 + 900] = burst
    return y, times


def proposals(times):
    return {"candidates": [{"time_s": t / 1000} for t in times], "band_hz": 5000}


@pytest.mark.parametrize("winner", ["spectral", "kick"])
def test_repeated_waveform_wins_over_denser_false_track(winner):
    y, times = samples()
    other = list(range(125, 48000, 250))
    a, b = (times, other) if winner == "spectral" else (other, times)
    result = audio_v3.select(y, proposals(a), {"hits_ms": b})
    assert result["hits_ms"] == times
    assert result["diagnostics"]["selected"] == winner
    assert result["diagnostics"][winner]["votes"] == 4


def test_local_repetition_abstains():
    y, times = samples()
    y[24 * 32000 :] = 0
    assert audio_v3.select(y, proposals(times), {"hits_ms": []})["hits_ms"] == []


def test_identical_proposals_are_not_merged():
    y, times = samples()
    r = audio_v3.select(y, proposals(times), {"hits_ms": times})
    assert r["hits_ms"] == times
    assert r["diagnostics"]["agreement_35ms"] == len(times)
    assert audio_v3.agreement([100, 120], [110]) == 1


def test_silence_abstains():
    assert audio_v3.analyze(np.zeros(48 * 32000, dtype="f"))["hits_ms"] == []
