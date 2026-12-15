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


def test_previews_need_a_louder_continuation_and_measured_peaks():
    run = list(range(500, 4500, 500))
    following = [4500, 5000, 5500, 6000]
    found = {t: (0.8, 0.6) for t in run}
    found.update({t: (0.8, 1.0) for t in following})
    check = audio_v3.quiet_preview
    assert check(found, 0, following) == run
    assert check(found, 0, following[:-1]) == []
    assert check({t: (0.8, 1.0) for t in found}, 0, following) == []
    assert check(found, 0, [4500, 5100, 5500, 6000]) == []
    del found[2000]
    assert check(found, 0, following) == []


def test_preview_includes_the_already_detected_last_beat():
    phrase = [500, 800, 1100, 3500, 3800, 4100, 6500, 6800, 7100]
    following = [7100, 7800, 8300, 8800, 9300]
    found = {t: (0.8, 0.65) for t in phrase}
    found.update({t: (0.8, 1.0) for t in following[1:]})
    assert audio_v3.quiet_preview(found, 0, following) == phrase


def test_quiet_groups_require_anchor_and_repeated_pickups():
    groups = [500, 800, 1100, 3500, 3800, 4100, 6500, 6800, 7100]
    detect = audio_v3.repeated_groups
    assert detect(groups, 7100) == groups[:-1]
    assert all(type(t) is int for t in detect(groups, 7100))
    longer = groups + [9500, 9800, 10100]
    assert detect(longer, 10100) == longer[:-1]
    assert detect(groups, 7300) == []
    assert detect(groups[3:], 7100) == []
    assert detect(sorted(groups + [3300]), 7100) == groups[:-1]
    assert detect(sorted(groups + [3300, 6300]), 7100) == sorted(
        groups[:-1] + [3300, 6300]
    )
    assert detect(sorted(groups + [1700, 2000, 2300]), 7100) == []
    groups[4] += 30
    assert detect(groups, 7100) == []


def test_cycle_needs_a_displaced_peak_and_matching_audio():
    t = np.arange(124 * 32) / 32000
    wave = (np.sin(2 * np.pi * 110 * t) * np.hanning(len(t))).astype("f")
    audio = np.zeros(5 * 32000, dtype="f")
    hits = [(i, 0.9) for i in [500, 1000, 1500, 1750, 2500, 2750, 3000, 3500]]
    peak = [(2000 * 32, 0.6)]
    check = audio_v3.bass_recovery
    assert check(audio, wave, 35, hits, peak) == []
    audio[1965 * 32 : 2089 * 32] = wave
    assert check(audio, wave, 35, hits, []) == []
    assert check(audio, wave, 35, hits, peak) == [(2000, 0.6)]
    hits[1] = (900, 0.9)
    assert check(audio, wave, 35, hits, peak) == []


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
