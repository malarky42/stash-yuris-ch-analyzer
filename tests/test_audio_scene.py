import numpy as np
from scipy import signal

from beatbar.audio_scene import RATE, analyze, discover, scan


def scene(shared):
    audio = np.zeros(60 * RATE, dtype=np.float32)
    t = np.arange(576) / RATE

    def add(at, hz):
        i = round(at * RATE)
        audio[i : i + len(t)] += (
            0.35 * np.hanning(len(t)) * signal.chirp(t, hz, 0.024, hz - 250)
        )

    for section in range(5):
        for at in np.arange(0.2, 11.9, 0.4):
            add(12 * section + at, 3000 + section * 900)
        if shared and section != 2:
            for at in np.arange(0.35, 11.9, 0.5):
                add(12 * section + at, 1550)
    return audio


def test_scene_backfills_and_leaves_gap():
    audio = scene(True)
    result = analyze(audio)
    assert result["discovery"]["starts_s"][0] == 12
    assert 1250 <= result["band_hz"] <= 1600
    expected = [
        12 * i + t + 0.012 for i in [0, 1, 3, 4] for t in np.arange(0.35, 11.9, 0.5)
    ]
    np.testing.assert_allclose(
        [h["time_s"] for h in result["candidates"]], expected, atol=0.01
    )


def test_local_percussion_alone_cannot_win():
    assert analyze(scene(False))["candidates"] == []


def test_chunk_seam_has_no_duplicate_or_loss():
    audio = scene(True)
    model, _ = discover(audio)
    hits = scan(audio[: 12 * RATE], model, chunk_s=2.36)
    assert len(hits) == 24
    assert abs(hits[4]["time_s"] - 2.36) < 0.01


def test_isolated_weak_subdivision_requires_both_timing_and_shape_evidence():
    from beatbar.audio_scene import split_weak_subdivisions

    times = [897262, 898200, 899138, 900076, 901012, 901950, 902888, 903826]
    base = [{"time_s": t / 1000, "similarity": 0.98} for t in times]
    extra = {"time_s": 900.558, "similarity": 0.6816}
    run = base[:4] + [extra] + base[4:]
    kept, rejected = split_weak_subdivisions(run)
    assert kept == base
    assert rejected == [{**extra, "midpoint_error_ms": 14}]
    for candidate in [{**extra, "time_s": 900.544}, {**extra, "similarity": 0.98}]:
        valid = base[:4] + [candidate] + base[4:]
        assert split_weak_subdivisions(valid) == (valid, [])
    faster = run[:6] + [{"time_s": 901.48, "similarity": 0.98}] + run[6:]
    assert split_weak_subdivisions(faster) == (faster, [])
