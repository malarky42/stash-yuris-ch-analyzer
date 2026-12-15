import json
import shutil
import wave

import numpy as np
import pytest
import task
from analyzers import Sidecar, audio_v2
from analyzers.audio_v2.selection import recover


def test_preview_modes_share_analysis_and_keep_speed_limits():
    hits = list(range(500, 7000, 500))
    group = hits[2:10]
    data = {
        "duration_s": 10,
        "hits_ms": hits,
        "diagnostics": {"quiet_previews_ms": [group]},
    }
    assert task.valid(data, 10)
    assert task.motion_hits(data, "audio_v3", 0) == hits[:2] + hits[10:]
    assert task.motion_hits(data, "audio_v1", 0) == hits
    profile = task.select_profile("Favorite 1 - Simplified")
    for speed in task.speed_limits()[0]:
        full = task.render(data, profile, speed, "audio_v3", 100)["actions"]
        soft = task.render(data, profile, speed, "audio_v3", 25)["actions"]
        assert task.render(data, profile, speed, "audio_v3")["actions"] == soft
        assert [p["at"] for p in soft] == [p["at"] for p in full]
        for p, q in zip(soft, full):
            if group[0] <= p["at"] <= group[-1]:
                assert 38 <= p["pos"] <= 63
            if p["at"] <= hits[1] or p["at"] >= hits[10]:
                assert p == q
    assert data["hits_ms"] == hits
    with pytest.raises(task.Problem):
        task.motion_hits(data, "audio_v3", 50)
    for invalid in [[], hits[:3], hits[-3:], [500, 2000], [1234]]:
        data["diagnostics"]["quiet_previews_ms"] = [invalid]
        assert not task.valid(data, 10)


def test_sidecar_identity_and_corruption(tmp_path):
    video = tmp_path / "movie.mp4"
    video.write_bytes(b"source")
    stamp = task.fingerprint(video)
    cache = Sidecar(video, "audio_v1", stamp)
    data = {"duration_s": 60, "hits_ms": [500, 1000, 1500]}
    assert cache.save(data) and cache.read(60) == data
    assert cache.read(70) is None
    assert Sidecar(video, "audio_v2", stamp).read(60) is None
    video.write_bytes(b"different")
    assert Sidecar(video, "audio_v1", task.fingerprint(video)).read(60) is None
    cache.key["revision"] += 1
    assert cache.read(60) is None
    cache.key["revision"] -= 1
    cache.path.write_text(cache.path.read_text().replace("1500", "1600"))
    assert cache.read(60) is None
    cache.path.write_text("{")
    assert cache.read(60) is None
    assert cache.save(dict(data, hits_ms=[500, 500]))
    assert cache.read(60) is None


def test_reuse_and_optional_cache(monkeypatch, tmp_path):
    video = tmp_path / "sample.mp4"
    video.touch()
    monkeypatch.setattr(task, "source", lambda *_: (video, 60))
    monkeypatch.setattr(task.shutil, "which", lambda *_: "ffmpeg")
    monkeypatch.setattr(task, "tag_scene", lambda *_: None)
    calls = []

    def analyze(path):
        calls.append(path)
        return {"duration_s": 60, "hits_ms": list(range(1000, 55000, 500))}

    monkeypatch.setitem(task.ENGINES, "audio_v1", ("Test", 1, analyze))
    profiles = list(task.read_profiles()[0])
    task.generate({}, "1", profiles[0], "audio_v1", 800)
    msg, _ = task.generate({}, "1", profiles[1], "audio_v1", 600)
    assert "Reused" in msg and calls == [video]
    result = json.loads(video.with_suffix(".funscript").read_text())
    assert result["metadata"]["yuri_ch_analyzer"]["speed_mm_s"] == 600
    video.write_bytes(b"changed")
    monkeypatch.setattr(Sidecar, "save", lambda *_: False)
    assert "Could not save" in task.generate({}, "1", profiles[0])[0]
    assert calls == [video, video]


@pytest.mark.parametrize(
    "engine,speed", [("../v1", 800), ("audio_v1", 801), ("audio_v1", True)]
)
def test_invalid_options(engine, speed):
    with pytest.raises(task.Problem):
        task.generate({}, "1", next(iter(task.read_profiles()[0])), engine, speed)


def test_v2_silence():
    assert not audio_v2.analyze(np.zeros(50 * 32000, dtype="f"))["hits_ms"]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg required")
def test_v2_kicks(tmp_path):
    t = np.arange(8000) / 48000
    kick = (
        0.85
        * np.exp(-t * 22)
        * np.sin(2 * np.pi * (80 * t + 10 * (1 - np.exp(-40 * t))))
    )
    times = np.r_[np.arange(730, 9000, 433), 15501, 15922, 29982, 30304, 30821, 49100]
    y = np.zeros(50 * 48000)
    for ms in times:
        y[ms * 48 : ms * 48 + len(kick)] = kick
    path = tmp_path / "sample.wav"
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 48000, 0, "NONE", "NONE"))
        out.writeframes((y * 32000).astype("<i2").tobytes())
    np.testing.assert_allclose(
        audio_v2.analyze_source(path)["hits_ms"], times, atol=5, rtol=0
    )


def test_recover_only_stable_pair():
    y = np.zeros(96000, dtype="f")
    template = np.zeros(5760, dtype="f")
    template[1200:4000] = np.random.default_rng(17).normal(0, 0.1, 2800)
    white = np.array([[700, 0.6, 0.12], [935, 0.6, 0.12], [2000, 0.7, 0.15]])
    for ms in white[:, 0].astype(int):
        y[ms * 32 : ms * 32 + 2800] = template[1200:4000]
    added = recover(
        y, template, np.array([450, 1190, 2400]), white, np.full((3, 3), 4.0)
    )
    np.testing.assert_array_equal(added, [700, 935])
