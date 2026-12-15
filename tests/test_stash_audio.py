import importlib.util
import itertools
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "ch_task", ROOT / "yuri_ch_analyzer/task.py"
)
task = importlib.util.module_from_spec(spec)
spec.loader.exec_module(task)


def test_first_publish_and_rotation(tmp_path):
    target = tmp_path / "clip.v2.funscript"
    for n in range(4):
        assert task.publish(target, task.fingerprint(target), {"n": n}) == (n > 0)
    for suffix, n in [("", 3), (".old", 2), (".old.2", 0), (".old.3", 1)]:
        assert json.loads((tmp_path / f"clip.v2{suffix}.funscript").read_text()) == {
            "n": n
        }


def test_changed_script_is_preserved(tmp_path):
    target = tmp_path / "clip.funscript"
    target.write_bytes(b"first")
    before = task.fingerprint(target)
    target.write_bytes(b"new edit")
    with pytest.raises(task.Problem, match="changed"):
        task.publish(target, before, {})
    assert target.read_bytes() == b"new edit"
    assert list(tmp_path.iterdir()) == [target]


def test_click_absence_never_publishes(monkeypatch, tmp_path):
    from beatbar import audio_scene

    video = tmp_path / "test.mp4"
    video.touch()
    target = video.with_suffix(".funscript")
    target.write_bytes(b"keep")
    monkeypatch.setattr(task, "tag_scene", lambda *_: pytest.fail("tagged on failure"))
    monkeypatch.setattr(task, "source", lambda *_: (video, 90))
    monkeypatch.setattr(task.shutil, "which", lambda *_: "ffmpeg")
    monkeypatch.setattr(
        audio_scene, "analyze_source", lambda _: {"duration_s": 90, "candidates": []}
    )
    with pytest.raises(task.Problem, match="No recurring audio click"):
        task.generate({}, "12", next(iter(task.read_profiles()[0])))
    assert target.read_bytes() == b"keep"
    assert not video.with_suffix(".old.funscript").exists()


def test_failed_replace_retains_current_script(monkeypatch, tmp_path):
    target = tmp_path / "clip.funscript"
    target.write_bytes(b"original")
    replace = task.os.replace

    def fail_new(src, dst):
        if dst == target:
            raise OSError("busy")
        replace(src, dst)

    monkeypatch.setattr(task.os, "replace", fail_new)
    with pytest.raises(OSError):
        task.publish(target, task.fingerprint(target), {})
    assert target.read_bytes() == b"original"


@pytest.mark.parametrize("speed", task.speed_limits()[0])
@pytest.mark.parametrize("profile", task.read_profiles()[0])
def test_rendered_speed_and_hits(profile, speed, monkeypatch):
    monkeypatch.syspath_prepend(str(task.HERE))
    hits = [1 + i * 0.15 for i in range(70)]
    data = {"duration_s": 60, "hits_ms": [round(t * 1000) for t in hits]}
    points = task.render(data, task.select_profile(profile), speed, "audio_v1")[
        "actions"
    ]
    limit = task.position_limit(speed)
    assert {round(t * 1000) for t in hits} <= {a["at"] for a in points}
    for a, b in itertools.pairwise(points):
        assert abs(a["pos"] - b["pos"]) * 1000 <= limit * (b["at"] - a["at"])


def setup_module_for_test(monkeypatch, tmp_path, uid=1000, tools=("ffmpeg",)):
    monkeypatch.syspath_prepend(str(task.HERE))
    import ch_setup

    monkeypatch.setattr(ch_setup.os, "geteuid", lambda: uid, raising=False)
    monkeypatch.setattr(
        ch_setup.shutil, "which", lambda name: name if name in tools else None
    )
    monkeypatch.setattr(ch_setup, "probe", lambda folder: {})
    monkeypatch.setattr(ch_setup, "writable", lambda folder: True)
    monkeypatch.setattr(ch_setup.importlib.util, "find_spec", lambda name: True)
    return ch_setup, {"Dir": str(tmp_path)}


def test_settings_read_only_and_install_requires_confirmation(monkeypatch, tmp_path):
    setup, conn = setup_module_for_test(monkeypatch, tmp_path)
    monkeypatch.setattr(
        setup, "execute", lambda _: pytest.fail("unexpected installation")
    )
    report = task.run({"server_connection": conn, "args": {"operation": "check"}})
    assert not report["ready"] and report["steps"] and not report["blockers"]
    with pytest.raises(task.Problem, match="Confirm"):
        task.run({"server_connection": conn, "args": {"operation": "install"}})
    assert not list(tmp_path.iterdir())


def test_no_privilege_escalation(monkeypatch, tmp_path):
    setup, conn = setup_module_for_test(monkeypatch, tmp_path, tools=("apk",))
    monkeypatch.setattr(
        setup, "execute", lambda _: pytest.fail("unexpected installation")
    )
    report = setup.install(conn)
    assert report["blockers"] and not report["steps"]


def test_alpine_plan_without_pip(monkeypatch, tmp_path):
    setup, conn = setup_module_for_test(monkeypatch, tmp_path, uid=0, tools=("apk",))
    monkeypatch.setattr(setup.importlib.util, "find_spec", lambda name: None)
    report, commands, wheels = setup.plan(conn)
    assert not report["blockers"] and not wheels
    assert commands == [
        ["apk", "add", "--no-cache", "ffmpeg", "py3-numpy", "py3-scipy"]
    ]


def test_generation_never_calls_setup(monkeypatch, tmp_path):
    setup, conn = setup_module_for_test(monkeypatch, tmp_path)
    monkeypatch.setattr(
        setup, "plan", lambda _: pytest.fail("generation checked dependencies")
    )
    monkeypatch.setattr(task, "generate", lambda *_: ("done", tmp_path))
    monkeypatch.setattr(task, "queue_refresh", lambda *_: {})
    assert task.run(
        {
            "server_connection": conn,
            "args": {"operation": "generate", "token": "f" * 32, "scene_id": "1"},
        }
    ) == {"message": "done"}


@pytest.mark.parametrize("existing", [True, False])
def test_add_scene_tag(monkeypatch, existing):
    tag = {"id": "7"}
    created = []

    def query(conn, text, variables):
        if "findTags" in text:
            assert variables == {"name": "Scripted by Yuri"}
            return {"findTags": {"tags": [tag] if existing else []}}
        if "tagCreate" in text:
            created.append(variables["name"])
            return {"tagCreate": tag}
        assert "bulkSceneUpdate" in text
        assert variables["input"] == {
            "ids": ["12"],
            "tag_ids": {"mode": "ADD", "ids": ["7"]},
        }
        return {"bulkSceneUpdate": [{"id": "12"}]}

    monkeypatch.setattr(task, "query", query)
    task.tag_scene({}, "12")
    assert created == ([] if existing else ["Scripted by Yuri"])


def test_creator_and_tag(monkeypatch):
    monkeypatch.syspath_prepend(str(task.HERE))
    result = task.render(
        {"duration_s": 60, "hits_ms": list(range(1000, 50000, 1000))},
        next(iter(task.read_profiles()[0].values())),
        600,
        "audio_v2",
    )
    assert result["metadata"] == {
        "creator": "Yuri's CH Analyzer",
        "tags": ["Created with AI Assistance"],
        "yuri_ch_analyzer": {
            "engine": "audio_v2",
            "revision": 1,
            "profile": next(iter(task.read_profiles()[0])),
            "speed_mm_s": 600,
        },
    }


def test_refresh_orders_jobs_and_scopes_generate(monkeypatch, tmp_path):
    calls = []

    def query(conn, text, variables):
        calls.append(variables)
        return next(replies)

    replies = iter(
        [
            {"metadataScan": "31"},
            {"runPluginTask": "32"},
            {"findJob": {"status": "FINISHED", "error": None}},
            {"metadataGenerate": "33"},
        ]
    )
    monkeypatch.setattr(task, "query", query)
    assert task.queue_refresh({}, "42", tmp_path, "abc") == {
        "scan": "31",
        "follow": "32",
    }
    assert calls[1]["args"] == {"after_scan": "31", "token": "abc", "scene_id": "42"}
    assert task.queue_heatmap({}, "42", "31") == "33"
    assert calls[2:] == [
        {"id": "31"},
        {"input": {"sceneIDs": ["42"], "interactiveHeatmapsSpeeds": True}},
    ]


@pytest.mark.parametrize("state", ["CANCELLED", "FAILED", "RUNNING"])
def test_unfinished_scan_skips_generate(monkeypatch, state):
    def query(conn, text, variables):
        assert "metadataGenerate" not in text
        return {"findJob": {"status": state}}

    monkeypatch.setattr(task, "query", query)
    with pytest.raises(task.Problem, match="skipped"):
        task.queue_heatmap({}, "42", "31")


def test_profile_files_are_the_menu(tmp_path, monkeypatch):
    monkeypatch.setattr(task, "PROFILE_DIR", tmp_path)

    def add(name, order, speed):
        path = tmp_path / f"{name}.json"
        path.write_text(
            json.dumps(
                {
                    "order": order,
                    "speed_mm_s": speed,
                    "generation": {"strategy": "Adaptive"},
                }
            )
        )
        return path

    add("Zeta", 1, 600)
    a = add("Alpha", 2, 800)
    req = {"args": {"operation": "profiles"}, "server_connection": {}}
    assert task.run(req) == {
        "profiles": ["Zeta", "Alpha"],
        "speeds": task.speed_limits()[0],
        "default_speed": task.speed_limits()[1],
        "engines": {key: v[0] for key, v in task.ENGINES.items()},
        "warnings": [],
    }
    assert task.select_profile("Zeta").legacy_speed == 600
    a.unlink()
    add("Bad", 1, 801)
    (tmp_path / "Broken.json").write_text("{")
    menu = task.run(req)
    assert menu["profiles"] == ["Zeta"]
    assert len(menu["warnings"]) == 2
    for name in ("../Zeta", "Alpha", "Bad"):
        with pytest.raises(task.Problem):
            task.select_profile(name)


def test_bundled_profiles_valid():
    profiles, warnings = task.read_profiles()
    assert profiles and not warnings
    for name, profile in profiles.items():
        assert profile.name == name


def test_legacy_dependencies_are_reused(tmp_path, monkeypatch):
    setup, conn = setup_module_for_test(monkeypatch, tmp_path)
    current = setup.library(conn)
    legacy = tmp_path / "ch-audio-deps" / current.name
    legacy.mkdir(parents=True)
    assert setup.library(conn) == legacy
    current.mkdir(parents=True)
    assert setup.library(conn) == current
