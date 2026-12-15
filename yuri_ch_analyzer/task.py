"""Stash raw plugin. Only Stash resolves the media path."""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

from analyzers import ENGINES, Sidecar, valid

HERE = Path(__file__).resolve().parent
PROFILE_DIR = HERE / "profiles"
NO_CLICK = "No recurring audio click found. No funscript was changed."


class Problem(Exception):
    pass


class Profile(NamedTuple):
    name: str
    order: int
    generation: object
    legacy_speed: int | None = None


def speed_limits():
    try:
        config = json.loads(
            (HERE / "speed_limits.json").read_text(encoding="utf-8-sig")
        )
        speeds, default = config["limits_mm_s"], config["default"]
        if (
            not isinstance(speeds, list)
            or type(default) is not int
            or default not in speeds
            or any(type(v) is not int or not 1 <= v <= 800 for v in speeds)
            or len(speeds) != len(set(speeds))
        ):
            raise ValueError
        return speeds, default
    except (TypeError, KeyError, OSError, ValueError) as e:
        raise Problem(
            "Check speed_limits.json. Use unique integer speeds from 1 to 800 and a listed default."
        ) from e


def position_limit(speed):
    return int(speed * 100 / 112.993)


def read_profiles():
    import renderer

    profiles = []
    warnings = []
    for path in sorted(PROFILE_DIR.glob("*.json")):
        try:
            if path.is_symlink() or not path.is_file() or not path.stem.strip():
                raise ValueError("Expected a regular named file")
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict) or set(data) - {
                "order",
                "speed_mm_s",
                "generation",
            }:
                raise ValueError("Unknown profile fields")
            order = data.get("order", 1000)
            speed = data.get("speed_mm_s")
            if type(order) is not int or (
                "speed_mm_s" in data
                and (type(speed) is not int or not 1 <= speed <= 800)
            ):
                raise ValueError("Use an integer order and speed_mm_s from 1 to 800")
            opts = data["generation"]
            if (
                not isinstance(opts, dict)
                or "strategy" not in opts
                or opts["strategy"] == "Classic"
            ):
                raise ValueError("A supported generation strategy is required")
            if opts["strategy"] == "Faithful" and len(opts) > 1:
                raise ValueError("Faithful uses fixed movement parameters")
            profiles.append(
                Profile(path.stem, order, renderer.Generation(**opts), speed)
            )
        except (ValueError, TypeError, KeyError, OSError) as exc:
            warnings.append(f"Skipped {path.name}: {exc}")
    profiles.sort(key=lambda p: (p.order, p.name.casefold()))
    return {p.name: p for p in profiles}, warnings


def select_profile(name):
    profiles, _ = read_profiles()
    if not isinstance(name, str) or name not in profiles:
        raise Problem(
            "Unknown or invalid scripting profile. Reopen the profile picker."
        )
    return profiles[name]


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def query(conn, text, variables):
    host = conn.get("Host") or "127.0.0.1"
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1"
    if ":" in host:
        host = f"[{host}]"
    endpoint = f"{conn['Scheme']}://{host}:{int(conn['Port'])}/graphql"
    headers = {"Content-Type": "application/json"}
    cookie = conn.get("SessionCookie")
    if cookie:
        headers["Cookie"] = f"{cookie['Name']}={cookie['Value']}"
    body = json.dumps({"query": text, "variables": variables}).encode()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    try:
        with opener.open(
            urllib.request.Request(endpoint, body, headers), timeout=20
        ) as response:
            result = json.load(response)
        if result.get("errors") or not result.get("data"):
            raise Problem("Stash rejected the scene request.")
        return result["data"]
    except (OSError, ValueError) as e:
        raise Problem("Could not reach the Stash API.") from e


def source(conn, scene):
    data = query(
        conn,
        "query($id:ID!){findScene(id:$id){interactive files{path duration}}}",
        {"id": scene},
    )
    info = data.get("findScene")
    if not info or len(info["files"]) != 1:
        raise Problem("Choose a Stash scene with exactly one video file.")
    video = info["files"][0]
    path = Path(video["path"])
    if not path.is_absolute() or not path.is_file() or path.is_symlink():
        raise Problem("The video must be a regular file accessible to Stash.")
    if info["interactive"] and not path.with_suffix(".funscript").is_file():
        raise Problem(
            "Stash reports a script outside the expected sidecar location. Check the scene files first."
        )
    return path, float(video["duration"])


def preview_groups(data, engine):
    if engine != "audio_v3":
        return []
    return data.get("diagnostics", {}).get("quiet_previews_ms", [])


def motion_hits(data, engine, preview):
    if type(preview) is not int or preview not in (0, 25, 100):
        raise Problem("Invalid quiet preview strength.")
    if preview:
        return data["hits_ms"]
    omit = {t for group in preview_groups(data, engine) for t in group}
    return [t for t in data["hits_ms"] if t not in omit]


def soften_previews(points, hits, groups, limit):
    """Compress around mid-travel, keeping both adjacent normal hits fixed."""
    index = {t: i for i, (t, _) in enumerate(points)}
    order = {t: i for i, t in enumerate(hits)}
    for group in groups:
        left = index[hits[order[group[0]] - 1]]
        right = index[hits[order[group[-1]] + 1]]
        # Preserve the integer speed budget to reach the next full stroke.
        budgets = [
            (points[i + 1][0] - points[i][0]) * limit // 1000
            for i in range(left, right)
        ]
        remaining = sum(budgets)
        target = points[right][1]
        for i, step in enumerate(budgets[:-1], left + 1):
            remaining -= step
            prev = points[i - 1][1]
            t, pos = points[i]
            small = 38 + (pos + 2) // 4
            points[i] = (
                t,
                max(
                    prev - step,
                    target - remaining,
                    min(small, prev + step, target + remaining),
                ),
            )


DEFAULT_PREVIEW = 25


def render(data, profile, speed, engine, preview=DEFAULT_PREVIEW):
    hits = motion_hits(data, engine, preview)
    limit = position_limit(speed)
    if not hits:
        raise Problem(NO_CLICK)
    import renderer

    renderer.MAX_PPS = limit
    try:
        seq, _ = renderer.plan_file(
            [t / 1000 for t in hits], data["duration_s"], profile.generation
        )
    except (ValueError, ArithmeticError, IndexError) as e:
        raise Problem(
            "This profile could not preserve the hits within the speed limit. No file changed."
        ) from e
    points = [(round(t * 1000), round(p)) for t, p in seq]
    if preview == 25:
        soften_previews(points, hits, preview_groups(data, engine), limit)
    if (
        not set(hits).issubset(t for t, _ in points)
        or any(not 0 <= p <= 100 or t < 0 for t, p in points)
        or any(
            b <= a or abs(y - x) * 1000 > limit * (b - a)
            for (a, x), (b, y) in pairwise(points)
        )
    ):
        raise Problem(
            "Generated actions failed timing or speed checks. No file changed."
        )
    return {
        "version": "1.0",
        "inverted": False,
        "range": 100,
        "metadata": {
            "creator": "Yuri's CH Analyzer",
            "tags": ["Created with AI Assistance"],
            "yuri_ch_analyzer": {
                "engine": engine,
                "revision": ENGINES[engine][1],
                "profile": profile.name,
                "speed_mm_s": speed,
                **({"quiet_preview_percent": preview} if engine == "audio_v3" else {}),
            },
        },
        "actions": [{"at": t, "pos": p} for t, p in points],
    }


def fingerprint(path):
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise Problem("Cannot replace a link or non-file. Check the scene folder.")
    if not path.exists():
        return None
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def copy_exclusive(src, dest):
    with src.open("rb") as inp, dest.open("xb") as out:
        try:
            shutil.copyfileobj(inp, out)
            out.flush()
            os.fsync(out.fileno())
        except OSError:
            out.close()
            dest.unlink(missing_ok=True)
            raise


def publish(target, expected, script):
    """Stage on the same volume. Keep the live file until atomic replacement."""
    backup = target.with_suffix(".old.funscript")
    with tempfile.TemporaryDirectory(
        dir=target.parent, prefix=".yuri-ch-analyzer-"
    ) as tmp:
        new = Path(tmp) / "new"
        with new.open("x", encoding="utf8") as out:
            json.dump(script, out, allow_nan=False, separators=(",", ":"))
            out.flush()
            os.fsync(out.fileno())
        if fingerprint(target) != expected:
            raise Problem("The existing script changed during analysis. Run again.")
        if expected is None:
            # Hard link creates the new name without clobbering a concurrent writer.
            try:
                os.link(new, target)
            except FileExistsError:
                raise Problem("Another writer created a script. Run again.") from None
            except OSError:
                # Some network shares do not support hard links.
                copy_exclusive(new, target)
            return False
        old = Path(tmp) / "prior"
        try:
            os.link(target, old)
        except OSError:
            copy_exclusive(target, old)
        if fingerprint(backup) is not None:
            for n in range(2, 10000):
                try:
                    copy_exclusive(backup, target.with_suffix(f".old.{n}.funscript"))
                    break
                except FileExistsError:
                    continue
            else:
                raise Problem("Too many previous backups.")
        if fingerprint(target) != expected:
            raise Problem("The existing script changed during backup. Run again.")
        os.replace(old, backup)
        os.replace(new, target)
        return True


SCENE_TAG = "Scripted by Yuri"


def tag_scene(conn, scene):
    tags = query(
        conn,
        "query($name:String!){findTags(tag_filter:{name:{value:$name,modifier:EQUALS}})"
        "{tags{id}}}",
        {"name": SCENE_TAG},
    )["findTags"]["tags"]
    tag = (
        tags[0]
        if tags
        else query(
            conn,
            "mutation($name:String!){tagCreate(input:{name:$name}){id}}",
            {"name": SCENE_TAG},
        ).get("tagCreate")
    )
    if not tag:
        raise Problem("Could not create scene tag.")
    # ADD leaves unrelated tags (including concurrent edits) untouched.
    result = query(
        conn,
        "mutation($input:BulkSceneUpdateInput!){bulkSceneUpdate(input:$input){id}}",
        {"input": {"ids": [scene], "tag_ids": {"mode": "ADD", "ids": [tag["id"]]}}},
    )
    if not result.get("bulkSceneUpdate"):
        raise Problem("Could not update scene tags.")


def generate(
    conn, scene, profile, engine="audio_v1", speed=None, preview=DEFAULT_PREVIEW
):
    profile = select_profile(profile)
    if not isinstance(engine, str) or engine not in ENGINES:
        raise Problem("Unknown analyzer. Reopen the picker.")
    speeds, default = speed_limits()
    if speed is None:
        speed = profile.legacy_speed or default
    elif type(speed) is not int or speed not in speeds:
        raise Problem("Invalid speed limit. Reopen the picker.")
    path, duration = source(conn, scene)
    target = path.with_suffix(".funscript")
    expected = fingerprint(target)
    video = fingerprint(path)
    if duration < 48:
        raise Problem("Audio discovery needs at least 48 seconds. No file changed.")
    cache = Sidecar(path, engine, video)
    data = cache.read(duration)
    reused = data is not None
    if not reused:
        if not shutil.which("ffmpeg"):
            raise Problem("FFmpeg is missing from the Stash server PATH.")
        try:
            data = ENGINES[engine][2](path)
        except ImportError as e:
            raise Problem(
                "Install NumPy and SciPy for the plugin Python interpreter."
            ) from e
        except ValueError as e:
            raise Problem(
                "Could not decode audio or resolve hit timing. No file changed."
            ) from e
        if not data["hits_ms"]:
            raise Problem(NO_CLICK)
        if not valid(data, duration):
            raise Problem("Check audio duration and hit timing. No file changed.")
    script = render(data, profile, speed, engine, preview)
    if fingerprint(path) != video or source(conn, scene)[0] != path:
        raise Problem("The scene changed during analysis. Run again.")
    backed = publish(target, expected, script)
    msg = f"Saved {len(motion_hits(data, engine, preview))} hits with {profile.name} at {speed} mm/s."
    groups = preview_groups(data, engine)
    if groups:
        msg += f" Quiet preview beats: {sum(map(len, groups))} at {preview}%."
    if reused:
        msg += " Reused saved analysis."
    elif not cache.save(data):
        msg += " Could not save the analysis sidecar."
    if backed:
        msg += " Previous script saved as .old.funscript."
    try:
        tag_scene(conn, scene)
    except Problem:
        msg += f' Warning: could not apply the "{SCENE_TAG}" scene tag.'
    return msg, path.parent


def queue_refresh(conn, scene, folder, token):
    # Stash serializes tasks. Waiting for the scan in this task would block it.
    scan = query(
        conn,
        "mutation($input:ScanMetadataInput!){metadataScan(input:$input)}",
        {"input": {"paths": [str(folder)], "rescan": True}},
    )["metadataScan"]
    if not scan:
        raise Problem("No rescan job returned.")
    follow = query(
        conn,
        'mutation($args:Map){runPluginTask(plugin_id:"yuri_ch_analyzer",'
        'task_name:"Generate audio funscript",args_map:$args)}',
        {"args": {"scene_id": scene, "token": token, "after_scan": str(scan)}},
    )["runPluginTask"]
    if not follow:
        raise Problem("No follow-up job returned.")
    return {"scan": str(scan), "follow": str(follow)}


def queue_heatmap(conn, scene, scan):
    job = query(
        conn, "query($id:ID!){findJob(input:{id:$id}){status error}}", {"id": scan}
    )["findJob"]
    if not job or job["status"] != "FINISHED" or job.get("error"):
        raise Problem("Rescan did not finish successfully. Heatmap generation skipped.")
    result = query(
        conn,
        "mutation($input:GenerateMetadataInput!){metadataGenerate(input:$input)}",
        {"input": {"sceneIDs": [scene], "interactiveHeatmapsSpeeds": True}},
    )
    if not result.get("metadataGenerate"):
        raise Problem("Stash did not queue heatmap generation.")
    return str(result["metadataGenerate"])


def run(req):
    args = req["args"]
    conn = req["server_connection"]
    if args.get("operation") == "profiles":
        profiles, warnings = read_profiles()
        speeds, default = speed_limits()
        return {
            "profiles": list(profiles),
            "engines": {name: info[0] for name, info in ENGINES.items()},
            "speeds": speeds,
            "default_speed": default,
            "warnings": warnings,
        }
    import ch_setup

    if args.get("operation") == "check":
        return ch_setup.plan(conn)[0]
    if args.get("operation") == "install" and args.get("confirmed") is not True:
        raise Problem(
            "Confirm installation in Settings > Plugins > Yuri's CH Analyzer."
        )
    setup = args.get("operation") in {"install", "install_result"}
    scene = str(args.get("scene_id", ""))
    token = str(args.get("token", ""))
    if (not setup and not re.fullmatch(r"[1-9][0-9]{0,17}", scene)) or not re.fullmatch(
        "[0-9a-f]{32}", token
    ):
        raise Problem("Use Audio funscript on a scene page.")
    status = (
        Path(conn["Dir"])
        / "yuri-ch-analyzer-results"
        / ("setup.json" if setup else f"{scene}.json")
    )
    if args.get("operation") in {"result", "install_result"}:
        result = json.loads(status.read_text()) if status.exists() else {}
        return (
            result
            if result.get("token") == token
            else {"message": "Result unavailable. Check the Stash task log."}
        )
    if not setup and args.get("operation") != "generate":
        raise Problem("Invalid operation.")
    status.parent.mkdir(exist_ok=True)
    prior = None
    if not setup and "after_scan" in args:
        prior = json.loads(status.read_text())
        if (
            prior.get("token") != token
            or not prior.get("scan")
            or prior["scan"] != args["after_scan"]
        ):
            raise Problem("This refresh is no longer current.")
    jobs = {}
    saved = ""
    try:
        if setup:
            report = ch_setup.install(conn)
            if not report["ready"]:
                raise Problem(
                    "Dependencies are incomplete. Recheck versions and permissions."
                )
            message = "Dependencies installed and verified."
        elif prior is not None:
            saved = prior["message"]
            jobs["heatmap"] = queue_heatmap(conn, scene, prior["scan"])
            message = saved
        else:
            ch_setup.activate(conn)
            message, folder = generate(
                conn,
                scene,
                args.get("profile"),
                args.get("engine", "audio_v1"),
                args.get("speed_mm_s"),
                args.get("quiet_preview_percent", DEFAULT_PREVIEW),
            )
            saved = message
            jobs = queue_refresh(conn, scene, folder, token)
        ok = True
    except (RuntimeError, subprocess.TimeoutExpired):
        message = (
            "Setup failed. Check permissions, repository access and wheel availability."
            if setup
            else "Audio analysis failed."
        )
        ok = False
    except Problem as e:
        message = (saved + " Refresh failed. " if saved else "") + str(e)
        ok = False
    except OSError:
        message = (
            "File operation failed. Check free space and Stash folder permissions."
        )
        ok = False
    with tempfile.NamedTemporaryFile(mode="w", dir=status.parent, delete=False) as out:
        json.dump({"token": token, "ok": ok, "message": message, **jobs}, out)
    os.replace(out.name, status)
    if not ok:
        raise Problem(message)
    return {"message": message}


if __name__ == "__main__":
    try:
        print(json.dumps({"output": run(json.load(sys.stdin))}))
    except Problem as exc:
        print(json.dumps({"error": str(exc)}))
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError):
        print(
            json.dumps(
                {
                    "error": "Yuri's CH Analyzer failed. Check the plugin installation and Stash file permissions."
                }
            )
        )
