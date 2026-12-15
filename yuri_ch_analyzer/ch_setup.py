"""Dependency checks and explicit setup, invoked only by Stash Settings."""

import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

WHEELS = ("numpy>=2,<3", "scipy>=1.16,<2")


def library(conn):
    tag = f"{sys.implementation.cache_tag}-{sys.platform}-{platform.machine()}"
    base = Path(conn["Dir"])
    current = base / "yuri-ch-analyzer-deps" / tag
    legacy = base / "ch-audio-deps" / tag
    return legacy if not current.exists() and legacy.is_dir() else current


def activate(conn):
    folder = library(conn)
    if folder.is_dir():
        sys.path.insert(0, str(folder))


def probe(folder):
    # Isolate failed imports and keep package caches out of the plugin directory.
    code = """
import json, sys
sys.path.insert(0,sys.argv[1])
versions = {}
try:
    import numpy
    versions['NumPy'] = numpy.__version__
    import scipy.signal
    versions['SciPy'] = scipy.__version__
except (ImportError, OSError, ValueError, AttributeError):
    pass
print(json.dumps(versions))
"""
    p = subprocess.run(
        [sys.executable, "-B", "-c", code, str(folder)],
        capture_output=True,
        check=False,
        timeout=40,
    )
    return json.loads(p.stdout) if p.returncode == 0 else {}


def writable(folder):
    return folder.is_dir() and os.access(folder, os.W_OK | os.X_OK)


def plan(conn):
    dest = library(conn)
    versions = probe(dest)
    root = getattr(os, "geteuid", lambda: None)()
    ffmpeg = shutil.which("ffmpeg")
    pip = importlib.util.find_spec("pip") is not None
    manager = None
    if root == 0 and writable(Path("/usr/bin")):
        if shutil.which("apk") and writable(Path("/lib/apk/db")):
            manager = "apk"
        elif shutil.which("apt-get") and writable(Path("/var/lib/dpkg")):
            manager = "apt-get"
    storage = writable(dest.parent if dest.parent.exists() else dest.parent.parent)
    facts = [
        f"Python {platform.python_version()}",
        f"NumPy {versions.get('NumPy', 'missing')}",
        f"SciPy {versions.get('SciPy', 'missing')}",
        f"FFmpeg {'available' if ffmpeg else 'missing'}",
        f"Process UID {root if root is not None else 'unavailable'}",
        f"Dependency folder {'writable' if storage else 'not writable'}",
        f"pip {'available' if pip else 'unavailable'}",
        f"System package access: {manager or 'not detected'}",
    ]
    commands = []
    blockers = []
    packages = []
    needs_libs = (
        not versions.get("NumPy", "").startswith("2.")
        or not versions.get("SciPy", "").startswith("1.")
        or int(versions["SciPy"].split(".")[1]) < 16
    )
    if sys.version_info < (3, 11):  # noqa: UP036 - plugin host may use an older Python
        blockers.append("Use Python 3.11 or newer.")
    if not ffmpeg:
        if manager:
            packages.append("ffmpeg")
        else:
            blockers.append("Add FFmpeg to the Stash container PATH.")
    if needs_libs:
        if dest.exists():
            blockers.append(
                "The private libraries failed validation. Check the dependency folder."
            )
        elif manager == "apk" and not pip:
            packages.extend(["py3-numpy", "py3-scipy"])
        elif not storage:
            blockers.append("Allow writes under the Stash configuration directory.")
        elif not pip:
            if manager == "apt-get":
                packages.append("python3-pip")
            else:
                blockers.append(
                    "Provide pip or install NumPy and SciPy in the Stash image."
                )
    if packages:
        if manager == "apk":
            commands.append(["apk", "add", "--no-cache", *packages])
        else:
            commands.extend(
                [
                    ["apt-get", "update"],
                    ["apt-get", "install", "-y", "--no-install-recommends", *packages],
                ]
            )
    wheels = needs_libs and "py3-numpy" not in packages
    summary = [" ".join(command) for command in commands]
    if wheels:
        summary.append("Install NumPy and SciPy wheels in the private analyzer folder.")
    return (
        {
            "facts": facts,
            "blockers": blockers,
            "steps": summary if not blockers else [],
            "ready": not blockers and not summary,
        },
        commands,
        wheels,
    )


def execute(cmd):
    result = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=420,
        env={**os.environ, "DEBIAN_FRONTEND": "noninteractive"},
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            "Package installation failed. Check repository access, permissions and compatible wheels."
        )


def install(conn):
    report, commands, wheels = plan(conn)
    if report["blockers"] or report["ready"]:
        return report
    for command in commands:
        execute(command)
    if wheels:
        folder = library(conn)
        folder.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
            stage = Path(temp) / "packages"
            execute(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "--isolated",
                    "install",
                    "--disable-pip-version-check",
                    "--no-input",
                    "--no-cache-dir",
                    "--only-binary=:all:",
                    "--target",
                    str(stage),
                    *WHEELS,
                ]
            )
            if len(probe(stage)) != 2:
                raise RuntimeError("Python dependency verification failed.")
            stage.rename(folder)
    return plan(conn)[0]
