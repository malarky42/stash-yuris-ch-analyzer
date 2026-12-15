"""Build a reproducible Stash plugin ZIP and index with no external dependencies."""

import hashlib
import io
import re
from pathlib import Path
from zipfile import ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "yuri_ch_analyzer"
FILES = (
    "yuri_ch_analyzer.yml",
    "scene.js",
    "settings.js",
    "task.py",
    "speed_limits.json",
    "analyzers/__init__.py",
    "analyzers/audio_v3.py",
    "analyzers/audio_v2/__init__.py",
    "analyzers/audio_v2/detector.py",
    "analyzers/audio_v2/selection.py",
    "analyzers/audio_v2/parameters.json",
    "ch_setup.py",
    "renderer.py",
    "beatbar/__init__.py",
    "beatbar/audio_click.py",
    "beatbar/audio_scene.py",
)


def build():
    descriptor = (SOURCE / "yuri_ch_analyzer.yml").read_text(encoding="utf8")
    version = re.search(r'^version: "([0-9]+\.[0-9]+\.[0-9]+)"$', descriptor, re.MULTILINE)[1]
    profiles = sorted(
        p.relative_to(SOURCE).as_posix()
        for p in (SOURCE / "profiles").glob("*.json")
        if not p.is_symlink()
    )
    if not profiles:
        raise ValueError("No profile files")
    archive = io.BytesIO()
    with ZipFile(archive, "w") as z:
        for name in (*FILES, *profiles):
            entry = ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, (SOURCE / name).read_text(encoding="utf8").encode())
    data = archive.getvalue()
    path = f"packages/yuri_ch_analyzer-{version}.zip"
    target = ROOT / path
    target.parent.mkdir(exist_ok=True)
    target.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    index = f"""- id: yuri_ch_analyzer
  name: Yuri's CH Analyzer
  metadata:
    description: Generate a funscript from a recurring audio cue using a selectable motion profile.
  version: {version}
  date: 2026-12-15 00:00:00
  path: {path}
  sha256: {digest}
"""
    (ROOT / "index.yml").write_bytes(index.encode())
    print(path, digest)


if __name__ == "__main__":
    build()
