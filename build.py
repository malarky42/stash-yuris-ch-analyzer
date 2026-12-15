"""Build a reproducible Stash plugin ZIP and index with no external dependencies."""

import hashlib
import io
import re
from pathlib import Path
from zipfile import ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "ch_audio"
FILES = (
    "ch_audio.yml",
    "scene.js",
    "settings.js",
    "task.py",
    "ch_setup.py",
    "renderer.py",
    "Favorite 1.json",
    "Favorite 1 - Simplified.json",
    "beatbar/__init__.py",
    "beatbar/audio_click.py",
    "beatbar/audio_scene.py",
)


def build():
    descriptor = (SOURCE / "ch_audio.yml").read_text(encoding="utf8")
    version = re.search(r'^version: "([0-9]+\.[0-9]+\.[0-9]+)"$', descriptor, re.M)[1]
    archive = io.BytesIO()
    with ZipFile(archive, "w") as z:
        for name in FILES:
            entry = ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, (SOURCE / name).read_text(encoding="utf8").encode())
    data = archive.getvalue()
    path = f"packages/ch_audio-{version}.zip"
    target = ROOT / path
    target.parent.mkdir(exist_ok=True)
    target.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    index = f"""- id: ch_audio
  name: CH Audio Funscript
  metadata:
    description: Generate a funscript from a recurring audio click using a selectable motion profile.
  version: {version}
  date: 2026-12-15 00:00:00
  path: {path}
  sha256: {digest}
"""
    (ROOT / "index.yml").write_bytes(index.encode())
    print(path, digest)


if __name__ == "__main__":
    build()
