"""Audio engines return strictly ordered source milliseconds and summary data."""

import hashlib
import json
import math
import os
import tempfile
from itertools import pairwise
from pathlib import Path


def clicks(path):
    from beatbar.audio_scene import analyze_source

    data = analyze_source(path)
    return {
        "duration_s": data["duration_s"],
        "hits_ms": [round(h["time_s"] * 1000) for h in data["candidates"]],
        "diagnostics": {"band_hz": data.get("band_hz")},
    }


def kicks(path):
    from .audio_v2 import analyze_source

    return analyze_source(path)


def unified(path):
    from .audio_v3 import analyze_source

    return analyze_source(path)


# The revision identifies detection behavior, independent of plugin releases.
ENGINES = {
    "audio_v1": ("Audio v1 · Recurring click", 1, clicks),
    "audio_v2": ("Audio v2 · Bass kick (experimental)", 1, kicks),
    "audio_v3": ("Audio v3 · Unified waveform (experimental)", 3, unified),
}


def valid(data, duration):
    if not isinstance(data, dict):
        return False
    length, hits = data.get("duration_s"), data.get("hits_ms")
    if not (
        type(length) in (int, float)
        and math.isfinite(length)
        and abs(length - duration) <= 1
        and isinstance(hits, list)
        and bool(hits)
        and all(type(t) is int and 0 <= t <= round(length * 1000) for t in hits)
        and all(a < b for a, b in pairwise(hits))
    ):
        return False
    diagnostics = data.get("diagnostics", {})
    if not isinstance(diagnostics, dict):
        return False
    groups = diagnostics.get("quiet_previews_ms", [])
    if not isinstance(groups, list):
        return False
    if groups:
        order = {t: i for i, t in enumerate(hits)}
        previous = -1
        for group in groups:
            if (
                not isinstance(group, list)
                or not group
                or any(type(t) is not int for t in group)
            ):
                return False
            first = order.get(group[0], -1)
            end = first + len(group)
            if first <= previous + 1 or end >= len(hits) or hits[first:end] != group:
                return False
            previous = end - 1
    return True


def digest(payload):
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class Sidecar:
    """One replaceable timeline per engine. Never store media, paths or rendered actions."""

    def __init__(self, source, engine, fingerprint):
        self.path = source.with_suffix(f".yuri.{engine}.json")
        self.key = {
            "schema": 1,
            "engine": engine,
            "revision": ENGINES[engine][1],
            "bytes": fingerprint[2],
            "mtime_ns": fingerprint[3],
        }

    def read(self, duration):
        try:
            if self.path.is_symlink() or self.path.stat().st_size > 8_000_000:
                return None
            doc = json.loads(self.path.read_text(encoding="utf8"))
            if not isinstance(doc, dict) or doc.get("source") != self.key:
                return None
            checksum = doc.pop("sha256", None)
            if checksum == digest(doc) and valid(doc.get("analysis"), duration):
                return doc["analysis"]
        except (OSError, ValueError, RecursionError, OverflowError):
            pass
        return None

    def save(self, data):
        temp = None
        try:
            if self.path.is_symlink():
                return False
            doc = {"source": self.key, "analysis": data}
            doc["sha256"] = digest(doc)
            with tempfile.NamedTemporaryFile(
                dir=self.path.parent, mode="w", delete=False
            ) as out:
                temp = Path(out.name)
                json.dump(doc, out, separators=(",", ":"))
            os.replace(temp, self.path)
            return True
        except (OSError, TypeError, ValueError):
            return False
        finally:
            if temp:
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    pass
