"""ADB utilities and sensor parsing helpers."""

import os
import re

_GRAV_RE = re.compile(r"(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)")
_WALL_RE = re.compile(r"wall=(\d{2}-\d{2} \d{2}:\d{2}:\d{2})")


def _parse_gravity_events(text: str) -> list:
    """[(wall_str, [gx, gy, gz]), ...] from `dumpsys sensorservice`, newest
    first. The accelerometer block is preferred: it stays ALIVE (scrcpy and
    the system keep connections), while the gravity block's events freeze
    for hours once its last client dies. Values are the same up-vector at
    rest (accelerometer = -gravity when still)."""
    blocks = []
    in_block = None
    for line in text.splitlines():
        low = line.lower()
        if "non-wakeup: last" in low:
            in_block = ("accelerometer" if "accelerometer" in low
                        else "gravity" if low.startswith("gravity")
                        else None)
            continue
        if in_block is None:
            continue
        g = _GRAV_RE.search(line)
        if not g:
            continue
        a, b, c = (float(g.group(1)), float(g.group(2)), float(g.group(3)))
        n = (a * a + b * b + c * c) ** 0.5
        if not 8.0 < n < 11.0:
            continue
        w = _WALL_RE.search(line)
        blocks.append((in_block, w.group(1) if w else None, [a, b, c]))
    # prefer the freshest accelerometer event over any gravity event
    accel = [b for b in blocks if b[0] == "accelerometer"]
    return [(w, v) for _, w, v in (accel or blocks)]


def _parse_gravity(text: str) -> list | None:
    ev = _parse_gravity_events(text)
    return ev[0][1] if ev else None


def get_adb_device(cfg):
    from mlbodytracking.capture.scrcpy import AdbTool
    adb_path = os.path.join(cfg.source.scrcpy_dir, "adb.exe")
    return AdbTool(adb_path)
