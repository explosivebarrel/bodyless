"""Debug/telemetry infrastructure.

- Telemetry: per-frame records kept in a ring buffer (served via /api/debug)
  and optionally appended to a JSONL file for post-session analysis.
- TestPattern: synthetic tracker motion (figure-8 + bob) to verify the
  VRChat OSC chain without the camera — splits "VRChat config problem" from
  "our solve problem" (server: config debug.pattern_seconds).
"""

import json
import logging
import math
import os
import threading
import time
from collections import deque

import numpy as np

log = logging.getLogger(__name__)

# body keypoints the pipeline actually uses — quality gate must not be dragged
# down by face/hand landmarks that are often unseen
BODY_SCORE_INDICES = [5, 6, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]


class Telemetry:
    """Ring buffer + optional JSONL writer. Thread-safe.

    Records carry a monotonically increasing `seq` so the status WebSocket
    can push only the records a client has not seen yet (no REST polling)."""

    def __init__(self, maxlen: int = 7200, jsonl_path: str | None = None):
        self._lock = threading.Lock()
        self._buf: deque[dict] = deque(maxlen=maxlen)
        self._seq = 0
        self._jsonl_path = jsonl_path
        self.recorded_frames = 0
        self._pct_cache: dict | None = None
        self._pct_at = 0.0
        if jsonl_path:
            os.makedirs(os.path.dirname(jsonl_path) or ".", exist_ok=True)
            self._fh = open(jsonl_path, "a", encoding="utf-8")
            log.info("telemetry: recording to %s", jsonl_path)
        else:
            self._fh = None

    def record(self, record: dict) -> None:
        with self._lock:
            self._seq += 1
            record = {"t": round(time.time(), 3), "seq": self._seq, **record}
            self._buf.append(record)
            if self._fh is not None:
                self._fh.write(json.dumps(record, default=float) + "\n")
                self.recorded_frames += 1

    def recent(self, n: int = 240) -> list[dict]:
        with self._lock:
            items = list(self._buf)[-n:]
        return items

    def percentiles(self, keys=("queue_ms", "det_ms", "pose_ms", "infer_ms",
                                "fusion_ms",
                                "solve_ms", "filt_ms", "pred_ms", "interp_ms",
                                "draw_ms", "osc_ms", "slimevr_ms", "steamvr_ms",
                                "vmt_ms", "openvr_native_ms", "e2e_ms")) -> dict[str, dict]:
        """p1/p50/p90/p99 over the ring buffer, skipping zero values (the
        motion gate records infer_ms=0 for skipped frames).

        Cached for 1 s: the status WebSocket builds its payload on the event
        loop at 20 Hz and sorting 7 keys over the full ring every frame is
        wasted work — the numbers only move as the ring rolls. (The ring
        holds ~4 min at 30 fps — 7200 records; sorting 7 keys over it per
        frame would be real work, per second it is noise.)"""
        now = time.monotonic()
        if self._pct_cache is not None and now - self._pct_at < 1.0:
            return self._pct_cache
        with self._lock:
            items = list(self._buf)
        out: dict[str, dict] = {}
        for key in keys:
            vals = sorted(r[key] for r in items
                          if isinstance(r.get(key), (int, float)) and r[key] > 0)
            if not vals:
                continue
            n = len(vals)
            out[key] = {"p1": round(vals[int(n * 0.01)], 1),
                        "p50": round(vals[n // 2], 1),
                        "p90": round(vals[int(n * 0.90)], 1),
                        "p99": round(vals[min(n - 1, int(n * 0.99))], 1),
                        "n": n}
        self._pct_cache = out
        self._pct_at = now
        return out

    def since(self, seq: int) -> list[dict]:
        """Records with seq greater than the given value."""
        with self._lock:
            return [r for r in self._buf if r.get("seq", 0) > seq]

    @property
    def last_seq(self) -> int:
        return self._seq

    @property
    def recording(self) -> bool:
        return self._fh is not None

    def enable_jsonl(self, path: str = "debug/telemetry.jsonl") -> None:
        if self._fh is None:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            self._fh = open(path, "a", encoding="utf-8")
            log.info("telemetry: recording to %s", path)

    def disable(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


class TestPattern:
    """Generates synthetic tracker positions (no camera needed).

    Hips trace a figure-8 in the horizontal plane while bobbing vertically;
    feet/knees follow below. If VRChat shows this motion, the OSC chain works
    and any remaining issue is in the solve stage.
    """
    __test__ = False

    def __init__(self, duration_s: float = 10.0, hip_height_m: float = 1.0):
        self.duration_s = duration_s
        self.hip_height_m = hip_height_m
        self._t0 = None

    def active(self) -> bool:
        return self._t0 is not None and time.time() - self._t0 < self.duration_s

    def start(self) -> float:
        self._t0 = time.time()
        log.info("debug: OSC test pattern for %.0fs — watch VRChat", self.duration_s)
        return self.duration_s

    def trackers(self, names: tuple[str, ...]) -> list[dict]:
        if not self.active():
            return []
        t = time.time() - self._t0
        out = []
        hip_x = 0.30 * math.sin(2 * math.pi * t / 3.0)
        hip_z = 0.30 * math.sin(2 * math.pi * t / 1.5)   # figure-8
        hip_y = self.hip_height_m + 0.10 * math.sin(2 * math.pi * t / 2.0)
        leg = 0.75
        for name in names:
            if name == "hip":
                p = np.array([hip_x, hip_y, hip_z])
            elif name == "chest":
                p = np.array([hip_x, hip_y + 0.35, hip_z])
            elif "knee" in name:
                side = 0.10 if name.startswith("r") else -0.10
                p = np.array([hip_x + side, hip_y - leg / 2, hip_z])
            else:  # feet
                side = 0.10 if name.startswith("r") else -0.10
                p = np.array([hip_x + side, hip_y - leg, hip_z])
            out.append({"name": name, "x": float(p[0]), "y": float(p[1]),
                        "z": float(p[2])})
        return out
