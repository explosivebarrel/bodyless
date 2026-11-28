"""Synchronized multi-camera session recorder and replay frame source.

Records raw camera frames from all active slots into debug/replays/<clip>/
(MJPG .avi per slot + meta.json) and can hot-swap live cameras with a
looping ReplayCamera per slot via SourceHub / MultiCameraHub.
"""

from __future__ import annotations

import json
import logging
import shutil
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2

log = logging.getLogger(__name__)

REPLAYS_DIR = Path("debug") / "replays"


class ReplayCamera:
    """Camera-compatible frame source fed by ReplayDriver."""

    kind = "replay"

    def __init__(self, slot: int, width: int, height: int, fps: float = 30.0) -> None:
        self.slot = slot
        self.index = slot
        self.width = width
        self.height = height
        self.mirror_input = False
        self.rotate_deg = 0
        self._target_fps = float(fps) if fps > 0 else 30.0
        self._lock = threading.Condition()
        self._stop = threading.Event()
        self._frame = None
        self._ts = 0.0
        self._grab_ts: deque[float] = deque(maxlen=60)

    def push_frame(self, frame: Any, ts: float) -> None:
        with self._lock:
            self._frame = frame
            self._ts = ts
            self._lock.notify_all()
        self._grab_ts.append(ts)

    def wait_frame(self, last_ts: float, timeout: float = 0.02) -> tuple:
        with self._lock:
            if self._frame is None or self._ts == last_ts:
                self._lock.wait_for(
                    lambda: self._stop.is_set() or (self._frame is not None and self._ts != last_ts),
                    timeout=timeout,
                )
            if self._frame is None:
                return None, 0.0
            return self._frame.copy(), self._ts

    def latest(self) -> tuple:
        with self._lock:
            if self._frame is None:
                return None, 0.0
            return self._frame.copy(), self._ts

    def meta(self) -> tuple:
        with self._lock:
            size = ((self._frame.shape[1], self._frame.shape[0])
                    if self._frame is not None else (self.width, self.height))
            return size, self._ts

    def actual_size(self) -> tuple[int, int] | None:
        return (self.width, self.height)

    @property
    def opened(self) -> bool:
        return not self._stop.is_set()

    @property
    def fps(self) -> float:
        ts = list(self._grab_ts)
        if len(ts) < 2:
            return self._target_fps
        span = ts[-1] - ts[0]
        return (len(ts) - 1) / span if span > 0 else self._target_fps

    def info(self) -> dict[str, Any]:
        return {"kind": "replay", "slot": self.slot, "width": self.width, "height": self.height}

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            self._lock.notify_all()


class ReplayManager:
    """Manages recording clips from active cameras and playing them back."""

    def __init__(self, replays_dir: Path | str = REPLAYS_DIR) -> None:
        self.replays_dir = Path(replays_dir)
        self._lock = threading.Lock()

        # Recording state
        self._rec_stop = threading.Event()
        self._rec_thread: threading.Thread | None = None
        self._rec_active = False
        self._rec_started_t = 0.0
        self._rec_frames = 0
        self._rec_clip_name = ""

        # Replay state
        self._play_stop = threading.Event()
        self._play_thread: threading.Thread | None = None
        self._play_active = False
        self._play_paused = False
        self._play_clip = ""
        self._play_idx = 0
        self._play_total = 0
        self._play_slots: list[int] = []
        self._play_cameras: dict[int, ReplayCamera] = {}

    def list_clips(self) -> list[dict[str, Any]]:
        if not self.replays_dir.exists():
            return []
        clips: list[dict[str, Any]] = []
        for d in sorted(self.replays_dir.iterdir(), reverse=True):
            meta_p = d / "meta.json"
            if not d.is_dir() or not meta_p.exists():
                continue
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                clips.append({
                    "name": d.name,
                    "created_at": meta.get("created_at", ""),
                    "fps": meta.get("fps", 30.0),
                    "slots": meta.get("slots", [0]),
                    "frames": meta.get("frames", 0),
                    "duration_s": meta.get("duration_s", 0.0),
                })
            except Exception:
                continue
        return clips

    def status(self) -> dict[str, Any]:
        with self._lock:
            rec_elapsed = round(time.time() - self._rec_started_t, 1) if self._rec_active else 0.0
            return {
                "recording": self._rec_active,
                "record_clip": self._rec_clip_name if self._rec_active else None,
                "record_elapsed_s": rec_elapsed,
                "record_frames": self._rec_frames if self._rec_active else 0,
                "replaying": self._play_active,
                "active_clip": self._play_clip if self._play_active else None,
                "paused": self._play_paused if self._play_active else False,
                "frame_idx": self._play_idx if self._play_active else 0,
                "total_frames": self._play_total if self._play_active else 0,
                "slots": list(self._play_slots) if self._play_active else [],
            }

    def start_recording(
        self, camera: Any, multi_hub: Any = None, duration_s: float = 15.0, name: str | None = None
    ) -> dict[str, Any]:
        with self._lock:
            if self._rec_active:
                return {"error": "already recording"}
            if self._play_active:
                return {"error": "cannot record while replaying"}

            clip_name = (name or "").strip() or f"clip_{time.strftime('%Y%m%d_%H%M%S')}"
            clip_name = "".join(c for c in clip_name if c.isalnum() or c in ("_", "-")) or f"clip_{int(time.time())}"
            clip_dir = self.replays_dir / clip_name
            clip_dir.mkdir(parents=True, exist_ok=True)

            self._rec_stop.clear()
            self._rec_active = True
            self._rec_started_t = time.time()
            self._rec_frames = 0
            self._rec_clip_name = clip_name

        def _rec_loop() -> None:
            writers: dict[int, cv2.VideoWriter] = {}
            slot_sizes: dict[int, tuple[int, int]] = {}
            rel_times: list[float] = []
            last_ts0 = 0.0
            t0 = time.perf_counter()
            max_dur = max(1.0, min(120.0, float(duration_s)))
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            fps_est = 30.0
            try:
                if hasattr(camera, "fps") and camera.fps > 1.0:
                    fps_est = min(60.0, max(5.0, round(float(camera.fps), 1)))
                while not self._rec_stop.is_set() and (time.perf_counter() - t0) < max_dur:
                    pairs: dict[int, tuple[Any, float]] = {}
                    if multi_hub is not None and hasattr(multi_hub, "latest_all"):
                        for idx, pair in enumerate(multi_hub.latest_all()):
                            if pair[0] is not None:
                                pairs[idx] = pair
                    else:
                        f0, ts0 = camera.latest()
                        if f0 is not None:
                            pairs[0] = (f0, ts0)

                    if 0 not in pairs:
                        time.sleep(0.01)
                        continue
                    _, ts0 = pairs[0]
                    if ts0 == last_ts0:
                        time.sleep(0.005)
                        continue
                    last_ts0 = ts0

                    for s, (fr, _) in pairs.items():
                        h, w = fr.shape[:2]
                        if s not in writers:
                            slot_sizes[s] = (w, h)
                            writers[s] = cv2.VideoWriter(
                                str(clip_dir / f"cam_{s}.avi"), fourcc, fps_est, (w, h)
                            )
                        if (w, h) != slot_sizes[s]:
                            fr = cv2.resize(fr, slot_sizes[s])
                        writers[s].write(fr)

                    rel_times.append(round(time.perf_counter() - t0, 4))
                    with self._lock:
                        self._rec_frames = len(rel_times)
            finally:
                for w_obj in writers.values():
                    try:
                        w_obj.release()
                    except Exception:
                        pass
                dur = round(time.perf_counter() - t0, 2)
                actual_fps = round(len(rel_times) / dur, 2) if dur > 0 and rel_times else fps_est
                meta = {
                    "name": clip_name,
                    "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "fps": actual_fps,
                    "slots": sorted(writers.keys()),
                    "sizes": {str(k): list(v) for k, v in slot_sizes.items()},
                    "frames": len(rel_times),
                    "duration_s": dur,
                    "timestamps": rel_times,
                }
                try:
                    (clip_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
                except Exception as exc:
                    log.warning("replay: failed to write meta.json: %s", exc)
                with self._lock:
                    self._rec_active = False

        self._rec_thread = threading.Thread(target=_rec_loop, name="replay-record", daemon=True)
        self._rec_thread.start()
        return {"started": True, "clip": clip_name, "duration_s": duration_s}

    def stop_recording(self) -> dict[str, Any]:
        with self._lock:
            if not self._rec_active:
                return {"stopped": False, "note": "not recording"}
            clip = self._rec_clip_name
        self._rec_stop.set()
        if self._rec_thread is not None:
            self._rec_thread.join(timeout=3.0)
        return {"stopped": True, "clip": clip}

    def start_replay(self, clip_name: str, camera_hub: Any, multi_hub: Any = None) -> dict[str, Any]:
        clip_dir = self.replays_dir / clip_name
        meta_p = clip_dir / "meta.json"
        if not meta_p.exists():
            return {"error": f"clip {clip_name!r} not found"}

        self.stop_recording()
        self.stop_replay_driver_only()

        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        slots: list[int] = [int(s) for s in meta.get("slots", [0])]
        fps = float(meta.get("fps", 30.0) or 30.0)
        sizes: dict[str, list[int]] = meta.get("sizes", {})
        timestamps: list[float] = meta.get("timestamps", [])

        # Load frames into memory for crisp, zero-jitter looping (clips are ~10-15s)
        slot_frames: dict[int, list[Any]] = {}
        for s in slots:
            avi_p = clip_dir / f"cam_{s}.avi"
            if not avi_p.exists():
                continue
            cap = cv2.VideoCapture(str(avi_p))
            frames: list[Any] = []
            while True:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                frames.append(fr)
            cap.release()
            if frames:
                slot_frames[s] = frames

        if 0 not in slot_frames or not slot_frames[0]:
            return {"error": f"clip {clip_name!r} has no frames"}

        total = min(len(v) for v in slot_frames.values())
        replay_cams: dict[int, ReplayCamera] = {}
        for s, frames in slot_frames.items():
            wh = sizes.get(str(s), [frames[0].shape[1], frames[0].shape[0]])
            rc = ReplayCamera(slot=s, width=int(wh[0]), height=int(wh[1]), fps=fps)
            rc.push_frame(frames[0], time.time())
            replay_cams[s] = rc

        with self._lock:
            self._play_stop.clear()
            self._play_active = True
            self._play_paused = False
            self._play_clip = clip_name
            self._play_idx = 0
            self._play_total = total
            self._play_slots = sorted(replay_cams.keys())
            self._play_cameras = replay_cams

        # Swap live sources out for ReplayCamera instances
        camera_hub.switch(replay_cams[0])
        if multi_hub is not None:
            for s, rc in replay_cams.items():
                if s > 0:
                    multi_hub.set_slot(s, rc)

        def _play_loop() -> None:
            idx = 0
            dt_default = 1.0 / max(1.0, fps)
            try:
                while not self._play_stop.is_set():
                    with self._lock:
                        paused = self._play_paused
                    if paused:
                        time.sleep(0.03)
                        continue

                    now = time.time()
                    for s, rc in replay_cams.items():
                        frames = slot_frames[s]
                        rc.push_frame(frames[idx % len(frames)], now)

                    with self._lock:
                        self._play_idx = idx

                    next_idx = (idx + 1) % total
                    if timestamps and next_idx > 0 and next_idx < len(timestamps):
                        dt = max(0.005, min(0.5, timestamps[next_idx] - timestamps[idx]))
                    else:
                        dt = dt_default
                    idx = next_idx
                    time.sleep(dt)
            finally:
                slot_frames.clear()

        self._play_thread = threading.Thread(target=_play_loop, name="replay-play", daemon=True)
        self._play_thread.start()
        return {"replaying": True, "clip": clip_name, "frames": total, "fps": fps, "slots": self._play_slots}

    def stop_replay_driver_only(self) -> None:
        self._play_stop.set()
        if self._play_thread is not None:
            self._play_thread.join(timeout=2.0)
            self._play_thread = None
        with self._lock:
            for rc in self._play_cameras.values():
                rc.close()
            self._play_cameras.clear()
            self._play_active = False
            self._play_paused = False
            self._play_clip = ""
            self._play_idx = 0
            self._play_total = 0
            self._play_slots = []

    def stop_replay(self, cfg: Any, camera_hub: Any, multi_hub: Any = None) -> dict[str, Any]:
        from mlbodytracking.capture.multi import build_secondary_source
        from mlbodytracking.capture.source import build_source

        self.stop_replay_driver_only()
        if cfg is not None and camera_hub is not None:
            camera_hub.switch(build_source(cfg))
        if cfg is not None and multi_hub is not None:
            multi_hub.set_secondary(build_secondary_source(cfg.secondary_camera))
            for idx, ec in enumerate(getattr(cfg, "extra_cameras", [])):
                multi_hub.set_slot(idx + 2, build_secondary_source(ec))
        return {"replaying": False}

    def set_paused(self, paused: bool | None = None) -> dict[str, Any]:
        with self._lock:
            if not self._play_active:
                return {"error": "not replaying"}
            self._play_paused = (not self._play_paused) if paused is None else bool(paused)
            return {"paused": self._play_paused}

    def delete_clip(self, clip_name: str) -> dict[str, Any]:
        with self._lock:
            if self._play_active and self._play_clip == clip_name:
                return {"error": "cannot delete active replay clip"}
        clip_dir = self.replays_dir / clip_name
        if not clip_dir.exists():
            return {"error": "clip not found"}
        shutil.rmtree(clip_dir, ignore_errors=True)
        return {"deleted": clip_name}
