"""Empirical per-device camera mode probing with persistent JSON cache.

Many USB webcams report inaccurate FPS/codec capabilities in OS descriptors.
This module probes candidate (width, height, fps, fourcc) modes using real
frame capture, caches verified profiles keyed by device fingerprint (not
volatile USB index), and supports forced re-probing at any time.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("mlbodytracking.capture.probe")

DEFAULT_CACHE_PATH = Path("cache") / "camera_profiles.json"

DEFAULT_CANDIDATES: list[tuple[int, int, int, str]] = [
    (1920, 1080, 30, "MJPG"),
    (1440, 1080, 30, "MJPG"),
    (1280, 960, 30, "MJPG"),
    (1280, 720, 30, "MJPG"),
    (640, 480, 30, "MJPG"),
    (640, 360, 30, "MJPG"),
    (640, 480, 60, "MJPG"),
    (640, 360, 60, "MJPG"),
    (1280, 720, 30, "YUY2"),
    (640, 480, 30, "YUY2"),
]


def device_fingerprint(name: str | None, dup_num: int, dshow: bool) -> str:
    """Build a stable cache key independent of volatile USB device index."""
    backend = "dshow" if (os.name == "nt" and dshow) else ("msmf" if os.name == "nt" else "v4l2")
    clean = (name or "unknown").strip().lower()
    return f"{clean}#{dup_num}:{backend}"


def _read_all_profiles(cache_path: Path = DEFAULT_CACHE_PATH) -> dict[str, Any]:
    if not cache_path.exists():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        log.warning("probe: failed to read cache %s", cache_path)
        return {}


def _write_all_profiles(data: dict[str, Any], cache_path: Path = DEFAULT_CACHE_PATH) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(cache_path)


def load_cached_profile(key: str, cache_path: Path = DEFAULT_CACHE_PATH) -> dict[str, Any] | None:
    """Return cached probe profile dict for key, or None if not probed yet."""
    return _read_all_profiles(cache_path).get(key)


def save_cached_profile(key: str, profile: dict[str, Any], cache_path: Path = DEFAULT_CACHE_PATH) -> None:
    """Persist a device probe profile atomically."""
    data = _read_all_profiles(cache_path)
    data[key] = profile
    _write_all_profiles(data, cache_path)


def delete_cached_profile(key: str, cache_path: Path = DEFAULT_CACHE_PATH) -> bool:
    """Remove a cached probe profile so the next check re-probes the device."""
    data = _read_all_profiles(cache_path)
    if key not in data:
        return False
    del data[key]
    _write_all_profiles(data, cache_path)
    return True


def _capture_backend(dshow: bool) -> int:
    import cv2

    if os.name == "nt":
        return cv2.CAP_DSHOW if dshow else cv2.CAP_MSMF
    if hasattr(cv2, "CAP_V4L2"):
        return cv2.CAP_V4L2
    return cv2.CAP_ANY


def probe_camera_modes(
    index: int,
    *,
    name: str | None = None,
    dup_num: int = 0,
    dshow: bool = False,
    candidates: list[tuple[int, int, int, str]] | None = None,
    warmup_frames: int = 4,
    measure_frames: int = 12,
    progress_cb: Callable[[float, str], None] | None = None,
    cache_path: Path = DEFAULT_CACHE_PATH,
    save_cache: bool = True,
) -> dict[str, Any]:
    """Actively probe candidate camera modes and measure actual resolution/FPS.

    Caller must ensure the camera slot is not actively opened by another thread.
    """
    import cv2

    cand_list = candidates or DEFAULT_CANDIDATES
    backend = _capture_backend(dshow)
    key = device_fingerprint(name, dup_num, dshow)
    results: list[dict[str, Any]] = []

    total = max(1, len(cand_list))
    for i, (w, h, target_fps, fourcc) in enumerate(cand_list):
        desc = f"{w}x{h} @ {target_fps} fps ({fourcc})"
        if progress_cb is not None:
            progress_cb((i / total) * 100.0, f"Testing {desc}")

        cap = None
        try:
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                results.append({
                    "width": w, "height": h, "fps": target_fps, "fourcc": fourcc,
                    "status": "failed", "reason": "open_failed",
                })
                continue

            if not dshow and os.name == "nt" and hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if fourcc and len(fourcc) == 4:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            cap.set(cv2.CAP_PROP_FPS, target_fps)

            actual_w = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0))
            actual_h = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))

            # Discard warmup frames so auto-exposure / USB buffers settle
            ok_warm = True
            for _ in range(max(0, warmup_frames)):
                ok, _ = cap.read()
                if not ok:
                    ok_warm = False
                    break
            if not ok_warm:
                results.append({
                    "width": w, "height": h, "fps": target_fps, "fourcc": fourcc,
                    "status": "failed", "reason": "read_failed",
                })
                continue

            t0 = time.perf_counter()
            got = 0
            for _ in range(max(2, measure_frames)):
                ok, _ = cap.read()
                if not ok:
                    break
                got += 1
            elapsed = max(1e-4, time.perf_counter() - t0)
            if got < 2:
                results.append({
                    "width": w, "height": h, "fps": target_fps, "fourcc": fourcc,
                    "status": "failed", "reason": "insufficient_frames",
                })
                continue

            fps_actual = round(got / elapsed, 1)
            frame_ms = round((elapsed / got) * 1000.0, 1)
            matched = (actual_w == w and actual_h == h)
            results.append({
                "width": actual_w if matched else w,
                "height": actual_h if matched else h,
                "actual_width": actual_w,
                "actual_height": actual_h,
                "fps": int(round(fps_actual)) if matched else target_fps,
                "fps_actual": fps_actual,
                "frame_ms": frame_ms,
                "formats": [fourcc.lower()],
                "fourccs": [fourcc],
                "verified": matched,
                "status": "verified" if matched else "mismatch",
                "label": (
                    f"{actual_w}×{actual_h} · {fps_actual:.1f} fps · {fourcc}"
                    if matched
                    else f"{w}×{h} → {actual_w}×{actual_h} · {fps_actual:.1f} fps · {fourcc}"
                ),
            })
        except Exception as exc:
            results.append({
                "width": w, "height": h, "fps": target_fps, "fourcc": fourcc,
                "status": "failed", "reason": str(exc),
            })
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

    verified_modes = [r for r in results if r.get("status") == "verified"]
    verified_modes.sort(key=lambda r: (r["width"] * r["height"], r.get("fps_actual", 0.0)), reverse=True)

    profile = {
        "key": key,
        "name": name or f"Camera {index}",
        "backend": "dshow" if (os.name == "nt" and dshow) else ("msmf" if os.name == "nt" else "v4l2"),
        "probed_at": time.time(),
        "modes": verified_modes,
        "all_results": results,
    }
    if save_cache:
        save_cached_profile(key, profile, cache_path=cache_path)
    if progress_cb is not None:
        progress_cb(100.0, f"Done — {len(verified_modes)} verified modes")
    return profile


@dataclass
class _ProbeState:
    running: bool = False
    done: bool = False
    progress_pct: float = 0.0
    message: str = ""
    error: str | None = None
    slot: int | None = None
    modes_found: int = 0
    profile: dict[str, Any] | None = None

    def snapshot(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "done": self.done,
            "progress_pct": round(self.progress_pct, 1),
            "message": self.message,
            "error": self.error,
            "slot": self.slot,
            "modes_found": self.modes_found,
        }


_probe_lock = threading.Lock()
_probe_state = _ProbeState()


def get_probe_status() -> dict[str, Any]:
    with _probe_lock:
        return _probe_state.snapshot()


def start_probe_job(
    *,
    slot: int,
    index: int,
    name: str | None,
    dup_num: int,
    dshow: bool,
    force: bool = True,
    release_fn: Callable[[], None] | None = None,
    reopen_fn: Callable[[], None] | None = None,
    on_complete: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Start a background camera probe job, temporarily releasing and restoring the camera."""
    with _probe_lock:
        if _probe_state.running:
            return _probe_state.snapshot()
        _probe_state.running = True
        _probe_state.done = False
        _probe_state.error = None
        _probe_state.progress_pct = 0.0
        _probe_state.message = "Starting probe…"
        _probe_state.slot = slot
        _probe_state.modes_found = 0
        _probe_state.profile = None

    def _run() -> None:
        key = device_fingerprint(name, dup_num, dshow)
        try:
            if not force:
                cached = load_cached_profile(key)
                if cached is not None:
                    with _probe_lock:
                        _probe_state.progress_pct = 100.0
                        _probe_state.message = f"Loaded cached profile ({len(cached.get('modes', []))} modes)"
                        _probe_state.modes_found = len(cached.get("modes", []))
                        _probe_state.profile = cached
                        _probe_state.done = True
                        _probe_state.running = False
                    if on_complete is not None:
                        on_complete()
                    return

            if release_fn is not None:
                release_fn()
                time.sleep(0.25)

            def _progress(pct: float, msg: str) -> None:
                with _probe_lock:
                    _probe_state.progress_pct = pct
                    _probe_state.message = msg

            profile = probe_camera_modes(
                index=index,
                name=name,
                dup_num=dup_num,
                dshow=dshow,
                progress_cb=_progress,
            )
            if on_complete is not None:
                on_complete()
            with _probe_lock:
                _probe_state.progress_pct = 100.0
                _probe_state.message = f"Verified {len(profile.get('modes', []))} modes"
                _probe_state.modes_found = len(profile.get("modes", []))
                _probe_state.profile = profile
                _probe_state.done = True
                _probe_state.running = False
        except Exception as exc:
            log.exception("probe job failed for slot=%s index=%s", slot, index)
            with _probe_lock:
                _probe_state.error = str(exc)
                _probe_state.message = f"Probe failed: {exc}"
                _probe_state.running = False
                _probe_state.done = False
        finally:
            if reopen_fn is not None:
                try:
                    reopen_fn()
                except Exception:
                    log.exception("failed to reopen camera slot=%s after probe", slot)

    threading.Thread(target=_run, name=f"cam-probe-{slot}", daemon=True).start()
    return get_probe_status()
