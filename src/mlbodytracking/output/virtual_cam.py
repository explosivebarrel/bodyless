"""Virtual webcam output (pyvirtualcam / OBS Virtual Camera) for anonymized preview."""

from __future__ import annotations

import logging
import threading
from typing import Any

import numpy as np

log = logging.getLogger(__name__)


class VirtualCamOutput:
    """Streams processed preview frames (with privacy & skeleton overlay) to a virtual webcam."""

    def __init__(self, fps: int = 30, slot: int = 0) -> None:
        self.fps = max(5, min(60, int(fps)))
        self.slot = int(slot)
        self._lock = threading.Lock()
        self._cam: Any = None
        self._size: tuple[int, int] | None = None
        self.device_name: str | None = None
        self.last_error: str | None = None
        self.sent_frames: int = 0

    @property
    def active(self) -> bool:
        return self._cam is not None

    def send(self, frame_bgr: np.ndarray | None) -> bool:
        if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
            return False
        h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        with self._lock:
            if self._cam is None or self._size != (w, h):
                self._close_unlocked()
                try:
                    import pyvirtualcam
                    self._cam = pyvirtualcam.Camera(
                        width=w,
                        height=h,
                        fps=self.fps,
                        fmt=pyvirtualcam.PixelFormat.BGR,
                    )
                    self._size = (w, h)
                    self.device_name = getattr(self._cam, "device", "Virtual Camera")
                    self.last_error = None
                    log.info("virtual_cam opened: %s (%dx%d @ %d fps)", self.device_name, w, h, self.fps)
                except Exception as exc:
                    self.last_error = str(exc)
                    self._cam = None
                    self._size = None
                    return False
            try:
                self._cam.send(np.ascontiguousarray(frame_bgr))
                self.sent_frames += 1
                return True
            except Exception as exc:
                self.last_error = str(exc)
                return False

    def _close_unlocked(self) -> None:
        if self._cam is not None:
            try:
                self._cam.close()
            except Exception:
                pass
            self._cam = None
            self._size = None

    def close(self) -> None:
        with self._lock:
            self._close_unlocked()
