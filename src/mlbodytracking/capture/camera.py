"""Camera capture.

DirectShow-first on Windows: the default MSMF backend returns zero frames from
OBS Virtual Camera (debugging history in docs/00-START-HERE.md). Every frame is
timestamped at grab time — the OSC output has no timestamps of its own, so
latency compensation starts here (docs/04, docs/05).
"""

import logging
import os
import threading
import time
from collections import deque

import cv2

log = logging.getLogger(__name__)


class Camera:
    """Background camera reader with automatic reconnect.

    The thread continuously grabs frames; `latest()` returns the most recent
    one. If the camera dies (OBS virtual cam stopped, USB unplug) the thread
    retries opening every `reconnect_s` seconds instead of crashing the app.
    """

    kind = "opencv"

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720,
                 dshow: bool = True, reconnect_s: float = 2.0,
                 mirror_input: bool = False, rotate_deg: int = 0,
                 autofocus: bool = True, focus: float | None = None,
                 zoom: float | None = None,
                 manual_exposure: bool = False, exposure: float = -5.0,
                 gain: float = 64.0,
                 fourcc: str = "MJPG", target_fps: int = 30):
        self.index = index
        self.width = width
        self.height = height
        self.mirror_input = mirror_input   # horizontal flip, toggles live
        self.rotate_deg = int(rotate_deg) % 360
        self.autofocus = bool(autofocus)
        self.focus = focus
        self.zoom = float(zoom) if zoom is not None else None
        self.manual_exposure = bool(manual_exposure)
        self.exposure = float(exposure)
        self.gain = float(gain)
        self.fourcc = (fourcc or "").strip().upper()
        self.target_fps = int(target_fps) if target_fps else 0
        self._backend = (
            (cv2.CAP_DSHOW if dshow else cv2.CAP_MSMF)
            if os.name == "nt"
            else cv2.CAP_ANY
        )
        self._reconnect_s = reconnect_s
        self._reopen = False
        self._actual: tuple[int, int] | None = None   # actual delivered frame size

        self._cap: cv2.VideoCapture | None = None
        self._lock = threading.Condition()
        self._stop = threading.Event()
        self._frame = None
        self._ts = 0.0
        self._grab_ts: deque[float] = deque(maxlen=60)
        self._open_failed_logged = False
        self._thread = threading.Thread(target=self._loop, name=f"camera-{index}", daemon=True)
        self._thread.start()

    def _open(self) -> bool:
        cap = cv2.VideoCapture(self.index, self._backend)
        if not cap.isOpened():
            cap.release()
            if not self._open_failed_logged:
                log.warning("camera #%d: failed to open (in use by another slot/app or disconnected)", self.index)
                self._open_failed_logged = True
            return False
        self._open_failed_logged = False
        if len(self.fourcc) == 4:
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
            except Exception:
                pass
        if self.width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if len(self.fourcc) == 4:
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
            except Exception:
                pass
        if self.target_fps > 0:
            cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        if self._backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        try:
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 1.0 if self.autofocus else 0.0)
            if not self.autofocus and self.focus is not None:
                cap.set(cv2.CAP_PROP_FOCUS, float(self.focus))
            if self.zoom is not None:
                cap.set(cv2.CAP_PROP_ZOOM, float(self.zoom))
        except Exception:
            pass
        self._apply_exposure(cap)
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        log.info("camera #%d: opened %dx%d (requested %dx%d, fourcc=%s)",
                 self.index, actual_w, actual_h, self.width, self.height, self.fourcc or "auto")
        self._cap = cap
        return True

    def _apply_exposure(self, cap: cv2.VideoCapture) -> None:
        try:
            if self.manual_exposure:
                # DSHOW uses 0.25 for manual exposure, MSMF/V4L2 use 1.0
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25 if self._backend == cv2.CAP_DSHOW else 1.0)
                cap.set(cv2.CAP_PROP_EXPOSURE, float(self.exposure))
                cap.set(cv2.CAP_PROP_GAIN, float(self.gain))
            else:
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75 if self._backend == cv2.CAP_DSHOW else 3.0)
        except Exception:
            pass

    def set_exposure(self, manual: bool, exposure: float | None = None, gain: float | None = None) -> None:
        """Toggle manual exposure (to unlock 30fps in dim rooms) live."""
        self.manual_exposure = bool(manual)
        if exposure is not None:
            self.exposure = float(exposure)
        if gain is not None:
            self.gain = float(gain)
        cap = self._cap
        if cap is not None:
            self._apply_exposure(cap)

    def set_autofocus(self, enabled: bool, focus: float | None = None) -> None:
        """Toggle webcam autofocus (or lock manual focus) live."""
        self.autofocus = bool(enabled)
        if focus is not None:
            self.focus = float(focus)
        cap = self._cap
        if cap is not None:
            try:
                cap.set(cv2.CAP_PROP_AUTOFOCUS, 1.0 if self.autofocus else 0.0)
                if not self.autofocus and self.focus is not None:
                    cap.set(cv2.CAP_PROP_FOCUS, float(self.focus))
            except Exception:
                pass

    def get_zoom(self) -> float | None:
        """Read current hardware UVC zoom (CAP_PROP_ZOOM), or None if unsupported."""
        cap = self._cap
        if cap is None:
            return self.zoom
        try:
            v = float(cap.get(cv2.CAP_PROP_ZOOM))
            return round(v, 1) if v >= 0 else self.zoom
        except Exception:
            return self.zoom

    def set_zoom(self, zoom: float | None) -> None:
        """Set hardware UVC zoom (CAP_PROP_ZOOM) live."""
        self.zoom = float(zoom) if zoom is not None else None
        cap = self._cap
        if cap is not None and self.zoom is not None:
            try:
                cap.set(cv2.CAP_PROP_ZOOM, float(self.zoom))
            except Exception:
                pass

    def apply_resolution(self, width: int, height: int) -> None:
        """Request a new capture size; the capture is reopened live. The
        driver may negotiate a different size — read actual_size()."""
        self.width = width
        self.height = height
        self._reopen = True

    def apply_capture_settings(
        self,
        width: int | None = None,
        height: int | None = None,
        fourcc: str | None = None,
        target_fps: int | None = None,
    ) -> None:
        """Update capture format/size/fps and reopen cleanly in the capture thread."""
        if width is not None and width > 0:
            self.width = int(width)
        if height is not None and height > 0:
            self.height = int(height)
        if fourcc is not None:
            self.fourcc = str(fourcc).strip().upper()
        if target_fps is not None:
            self.target_fps = int(target_fps) if target_fps else 0
        self._reopen = True

    def actual_size(self) -> tuple[int, int] | None:
        return self._actual

    def info(self) -> dict:
        return {"kind": self.kind, "state": "streaming" if self.opened
                else "closed", "index": self.index, "opened": self.opened,
                "fps": round(self.fps, 1)}

    def _loop(self) -> None:
        while not self._stop.is_set():
            if self._reopen and self._cap is not None:
                self._cap.release()
                self._cap = None
                self._reopen = False
                self._actual = None
                time.sleep(0.05)
            if self._cap is None:
                if not self._open():
                    time.sleep(self._reconnect_s)
                    continue
            ok, frame = self._cap.read()
            if not ok or frame is None or frame.size == 0:
                log.warning("camera #%d: read() failed — reopening", self.index)
                self._cap.release()
                self._cap = None
                continue
            if frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            elif frame.ndim == 3 and frame.shape[2] == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_YUY2)
            rot = self.rotate_deg
            if rot == 90:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            elif rot == 180:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            elif rot == 270:
                frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
            if self.mirror_input:
                frame = cv2.flip(frame, 1)
            self._actual = (frame.shape[1], frame.shape[0])
            now = time.time()
            with self._lock:
                self._frame = frame
                self._ts = now
                self._lock.notify_all()
            self._grab_ts.append(now)

    def wait_frame(self, last_ts: float, timeout: float = 0.02) -> tuple:
        """Block until a frame newer than last_ts arrives or timeout elapses."""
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
        """(frame_copy, grab_timestamp) or (None, 0.0) before the first frame."""
        with self._lock:
            if self._frame is None:
                return None, 0.0
            return self._frame.copy(), self._ts

    def meta(self) -> tuple:
        """((width, height), grab_timestamp) without copying the frame —
        cheap enough to poll at 20 Hz from the status WebSocket."""
        with self._lock:
            size = ((self._frame.shape[1], self._frame.shape[0])
                    if self._frame is not None else None)
            return size, self._ts

    @property
    def opened(self) -> bool:
        return self._cap is not None

    @property
    def fps(self) -> float:
        ts = list(self._grab_ts)
        if len(ts) < 2:
            return 0.0
        span = ts[-1] - ts[0]
        return (len(ts) - 1) / span if span > 0 else 0.0

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            self._lock.notify_all()
        self._thread.join(timeout=3)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
