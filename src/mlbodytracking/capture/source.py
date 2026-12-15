"""Frame source selection: webcam (DirectShow) or phone camera over scrcpy.

SourceHub delegates the Camera frame interface to whichever source is active
so the pose thread never notices a switch; the web UI swaps sources through
build_source + SourceHub.switch.
"""

import threading

from mlbodytracking.capture.camera import Camera
from mlbodytracking.capture.scrcpy import ScrcpySource


def build_source(config) -> object:
    """Build the frame source described by config.source."""
    s = config.source
    if s.type == "scrcpy":
        import os
        adb = os.path.join(s.scrcpy_dir, "adb.exe")
        jar = os.path.join(s.scrcpy_dir, "scrcpy-server")
        exe = os.path.join(s.scrcpy_dir, "scrcpy.exe")
        return ScrcpySource(
            adb_path=adb, server_jar=jar, scrcpy_exe=exe,
            mirror_input=config.camera.mirror_input,
            transport=s.transport, wifi_addr=s.wifi_addr,
            device_serial=s.device_serial, mode=s.mode,
            camera_facing=s.camera_facing, camera_id=s.camera_id,
            camera_zoom=s.camera_zoom,
            max_size=s.max_size, max_fps=s.max_fps,
            orientation=s.orientation, server_version=s.server_version)
    return Camera(index=config.camera.index,
                  width=config.camera.width,
                  height=config.camera.height,
                  dshow=config.camera.dshow,
                  mirror_input=config.camera.mirror_input,
                  rotate_deg=getattr(config.camera, "rotate_deg", 0),
                  autofocus=getattr(config.camera, "autofocus", True),
                  focus=getattr(config.camera, "focus", None),
                  zoom=getattr(config.camera, "zoom", None),
                  manual_exposure=getattr(config.camera, "manual_exposure", False),
                  exposure=getattr(config.camera, "exposure", -5.0),
                  gain=getattr(config.camera, "gain", 64.0),
                  fourcc=getattr(config.camera, "fourcc", "MJPG"),
                  target_fps=getattr(config.camera, "fps", 30))


class SourceHub:
    """Holds the active frame source and hot-swaps it on demand.

    Exposes the Camera frame interface (latest/meta/fps/opened/actual_size/
    apply_resolution/mirror_input/close) plus kind/info for the status API.
    The old source is closed in a background thread: Camera.close() joins its
    worker and must never block the pose loop or a request handler.
    """

    def __init__(self, source):
        self._source = source
        self._lock = threading.Lock()

    def switch(self, source) -> None:
        with self._lock:
            old, self._source = self._source, source

        def _close_old():
            try:
                old.close()
            except Exception:
                pass
        threading.Thread(target=_close_old, name="source-close",
                         daemon=True).start()

    @property
    def source(self):
        return self._source

    @property
    def kind(self) -> str:
        return getattr(self._source, "kind", "opencv")

    def info(self) -> dict:
        return self._source.info()

    # -- Camera-compatible delegation ----------------------------------------

    def latest(self) -> tuple:
        return self._source.latest()

    def wait_frame(self, last_ts: float, timeout: float = 0.02) -> tuple:
        src = self._source
        if hasattr(src, "wait_frame"):
            return src.wait_frame(last_ts, timeout=timeout)
        frame, ts = src.latest()
        if frame is None or ts == last_ts:
            import time
            time.sleep(min(0.001, timeout))
        return src.latest()

    def meta(self) -> tuple:
        return self._source.meta()

    @property
    def opened(self) -> bool:
        return self._source.opened

    @property
    def fps(self) -> float:
        return self._source.fps

    def actual_size(self):
        if hasattr(self._source, "actual_size"):
            return self._source.actual_size()
        return None

    def apply_resolution(self, width: int, height: int) -> None:
        self._source.apply_resolution(width, height)

    def apply_capture_settings(self, **kwargs) -> None:
        if hasattr(self._source, "apply_capture_settings"):
            self._source.apply_capture_settings(**kwargs)

    @property
    def mirror_input(self) -> bool:
        return self._source.mirror_input

    @mirror_input.setter
    def mirror_input(self, v: bool) -> None:
        self._source.mirror_input = v

    @property
    def rotate_deg(self) -> int:
        return int(getattr(self._source, "rotate_deg", 0))

    @rotate_deg.setter
    def rotate_deg(self, v: int) -> None:
        if hasattr(self._source, "rotate_deg"):
            self._source.rotate_deg = int(v) % 360

    def set_autofocus(self, enabled: bool, focus: float | None = None) -> None:
        if hasattr(self._source, "set_autofocus"):
            self._source.set_autofocus(enabled, focus)

    def get_zoom(self) -> float | None:
        if hasattr(self._source, "get_zoom"):
            return self._source.get_zoom()
        return None

    def set_zoom(self, zoom: float | None) -> None:
        if hasattr(self._source, "set_zoom"):
            self._source.set_zoom(zoom)

    def set_exposure(self, manual: bool, exposure: float | None = None, gain: float | None = None) -> None:
        if hasattr(self._source, "set_exposure"):
            self._source.set_exposure(manual, exposure, gain)

    @property
    def index(self):
        return getattr(self._source, "index", None)

    def close(self) -> None:
        self._source.close()
