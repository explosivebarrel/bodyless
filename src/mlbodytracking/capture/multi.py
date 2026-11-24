"""Multi-camera capture hub with timestamp synchronization for 3D triangulation."""

from __future__ import annotations

import threading
from typing import Any

from mlbodytracking.capture.camera import Camera
from mlbodytracking.config import SecondaryCameraConfig


def build_secondary_source(cfg: SecondaryCameraConfig) -> Camera | None:
    """Instantiate the secondary camera if enabled."""
    if not cfg.enabled:
        return None
    return Camera(
        index=cfg.index,
        width=cfg.width,
        height=cfg.height,
        dshow=cfg.dshow,
        mirror_input=cfg.mirror_input,
        rotate_deg=cfg.rotate_deg,
        autofocus=cfg.autofocus,
        focus=cfg.focus,
        fourcc=cfg.fourcc,
        target_fps=cfg.fps,
    )


class MultiCameraHub:
    """Coordinates primary SourceHub and an optional secondary camera for multi-view capture."""

    def __init__(self, primary: Any, secondary: Any = None) -> None:
        self.primary = primary
        self._secondary = secondary
        self._lock = threading.Lock()

    @property
    def secondary(self) -> Any:
        with self._lock:
            return self._secondary

    def set_secondary(self, source: Any) -> None:
        """Hot-swap or disable the secondary camera, closing the old one asynchronously."""
        with self._lock:
            old, self._secondary = self._secondary, source
        if old is not None and old is not source:
            def _close_old():
                try:
                    old.close()
                except Exception:
                    pass
            threading.Thread(target=_close_old, name="sec-cam-close", daemon=True).start()

    def latest_all(self) -> list[tuple[Any, float]]:
        """Return [(frame, ts), ...] for primary and active secondary camera."""
        out = [self.primary.latest()]
        sec = self.secondary
        if sec is not None:
            out.append(sec.latest())
        return out

    def latest_synced(self, max_skew_ms: float = 40.0) -> tuple[tuple[Any, float], tuple[Any, float] | None, float | None]:
        """Return (primary_pair, secondary_pair_or_None, skew_ms_or_None).

        If the secondary camera is missing, closed, or its latest frame is older
        than `max_skew_ms` relative to the primary frame, secondary is returned as None
        so the caller can cleanly fall back to single-camera mode without stalling.
        """
        f0, ts0 = self.primary.latest()
        sec = self.secondary
        if sec is None or f0 is None:
            return (f0, ts0), None, None

        f1, ts1 = sec.latest()
        if f1 is None or ts1 <= 0.0:
            return (f0, ts0), None, None

        skew_ms = abs(ts0 - ts1) * 1000.0
        if skew_ms > max_skew_ms:
            return (f0, ts0), None, round(skew_ms, 1)
        return (f0, ts0), (f1, ts1), round(skew_ms, 1)

    def info(self) -> dict[str, Any]:
        sec = self.secondary
        return {
            "primary": self.primary.info() if hasattr(self.primary, "info") else {},
            "secondary": sec.info() if (sec is not None and hasattr(sec, "info")) else None,
        }

    def close(self) -> None:
        sec = self.secondary
        if sec is not None:
            try:
                sec.close()
            except Exception:
                pass
