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
        zoom=getattr(cfg, "zoom", None),
        manual_exposure=getattr(cfg, "manual_exposure", False),
        exposure=getattr(cfg, "exposure", -5.0),
        gain=getattr(cfg, "gain", 64.0),
        fourcc=cfg.fourcc,
        target_fps=cfg.fps,
    )


class MultiCameraHub:
    """Coordinates primary SourceHub and 0..N secondary/extra cameras for multi-view capture."""

    def __init__(self, primary: Any, secondary: Any = None, extras: list[Any] | None = None) -> None:
        self.primary = primary
        self._extras: list[Any] = []
        if secondary is not None:
            self._extras.append(secondary)
        if extras:
            self._extras.extend(e for e in extras if e is not None)
        self._lock = threading.Lock()

    @property
    def secondary(self) -> Any:
        with self._lock:
            return self._extras[0] if self._extras else None

    def extras(self) -> list[Any]:
        with self._lock:
            return list(self._extras)

    def get_slot(self, slot: int) -> Any:
        if slot == 0:
            return self.primary
        idx = slot - 1
        with self._lock:
            return self._extras[idx] if 0 <= idx < len(self._extras) else None

    def _close_async(self, src: Any) -> None:
        if src is None:
            return
        def _close_old():
            try:
                src.close()
            except Exception:
                pass
        threading.Thread(target=_close_old, name="sec-cam-close", daemon=True).start()

    def set_secondary(self, source: Any) -> None:
        """Hot-swap or disable slot 1 (secondary camera), closing the old one asynchronously."""
        with self._lock:
            old = self._extras[0] if self._extras else None
            if source is None:
                if self._extras:
                    self._extras.pop(0)
            else:
                if self._extras:
                    self._extras[0] = source
                else:
                    self._extras.append(source)
        if old is not None and old is not source:
            self._close_async(old)

    def set_slot(self, slot: int, source: Any) -> None:
        """Hot-swap extra camera at slot >= 1."""
        if slot == 0:
            if hasattr(self.primary, "switch"):
                self.primary.switch(source)
            return
        idx = slot - 1
        old = None
        with self._lock:
            while len(self._extras) <= idx:
                self._extras.append(None)
            old, self._extras[idx] = self._extras[idx], source
        if old is not None and old is not source:
            self._close_async(old)

    def add_slot(self, source: Any) -> int:
        """Append a new extra camera and return its slot index (>= 1)."""
        with self._lock:
            self._extras.append(source)
            return len(self._extras)

    def remove_slot(self, slot: int) -> None:
        """Remove and close extra camera at slot >= 1."""
        if slot <= 0:
            return
        idx = slot - 1
        old = None
        with self._lock:
            if 0 <= idx < len(self._extras):
                old = self._extras.pop(idx)
        if old is not None:
            self._close_async(old)

    def latest_all(self) -> list[tuple[Any, float]]:
        """Return [(frame, ts), ...] for primary and all active extra cameras."""
        out = [self.primary.latest()]
        for sec in self.extras():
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

    def latest_synced_all(
        self, max_skew_ms: float = 90.0
    ) -> tuple[dict[int, tuple[Any, float]], dict[int, tuple[Any, float]], dict[int, float]]:
        """Return (synced_by_slot, all_by_slot, skew_ms_by_slot) across all 0..N-1 cameras.

        Slot 0 is always present in both dicts when primary has a frame.
        """
        f0, ts0 = self.primary.latest()
        if f0 is None:
            return {}, {}, {}
        synced: dict[int, tuple[Any, float]] = {0: (f0, ts0)}
        all_frames: dict[int, tuple[Any, float]] = {0: (f0, ts0)}
        skews: dict[int, float] = {}
        for idx, sec in enumerate(self.extras()):
            slot = idx + 1
            if sec is None:
                continue
            fi, tsi = sec.latest()
            if fi is None or tsi <= 0.0:
                continue
            all_frames[slot] = (fi, tsi)
            skew_ms = abs(ts0 - tsi) * 1000.0
            skews[slot] = round(skew_ms, 1)
            if skew_ms <= max_skew_ms:
                synced[slot] = (fi, tsi)
        return synced, all_frames, skews

    def info(self) -> dict[str, Any]:
        sec = self.secondary
        return {
            "primary": self.primary.info() if hasattr(self.primary, "info") else {},
            "secondary": sec.info() if (sec is not None and hasattr(sec, "info")) else None,
            "extras_count": len(self.extras()),
        }

    def close(self) -> None:
        for sec in self.extras():
            if sec is not None:
                try:
                    sec.close()
                except Exception:
                    pass
