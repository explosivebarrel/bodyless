"""Unit tests for Stage 1 multi-camera capture, Camera rotation, and config persistence."""

import numpy as np

from mlbodytracking.capture.multi import MultiCameraHub
from mlbodytracking.config import AppConfig


class _StubSource:
    def __init__(self, frame=None, ts=0.0, kind="opencv"):
        self._frame = frame
        self._ts = ts
        self.kind = kind
        self.closed = False

    def latest(self):
        return (self._frame.copy() if self._frame is not None else None), self._ts

    def info(self):
        return {"kind": self.kind, "opened": self._frame is not None}

    def close(self):
        self.closed = True


def test_config_persists_camera_options_and_secondary(tmp_path):
    p = str(tmp_path / "cfg.json")
    cfg = AppConfig.load(p)
    cfg.camera.rotate_deg = 90
    cfg.camera.autofocus = False
    cfg.camera.fourcc = "MJPG"
    cfg.secondary_camera.enabled = True
    cfg.secondary_camera.index = 2
    cfg.secondary_camera.rotate_deg = 270
    cfg.secondary_camera.fov_deg = 79.0
    cfg.save()

    reloaded = AppConfig.load(p)
    assert reloaded.camera.rotate_deg == 90
    assert reloaded.camera.autofocus is False
    assert reloaded.camera.fourcc == "MJPG"
    assert reloaded.secondary_camera.enabled is True
    assert reloaded.secondary_camera.index == 2
    assert reloaded.secondary_camera.rotate_deg == 270
    assert reloaded.secondary_camera.fov_deg == 79.0


def test_multi_camera_hub_synced_within_skew():
    f0 = np.zeros((480, 640, 3), dtype=np.uint8)
    f1 = np.ones((480, 640, 3), dtype=np.uint8)
    s0 = _StubSource(f0, ts=100.000)
    s1 = _StubSource(f1, ts=100.015)

    hub = MultiCameraHub(s0, s1)
    p0, p1, skew = hub.latest_synced(max_skew_ms=40.0)
    assert p0[0] is not None and p1 is not None
    assert skew == 15.0

    # Too much skew (> 40 ms) drops secondary safely without stalling primary
    s1._ts = 100.080
    p0, p1, skew = hub.latest_synced(max_skew_ms=40.0)
    assert p0[0] is not None
    assert p1 is None
    assert skew == 80.0


def test_multi_camera_hub_hot_swap_closes_old():
    s0 = _StubSource()
    s1 = _StubSource()
    s2 = _StubSource()
    hub = MultiCameraHub(s0, s1)
    hub.set_secondary(s2)
    # Give async closer thread a moment
    import time
    time.sleep(0.05)
    assert s1.closed is True
    assert hub.secondary is s2


def test_multi_camera_hub_synced_all_three_cameras():
    f0 = np.zeros((480, 640, 3), dtype=np.uint8)
    f1 = np.ones((480, 640, 3), dtype=np.uint8)
    f2 = np.full((480, 640, 3), 2, dtype=np.uint8)
    s0 = _StubSource(f0, ts=100.000)
    s1 = _StubSource(f1, ts=100.020)
    s2 = _StubSource(f2, ts=100.150)

    hub = MultiCameraHub(s0, s1, extras=[s2])
    synced, all_frames, skews = hub.latest_synced_all(max_skew_ms=50.0)
    assert set(synced.keys()) == {0, 1}
    assert set(all_frames.keys()) == {0, 1, 2}
    assert skews[1] == 20.0
    assert skews[2] == 150.0

    s2._ts = 100.030
    synced, all_frames, skews = hub.latest_synced_all(max_skew_ms=50.0)
    assert set(synced.keys()) == {0, 1, 2}
    assert skews[2] == 30.0
