"""Unit tests for empirical camera probing, persistent cache, and probe API routes."""

from types import SimpleNamespace
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mlbodytracking.capture.probe import (
    delete_cached_profile,
    device_fingerprint,
    load_cached_profile,
    probe_camera_modes,
    save_cached_profile,
)
from mlbodytracking.server.routes.source import router as source_router


def test_device_fingerprint_and_cache_roundtrip(tmp_path):
    cache_file = tmp_path / "camera_profiles.json"
    k0 = device_fingerprint("1080P USB Camera", 0, dshow=False)
    k1 = device_fingerprint("1080P USB Camera", 1, dshow=False)
    k_ds = device_fingerprint("1080P USB Camera", 0, dshow=True)

    assert k0 != k1
    assert k0 != k_ds
    assert load_cached_profile(k0, cache_path=cache_file) is None

    prof = {"key": k0, "modes": [{"width": 1280, "height": 960, "fps": 30, "fps_actual": 30.1}]}
    save_cached_profile(k0, prof, cache_path=cache_file)
    assert load_cached_profile(k0, cache_path=cache_file) == prof

    assert delete_cached_profile(k0, cache_path=cache_file) is True
    assert delete_cached_profile(k0, cache_path=cache_file) is False
    assert load_cached_profile(k0, cache_path=cache_file) is None


def test_probe_camera_modes_classifies_verified_mismatch_and_failed(tmp_path, monkeypatch):
    import cv2

    cache_file = tmp_path / "profiles.json"

    class _FakeCap:
        def __init__(self, idx, backend):
            self._w = 0
            self._h = 0
            self._fourcc = 0
            self._open = True

        def isOpened(self):
            return self._open

        def set(self, prop, val):
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                # Simulate camera that supports 1280x720 but falls back on 1920x1080
                if val == 1920:
                    self._w = 640
                    self._h = 480
                else:
                    self._w = int(val)
            elif prop == cv2.CAP_PROP_FRAME_HEIGHT:
                if val != 1080:
                    self._h = int(val)
            elif prop == cv2.CAP_PROP_FOURCC:
                self._fourcc = val
            return True

        def get(self, prop):
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return float(self._w)
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return float(self._h)
            return 0.0

        def read(self):
            # Fail reads specifically for YUY2
            if self._w == 320:
                return False, None
            return True, np.zeros((10, 10, 3), dtype=np.uint8)

        def release(self):
            self._open = False

    monkeypatch.setattr(cv2, "VideoCapture", _FakeCap)

    progress_events = []
    prof = probe_camera_modes(
        index=0,
        name="Test Cam",
        dup_num=0,
        dshow=False,
        candidates=[
            (1280, 720, 30, "MJPG"),
            (1920, 1080, 30, "MJPG"),
            (320, 240, 30, "YUY2"),
        ],
        warmup_frames=1,
        measure_frames=3,
        progress_cb=lambda pct, msg: progress_events.append((pct, msg)),
        cache_path=cache_file,
        save_cache=True,
    )

    assert len(prof["modes"]) == 1
    assert prof["modes"][0]["width"] == 1280
    assert prof["modes"][0]["height"] == 720
    assert prof["modes"][0]["verified"] is True
    assert prof["modes"][0]["status"] == "verified"

    statuses = {r["width"]: r["status"] for r in prof["all_results"]}
    assert statuses[1280] == "verified"
    assert statuses[1920] == "mismatch"
    assert statuses[320] == "failed"
    assert progress_events[-1][0] == 100.0
    assert load_cached_profile(prof["key"], cache_path=cache_file) is not None


def test_probe_status_and_clear_endpoints():
    app = FastAPI()
    app.state.camera = SimpleNamespace()
    app.state.camera_cfg = SimpleNamespace()
    app.include_router(source_router)
    client = TestClient(app)

    r = client.get("/api/camera/probe/status")
    assert r.status_code == 200
    body = r.json()
    assert {"running", "done", "progress_pct", "message", "error", "slot", "modes_found"} <= set(body.keys())
