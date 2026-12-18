"""Tests for granular Privacy options (head-only mosaic) and VirtualCam output."""

import numpy as np
import pytest

from mlbodytracking.config import AppConfig
from mlbodytracking.pose.privacy import PrivacyProcessor


def test_body_mosaic_head_only_leaves_body_unblurred():
    # Create a high-frequency checkerboard image so pixelation noticeably changes pixels
    h, w = 480, 640
    yy, xx = np.indices((h, w))
    frame = np.where(((xx // 2) + (yy // 2)) % 2 == 0, 240, 20).astype(np.uint8)
    frame = np.stack([frame, frame, frame], axis=-1)

    k2d = np.zeros((17, 2), dtype=np.float32)
    scores = np.ones(17, dtype=np.float32)
    # Head at y=90, shoulders at y=160, hips at y=300, knees/ankles lower
    k2d[0] = [320, 90]
    k2d[1] = [310, 82]; k2d[2] = [330, 82]
    k2d[3] = [295, 90]; k2d[4] = [345, 90]
    k2d[5] = [270, 160]; k2d[6] = [370, 160]
    k2d[11] = [285, 300]; k2d[12] = [355, 300]
    k2d[13] = [285, 380]; k2d[14] = [355, 380]
    k2d[15] = [285, 450]; k2d[16] = [355, 450]

    proc = PrivacyProcessor()
    # Warm up streak >= 3
    for _ in range(3):
        out = proc.apply(frame, "body_mosaic", k2d=k2d, scores=scores, blur_body=False, blur_head=True, mosaic_px=20)

    # Head region must be pixelated (changed from original checkerboard)
    assert not np.array_equal(out[70:110, 300:340], frame[70:110, 300:340])
    # Lower leg region (y=410..460) must remain unblurred when blur_body=False
    assert np.array_equal(out[410:460, 280:360], frame[410:460, 280:360])


def test_virtual_cam_output_and_api(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from starlette.testclient import TestClient
    from mlbodytracking.capture.source import SourceHub
    from mlbodytracking.output.virtual_cam import VirtualCamOutput
    from mlbodytracking.server.app import create_app
    from tests.test_server import MockCamera

    sent_frames = []

    class FakeVCam:
        def __init__(self, width, height, fps, fmt=None):
            self.width = width
            self.height = height
            self.fps = fps
            self.device = "OBS Virtual Camera"
        def send(self, frm):
            sent_frames.append(frm.shape)
        def close(self):
            pass

    fake_mod = SimpleNamespace(Camera=FakeVCam, PixelFormat=SimpleNamespace(BGR="BGR"))
    monkeypatch.setitem(sys.modules, "pyvirtualcam", fake_mod)

    vcam = VirtualCamOutput(fps=30, slot=0)
    assert vcam.send(np.zeros((480, 640, 3), dtype=np.uint8)) is True
    assert vcam.active is True
    assert vcam.sent_frames == 1
    assert sent_frames == [(480, 640, 3)]
    vcam.close()
    assert vcam.active is False

    cfg = AppConfig.load(str(tmp_path / "config.json"))
    cfg.save()
    cam = SourceHub(MockCamera())
    runtime = {"config": cfg, "camera": cam, "solver": None, "filters": None, "sender": None, "telemetry": None, "pattern": None}
    app = create_app(cam, cfg.camera, runtime=runtime)
    client = TestClient(app)

    res = client.post("/api/config/virtual-cam", json={"enabled": True, "slot": 0, "fps": 30})
    assert res.status_code == 200
    assert res.json()["enabled"] is True
    assert runtime["virtual_cam"] is not None
    assert client.get("/api/status").json()["virtual_cam"]["enabled"] is True

    res_off = client.post("/api/config/virtual-cam", json={"enabled": False})
    assert res_off.status_code == 200
    assert res_off.json()["enabled"] is False
    assert runtime["virtual_cam"] is None
