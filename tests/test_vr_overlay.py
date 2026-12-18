"""Tests for the SteamVR Dashboard Overlay plugin (Pillow renderer, actions, API)."""

from types import SimpleNamespace

import pytest

from mlbodytracking.config import AppConfig
from mlbodytracking.output.vr_overlay import (
    PANEL_H,
    PANEL_W,
    VROverlayRenderer,
    _snapshot_runtime,
    execute_vr_action,
)


def test_vr_overlay_renderer_produces_rgba_and_buttons(tmp_path):
    cfg = AppConfig.load(str(tmp_path / "cfg.json"))
    tel_records = [{"t": 10.0 + i * 0.033, "e2e_ms": 40.0 + (i % 10), "gate": "sent"} for i in range(20)]
    tel = SimpleNamespace(recent=lambda n=60: tel_records[-n:])
    runtime = {"config": cfg, "telemetry": tel, "pose_frozen": False}

    snap = _snapshot_runtime(runtime)
    raw, buttons = VROverlayRenderer().render(snap, hover_action="freeze_pose", cursor_xy=(800, 40))

    assert len(raw) == PANEL_W * PANEL_H * 4
    ids = {b.action_id for b in buttons}
    assert {
        "freeze_pose", "align_hmd", "toggle_triangulate",
        "toggle_mirror", "toggle_anchor",
        "toggle_osc", "toggle_slimevr", "toggle_vmt", "toggle_openvr",
        "scale:-0.05", "scale:+0.05", "yaw:-15", "yaw:+15",
        "fps:90", "filter:toggle", "filter:low_latency", "predict:25",
    } <= ids


def test_vr_overlay_execute_actions(tmp_path):
    cfg = AppConfig.load(str(tmp_path / "cfg.json"))
    cfg.save()
    solver = SimpleNamespace(scale_m=1.0, yaw_offset_deg=0.0, anchor_relative=False)

    class DummyEngine:
        def __init__(self):
            self.hz = 90
            self.pred = 0.0
        def configure(self, interp_rate_hz=None, predict_ms=None):
            if interp_rate_hz is not None:
                self.hz = interp_rate_hz
            if predict_ms is not None:
                self.pred = predict_ms

    eng = DummyEngine()
    runtime = {"config": cfg, "solver": solver, "motion_engine": eng, "filters": None, "pipeline": None}

    assert execute_vr_action("scale:+0.05", runtime) is True
    assert solver.scale_m == pytest.approx(1.05)

    assert execute_vr_action("yaw:-15", runtime) is True
    assert solver.yaw_offset_deg == pytest.approx(-15.0)

    assert execute_vr_action("fps:120", runtime) is True
    assert eng.hz == 120

    assert execute_vr_action("filter:low_latency", runtime) is True
    assert cfg.filt.min_cutoff == pytest.approx(1.2)
    assert runtime["filters"] is not None

    assert execute_vr_action("predict:25", runtime) is True
    assert eng.pred == pytest.approx(25.0)

    assert execute_vr_action("toggle_mirror", runtime) is True
    assert cfg.solve.mirror_trackers is True

    assert execute_vr_action("toggle_triangulate", runtime) is True
    assert cfg.solve.multicam_triangulate is False


def test_vr_overlay_api_endpoint(tmp_path, monkeypatch):
    from starlette.testclient import TestClient
    from mlbodytracking.capture.source import SourceHub
    from mlbodytracking.server.app import create_app
    from tests.test_server import MockCamera

    started = []
    stopped = []

    class FakePlugin:
        def __init__(self, runtime=None, mode="dashboard", width_m=1.6, fps=12,
                     alpha=0.95, gaze_fade_deg=0.0,
                     pos_xyz=(0.0, 0.08, -0.15), rot_pyr=(-25.0, 0.0, 0.0)):
            self.connected = False
            self.visible = False
            self.last_error = None
            self.mode = mode
            self.width_m = width_m
            self.alpha = alpha
            self.gaze_fade_deg = gaze_fade_deg
            self.pos_xyz = pos_xyz
            self.rot_pyr = rot_pyr
        def start(self):
            started.append(True)
        def stop(self):
            stopped.append(True)
        def apply_config(self, **kw):
            for k, v in kw.items():
                if v is not None:
                    setattr(self, k, v)

    monkeypatch.setattr("mlbodytracking.output.vr_overlay.VROverlayPlugin", FakePlugin)

    cfg = AppConfig.load(str(tmp_path / "config.json"))
    cfg.save()
    cam = SourceHub(MockCamera())
    runtime = {"config": cfg, "camera": cam, "solver": None, "filters": None, "sender": None, "telemetry": None, "pattern": None}
    app = create_app(cam, cfg.camera, runtime=runtime)
    client = TestClient(app)

    res_on = client.post("/api/config/vr-overlay", json={
        "enabled": True, "mode": "left_hand", "width_m": 0.4,
        "pos_x": 0.05, "pos_y": 0.1, "pos_z": -0.2, "rot_pitch": -30.0,
    })
    assert res_on.status_code == 200
    assert res_on.json()["enabled"] is True
    assert res_on.json()["mode"] == "left_hand"
    assert res_on.json()["width_m"] == pytest.approx(0.4)
    assert len(started) == 1
    st_vr = client.get("/api/status").json()["vr_overlay"]
    assert st_vr["enabled"] is True
    assert st_vr["mode"] == "left_hand"
    assert st_vr["pos_x"] == pytest.approx(0.05)

    res_off = client.post("/api/config/vr-overlay", json={"enabled": False})
    assert res_off.status_code == 200
    assert res_off.json()["enabled"] is False
    assert len(stopped) == 1


def test_d3d11_texture_uploader_smoke():
    import ctypes, os
    if os.name != "nt":
        pytest.skip("Windows-only D3D11 test")
    from mlbodytracking.output.vr_overlay import _D3D11TextureUploader
    up = _D3D11TextureUploader(64, 64)
    try:
        assert up.handle.value
        buf = (ctypes.c_ubyte * (64 * 64 * 4))()
        up.upload(buf)
    finally:
        up.close()


def test_gaze_angle_alpha_fade():
    import numpy as np
    from mlbodytracking.output.vr_overlay import _compute_gaze_alpha

    # Overlay at origin facing +Z toward HMD at (0, 0, 1) -> 0 deg angle -> full alpha
    ov = np.eye(3, 4, dtype=float)
    hmd_front = np.eye(3, 4, dtype=float)
    hmd_front[2, 3] = 1.0
    assert _compute_gaze_alpha(hmd_front, ov, 0.9, 55.0) == pytest.approx(0.9)

    # HMD off to the side at (1, 0, 0) -> 90 deg > 55+5 -> faded to 0.0
    hmd_side = np.eye(3, 4, dtype=float)
    hmd_side[0, 3] = 1.0
    assert _compute_gaze_alpha(hmd_side, ov, 0.9, 55.0) == pytest.approx(0.0)

    # Disabled gaze fade (0 deg) -> always returns base alpha even at 90 deg
    assert _compute_gaze_alpha(hmd_side, ov, 0.9, 0.0) == pytest.approx(0.9)
