"""Endpoint coverage for the remaining UI buttons (everything the web
frontend can trigger that test_server.py + test_status_contract.py don't
already exercise). GPU-free: stubs/monkeypatches for the heavy paths."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from mlbodytracking.config import AppConfig
from mlbodytracking.output.osc import OSCTrackerSender
from mlbodytracking.server.app import create_app
from mlbodytracking.solve.strategies import build_solver
from tests.test_server import MockCamera
from tests.test_status_contract import StubEstimator


@pytest.fixture
def coverage_client(tmp_path):
    cfg = AppConfig.load(str(tmp_path / "config.json"))
    from mlbodytracking.capture.source import SourceHub
    camera = SourceHub(MockCamera())
    solver = build_solver(cfg.solve, cfg.anthro, "keypoint_dz")
    solver.apply_config(cfg.solve)
    solver.torso_len_m = cfg.anthro.segments_m.get("torso_len")
    solver.segments_m = dict(cfg.anthro.segments_m)
    sender = OSCTrackerSender("127.0.0.1", 9000)
    runtime = {
        "config": cfg, "solver": solver, "sender": sender, "filters": None,
        "camera": camera, "pattern": None, "telemetry": None,
        "anthro_collect": None, "anthro_result": None, "pipeline": None,
        "steamvr": None, "slimevr": None,
    }
    app = create_app(camera, cfg.camera, pose_worker=None, solver=solver,
                     runtime=runtime)
    return TestClient(app), runtime, camera, tmp_path


def test_camera_resolution_roundtrip(coverage_client):
    client, runtime, camera, tmp_path = coverage_client
    res = client.get("/api/camera/resolution")
    assert res.status_code == 200
    body = res.json()
    assert body["requested"]["width"] == 1280
    assert body["actual"] == [1280, 720]

    res = client.post("/api/camera/resolution?width=960&height=540")
    assert res.status_code == 200
    assert camera._source.width == 960
    saved = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert saved["camera"]["width"] == 960
    assert saved["camera"]["height"] == 540

    # a zero/negative request changes nothing
    client.post("/api/camera/resolution?width=0&height=0")
    assert camera._source.width == 960


def test_calib_yaw_endpoint(coverage_client):
    client, runtime, _, tmp_path = coverage_client
    res = client.post("/api/calib/yaw")
    assert res.status_code == 200
    assert "error" in res.json()  # no metric skeleton yet

    pts = np.zeros((133, 3))
    pts[5], pts[6] = [-0.15, 1.45, 2.5], [0.15, 1.45, 2.5]
    pts[11], pts[12] = [-0.10, 0.95, 2.5], [0.10, 0.95, 2.5]
    runtime["solver"].last_metric = pts
    res = client.post("/api/calib/yaw")
    assert res.status_code == 200
    assert "error" not in res.json()
    saved = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert "yaw_offset_deg" in saved["solve"]


def test_debug_pattern_endpoint(coverage_client):
    client, runtime, _, _ = coverage_client
    # no pattern object -> explicit 400 (the UI shows the error toast)
    assert client.post("/api/debug/pattern").status_code == 400
    from mlbodytracking.debug import TestPattern
    runtime["pattern"] = TestPattern()
    res = client.post("/api/debug/pattern")
    assert res.status_code == 200
    assert res.json()["pattern_s"] == pytest.approx(10.0)


def test_debug_record_endpoint(coverage_client, tmp_path, monkeypatch):
    client, runtime, _, _ = coverage_client
    res = client.post("/api/debug/record?enable=true")
    assert res.status_code == 200
    assert res.json()["error"] == "no telemetry"  # 200-with-error shape

    from mlbodytracking.debug import Telemetry
    monkeypatch.chdir(tmp_path)  # the endpoint writes debug/telemetry.jsonl
    tel = Telemetry()
    runtime["telemetry"] = tel
    res = client.post("/api/debug/record?enable=true")
    assert res.json()["recording"] is True
    res = client.post("/api/debug/record?enable=false")
    assert res.json()["recording"] is False


def test_anthro_manual_and_reset(coverage_client):
    client, runtime, _, tmp_path = coverage_client
    res = client.post("/api/anthro/manual",
                      json={"torso_len": 0.49, "bogus": 1.0})
    assert res.status_code == 200
    assert res.json()["saved"] == {"torso_len": 0.49}
    assert runtime["config"].anthro.source["torso_len"] == "manual"
    assert runtime["solver"].torso_len_m == pytest.approx(0.49)

    res = client.post("/api/anthro/manual", json={"torso_len": 99})
    assert res.status_code == 400  # out of the 0.05..1.0 sanity range

    res = client.post("/api/anthro/reset")
    assert res.status_code == 200
    assert runtime["config"].anthro.source["torso_len"] == "prior"
    saved = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert saved["anthro"]["source"]["torso_len"] == "prior"


def test_reconnect_endpoints(coverage_client):
    client, runtime, _, _ = coverage_client
    # not initialized -> explicit 400 (the UI shows the error toast)
    assert client.post("/api/slimevr/reconnect").status_code == 400
    assert client.post("/api/steamvr/reconnect").status_code == 400

    class StubFeeder:
        connected = False

        def reconnect(self):
            pass

        def connect(self, timeout):
            self.connected = True

    class StubSteamVR:
        connected = False
        available = True

        def reconnect(self):
            pass

        def ensure_connected(self):
            self.connected = True
            return True

    runtime["slimevr"] = StubFeeder()
    runtime["steamvr"] = StubSteamVR()
    assert client.post("/api/slimevr/reconnect").json()["connected"] is True
    body = client.post("/api/steamvr/reconnect").json()
    assert body == {"connected": True, "available": True}


def test_models_list_and_model_apply_paths(tmp_path):
    """modelsList + model hot-swap: saved-not-applied while a mesh detector
    is active (the apply would yank the mesh detector back to rtmw3d), and
    the RTMW3D rebuild path with a stubbed constructor."""
    from mlbodytracking.pose import rtmw3d as rtmw3d_mod
    from mlbodytracking.capture.source import SourceHub

    class StubTracker:
        class pose_model:
            model_input_size = [1, 3, 288, 384]

    stub = StubEstimator(mesh=False)
    stub.tracker = StubTracker()
    stub.gate_stats = lambda: {"enabled": False, "skipped_frames": 0,
                               "frames": 0, "frac": 0.0,
                               "last_changed_frac": 0.0}
    monkey_rtmw3d = lambda **kw: stub
    monkey_resolve = lambda p, prec: (p, "fp32")

    cfg = AppConfig.load(str(tmp_path / "config.json"))
    camera = SourceHub(MockCamera())
    solver = build_solver(cfg.solve, cfg.anthro, "keypoint_dz")
    runtime = {"config": cfg, "solver": solver, "sender": None,
               "filters": None, "camera": camera, "pattern": None,
               "telemetry": None, "anthro_collect": None,
               "anthro_result": None, "pipeline": None}

    # 1) pose disabled: saved, not applied
    app = create_app(camera, cfg.camera, pose_worker=None, solver=solver,
                     runtime=runtime)
    client = TestClient(app)
    res = client.get("/api/config/models")
    assert res.status_code == 200
    assert isinstance(res.json()["models"], list)
    assert "current" in res.json()

    res = client.post("/api/config/model",
                      json={"precision": "fp16", "engine": "cuda"})
    assert res.status_code == 200
    assert res.json()["applied"] is False
    assert cfg.pose.model_precision == "fp16"

    # 2) mesh detector active: saved with the yank-warning note
    class StubWorker:
        def __init__(self, est):
            self.estimator = est

    cfg.pose.detector = "instanthmr"
    worker = StubWorker(StubEstimator(mesh=True))
    app = create_app(camera, cfg.camera, pose_worker=worker, solver=solver,
                     runtime=runtime)
    client = TestClient(app)
    res = client.post("/api/config/model",
                      json={"precision": "fp32", "engine": "cuda"})
    assert res.status_code == 200
    body = res.json()
    assert body["applied"] is False
    assert "instanthmr" in body["note"]
    assert isinstance(worker.estimator, StubEstimator)  # not rebuilt

    # 3) rtmw3d active: estimator rebuilt and swapped live
    cfg.pose.detector = "rtmw3d"
    orig_rtmw3d, orig_resolve = rtmw3d_mod.RTMW3D, rtmw3d_mod.resolve_precision
    rtmw3d_mod.RTMW3D = monkey_rtmw3d
    rtmw3d_mod.resolve_precision = monkey_resolve
    try:
        worker = StubWorker(StubEstimator(mesh=False))
        app = create_app(camera, cfg.camera, pose_worker=worker,
                         solver=solver, runtime=runtime)
        client = TestClient(app)
        res = client.post("/api/config/model",
                          json={"precision": "fp32", "engine": "cuda"})
        assert res.status_code == 200
        assert res.json()["applied"] is True
        assert worker.estimator is stub
    finally:
        rtmw3d_mod.RTMW3D = orig_rtmw3d
        rtmw3d_mod.resolve_precision = orig_resolve


def test_source_cameras_no_device(coverage_client, monkeypatch):
    client, _, _, _ = coverage_client

    class FakeAdb:
        def __init__(self, adb_path):
            pass

        def devices(self):
            return []

    monkeypatch.setattr("mlbodytracking.capture.scrcpy.AdbTool", FakeAdb)
    res = client.get("/api/source/cameras")
    assert res.status_code == 409
    assert "no adb device" in res.json()["error"]
