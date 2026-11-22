"""Status-payload contract + detector hot-swap validation.

Regression ground for the "switch detector -> 500" class of bugs: the
status payload reads ~15 attributes off the live solver and estimator,
and every detector/strategy combination must satisfy that contract or
the 20 Hz WebSocket throws and the frontend dies.

No GPU: real solver objects are cheap to build; detector constructors
and RTMW3D are monkeypatched with stubs.
"""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from mlbodytracking.config import AppConfig
from mlbodytracking.output.osc import OSCTrackerSender
from mlbodytracking.server.app import create_app
from mlbodytracking.solve.strategies import build_solver
from tests.test_server import MockCamera


class StubEstimator:
    """What the status payload + main.py expect from ANY detector."""
    def __init__(self, mesh: bool):
        self.providers = {"pose_model": "stub", "det_model": "stub"}
        self._mesh = mesh

    # mesh detectors (multihmr/instanthmr) have no rtmw3d internals
    precision = "fp16"
    engine = "cuda"
    model_path = "models/rtmw3d-x_384x288.onnx"
    det_model_path = None
    tracker = None  # absent on mesh detectors -> hasattr guard

    def gate_stats(self):
        return {"enabled": False, "skipped_frames": 0, "frames": 0,
                "frac": 0.0, "last_changed_frac": 0.0}


class StubPoseWorker:
    def __init__(self, estimator):
        self.estimator = estimator
        self._stats = {"detected": True, "body_score": 0.7, "infer_ms": 10.0,
                       "gate": "sent", "trackers_sent": 8}

    def stats(self):
        return dict(self._stats)


def make_client(tmp_path, solver, estimator=None):
    cfg = AppConfig.load(str(tmp_path / "config.json"))
    from mlbodytracking.capture.source import SourceHub
    camera = SourceHub(MockCamera())
    runtime = {
        "config": cfg, "solver": solver, "sender": None, "filters": None,
        "camera": camera, "pattern": None, "telemetry": None,
        "anthro_collect": None, "anthro_result": None, "pipeline": None,
    }
    worker = StubPoseWorker(estimator) if estimator is not None else None
    app = create_app(camera, cfg.camera, pose_worker=worker,
                     solver=solver, runtime=runtime)
    return TestClient(app), runtime, cfg


# every solve-block key the frontend reads (CalibrationPanel/ModelPanel)
SOLVE_KEYS = ["scale_m", "yaw_offset_deg", "user_height_m", "depth_mode",
              "fov_deg", "camera_height_m", "camera_pitch_deg",
              "camera_roll_deg", "hip_height_auto", "hip_height_m",
              "hip_depth_m", "dz_gain", "leg_dz_gain", "leg_dz_max_m",
              "strategy", "kin_z_prior", "kin_flip_deg", "detector",
              "detector_engine", "mhmr_variant", "mirror_trackers",
              "yaw_rotates_output", "det_precision", "det_cadence_mode",
              "det_interval_s", "det_score_thr", "anchor_relative"]
MODEL_KEYS = ["precision", "engine", "pose_file", "gate",
              "requested_precision"]


@pytest.mark.parametrize("strategy", ["keypoint_dz", "kinematic", "mesh"])
def test_status_contract_all_strategies(tmp_path, strategy):
    """GET /api/status must render the full solve block for every solver —
    regression: MeshSolver had no user_height_m and the 20 Hz WS threw
    AttributeError, killing the frontend."""
    solver = build_solver(AppConfig.load().solve, AppConfig.load().anthro,
                          strategy)
    client, runtime, cfg = make_client(
        tmp_path, solver,
        estimator=StubEstimator(mesh=(strategy == "mesh")))
    res = client.get("/api/status")
    assert res.status_code == 200, res.text
    body = res.json()
    for key in SOLVE_KEYS:
        assert key in body["solve"], f"{strategy}: solve missing '{key}'"
    for key in MODEL_KEYS:
        assert key in body["model"], f"{strategy}: model missing '{key}'"
    assert body["pose"]["providers"] is not None
    assert body["solve"]["strategy"] == strategy


def test_ws_frame_all_strategies(tmp_path):
    """The 20 Hz WS frame must render too (the crash surfaced there first):
    websocket_connect + receive over every strategy."""
    for strategy in ("keypoint_dz", "kinematic", "mesh"):
        solver = build_solver(AppConfig.load().solve, AppConfig.load().anthro,
                              strategy)
        client, _, _ = make_client(
            tmp_path, solver,
            estimator=StubEstimator(mesh=(strategy == "mesh")))
        with client.websocket_connect("/ws/status") as ws:
            frame = ws.receive_json()
        assert frame["solve"]["strategy"] == strategy


def test_detector_switch_retargets_strategy(tmp_path, monkeypatch):
    """Detector hot-swap must re-pick the solver strategy BOTH ways:
    mesh detectors need the mesh solver (world_pts), rtmw3d needs
    keypoint_dz (a mesh solver returns [] on keypoints — trackers would
    vanish after switching back)."""
    from mlbodytracking.pose import multihmr as mhmr_mod
    from mlbodytracking.pose import rtmw3d as rtmw3d_mod
    from mlbodytracking.server import app as app_mod

    monkeypatch.setattr(mhmr_mod, "MultiHMRDetector",
                        lambda **kw: StubEstimator(mesh=True))
    monkeypatch.setattr(rtmw3d_mod, "RTMW3D",
                        lambda **kw: StubEstimator(mesh=False))
    monkeypatch.setattr(rtmw3d_mod, "resolve_precision",
                        lambda p, prec: (p, "fp32"))
    built = []
    real_build = app_mod.build_solver if hasattr(app_mod, "build_solver") \
        else None

    # the endpoint imports build_solver inside the function from
    # mlbodytracking.solve.strategies — patch the source module
    from mlbodytracking.solve import strategies as strat_mod
    orig_build = strat_mod.build_solver

    def spy_build(cfg_solve, anthro, strategy, rig_cfg=None):
        built.append((strategy, rig_cfg))
        return orig_build(cfg_solve, anthro, strategy, rig_cfg)

    monkeypatch.setattr(strat_mod, "build_solver", spy_build)

    solver = build_solver(AppConfig.load().solve, AppConfig.load().anthro,
                          "keypoint_dz")
    client, runtime, cfg = make_client(
        tmp_path, solver, estimator=StubEstimator(mesh=False))

    res = client.post("/api/config/detector",
                      json={"detector": "multihmr", "engine": "pytorch"})
    assert res.status_code == 200, res.text
    assert runtime["config"].solve.strategy == "mesh"
    assert built[-1][0] == "mesh"
    assert built[-1][1] is not None     # rig travels with the hot-swap
    assert runtime["solver"].strategy == "mesh"

    # switch back: rtmw3d must re-select keypoint_dz, not leave mesh
    res = client.post("/api/config/detector", json={"detector": "rtmw3d"})
    assert res.status_code == 200, res.text
    assert runtime["config"].solve.strategy == "keypoint_dz"
    assert built[-1][0] == "keypoint_dz"
    assert built[-1][1] is not None
    assert runtime["solver"].strategy == "keypoint_dz"

    # explicit strategy choices are kept when compatible
    client.post("/api/config/strategy", json={"strategy": "kinematic"})
    built.clear()
    res = client.post("/api/config/detector", json={"detector": "rtmw3d"})
    assert res.status_code == 200
    assert runtime["config"].solve.strategy == "kinematic"
    assert built == []  # no rebuild needed


def test_detector_switch_validates_inputs(tmp_path):
    client, runtime, _ = make_client(
        tmp_path, build_solver(AppConfig.load().solve,
                               AppConfig.load().anthro, "keypoint_dz"))
    res = client.post("/api/config/detector", json={"detector": "hax"})
    assert res.status_code == 400
    # an incompatible engine is NORMALIZED to the detector's default
    # (a UI switch carries the previous detector's engine — it must not
    # block the switch), unknown garbage values normalize the same way
    res = client.post("/api/config/detector",
                      json={"detector": "multihmr", "engine": "hax"})
    assert res.status_code == 200
    assert runtime["config"].pose.detector_engine == "pytorch"
    res = client.post("/api/config/detector",
                      json={"detector": "instanthmr", "engine": "pytorch"})
    assert res.status_code == 200
    assert runtime["config"].pose.detector_engine == "cuda"  # normalized

    res = client.post("/api/config/detector",
                      json={"detector": "multihmr", "variant": "hax"})
    assert res.status_code == 400
    # pose_worker=None path: saved, not applied
    res = client.post("/api/config/detector",
                      json={"detector": "instanthmr", "engine": "cuda"})
    assert res.status_code == 200
    assert res.json()["applied"] is False
    assert runtime["config"].pose.detector == "instanthmr"


def test_model_block_generic_mesh_estimator(tmp_path):
    """A mesh-detector estimator (no .tracker) must produce a model block
    without input_size — the frontend indexed input_size[2] and crashed."""
    client, _, _ = make_client(
        tmp_path, build_solver(AppConfig.load().solve,
                               AppConfig.load().anthro, "mesh"),
        estimator=StubEstimator(mesh=True))
    res = client.get("/api/status")
    assert res.status_code == 200
    model = res.json()["model"]
    assert model["pose_file"]  # falls back to the detector/model name
    assert "input_size" not in model or model["input_size"] is None


def test_strategy_endpoint_rejects_unknown(tmp_path):
    client, runtime, _ = make_client(
        tmp_path, build_solver(AppConfig.load().solve,
                               AppConfig.load().anthro, "keypoint_dz"))
    res = client.post("/api/config/strategy", json={"strategy": "hax"})
    assert res.status_code == 400
    res = client.post("/api/config/strategy", json={"strategy": "mesh"})
    assert res.status_code == 200
    assert runtime["config"].solve.strategy == "mesh"


def test_detector_switch_without_pose_worker_saves(tmp_path):
    """pose disabled: the switch persists and reports applied=false."""
    cfg = AppConfig.load(str(tmp_path / "config.json"))
    from mlbodytracking.capture.source import SourceHub
    camera = SourceHub(MockCamera())
    solver = build_solver(cfg.solve, cfg.anthro, "keypoint_dz")
    runtime = {"config": cfg, "solver": solver, "sender": None,
               "filters": None, "camera": camera, "pattern": None,
               "telemetry": None, "anthro_collect": None,
               "anthro_result": None, "pipeline": None}
    app = create_app(camera, cfg.camera, pose_worker=None, solver=solver,
                     runtime=runtime)
    client = TestClient(app)
    res = client.post("/api/config/detector",
                      json={"detector": "multihmr", "engine": "tensorrt",
                            "variant": "672_B"})
    assert res.status_code == 200
    body = res.json()
    assert body["applied"] is False
    assert cfg.pose.detector == "multihmr"
    assert cfg.pose.detector_engine == "tensorrt"
    assert cfg.pose.mhmr_variant == "672_B"


def test_mesh_solver_pipeline_end_to_end(tmp_path):
    """The mesh strategy end-to-end through Pipeline.process on slot-layout
    world_pts (what both mesh detectors emit) — no GPU."""
    from mlbodytracking.solve.contracts import Observation
    from mlbodytracking.solve.pipeline import Pipeline
    from mlbodytracking.solve.predict import PosePredictor
    from mlbodytracking.solve.skeleton import (
        L_ANKLE, L_HIP, L_KNEE, L_SHOULDER, R_ANKLE, R_HIP, R_KNEE,
        R_SHOULDER)

    cfg = AppConfig.load(str(tmp_path / "config.json"))
    solver = build_solver(cfg.solve, cfg.anthro, "mesh")
    solver.apply_config(cfg.solve)
    pipeline = Pipeline(solver=solver, filters=None,
                        predictor=PosePredictor(), sender=None, config=cfg)

    wp = np.zeros((133, 3))
    for slot, (x, h) in ((L_SHOULDER, (-0.18, 1.45)), (R_SHOULDER, (0.18, 1.45)),
                         (L_HIP, (-0.10, 0.95)), (R_HIP, (0.10, 0.95)),
                         (L_KNEE, (-0.11, 0.50)), (R_KNEE, (0.11, 0.50)),
                         (L_ANKLE, (-0.11, 0.07)), (R_ANKLE, (0.11, 0.07))):
        wp[slot] = [x, 1.2 - h, 2.5]
    obs = Observation(world_pts=wp, frame_w=1280, frame_h=720, frame_ts=None)
    stats = {"body_score": 0.8}
    trackers = pipeline.process(obs, stats)
    assert stats["gate"] == "sent"
    assert [t.name for t in trackers] == ["hip", "chest", "r_foot",
                                          "r_ankle", "r_knee", "l_foot",
                                          "l_ankle", "l_knee"]
    assert abs(trackers[0].position[2] - 2.5) < 0.2  # absolute placement

    # no-person path
    stats2 = {}
    assert pipeline.process(Observation(), stats2) == []
    assert stats2["gate"] == "no_person"
