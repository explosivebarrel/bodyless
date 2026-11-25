"""GET /api/config/capabilities — the UI contract must stay in sync with
the detector-endpoint validation (they share one source in
mlbodytracking.capabilities; the detector-switch 400 lived in drift)."""

from fastapi.testclient import TestClient

from mlbodytracking.capabilities import capabilities
from mlbodytracking.config import AppConfig
from mlbodytracking.server.app import create_app
from mlbodytracking.solve.strategies import build_solver
from tests.test_server import MockCamera


def test_capabilities_contract(tmp_path):
    cfg = AppConfig.load(str(tmp_path / "config.json"))
    from mlbodytracking.capture.source import SourceHub
    camera = SourceHub(MockCamera())
    solver = build_solver(cfg.solve, cfg.anthro, "keypoint_dz")
    runtime = {"config": cfg, "solver": solver, "sender": None,
               "filters": None, "camera": camera, "pattern": None,
               "telemetry": None, "anthro_collect": None,
               "anthro_result": None, "pipeline": None}
    client = TestClient(create_app(camera, cfg.camera, pose_worker=None,
                                   solver=solver, runtime=runtime))
    res = client.get("/api/config/capabilities")
    assert res.status_code == 200
    caps = res.json()

    # the contract must cover exactly the detectors the endpoint validates
    from mlbodytracking.capabilities import DETECTOR_ENGINES
    assert set(caps["detectors"]) == set(DETECTOR_ENGINES)
    for name, spec in caps["detectors"].items():
        assert spec["engines"] == list(DETECTOR_ENGINES[name])
        assert spec["default_engine"] in spec["engines"]
        assert spec["strategy"] in caps["solver_strategies"]
    assert caps["detectors"]["multihmr"]["variants"] == ["672_B", "672_S",
                                                         "896_L"]
    assert caps["detectors"]["instanthmr"]["variants"] == ["nano", "tiny",
                                                           "small", "medium"]
    assert caps["detectors"]["instanthmr"]["fit_options"] == [0, 1, 2]
    # mesh detectors must not show the rtmw3d pose-model block
    assert caps["detectors"]["rtmw3d"]["has_pose_model_block"] is True
    assert caps["detectors"]["multihmr"]["has_pose_model_block"] is False
    for key in ("solver_strategies", "pose_precisions", "pose_engines",
                "depth_modes"):
        assert key in caps and caps[key]


def test_telemetry_records_carry_time(tmp_path):
    """Mini-graphs need a time-based x: Telemetry stamps wall-clock t."""
    cfg = AppConfig.load(str(tmp_path / "config.json"))
    from mlbodytracking.capture.source import SourceHub
    camera = SourceHub(MockCamera())
    solver = build_solver(cfg.solve, cfg.anthro, "keypoint_dz")
    runtime = {"config": cfg, "solver": solver, "sender": None,
               "filters": None, "camera": camera, "pattern": None,
               "telemetry": None, "anthro_collect": None,
               "anthro_result": None, "pipeline": None}
    client = TestClient(create_app(camera, cfg.camera, pose_worker=None,
                                   solver=solver, runtime=runtime))
    import time
    from mlbodytracking.debug import Telemetry
    tel = Telemetry()
    runtime["telemetry"] = tel
    tel.record({"body_score": 0.5})
    with client.websocket_connect("/ws/status") as ws:
        frame = ws.receive_json()
    recs = frame["telemetry"]["records"]
    assert recs and all("t" in r for r in recs)
    assert all(isinstance(r["t"], (int, float)) and r["t"] <= time.time() + 5
               for r in recs)


def test_percentiles_cached_but_fresh():
    """percentiles() is called from the 20 Hz WS loop — it must serve a
    1 s cache, yet reflect new records once the cache expires."""
    from mlbodytracking.debug import Telemetry
    tel = Telemetry()
    for v in (10.0, 20.0, 30.0):
        tel.record({"infer_ms": v})
    p1 = tel.percentiles()
    assert p1["infer_ms"]["p50"] == 20.0
    # within the cache window: same dict identity, no recompute
    assert tel.percentiles() is p1
    tel.record({"infer_ms": 40.0})
    assert tel.percentiles() is p1  # still cached
    tel._pct_at = 0.0  # expire the cache
    p2 = tel.percentiles()
    assert p2 is not p1 and p2["infer_ms"]["p50"] == 30.0
