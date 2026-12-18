"""Unit tests for FastAPI endpoints in mlbodytracking.server.app."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from mlbodytracking.config import AppConfig
from mlbodytracking.output.osc import OSCTrackerSender
from mlbodytracking.server.app import create_app
from mlbodytracking.solve.skeleton import SkeletonSolver


class MockCamera:
    kind = "opencv"

    def __init__(self):
        self.index = 0
        self.width = 1280
        self.height = 720
        self.mirror_input = False
        self.opened = True
        self.fps = 30.0

    def actual_size(self):
        return (self.width, self.height)

    def apply_resolution(self, w, h):
        self.width = w
        self.height = h

    def meta(self):
        return (self.width, self.height), 1.0

    def latest(self):
        return None, 0.0

    def info(self):
        return {"kind": self.kind, "state": "streaming", "index": self.index,
                "opened": self.opened, "fps": round(self.fps, 1)}

    def close(self):
        pass


@pytest.fixture
def app_client(tmp_path):
    cfg_file = str(tmp_path / "config.json")
    cfg = AppConfig.load(cfg_file)

    from mlbodytracking.capture.source import SourceHub
    camera = SourceHub(MockCamera())
    solver = SkeletonSolver()
    sender = OSCTrackerSender("127.0.0.1", 9000)
    runtime = {
        "config": cfg,
        "solver": solver,
        "sender": sender,
        "filters": None,
        "camera": camera,
        "pattern": None,
        "telemetry": None,
        "anthro_collect": None,
        "anthro_result": None,
    }

    app = create_app(camera, cfg.camera, pose_worker=None, solver=solver, runtime=runtime)
    client = TestClient(app)
    return client, runtime, camera


def test_mirror_endpoint(app_client):
    client, runtime, camera = app_client
    res = client.post("/api/config/mirror?enable=true")
    assert res.status_code == 200
    assert res.json()["mirror_input"] is True
    assert camera.mirror_input is True
    assert runtime["config"].camera.mirror_input is True


def test_reload_config_endpoint(app_client):
    client, runtime, _ = app_client
    res = client.post("/api/config/reload")
    assert res.status_code == 200
    data = res.json()
    assert "reloaded" in data
    assert "osc" in data["reloaded"]


def test_anthro_measure_and_get_lifecycle(app_client):
    client, runtime, _ = app_client
    # Start measurement
    res = client.post("/api/anthro/measure")
    assert res.status_code == 200
    assert res.json()["measuring"] is True

    # Immediately poll /api/anthro before frames arrive (must not throw KeyError)
    res_get = client.get("/api/anthro")
    assert res_get.status_code == 200
    data = res_get.json()
    assert data["measuring"] is True
    assert data["frames"] == 0


def test_config_anthro_updates_both_and_rejects_nan(app_client):
    client, runtime, _ = app_client
    # Valid height
    res = client.post("/api/config/anthro?height=1.82")
    assert res.status_code == 200
    assert runtime["config"].solve.user_height_m == 1.82
    assert runtime["config"].anthro.user_height_m == 1.82
    assert runtime["solver"].user_height_m == 1.82

    # NaN height
    res_nan = client.post("/api/config/anthro?height=nan")
    assert res_nan.status_code == 400


def test_steamvr_status_and_calibrate_endpoint(app_client):
    client, runtime, _ = app_client
    # Status contains steamvr field
    res = client.get("/api/status")
    assert res.status_code == 200
    assert "steamvr" in res.json()

    # Calibrate without steamvr initialized
    res_cal = client.post("/api/steamvr/calibrate")
    assert res_cal.status_code == 400

    # Mock steamvr driver and solver last_metric
    from tests.test_steamvr import MockPipeDriver
    driver = MockPipeDriver()
    driver.cmd_responses["getdevicepose 0"] = [
        "devicepose", "0", "0",
        "0.0", "1.75", "0.0",
        "1.0", "0.0", "0.0", "0.0"
    ]
    runtime["steamvr"] = driver
    pts = np.zeros((133, 3), dtype=np.float32)
    pts[0] = [0.0, 1.65, 2.0]
    pts[15] = [-0.15, 0.05, 2.0]
    pts[16] = [0.15, 0.05, 2.0]
    runtime["solver"].last_metric = pts

    res_cal_ok = client.post("/api/steamvr/calibrate")
    assert res_cal_ok.status_code == 200
    assert res_cal_ok.json()["success"] is True

    # Check status reflects steamvr driver
    res_status = client.get("/api/status")
    assert res_status.json()["steamvr"]["enabled"] is True
    assert res_status.json()["steamvr"]["calibrated"] is True



def test_calibration_endpoints(app_client):
    client, runtime, _ = app_client
    # Reset calibration
    res_reset = client.post("/api/calib/reset")
    assert res_reset.status_code == 200
    assert res_reset.json()["scale_m"] == 1.0


def test_ws_status_parity_with_rest(app_client):
    """/ws/status must carry the same fields as /api/status: the frontend
    types both as one `Status` (regression: WS used to omit camera/debug and
    most solve keys, so the UI showed fake 'camera CLOSED' and yaw undefined)."""
    client, _, _ = app_client
    rest = client.get("/api/status").json()
    with client.websocket_connect("/ws/status") as ws:
        ws_payload = ws.receive_json()
    for key in ("version", "uptime_s", "camera", "pose", "solve", "debug",
                "steamvr", "slimevr", "telemetry", "anthro"):
        assert key in ws_payload, f"/ws/status is missing '{key}'"
        assert key in rest, f"/api/status is missing '{key}'"
    for key in ("index", "opened", "fps", "width", "height", "requested",
                "last_frame_age_s", "mirror"):
        assert key in ws_payload["camera"]
    for key in ("scale_m", "yaw_offset_deg", "user_height_m", "depth_mode"):
        assert key in ws_payload["solve"]
    for key in ("records", "recording"):
        assert key in ws_payload["telemetry"]


def test_ws_telemetry_is_incremental(app_client):
    """The WS pushes only unseen telemetry records (seq-based), so the UI
    needs no /api/debug/telemetry polling."""
    client, runtime, _ = app_client
    from mlbodytracking.debug import Telemetry
    tel = Telemetry()
    tel.record({"probe": 0})
    runtime["telemetry"] = tel
    with client.websocket_connect("/ws/status") as ws:
        first = ws.receive_json()
        assert len(first["telemetry"]["records"]) >= 1  # full ring on connect
        last_seq = max(r.get("seq", 0) for r in first["telemetry"]["records"])

        # no new frames -> no new records
        second = ws.receive_json()
        assert second["telemetry"]["records"] == []

        # a new record arrives and is pushed exactly once
        tel.record({"probe": 1})
        third = ws.receive_json()
        seqs = [r.get("seq", 0) for r in third["telemetry"]["records"]]
        assert seqs == [last_seq + 1]


def test_anthro_height_endpoint_requires_value(app_client):
    """A bare POST used to silently reset the height to 1.75 and persist it."""
    client, runtime, _ = app_client
    res = client.post("/api/config/anthro")
    assert res.status_code == 400
    assert runtime["config"].solve.user_height_m == 1.75  # unchanged default


def test_saves_go_to_loaded_config_path(app_client, tmp_path):
    """Endpoints must save to the config file the app was loaded from, never
    to the CWD (regression: pytest runs overwrote the real config.json with
    test data — the calibrated anthropometry was wiped twice this way)."""
    client, _, _ = app_client
    res = client.post("/api/config/anthro?height=1.9")
    assert res.status_code == 200
    saved = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert saved["solve"]["user_height_m"] == 1.9
    assert "_path" not in saved  # internal attribute must not leak into JSON


def test_calibration_persists_across_restart(app_client, tmp_path):
    """scale/yaw/floor-offset calibration must land in the loaded config file,
    so a server restart restores it instead of requiring full recalibration."""
    client, runtime, _ = app_client
    solver = runtime["solver"]
    pts = np.zeros((133, 3), dtype=np.float32)
    pts[11, 1] = 0.9   # hips at 0.9 m
    pts[12, 1] = 0.9
    pts[15, 1] = 0.05  # ankles at 0.05 m
    pts[16, 1] = 0.05
    solver.last_metric = pts

    res = client.post("/api/calib/scale")
    assert res.status_code == 200
    assert res.json().get("error") is None

    saved = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert saved["solve"]["scale_m"] == pytest.approx(solver.scale_m)
    assert saved["solve"]["hip_y_offset_m"] == pytest.approx(solver.hip_y_offset)

    # a fresh instance loaded from that file restores the calibration
    from mlbodytracking.config import AppConfig
    restored = AppConfig.load(str(tmp_path / "config.json"))
    assert restored.solve.scale_m == pytest.approx(solver.scale_m)


class FakeSource:
    kind = "fake"

    def __init__(self, **kw):
        self.kw = kw
        self.mirror_input = False

    def latest(self):
        return None, 0.0

    def meta(self):
        return (None, 0.0)

    opened = False
    fps = 0.0

    def actual_size(self):
        return None

    def apply_resolution(self, w, h):
        pass

    def info(self):
        return {"kind": self.kind, "state": "connecting"}

    def close(self):
        pass


def test_source_switch_persists_and_swaps(app_client, monkeypatch):
    client, runtime, hub = app_client
    from mlbodytracking.capture import source as source_mod
    built = []

    def fake_build(cfg):
        built.append(cfg.source.type)
        return FakeSource()

    monkeypatch.setattr(source_mod, "build_source", fake_build)
    res = client.post("/api/source/switch", json={
        "type": "scrcpy", "transport": "wifi",
        "wifi_addr": "192.168.1.5:41579", "max_size": 960})
    assert res.status_code == 200
    body = res.json()
    assert body["current"] == "fake"
    assert built == ["scrcpy"]

    cfg = runtime["config"]
    assert cfg.source.type == "scrcpy"
    assert cfg.source.transport == "wifi"
    assert cfg.source.wifi_addr == "192.168.1.5:41579"
    assert cfg.source.max_size == 960
    saved = json.loads(
        open(runtime["config"]._path, encoding="utf-8").read())
    assert saved["source"]["type"] == "scrcpy"

    # unknown keys are ignored, not persisted
    res = client.post("/api/source/switch", json={"hax": "sure"})
    assert res.status_code == 200
    assert "hax" not in runtime["config"].source.__dict__


def test_source_adb_devices_endpoint(app_client, monkeypatch):
    client, runtime, _ = app_client

    class FakeAdb:
        def __init__(self, adb_path):
            self.adb_path = adb_path

        def devices(self):
            return [("USB1", "device"), ("1.2.3.4:5555", "offline")]

    monkeypatch.setattr("mlbodytracking.capture.scrcpy.AdbTool", FakeAdb)
    res = client.get("/api/source/adb")
    assert res.status_code == 200
    body = res.json()
    assert body["devices"] == [{"serial": "USB1", "state": "device"},
                               {"serial": "1.2.3.4:5555", "state": "offline"}]
    assert body["server_jar"] is True   # default scrcpy_dir exists on this machine


def test_source_adb_connect_endpoint(app_client, monkeypatch):
    client, runtime, _ = app_client

    class FakeAdb:
        def __init__(self, adb_path):
            pass

        def connect(self, addr):
            return f"connected to {addr}"

        def connect_fail(self, addr):
            raise RuntimeError("boom")

    monkeypatch.setattr("mlbodytracking.capture.scrcpy.AdbTool", FakeAdb)
    ok = client.post("/api/source/adb/connect", json={"addr": "1.2.3.4:5555"})
    assert ok.status_code == 200
    assert ok.json()["connected"] == "1.2.3.4:5555"

    bad = client.post("/api/source/adb/connect", json={})
    assert bad.status_code == 400


def test_camera_geometry_endpoint(app_client):
    """Geometry patch: solver + config + persisted file, with clamps."""
    client, runtime, _ = app_client
    res = client.post("/api/config/camera-geometry", json={
        "camera_height_m": 1.6, "camera_pitch_deg": -12.0,
        "hip_height_m": 0.95, "hip_depth_m": 2.8, "dz_gain": 2.5,
        "depth_mode": "ground"})
    assert res.status_code == 200
    body = res.json()
    assert body["applied"]["depth_mode"] == "ground"
    assert body["applied"]["dz_gain"] == 2.5

    solver = runtime["solver"]
    assert solver.depth_mode == "ground"
    assert solver.camera_height_m == pytest.approx(1.6)
    assert solver.camera_pitch_deg == pytest.approx(-12.0)
    assert solver.hip_depth_m == pytest.approx(2.8)
    assert solver.dz_gain == pytest.approx(2.5)

    saved = json.loads(
        open(runtime["config"]._path, encoding="utf-8").read())
    assert saved["solve"]["depth_mode"] == "ground"
    assert saved["solve"]["dz_gain"] == pytest.approx(2.5)

    # unknown keys ignored, bad mode ignored
    res = client.post("/api/config/camera-geometry", json={
        "depth_mode": "hax", "camera_height_m": 999})
    assert res.json()["applied"].get("depth_mode") is None
    assert runtime["config"].solve.camera_height_m == pytest.approx(3.0)  # clamped


def test_calib_fov_endpoint(app_client):
    """FOV calibration from a known anchor distance."""
    client, runtime, _ = app_client
    res = client.post("/api/calib/fov?distance_m=0.1")
    assert res.status_code == 400   # out of range

    res = client.post("/api/calib/fov?distance_m=2.5")
    assert res.status_code == 409   # no torso measured yet

    solver = runtime["solver"]
    # feed a synthetic torso: torso real 0.49 m at 2.5 m, fov 113 -> px 83.7
    from mlbodytracking.solve.skeleton import L_HIP, L_SHOULDER, R_HIP, R_SHOULDER
    import numpy as np
    fx = 423.6
    torso_px = 0.49 * fx / 2.5
    k2 = np.zeros((133, 2))
    k2[L_HIP] = (620, 460)
    k2[R_HIP] = (660, 460)
    k2[L_SHOULDER] = (620, 460 - torso_px)
    k2[R_SHOULDER] = (660, 460 - torso_px)
    k3 = np.zeros((133, 3))
    solver.solve(k3, k2, 1280, 720)
    assert solver._last_torso_px is not None

    res = client.post("/api/calib/fov?distance_m=2.5")
    assert res.status_code == 200
    fov = res.json()["fov_deg"]
    assert 100 < fov < 130, fov   # back around the 113 default
    saved = json.loads(
        open(runtime["config"]._path, encoding="utf-8").read())
    assert saved["solve"]["fov_deg"] == pytest.approx(solver.fov_deg)


def test_phone_tilt_endpoint_no_device(app_client, monkeypatch):
    client, _, _ = app_client

    class FakeAdb:
        def __init__(self, adb_path):
            self.adb_path = adb_path

        def devices(self):
            return []

    monkeypatch.setattr("mlbodytracking.capture.scrcpy.AdbTool", FakeAdb)
    res = client.get("/api/source/phone-tilt")
    assert res.status_code == 409   # no adb device


def test_parse_gravity():
    from mlbodytracking.server.app import _parse_gravity
    text = ("gravity  Non-wakeup: last 50 events\n"
            "\t 1 (ts=230.13, wall=...) 0.0, 0.45, 9.80,\n"
            "\t 2 (ts=230.34, wall=...) 0.01, 0.44, 9.81,\n")
    g = _parse_gravity(text)
    assert g is not None and abs(g[2] - 9.8) < 0.01, g
    assert _parse_gravity("nothing here") is None


def test_geometry_pitch_not_clamped_at_45(app_client):
    """A flat phone reads pitch ~90 deg: the clamp must not truncate it."""
    client, runtime, _ = app_client
    res = client.post("/api/config/camera-geometry", json={
        "camera_pitch_deg": 89.6, "camera_roll_deg": -30.0})
    assert res.status_code == 200
    solver = runtime["solver"]
    assert solver.camera_pitch_deg == pytest.approx(89.6)
    assert solver.camera_roll_deg == pytest.approx(-30.0)


def test_camera_geometry_none_hip_height_is_auto(app_client):
    """hip_height_m null clears the override: the solver derives the value
    from the measured leg segment + ankle height."""
    client, runtime, _ = app_client
    solver = runtime["solver"]
    solver.segments_m["leg"] = 0.95
    solver.user_height_m = 1.85
    res = client.post("/api/config/camera-geometry", json={
        "hip_height_m": None})
    assert res.status_code == 200
    assert runtime["config"].solve.hip_height_m is None
    eff = solver.hip_height_eff
    assert eff == pytest.approx(0.95 + 0.039 * 1.85, abs=1e-6)
    # numeric value = explicit override
    res = client.post("/api/config/camera-geometry", json={
        "hip_height_m": 1.2})
    assert runtime["config"].solve.hip_height_m == pytest.approx(1.2)
    assert solver.hip_height_eff == pytest.approx(1.2)


def test_camera_roll_endpoint_and_solver(app_client):
    """roll: geometry endpoint applies it; the solver ray tilts sideways."""
    client, runtime, _ = app_client
    res = client.post("/api/config/camera-geometry", json={
        "camera_roll_deg": 10.0})
    assert res.status_code == 200
    solver = runtime["solver"]
    assert solver.camera_roll_deg == pytest.approx(10.0)

    import math
    # a ray through the RIGHT edge center pixel: roll 10° tilts it up
    d = solver._ray_dir(1279, 360, 1280, 720, 423.6, 423.6)
    assert d[1] > 0, d                     # right side of image looks higher
    # center pixel stays on the view axis
    d = solver._ray_dir(640, 360, 1280, 720, 423.6, 423.6)
    assert abs(d[1]) < 1e-9 and abs(d[0]) < 1e-9, d
    # pitch still works after roll
    solver.camera_roll_deg = 0.0
    solver.camera_pitch_deg = 10.0
    d = solver._ray_dir(640, 360, 1280, 720, 423.6, 423.6)
    assert d[1] < 0                        # looking down


def test_filter_endpoint(app_client):
    """One Euro tuning: clamped, applied live to runtime['filters'],
    persisted, and surfaced in the status payload."""
    client, runtime, _ = app_client
    from mlbodytracking.filter.one_euro import TrackerFilterSet

    res = client.post("/api/config/filter", json={
        "min_cutoff": 0.5, "beta": 0.1, "rot_alpha": 0.2})
    assert res.status_code == 200
    body = res.json()
    assert body["applied"]["min_cutoff"] == pytest.approx(0.5)
    assert body["applied"]["beta"] == pytest.approx(0.1)

    flt = runtime["filters"]
    assert isinstance(flt, TrackerFilterSet)
    assert flt.min_cutoff == pytest.approx(0.5)
    assert flt.rot.base_alpha == pytest.approx(0.2)

    saved = json.loads(
        open(runtime["config"]._path, encoding="utf-8").read())
    assert saved["filt"]["min_cutoff"] == pytest.approx(0.5)

    # disable -> runtime filter removed
    res = client.post("/api/config/filter", json={"enabled": False})
    assert runtime["filters"] is None

    # out-of-range clamps
    res = client.post("/api/config/filter", json={"min_cutoff": 99})
    assert runtime["config"].filt.min_cutoff == pytest.approx(5.0)

    # status payload carries the block (REST parity with WS)
    res = client.get("/api/status")
    assert "filter" in res.json()


def test_pose_freeze_endpoint(app_client):
    """POST /api/pose/freeze freezes/unfreezes Pipeline and surfaces pose_frozen in status."""
    import numpy as np
    from mlbodytracking.solve.contracts import Observation
    from mlbodytracking.solve.pipeline import Pipeline
    from mlbodytracking.solve.skeleton import TrackerPose

    client, runtime, _ = app_client

    class DummySolver:
        def __init__(self):
            self.x = 0.1
            self.last_metric = None
        def solve_obs(self, obs):
            return [TrackerPose("hip", np.array([self.x, 1.0, 2.0]), np.array([0.0, 0.0, 0.0, 1.0]))]

    class DummySender:
        def __init__(self):
            self.sent = []
        def send(self, trackers):
            self.sent.append(trackers[0].position[0])

    solver = DummySolver()
    sender = DummySender()
    pipe = Pipeline(solver=solver, filters=None, predictor=None, sender=sender,
                    config=runtime["config"], runtime=runtime)
    runtime["pipeline"] = pipe

    # Cannot freeze before any valid pose exists
    res_empty = client.post("/api/pose/freeze", json={"frozen": True})
    assert res_empty.status_code == 409
    assert res_empty.json()["pose_frozen"] is False

    # Process one valid pose -> then freeze
    obs = Observation(world_pts=np.zeros((133, 3)), scores=np.ones(133))
    pipe.process(obs, {"body_score": 0.9})
    res_on = client.post("/api/pose/freeze", json={"frozen": True})
    assert res_on.status_code == 200
    assert res_on.json()["pose_frozen"] is True
    assert client.get("/api/status").json()["pose_frozen"] is True

    # Solver moves, or person disappears -> pipeline keeps emitting frozen pose
    solver.x = 5.0
    out = pipe.process(Observation(), {})
    assert out[0].position[0] == pytest.approx(0.1)
    assert sender.sent[-1] == pytest.approx(0.1)

    # Unfreeze -> resumes tracking new pose
    res_off = client.post("/api/pose/freeze", json={"frozen": False})
    assert res_off.status_code == 200
    assert res_off.json()["pose_frozen"] is False
    out2 = pipe.process(obs, {})
    assert out2[0].position[0] == pytest.approx(5.0)


def test_multicam_triangulate_toggle(app_client):
    client, runtime, _ = app_client
    res = client.post("/api/config/multicam-sync", json={"triangulate": False})
    assert res.status_code == 200
    assert res.json()["multicam_triangulate"] is False
    assert runtime["config"].solve.multicam_triangulate is False
    assert client.get("/api/status").json()["solve"]["multicam_triangulate"] is False

    res2 = client.post("/api/config/multicam-sync", json={"triangulate": True})
    assert res2.status_code == 200
    assert res2.json()["multicam_triangulate"] is True
