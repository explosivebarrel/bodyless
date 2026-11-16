"""Unit tests for SteamVR named pipe driver and calibration."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from mlbodytracking.output.steamvr import SteamVRDriver


class MockPipeDriver(SteamVRDriver):
    """Subclass that intercepts send_cmd for testing."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.sent_cmds: list[str] = []
        self.cmd_responses: dict[str, list[str]] = {}

    def send_cmd(self, text: str) -> list[str]:
        self.sent_cmds.append(text)
        for prefix, resp in self.cmd_responses.items():
            if text.startswith(prefix):
                return resp
        return ["ok"]


def test_rotations_unit_norm():
    """Verify that hip and leg rotation helpers always produce valid unit quaternions."""
    l_hip = np.array([-0.15, 0.9, 0.0])
    r_hip = np.array([0.15, 0.9, 0.0])
    l_sh = np.array([-0.20, 1.4, 0.0])
    r_sh = np.array([0.20, 1.4, 0.0])

    hip_q, hip_fwd = SteamVRDriver._compute_hip_rotation(l_hip, r_hip, l_sh, r_sh)
    assert np.isclose(np.linalg.norm(hip_q), 1.0, atol=1e-4)

    # Leg rotations: hip -> knee -> ankle
    knee = np.array([0.15, 0.45, 0.05])
    ankle = np.array([0.15, 0.05, 0.0])
    r_leg_q = SteamVRDriver._compute_leg_rotation(r_hip, knee, ankle, hip_forward=hip_fwd)
    assert np.isclose(np.linalg.norm(r_leg_q), 1.0, atol=1e-4)

    l_knee = np.array([-0.15, 0.45, 0.05])
    l_ankle = np.array([-0.15, 0.05, 0.0])
    l_leg_q = SteamVRDriver._compute_leg_rotation(l_hip, l_knee, l_ankle, hip_forward=hip_fwd)
    assert np.isclose(np.linalg.norm(l_leg_q), 1.0, atol=1e-4)


def test_ensure_connected():
    driver = MockPipeDriver()
    driver.cmd_responses["numtrackers"] = ["numtrackers", "ok", "0"]
    connected = driver.ensure_connected()

    assert connected is True
    assert driver.connected is True
    assert driver.num_trackers == 3
    # Verify addtracker commands sent
    assert any("addtracker MPTracker0 TrackerRole_Waist" in cmd for cmd in driver.sent_cmds)
    assert any("addtracker MPTracker1 TrackerRole_RightFoot" in cmd for cmd in driver.sent_cmds)
    assert any("addtracker MPTracker2 TrackerRole_LeftFoot" in cmd for cmd in driver.sent_cmds)
    assert any("settings 50 0.5 0.7" in cmd for cmd in driver.sent_cmds)


def test_get_hmd_pose():
    driver = MockPipeDriver()
    # Format: devicepose <id> <status> <x> <y> <z> <qw> <qx> <qy> <qz>
    driver.cmd_responses["getdevicepose 0"] = [
        "devicepose", "0", "0",
        "0.100", "1.650", "-0.500",
        "1.0", "0.0", "0.0", "0.0"
    ]
    pose = driver.get_hmd_pose()
    assert pose is not None
    pos, rot = pose
    assert np.allclose(pos, [0.10, 1.65, -0.50], atol=1e-3)
    assert np.allclose(rot.as_quat(), [0.0, 0.0, 0.0, 1.0], atol=1e-3)


def test_update_trackers_anchored_to_hmd():
    driver = MockPipeDriver()
    driver.connected = True
    driver.cmd_responses["getdevicepose 0"] = [
        "devicepose", "0", "0",
        "0.0", "1.70", "0.0",
        "1.0", "0.0", "0.0", "0.0"
    ]

    # Synthesize 133 landmarks
    pts = np.zeros((133, 3), dtype=np.float32)
    pts[0] = [0.0, 1.65, 2.0]     # nose
    pts[5] = [-0.2, 1.40, 2.0]    # l_shoulder
    pts[6] = [0.2, 1.40, 2.0]     # r_shoulder
    pts[11] = [-0.15, 0.90, 2.0]  # l_hip
    pts[12] = [0.15, 0.90, 2.0]   # r_hip
    pts[13] = [-0.15, 0.45, 2.0]  # l_knee
    pts[14] = [0.15, 0.45, 2.0]   # r_knee
    pts[15] = [-0.15, 0.05, 2.0]  # l_ankle
    pts[16] = [0.15, 0.05, 2.0]   # r_ankle

    ok = driver.update_trackers(pts)
    assert ok is True

    update_cmds = [cmd for cmd in driver.sent_cmds if cmd.startswith("updatepose")]
    assert len(update_cmds) == 3
    # Check that waist (id 0), r_foot (id 1), l_foot (id 2) were updated
    assert any(cmd.startswith("updatepose 0") for cmd in update_cmds)
    assert any(cmd.startswith("updatepose 1") for cmd in update_cmds)
    assert any(cmd.startswith("updatepose 2") for cmd in update_cmds)


def test_calibrate():
    driver = MockPipeDriver()
    driver.cmd_responses["getdevicepose 0"] = [
        "devicepose", "0", "0",
        "0.0", "1.75", "0.0",
        "1.0", "0.0", "0.0", "0.0"
    ]

    pts = np.zeros((133, 3), dtype=np.float32)
    pts[0] = [0.0, 1.65, 2.0]     # nose
    pts[15] = [-0.15, 0.05, 2.0]  # l_ankle
    pts[16] = [0.15, 0.05, 2.0]   # r_ankle

    res = driver.calibrate(pts)
    assert res.get("success") is True
    assert driver.calibrated is True
    assert "scale" in res
    assert "yaw_deg" in res
    assert res["hmd_height_m"] == 1.75
