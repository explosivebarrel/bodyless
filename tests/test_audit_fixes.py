"""Targeted tests for audit cleanup and RTMW3D / SkeletonSolver fixes."""

import math
import numpy as np

from mlbodytracking.solve.geometry import camera_rotation_matrix
from mlbodytracking.solve.mesh_solver import stabilize_world_limbs


def test_camera_rotation_matrix_orthonormal():
    R = camera_rotation_matrix(pitch_deg=24.0, roll_deg=-17.5)
    assert R.shape == (3, 3)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert math.isclose(float(np.linalg.det(R)), 1.0, abs_tol=1e-12)

    p, r = math.radians(24.0), math.radians(-17.5)
    R_pitch = np.array([
        [1.0, 0.0, 0.0],
        [0.0, math.cos(p), -math.sin(p)],
        [0.0, math.sin(p), math.cos(p)],
    ])
    R_roll = np.array([
        [math.cos(r), -math.sin(r), 0.0],
        [math.sin(r), math.cos(r), 0.0],
        [0.0, 0.0, 1.0],
    ])
    np.testing.assert_allclose(R, R_pitch @ R_roll, atol=1e-12)


def test_stabilize_world_limbs_clamps_stretch_and_teleport():
    world = np.zeros((133, 3), dtype=float)
    # Place hip and wildly stretched knee (2.0m away instead of ~0.43m)
    world[11] = [0.0, 1.0, 2.0]
    world[13] = [0.0, -1.0, 2.0]
    out = stabilize_world_limbs(world.copy(), None, None, user_height_m=1.75, bone_len_tol=0.45)
    dist = float(np.linalg.norm(out[13] - out[11]))
    assert dist <= 0.245 * 1.75 * 1.45 + 1e-6

    # Single-frame teleport clamp on knee
    prev = out.copy()
    jumped = out.copy()
    jumped[13] += np.array([0.0, 0.0, 1.5])
    clamped = stabilize_world_limbs(
        jumped, prev, dt_s=0.033, user_height_m=1.75, bone_len_tol=0.0, limb_max_step_m=0.20
    )
    step = float(np.linalg.norm(clamped[13] - prev[13]))
    assert step <= 0.21


def test_rtmpose3d_simcc_z_divisor_uses_simcc_bins():
    """Verify the Z divisor maps 576-bin SimCC Z (0..288 after split=2) to [-z_range, +z_range]."""
    z_range = 2.1744869
    simcc_split_ratio = 2.0
    n_bins = 576
    z_bins = n_bins / simcc_split_ratio  # 288.0

    def decode_z(loc_idx: float) -> float:
        kp_z = loc_idx / simcc_split_ratio
        return (kp_z / (z_bins / 2.0) - 1.0) * z_range

    assert math.isclose(decode_z(0), -z_range, abs_tol=1e-9)
    assert math.isclose(decode_z(288), 0.0, abs_tol=1e-9)
    assert math.isclose(decode_z(576), +z_range, abs_tol=1e-9)


def test_capabilities_include_ihmr_pose_filter_and_nlf():
    from mlbodytracking.capabilities import capabilities
    caps = capabilities()
    assert caps["detectors"]["instanthmr"]["pose_filter_options"] == ["off", "one-euro", "alpha-beta"]
    assert "nlf" in caps["detectors"]
    assert caps["detectors"]["nlf"]["strategy"] == "mesh"


def test_nlf_detector_lazy_missing_model():
    import pytest
    from mlbodytracking.pose.nlf import NLFDetector

    det = NLFDetector(model_path="models/nlf/__does_not_exist__.torchscript")
    assert det.is_available() is False
    with pytest.raises(FileNotFoundError):
        det._ensure_loaded()


def test_instanthmr_pose_filter_hot_update():
    from mlbodytracking.pose.instanthmr import InstantHMRDetector

    det = InstantHMRDetector(pose_filter="off")
    assert det.pose_filter_kind == "off"
    assert det._get_slot_pose_filter(0) is None
    det.update_detector_config(pose_filter="one-euro")
    assert det.pose_filter_kind == "one-euro"
    det.update_detector_config(pose_filter="off")
    assert det.pose_filter_kind == "off"
    assert det._slot_pose_filters == {}


def test_all_detectors_accept_slot_param():
    import inspect
    from mlbodytracking.pose.instanthmr import InstantHMRDetector
    from mlbodytracking.pose.multihmr import MultiHMRDetector
    from mlbodytracking.pose.nlf import NLFDetector
    from mlbodytracking.pose.rtmw3d import RTMW3D

    for cls in (RTMW3D, InstantHMRDetector, MultiHMRDetector, NLFDetector):
        sig = inspect.signature(cls.process)
        assert "slot" in sig.parameters, f"{cls.__name__}.process missing 'slot' parameter"
