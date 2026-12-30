"""Unit tests for distortion sanity guards, scaled reprojection, and 3D pose fusion."""

import numpy as np

from mlbodytracking.solve.cam_calib import is_sane_distortion
from mlbodytracking.solve.triangulate import (
    _undistort_k2,
    fuse_multiview_poses,
    scale_reproj_px,
)


def test_is_sane_distortion():
    assert is_sane_distortion([-0.15, 0.08, 0.0, 0.0, 0.0]) is True
    assert is_sane_distortion([0.0, 0.0, 0.0, 0.0, 0.0]) is True
    # Actual exploded coefficients previously saved in config.json
    assert is_sane_distortion([-3.202463, 59.500476, 0.001109, 0.003278, -373.024224]) is False
    assert is_sane_distortion([0.141375, 2.403941, 0.05342, -0.099848, -4.925565]) is False
    assert is_sane_distortion(None) is False
    assert is_sane_distortion([np.nan, 0.0, 0.0, 0.0]) is False


def test_undistort_k2_ignores_corrupted_coeffs():
    k2 = np.array([[640.0, 360.0], [100.0, 50.0]], dtype=np.float64)
    out = _undistort_k2(k2, 1280, 720, 88.0, [-3.2, 59.5, 0.0, 0.0, -373.0])
    np.testing.assert_array_equal(out, k2)


def test_scale_reproj_px():
    assert scale_reproj_px(28.0, 640, 480) == 28.0
    assert scale_reproj_px(28.0, 1280, 720) == 42.0
    assert scale_reproj_px(28.0, 1920, 1080) == 63.0


def test_fuse_multiview_poses_averages_agreeing_views():
    p0 = np.zeros((17, 3), dtype=np.float64)
    p0[11] = [-0.1, 0.0, 2.0]
    p0[12] = [0.1, 0.0, 2.0]
    p0[9] = [-0.4, -0.3, 2.0]

    # View 1 shifted by +1m along X in world -> R=I, t=[-1, 0, 0] brings it back to cam0
    p1 = p0.copy()
    p1[9] = [-0.3, -0.3, 2.0]  # 0.1m away from p0[9]
    p1_local = p1 + np.array([1.0, 0.0, 0.0])

    fused, stats = fuse_multiview_poses(
        p0,
        [{"w3d": p1_local, "R_to_0": np.eye(3), "t_to_0": np.array([-1.0, 0.0, 0.0])}],
    )
    assert stats["fused_views"] == 2
    assert stats["rejected_views"] == 0
    np.testing.assert_allclose(fused[9], [-0.35, -0.3, 2.0], atol=1e-6)


def test_fuse_multiview_poses_root_aligns_large_depth_delta():
    p0 = np.zeros((17, 3), dtype=np.float64)
    p0[11] = [-0.1, 0.0, 2.0]
    p0[12] = [0.1, 0.0, 2.0]
    p0[9] = [-0.4, -0.3, 2.0]

    # View 1 has the exact same local pose, but pelvis shifted by +2.5m (> 0.85m root delta)
    p1_shifted = p0 + np.array([2.5, 0.0, 0.0])
    p1_shifted[9] = p0[9] + np.array([2.5, 0.0, -0.1])  # slight local arm difference
    fused, stats = fuse_multiview_poses(
        p0,
        [{"w3d": p1_shifted, "R_to_0": np.eye(3), "t_to_0": np.zeros(3)}],
    )
    assert stats["fused_views"] == 2
    assert stats["rejected_views"] == 1  # flagged as root-aligned due to large delta
    np.testing.assert_allclose(fused[11], p0[11], atol=1e-6)
    np.testing.assert_allclose(fused[9], [-0.4, -0.3, 1.95], atol=1e-6)


def test_fuse_multiview_poses_rejects_joint_outlier_and_blends_tri():
    p0 = np.zeros((17, 3), dtype=np.float64)
    p0[11] = [-0.1, 0.0, 2.0]
    p0[12] = [0.1, 0.0, 2.0]
    p0[9] = [-0.4, -0.3, 2.0]
    p0[10] = [0.4, -0.3, 2.0]

    p1 = p0.copy()
    p1[9] = [-0.4, -0.3, 3.2]  # 1.2m outlier -> keep p0[9]

    tri = np.zeros_like(p0)
    tri_valid = np.zeros(17, dtype=bool)
    tri[10] = [0.4, -0.3, 2.1]  # within 0.25m -> blend 35%
    tri[9] = [5.0, 5.0, 5.0]    # wild ray spike -> ignore
    tri_valid[9] = True
    tri_valid[10] = True

    fused, stats = fuse_multiview_poses(
        p0,
        [{"w3d": p1, "R_to_0": np.eye(3), "t_to_0": np.zeros(3)}],
        tri_pts=tri,
        tri_valid=tri_valid,
        tri_blend=0.35,
        tri_max_delta_m=0.25,
    )
    assert stats["rejected_outliers"] == 1
    assert stats["tri_blended"] == 1
    np.testing.assert_allclose(fused[9], p0[9], atol=1e-6)
    np.testing.assert_allclose(fused[10], [0.4, -0.3, 2.035], atol=1e-6)
