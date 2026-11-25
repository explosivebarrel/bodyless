"""Unit tests for multi-camera 3D ray triangulation and shared ArUco calibration."""

import math
import cv2
import numpy as np

from mlbodytracking.solve.cam_calib import calibrate_multicam_aruco
from mlbodytracking.solve.geometry import focal_px
from mlbodytracking.solve.triangulate import relative_extrinsics, triangulate_keypoints, triangulate_multiview


def test_triangulate_keypoints_recovers_exact_3d_points():
    w, h, fov = 1280, 720, 80.0
    f = focal_px(w, h, fov)
    cx, cy = w / 2.0, h / 2.0

    # Camera 1 is shifted 2.4 m right and rotated -45 deg around Y to converge on the center
    theta = math.radians(-45.0)
    R_1to0 = np.array([
        [math.cos(theta), 0.0, math.sin(theta)],
        [0.0, 1.0, 0.0],
        [-math.sin(theta), 0.0, math.cos(theta)],
    ], dtype=np.float64)
    t_1to0 = np.array([2.4, 0.1, 0.4], dtype=np.float64)
    R_0to1 = R_1to0.T

    # 17 synthetic 3D joints in Camera 0 space
    pts_3d = np.array([
        [0.2, -0.5 + i * 0.06, 2.8 + (i % 3) * 0.15] for i in range(17)
    ], dtype=np.float64)

    # Project into Camera 0 and Camera 1
    k2_0 = np.zeros((17, 2), dtype=np.float64)
    k2_1 = np.zeros((17, 2), dtype=np.float64)
    for i, p0 in enumerate(pts_3d):
        k2_0[i] = [cx + f * p0[0] / p0[2], cy + f * p0[1] / p0[2]]
        p1 = R_0to1 @ (p0 - t_1to0)
        k2_1[i] = [cx + f * p1[0] / p1[2], cy + f * p1[1] / p1[2]]

    scores0 = np.ones(17, dtype=np.float64) * 0.9
    scores1 = np.ones(17, dtype=np.float64) * 0.85
    # Mark joint 5 as occluded in cam 1
    scores1[5] = 0.05

    out, valid, stats = triangulate_keypoints(
        k2_0, scores0, w, h, fov,
        k2_1, scores1, w, h, fov,
        R_1to0, t_1to0,
    )
    assert stats["triangulated"] == 16
    assert valid[5] is np.bool_(False)
    assert stats["mean_reproj_px"] < 0.01
    assert np.allclose(out[valid], pts_3d[valid], atol=1e-4)


def _render_marker_view(w: int, h: int, fov: float, rvec: np.ndarray, tvec: np.ndarray, size_m: float = 0.35):
    f = focal_px(w, h, fov)
    K = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    half = size_m / 2.0
    obj = np.array([[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]], dtype=np.float64)
    img_pts, _ = cv2.projectPoints(obj, rvec, tvec, K, np.zeros(5))
    dst = img_pts.reshape(4, 2).astype(np.float32)

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(dictionary, 0, 240)
    src = np.array([[0, 0], [239, 0], [239, 239], [0, 239]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    frame = np.full((h, w, 3), 240, dtype=np.uint8)
    warped = cv2.warpPerspective(cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR), H, (w, h), borderValue=(240, 240, 240))
    mask = cv2.warpPerspective(np.full((240, 240), 255, dtype=np.uint8), H, (w, h))
    frame[mask > 128] = warped[mask > 128]
    return frame


def test_calibrate_multicam_aruco_recovers_baseline_and_angle():
    w, h, fov = 1280, 720, 90.0
    # Marker at floor origin: cam0 pitched down looking straight at marker from z=-2.2, y=1.8
    # cam1 pitched down from x=2.0, z=-2.2, y=1.8 (~42 deg convergence)
    R0 = cv2.Rodrigues(np.array([math.radians(130.0), 0.0, 0.0]))[0]
    rvec0, _ = cv2.Rodrigues(R0)
    tvec0 = np.array([0.0, 0.2, 2.5], dtype=np.float64)

    Ry = cv2.Rodrigues(np.array([0.0, math.radians(-40.0), 0.0]))[0]
    R1 = Ry @ R0
    rvec1, _ = cv2.Rodrigues(R1)
    tvec1 = np.array([-0.1, 0.2, 2.6], dtype=np.float64)

    f0 = _render_marker_view(w, h, fov, rvec0, tvec0)
    f1 = _render_marker_view(w, h, fov, rvec1, tvec1)

    res = calibrate_multicam_aruco(f0, f1, fov0_deg=fov, fov1_deg=fov, marker_size_m=0.35)
    assert "error" not in res, res
    assert res["method"] == "multicam_aruco"
    assert 35.0 < res["convergence_deg"] < 45.0, res
    assert res["baseline_m"] > 1.2, res


def test_triangulate_multiview_three_views_and_outlier_drop():
    w, h, fov = 1280, 720, 80.0
    f = focal_px(w, h, fov)
    cx, cy = w / 2.0, h / 2.0

    def _rot_y(deg: float) -> np.ndarray:
        th = math.radians(deg)
        return np.array([
            [math.cos(th), 0.0, math.sin(th)],
            [0.0, 1.0, 0.0],
            [-math.sin(th), 0.0, math.cos(th)],
        ], dtype=np.float64)

    R1 = _rot_y(-40.0)
    t1 = np.array([2.2, 0.1, 0.4], dtype=np.float64)
    R2 = _rot_y(40.0)
    t2 = np.array([-2.1, -0.05, 0.5], dtype=np.float64)

    pts_3d = np.array([
        [0.15, -0.4 + i * 0.05, 2.9 + (i % 3) * 0.12] for i in range(17)
    ], dtype=np.float64)

    def _proj(pts, R_to_0, t_to_0):
        out = np.zeros((len(pts), 2), dtype=np.float64)
        R_0to = R_to_0.T
        for i, p0 in enumerate(pts):
            pi = R_0to @ (p0 - t_to_0)
            out[i] = [cx + f * pi[0] / pi[2], cy + f * pi[1] / pi[2]]
        return out

    k2_0 = _proj(pts_3d, np.eye(3), np.zeros(3))
    k2_1 = _proj(pts_3d, R1, t1)
    k2_2 = _proj(pts_3d, R2, t2)
    # Inject a large outlier in view 2 on joint 3
    k2_2[3, 0] += 250.0

    views = [
        {"k2": k2_0, "scores": np.full(17, 0.9), "w": w, "h": h, "fov": fov, "R_to_0": np.eye(3), "t_to_0": np.zeros(3)},
        {"k2": k2_1, "scores": np.full(17, 0.88), "w": w, "h": h, "fov": fov, "R_to_0": R1, "t_to_0": t1},
        {"k2": k2_2, "scores": np.full(17, 0.85), "w": w, "h": h, "fov": fov, "R_to_0": R2, "t_to_0": t2},
    ]

    out, valid, stats = triangulate_multiview(views)
    assert stats["triangulated"] == 17
    assert bool(valid.all())
    assert stats["mean_reproj_px"] is not None and stats["mean_reproj_px"] < 1.0
    assert np.allclose(out, pts_3d, atol=1e-3)
