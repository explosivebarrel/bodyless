"""Tests for ChArUco/ArUco lens calibration (FOV + distortion) and undistortion."""

import cv2
import numpy as np

from mlbodytracking.solve.cam_calib import (
    calibrate_lens_from_samples,
    detect_lens_sample,
    generate_charuco_sheet_png,
)
from mlbodytracking.solve.geometry import focal_px
from mlbodytracking.solve.triangulate import _undistort_k2


def test_charuco_png_generation_and_detection():
    png_bytes = generate_charuco_sheet_png()
    assert len(png_bytes) > 5000
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert img is not None
    sample = detect_lens_sample(img, mode="charuco")
    assert sample is not None
    obj_pts, img_pts = sample
    assert len(obj_pts) >= 12
    assert len(img_pts) == len(obj_pts)


def test_calibrate_lens_from_synthetic_views():
    w, h, true_fov = 640, 480, 74.0
    f = focal_px(w, h, true_fov)
    K_true = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_true = np.array([-0.15, 0.05, 0.0, 0.0, 0.0], dtype=np.float64)

    # 5x4 planar grid
    xs, ys = np.meshgrid(np.linspace(-0.08, 0.08, 5), np.linspace(-0.06, 0.06, 4))
    obj = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(20)]).astype(np.float32).reshape(-1, 1, 3)

    rng = np.random.default_rng(7)
    obj_list, img_list = [], []
    for _ in range(12):
        rvec = rng.uniform(-0.35, 0.35, size=(3, 1))
        tvec = np.array([rng.uniform(-0.15, 0.15), rng.uniform(-0.1, 0.1), rng.uniform(0.45, 0.9)], dtype=np.float64).reshape(3, 1)
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K_true, dist_true)
        obj_list.append(obj)
        img_list.append(proj.astype(np.float32))

    res = calibrate_lens_from_samples(obj_list, img_list, w, h, min_frames=8)
    assert "error" not in res
    assert abs(res["fov_deg"] - true_fov) < 1.5
    assert res["rms_px"] < 0.2
    assert len(res["dist_coeffs"]) == 5


def test_undistort_k2_preserves_zeros_and_corrects_edge():
    k2 = np.array([[0.0, 0.0], [50.0, 50.0]], dtype=np.float64)
    und = _undistort_k2(k2, 640, 480, 74.0, [-0.2, 0.0, 0.0, 0.0, 0.0])
    assert np.allclose(und[0], [0.0, 0.0])
    assert not np.allclose(und[1], [50.0, 50.0])
