"""Tests for human-pose multi-camera extrinsics bundle adjustment."""

import cv2
import numpy as np

from mlbodytracking.solve.geometry import focal_px
from mlbodytracking.solve.triangulate import refine_extrinsics_bundle


def test_refine_extrinsics_bundle_reduces_reproj_error():
    w, h, fov = 640, 480, 90.0
    f = focal_px(w, h, fov)
    cx, cy = w / 2.0, h / 2.0

    # True relative pose: cam1 at (+1.5, 0, +0.5) rotated -45 deg around Y (looking inward toward person)
    R_true, _ = cv2.Rodrigues(np.array([0.0, np.radians(-45.0), 0.0]))
    t_true = np.array([1.5, 0.0, 0.5], dtype=np.float64)

    rng = np.random.default_rng(42)
    samples = []
    for _ in range(12):
        # 17 synthetic 3D joints in front of both cameras (around x=0, y=-0.3..0.8, z=2.5)
        pts0 = rng.uniform([-0.4, -0.4, 2.0], [0.4, 0.8, 3.2], size=(17, 3))
        u0 = f * (pts0[:, 0] / pts0[:, 2]) + cx
        v0 = f * (pts0[:, 1] / pts0[:, 2]) + cy
        k0 = np.column_stack([u0, v0])

        ptsi = (pts0 - t_true) @ R_true  # R_true.T @ (pts0 - t_true)
        ui = f * (ptsi[:, 0] / ptsi[:, 2]) + cx
        vi = f * (ptsi[:, 1] / ptsi[:, 2]) + cy
        ki = np.column_stack([ui, vi])
        samples.append((k0, np.ones(17), ki, np.ones(17)))

    # Perturb initial estimate by ~3 degrees and ~6 cm
    dR_err, _ = cv2.Rodrigues(np.array([0.04, -0.05, 0.03]))
    R_init = dR_err @ R_true
    t_init = t_true + np.array([0.05, -0.04, 0.03])

    res = refine_extrinsics_bundle(samples, R_init, t_init, w, h, fov, w, h, fov)
    assert "error" not in res
    assert res["before_px"] > 5.0
    assert res["after_px"] < 0.5
    assert res["pairs_used"] == 12 * 17
