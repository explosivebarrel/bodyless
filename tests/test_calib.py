"""Calibration math tests on the synthetic standing person."""

import numpy as np

from mlbodytracking.solve.calib import calibrate_scale, calibrate_yaw
from mlbodytracking.solve.skeleton import SkeletonSolver
from tests.test_skeleton import synthetic_standing_person


def test_scale_already_correct():
    k3, k2, w, h, _ = synthetic_standing_person()
    solver = SkeletonSolver(camera_height_m=1.2, hip_height_m=1.0,
                            user_height_m=1.75)
    solver.solve(k3, k2, w, h)
    res = calibrate_scale(solver)
    # synthetic person already matches the prior: factor ~1, scale stays ~1
    assert abs(res.get("factor", 99) - 1.0) < 0.15, res
    assert abs(solver.scale_m - 1.0) < 0.15


def test_scale_corrects_shrunk_person_without_ground_anchor():
    """Classic path (fixed fallback depth): uniform shrink of the 2D
    projection creates a proportional leg-length error; calibration undoes it."""
    k3, k2, w, h, _ = synthetic_standing_person()
    k2 = (k2 - np.array([w / 2, h / 2])) * 0.9 + np.array([w / 2, h / 2])
    solver = SkeletonSolver(camera_height_m=1.2, hip_height_m=1.0,
                            user_height_m=1.75, ground_anchor=False,
                            hip_depth_m=2.5)
    solver.solve(k3, k2, w, h)
    res = calibrate_scale(solver)
    assert res.get("factor", 0) > 1.05, res  # measured leg 10% short

    trackers = {t.name: t for t in solver.solve(k3, k2, w, h)}
    hip_to_ankle = np.linalg.norm(trackers["r_foot"].position
                                  - trackers["hip"].position)
    prior = 0.48 * 1.75
    assert abs(hip_to_ankle - prior) < 0.08, (hip_to_ankle, prior)


def test_yaw_corrects_turned_person():
    k3, k2, w, h, _ = synthetic_standing_person()
    solver = SkeletonSolver(camera_height_m=1.2, hip_height_m=1.0,
                            yaw_offset_deg=0.0)
    # rotate the person in the image plane by ~15 degrees
    ang = np.radians(15.0)
    c, s = np.cos(ang), np.sin(ang)
    for idx in (5, 6, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22):
        u, v = k2[idx]
        du, dv = u - w / 2, v - h / 2
        k2[idx] = (w / 2 + c * du + s * dv, h / 2 - s * du + c * dv)
    solver.solve(k3, k2, w, h)
    res = calibrate_yaw(solver)
    assert abs(res["shoulder_axis_deg"]) > 5, res
    assert abs(solver.yaw_offset_deg) > 5
