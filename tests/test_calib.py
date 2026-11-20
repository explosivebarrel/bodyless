"""Calibration math tests on the synthetic standing person."""

import numpy as np
import pytest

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
                            user_height_m=1.75, depth_mode="fixed",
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
    # A person standing straight facing camera should measure ~0 deg yaw
    solver.solve(k3, k2, w, h)
    res_front = calibrate_yaw(solver)
    assert abs(res_front["shoulder_axis_deg"]) < 2.0, res_front

    # Now turn the person in yaw by ~15 degrees:
    # Right shoulder rotates backward (+Z), left shoulder forward (-Z)
    ang = np.radians(15.0)
    shoulder_half_w = 0.20 * 1.75 / 2.0
    k3[6, 2] += shoulder_half_w * np.sin(ang)
    k3[5, 2] -= shoulder_half_w * np.sin(ang)
    solver.solve(k3, k2, w, h)
    res = calibrate_yaw(solver)
    assert abs(res["shoulder_axis_deg"] - 15.0) < 3.0, res
    assert abs(solver.yaw_offset_deg - 15.0) < 3.0


def test_scale_calibration_refuses_implausible_depth():
    """If the metric skeleton is >2x off (wrong fov -> wrong depth vote),
    scale calibration must refuse instead of baking a clamped garbage
    scale into the config."""
    import numpy as np
    from mlbodytracking.solve.skeleton import (
        L_ANKLE, L_HIP, R_ANKLE, R_HIP, SkeletonSolver)
    solver = SkeletonSolver(user_height_m=1.85)
    solver.scale_m = 0.85
    # a skeleton whose hip->ankle reads 2.5 m (3x the expected 0.888)
    pts = np.zeros((133, 3))
    pts[L_HIP] = (0, 0, 0)
    pts[R_HIP] = (0.1, 0, 0)
    pts[L_ANKLE] = (0, -2.5, 0)
    pts[R_ANKLE] = (0.1, -2.5, 0)
    solver.last_metric = pts
    res = calibrate_scale(solver)
    assert "error" in res
    assert "FOV" in res["error"]
    assert solver.scale_m == pytest.approx(0.85)   # unchanged, not poisoned


def test_unprojection_clamped_at_steep_pitch():
    """pitch ~90 deg makes horizon-row rays near-parallel to the floor:
    the unprojection must clamp instead of launching trackers to infinity
    (the 'depth estimate is 40x off' poison)."""
    from mlbodytracking.solve.skeleton import SkeletonSolver
    solver = SkeletonSolver(user_height_m=1.85, camera_pitch_deg=89.6,
                            camera_height_m=0.8)
    d = solver._ray_dir(640, 361, 1280, 720, 559.0, 559.0)
    assert abs(d[2]) < 0.01          # horizon row: ray ~parallel to floor
    p = solver._unproject(640, 361, 2.35, 1280, 720, 559.0, 559.0)
    assert abs(p[1]) < 50 and abs(p[2]) < 50, p   # clamped, not infinity
