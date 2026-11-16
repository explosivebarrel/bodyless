"""Calibration math tests on the synthetic standing person."""

import numpy as np

from mlbodytracking.solve.calib import calibrate_scale, calibrate_yaw
from mlbodytracking.solve.skeleton import SkeletonSolver
from tests.test_skeleton import synthetic_standing_person


def test_scale_already_correct():
    k3, k2, w, h, truth = synthetic_standing_person(user_height=1.75)
    solver = SkeletonSolver(hip_depth_m=truth["hip_depth"], user_height_m=1.75)
    solver.solve(k3, k2, w, h)
    res = calibrate_scale(solver)
    # synthetic person already matches the prior: factor ~1, scale stays ~1
    assert abs(res.get("factor", 99) - 1.0) < 0.15, res
    assert abs(solver.scale_m - 1.0) < 0.15


def test_scale_corrects_shrunk_person():
    k3, k2, w, h, truth = synthetic_standing_person(user_height=1.75)
    # pretend the solver measured a person 10% smaller than reality:
    # shrink the 2D projection (all offsets scale down)
    k2 = (k2 - np.array([w / 2, h / 2])) * 0.9 + np.array([w / 2, h / 2])
    solver = SkeletonSolver(hip_depth_m=truth["hip_depth"], user_height_m=1.75)
    solver.solve(k3, k2, w, h)
    res = calibrate_scale(solver)
    assert res.get("factor", 0) > 1.05, res  # needs to scale UP
    assert abs(solver.scale_m - 1 / 0.9) < 0.1, solver.scale_m

    # after correction, hip->ankle distance matches the prior again
    trackers = {t.name: t for t in solver.solve(k3, k2, w, h)}
    hip_to_ankle = np.linalg.norm(trackers["r_foot"].position
                                  - trackers["hip"].position)
    expected = 0.48 * 1.75 + 0.03  # leg + toe drop in synthetic layout
    assert abs(hip_to_ankle - expected) < 0.06, (hip_to_ankle, expected)


def test_yaw_corrects_turned_person():
    k3, k2, w, h, truth = synthetic_standing_person()
    solver = SkeletonSolver(hip_depth_m=truth["hip_depth"], yaw_offset_deg=0.0)
    # turn the person by rotating shoulder/hip x-offsets to simulate ~15 deg
    ang = np.radians(15.0)
    for idx in (5, 6, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22):
        dx, dz = k3[idx][0] * 0.02, 0.0  # synthetic x is ~0 in z-space; use k2
    # simpler: rotate the 2D shoulder/hip offsets in image plane
    c, s = np.cos(ang), np.sin(ang)
    for idx in (5, 6, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22):
        u, v = k2[idx]
        du, dv = u - w / 2, v - h / 2
        k2[idx] = (w / 2 + c * du + s * dv, h / 2 - s * du + c * dv)
    solver.solve(k3, k2, w, h)
    res = calibrate_yaw(solver)
    assert abs(res["shoulder_axis_deg"]) > 5, res
    assert abs(solver.yaw_offset_deg) > 5
    # after adding the offset, re-solving should zero the shoulder depth axis
    solver.solve(k3, k2, w, h)
    d = solver.last_metric[6] - solver.last_metric[5]
    res2 = calibrate_yaw(solver)
    assert abs(d[2]) < 0.2  # depth spread between shoulders is small
