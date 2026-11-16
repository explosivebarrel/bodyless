"""Depth stabilization tests: torso-length based, plausibility gate, slew."""

import numpy as np

from mlbodytracking.solve.skeleton import SkeletonSolver

FX = 423.6          # focal at fov 113, 1280px
TORSO_M = 0.28 * 1.75   # 0.49 m


def _torso_px(depth: float) -> float:
    return TORSO_M * FX / depth


def test_depth_median_rejects_spikes():
    solver = SkeletonSolver(user_height_m=1.75)
    px = _torso_px(2.5)                      # ≈ 83 px at 2.5 m
    for _ in range(9):
        solver._push_depth(2.5, px)
    # single-frame spike: median must reject it
    assert solver._push_depth(6.0, px / 2.4) < 3.0
    assert solver._push_depth(2.5, px) < 3.0


def test_depth_median_tracks_approach():
    solver = SkeletonSolver(user_height_m=1.75)
    t = 0.0
    for i in range(60):          # 2 s at 30 fps: 0.75 m/s < slew limit
        t += 1 / 30
        d = float(np.linspace(3.0, 1.5, 60)[i])
        out = solver._push_depth(d, _torso_px(d), t=t)
    assert 1.45 <= out <= 1.8, out  # converged to the new distance


def test_depth_median_fallback_without_samples():
    solver = SkeletonSolver(user_height_m=1.75, hip_depth_m=2.5)
    assert solver._push_depth(None) == 2.5  # no samples -> configured fallback


def test_plausibility_gate_rejects_pose_jump():
    """A sudden large jump of measured size = pose change (turn/sit), not a
    distance change: the measurement must be discarded, depth stays."""
    solver = SkeletonSolver(user_height_m=1.75, depth_slew_mps=1.2)
    t = 0.0
    px = _torso_px(2.5)
    for _ in range(12):
        t += 1 / 30
        solver._push_depth(2.5, px)
    # sit down: torso px jumps +45% (pose), depth did NOT change
    for _ in range(6):
        t += 1 / 30
        z = solver._push_depth(2.5, px * 1.45)
    assert abs(z - 2.5) < 0.35, z  # gate discarded the pose-jump measurement
