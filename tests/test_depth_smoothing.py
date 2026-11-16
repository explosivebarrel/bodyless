"""Depth median filter: spikes rejected, real approach passes with a lag."""

import numpy as np

from mlbodytracking.solve.skeleton import SkeletonSolver


def test_depth_median_rejects_spikes():
    solver = SkeletonSolver(user_height_m=1.75)
    # a person standing at ~2.5 m: shoulder width in pixels ≈ constant
    width_px = 0.20 * 1.75 * 423.6 / 2.5   # ≈ 59.3 px at fov 113
    for _ in range(9):
        solver._push_depth(2.5)
    # single-frame spike (bad width measurement): median must reject it
    assert solver._push_depth(6.0) < 3.0
    assert solver._push_depth(2.5) < 3.0


def test_depth_median_tracks_approach():
    solver = SkeletonSolver(user_height_m=1.75)
    t = 0.0
    for i in range(60):          # 2 s at 30 fps: 0.75 m/s < slew limit
        t += 1 / 30
        out = solver._push_depth(float(np.linspace(3.0, 1.5, 60)[i]), t=t)
    assert 1.45 <= out <= 1.8, out  # converged to the new distance


def test_width_gate_and_slew_reject_turn_throw():
    """User report: raising arms / turning collapsed apparent shoulder width,
    measured depth exploded and ALL trackers were thrown across the room.
    The width gate must discard those measurements, and the slew limit must
    cap any residual movement."""
    import time as _t

    solver = SkeletonSolver(user_height_m=1.75, depth_slew_mps=0.5)
    t = 0.0
    # stable standing at 2.5 m, shoulder width ~59 px
    for _ in range(12):
        t += 1 / 30
        solver._push_depth(2.5, 59.3, t)
    base = solver._push_depth(2.5, 59.3, t)
    assert abs(base - 2.5) < 0.2

    # turn sideways: width collapses to ~35 px, measured depth jumps to ~4.2
    for _ in range(8):
        t += 1 / 30
        z = solver._push_depth(4.2, 35.0, t)
    # gate discards the measurements -> depth stays near 2.5
    assert abs(z - 2.5) < 0.35, z


def test_depth_median_fallback_without_samples():
    solver = SkeletonSolver(user_height_m=1.75, hip_depth_m=2.5)
    assert solver._push_depth(None) == 2.5  # no samples -> configured fallback
