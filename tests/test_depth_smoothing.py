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
    for d in np.linspace(3.0, 1.5, 12):
        out = solver._push_depth(float(d))
    # median deliberately lags a linear ramp by ~half the window:
    # it must clearly move toward the new distance, not stay at 3.0
    assert 1.5 <= out <= 2.3, out


def test_depth_median_fallback_without_samples():
    solver = SkeletonSolver(user_height_m=1.75, hip_depth_m=2.5)
    assert solver._push_depth(None) == 2.5  # no samples -> configured fallback
