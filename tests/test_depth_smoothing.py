"""Depth stabilization tests: torso-length based, plausibility gate, slew."""

import numpy as np

from mlbodytracking.solve.skeleton import (
    L_HIP, L_SHOULDER, R_HIP, R_SHOULDER, SkeletonSolver)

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


def _feed_person(solver, depth: float, torso_frac: float = 1.0,
                 leg_frac: float = 1.0, frames: int = 30) -> float:
    """Feed `frames` synthetic solves of a geometrically consistent person at
    `depth` (all segment 2D lengths match their priors at that depth), with
    the torso and leg projections scaled by the given fractions to emulate a
    bow / sit. Returns the final hip depth."""
    w, h = 1280, 720
    p = lambda m: m * FX / depth              # 2D px of a real length
    shw, hipw = p(0.259 * 1.75), p(0.155 * 1.75)
    torso_px, leg_px = p(TORSO_M) * torso_frac, p(0.491 * 1.75) * leg_frac
    k2 = np.zeros((133, 2))
    k3 = np.zeros((133, 3))
    k2[L_HIP] = (610 - hipw / 2, 460)
    k2[R_HIP] = (610 + hipw / 2, 460)
    k2[L_SHOULDER] = (610 - shw / 2, 460 - torso_px)
    k2[R_SHOULDER] = (610 + shw / 2, 460 - torso_px)
    k2[15] = (610 - hipw / 2, 460 + leg_px)   # ankles
    k2[16] = (610 + hipw / 2, 460 + leg_px)
    out = 0.0
    for _ in range(frames):
        trackers = solver.solve(k3, k2, w, h)
        out = float(trackers[0].position[2])
    return out


def test_depth_stable_under_torso_foreshortening():
    """Bowing/sitting shrinks the 2D torso projection; the multi-segment
    depth vote must keep the hip depth at the true distance (regression: a
    held bow threw the torso-only depth by up to 1 m on recorded footage).
    One continuous session: upright -> deep bow -> sit -> stand, like real
    usage."""
    solver = SkeletonSolver(user_height_m=1.75,
                            depth_mode="body_size", hip_depth_m=2.5)
    # control: upright frontal person at 2.5 m (bootstraps the references)
    z_upright = _feed_person(solver, depth=2.5)
    assert abs(z_upright - 2.5) < 0.25, z_upright

    # deep bow: torso projected at 50% of frontal (other segments unchanged)
    z_bow = _feed_person(solver, depth=2.5, torso_frac=0.5)
    assert abs(z_bow - 2.5) < 0.4, z_bow

    # sit: torso leans back (90% projection), leg bent -> both voters biased;
    # depth must HOLD at the pre-sit distance, not follow the shrunk torso
    z_sit = _feed_person(solver, depth=2.5, torso_frac=0.9, leg_frac=0.6)
    assert abs(z_sit - 2.5) < 0.15, z_sit

    # stand up: the leg returns to its reference and votes normally again
    z_stand = _feed_person(solver, depth=2.5)
    assert abs(z_stand - 2.5) < 0.25, z_stand
