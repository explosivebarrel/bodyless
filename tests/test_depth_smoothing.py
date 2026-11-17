"""Depth stabilization tests: torso-length based, plausibility gate, slew."""

import numpy as np

from mlbodytracking.solve.skeleton import (
    L_HIP, L_KNEE, L_SHOULDER, R_HIP, R_KNEE, R_SHOULDER, SkeletonSolver)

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


def test_one_bent_leg_keeps_depth_tracking():
    """Regression: the knee-bend hold used to freeze depth whenever EITHER
    knee bent (min over both legs) — a forward leg lift stalled all depth.
    With per-leg voting the straight leg keeps voting."""
    solver = SkeletonSolver(user_height_m=1.75,
                            depth_mode="body_size", hip_depth_m=2.5)
    z_upright = _feed_person(solver, depth=2.5)
    assert abs(z_upright - 2.5) < 0.25, z_upright

    # one leg bends (leg_frac 0.6), the other stays straight: depth must
    # keep voting, not hold
    z_one_bent = _feed_one_leg_bent(solver, depth=2.5)
    assert abs(z_one_bent - 2.5) < 0.25, z_one_bent


def _feed_one_leg_bent(solver, depth: float, frames: int = 30) -> float:
    """Standing person with the RIGHT leg bent (knee off the hip-ankle
    line) and the LEFT leg straight, at `depth`."""
    w, h = 1280, 720
    p = lambda m: m * FX / depth
    shw, hipw = p(0.259 * 1.75), p(0.155 * 1.75)
    torso_px, leg_px = p(TORSO_M), p(0.491 * 1.75)
    k2 = np.zeros((133, 2))
    k3 = np.zeros((133, 3))
    k2[L_HIP] = (610 - hipw / 2, 460)
    k2[R_HIP] = (610 + hipw / 2, 460)
    k2[L_SHOULDER] = (610 - shw / 2, 460 - torso_px)
    k2[R_SHOULDER] = (610 + shw / 2, 460 - torso_px)
    # left leg: straight — knee exactly on the hip->ankle line
    k2[L_KNEE] = (610 - hipw / 2, 460 + leg_px / 2)
    k2[15] = (610 - hipw / 2, 460 + leg_px)           # L ankle
    # right leg: bent — knee pushed sideways out of the hip->ankle line
    k2[R_KNEE] = (610 + hipw / 2 + p(0.12), 460 + leg_px / 2)
    k2[16] = (610 + hipw / 2, 460 + leg_px)           # R ankle
    out = 0.0
    for _ in range(frames):
        trackers = solver.solve(k3, k2, w, h)
        out = float(trackers[0].position[2])
    return out


def test_dz_gain_amplifies_relative_depth():
    """dz_gain scales RTMW3D root-relative z: joint depth offsets grow."""
    import numpy as np
    k3 = np.zeros((133, 3))
    k3[16][2] = 0.2          # R ankle 0.2 m "closer" in root-relative z
    k2 = np.zeros((133, 2))
    for idx in (11, 12, 15, 16):
        k2[idx] = (640, 500)
    outs = {}
    for gain in (1.0, 3.0):
        solver = SkeletonSolver(user_height_m=1.75, dz_gain=gain)
        for _ in range(20):
            trackers = solver.solve(k3, k2, 1280, 720)
            outs[gain] = trackers[2].position[2]   # r_foot z
    assert outs[3.0] > outs[1.0] + 0.25, outs   # amplified -> farther (k3 +z)
