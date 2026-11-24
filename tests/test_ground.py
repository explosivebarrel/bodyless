"""Foot ground constraint (ZUPT stance gating) tests."""

import numpy as np
from scipy.spatial.transform import Rotation as R

from mlbodytracking.solve.ground import FootGroundConstraint
from mlbodytracking.solve.skeleton import TrackerPose


def _foot(name: str, x: float, y: float, z: float, yaw_deg: float):
    q = R.from_euler("y", yaw_deg, degrees=True).as_quat()
    return TrackerPose(name, np.array([x, y, z]), q)


def _feed(constraint: FootGroundConstraint, yaw_pattern, t0=0.0):
    """Feed 30 frames of a foot at a fixed spot (±2 cm jitter) whose yaw
    follows yaw_pattern (list of degrees). Returns (max_pos_step, yaw_span)
    of the CONSTRAINED outputs after the stance is confirmed (the first
    frames are raw passthrough until the foot is planted)."""
    outs = []
    for i in range(30):
        jitter = 0.02 * np.sin(i * 1.7)
        yaw = yaw_pattern[i % len(yaw_pattern)]
        trs = [_foot("r_foot", 0.1 + jitter, 0.05, 2.0 + jitter, yaw)]
        constraint.apply(trs, t0 + i / 30)
        outs.append(trs[0])
    pos = np.array([t.position for t in outs[8:]])
    yaws = np.array([R.from_quat(t.quat_xyzw).as_euler("xyz")[1]
                     for t in outs[8:]])
    max_step = float(np.abs(np.diff(pos, axis=0)).max())
    return max_step, float(yaws.max() - yaws.min())


def test_planted_foot_freezes_jitter_and_yaw():
    c = FootGroundConstraint()
    raw_yaw = [12.0, -12.0]                    # ±24° spin in the raw signal
    max_step, yaw_span = _feed(c, raw_yaw)
    # raw yaw swings 24°, position jitters ±2 cm every frame; the constraint
    # must collapse both once the foot is planted (the first few frames are
    # raw passthrough until the stance is confirmed)
    assert max_step < 0.01, max_step
    assert yaw_span < 3.0, yaw_span


def test_release_on_fast_motion():
    c = FootGroundConstraint()
    _feed(c, [0.0])                            # plant the foot (t ends ~0.97)
    # a step: the foot jumps 0.5 m in one frame -> must be released
    trs = [_foot("r_foot", 0.6, 0.05, 2.0, 0.0)]
    c.apply(trs, 1.0)
    assert abs(trs[0].position[0] - 0.6) < 0.1
    assert c._feet["r_foot"].planted is False
    # and it must re-plant at the new spot
    outs = []
    for i in range(20):
        trs = [_foot("r_foot", 0.6, 0.05, 2.0, 0.0)]
        c.apply(trs, 1.03 + i / 30)
        outs.append(trs[0])
    late = np.array([t.position for t in outs[-5:]])
    assert float(np.abs(np.diff(late, axis=0)).max()) < 0.01


def test_l_foot_is_independent():
    c = FootGroundConstraint()
    # right foot planted, left foot waving fast — right must stay frozen
    for i in range(30):
        trs = [
            _foot("r_foot", 0.1 + 0.02 * np.sin(i * 1.7), 0.05, 2.0, 0.0),
            _foot("l_foot", -0.1 + 0.3 * np.sin(i * 0.9), 0.05, 2.0, 0.0),
        ]
        c.apply(trs, 3.0 + i / 30)
    assert c._feet["r_foot"].planted is True
    assert c._feet["l_foot"].planted is False


def test_release_on_slow_drift():
    """A planted foot that SLOWLY leaves its anchor (0.04 m/frame, never
    crossing release_v) must still release via the displacement gate."""
    c = FootGroundConstraint()
    _feed(c, [0.0])                    # plant the foot at x=0.1 (t ends ~0.97)
    # drift 4 cm per frame: velocity on the EMA stays below release_v
    out = None
    for i in range(30):
        trs = [_foot("r_foot", 0.1 + 0.04 * (i + 1), 0.05, 2.0, 0.0)]
        c.apply(trs, 1.0 + (i + 1) / 30)
        out = trs[0]
    # after release the position follows the raw reading (no anchor lag)
    assert abs(out.position[0] - (0.1 + 0.04 * 30)) < 0.03, out.position


def test_in_air_foot_yaw_clamped_in_degrees():
    """In-air foot yaw must be clamped in degrees (e.g. 45 deg), not radians."""
    c = FootGroundConstraint(yaw_clamp_deg=45.0)
    hip = TrackerPose("hip", np.array([0.0, 0.9, 2.0]),
                      R.from_euler("y", 0.0, degrees=True).as_quat())
    # Foot swung 120 deg in yaw while in the air
    foot = _foot("r_foot", 0.1, 0.5, 2.0, 120.0)
    c.apply([hip, foot], t=0.0)
    yaw_deg = float(np.rad2deg(R.from_quat(foot.quat_xyzw).as_euler("yxz")[0]))
    assert abs(yaw_deg - 45.0) < 1.0, yaw_deg
