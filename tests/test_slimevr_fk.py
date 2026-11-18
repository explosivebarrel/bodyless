"""FK oracle: our wire quats must replay our tracker positions through
the SlimeVR-Server forward kinematics (ported in output/slimevr_fk.py).

This is the regression net for the live bug reports ("right leg goes
forward / body roll arrives as pitch"): any convention drift between
bone_rotation/quat_to_slimevr_bone and the server's skeleton shows up
here as displaced joints — without a GUI.
"""

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from mlbodytracking.output.slimevr import (
    bone_rotation, quat_to_slimevr, quat_to_slimevr_bone, vec_to_slimevr)
from mlbodytracking.output.slimevr_fk import fk_skeleton
from mlbodytracking.solve.skeleton import TrackerPose


def _unit(v):
    return v / np.linalg.norm(v)


def _leg_quats(hip_p, knee_p, ank_p):
    """Emit leg triads the way the solvers do: feet/knees
    (posterior, up-chain shin, lateral), ankles (lateral, shin, forward)."""
    y_shin = _unit(knee_p - ank_p)
    leg_vec = _unit(hip_p - ank_p)
    z_lat = np.cross(leg_vec, y_shin)
    if np.linalg.norm(z_lat) < 1e-6:                 # straight leg (solvers
        z_lat = np.array([1.0, 0.0, 0.0])            # fall back to the hip line)
    z_lat = _unit(z_lat)
    x_fwd = np.cross(y_shin, z_lat)
    q_leg = Rot.from_matrix(np.column_stack((x_fwd, y_shin, z_lat))).as_quat()
    lateral = np.array([1.0, 0.0, 0.0])          # R_HIP - L_HIP, facing +z
    z_f = _unit(np.cross(lateral, y_shin))
    x_f = _unit(np.cross(y_shin, z_f))
    q_ank = Rot.from_matrix(np.column_stack((x_f, y_shin, z_f))).as_quat()
    return q_leg, q_ank


def _skeleton(bent=False):
    """Person facing +z (post-calibration). Bent variant pushes the right
    knee/ankle forward (thigh flexed)."""
    fwd = np.array([0.0, 0.0, 1.0])
    up = np.array([0.0, 1.0, 0.0])
    right = np.array([1.0, 0.0, 0.0])
    ident = np.array([0.0, 0.0, 0.0, 1.0])
    hip_p = np.array([0.0, 1.0, 0.0])
    chest_p = hip_p + up * 0.35
    r_knee = np.array([0.1, 0.55, 0.15 if bent else 0.0])
    r_ank = np.array([0.1, 0.12, 0.30 if bent else 0.0])
    l_knee = np.array([-0.1, 0.55, 0.0])
    l_ank = np.array([-0.1, 0.12, 0.0])

    def mk(name, pos, q):
        return TrackerPose(name, np.asarray(pos, dtype=float), q)

    by = {
        "hip": mk("hip", hip_p, ident),
        "chest": mk("chest", chest_p, ident),
        "r_foot": mk("r_foot", r_ank, ident),
        "l_foot": mk("l_foot", l_ank, ident),
        "r_knee": mk("r_knee", r_knee, ident),
        "l_knee": mk("l_knee", l_knee, ident),
        "r_ankle": mk("r_ankle", r_ank, ident),
        "l_ankle": mk("l_ankle", l_ank, ident),
    }
    lengths = {}
    hw = 0.1
    for side, sx in (("r", 1.0), ("l", -1.0)):
        hip_j = hip_p + right * sx * hw
        knee_p = by[f"{side}_knee"].position
        ank_p = by[f"{side}_ankle"].position
        q_leg, q_ank = _leg_quats(hip_j, knee_p, ank_p)
        by[f"{side}_knee"].quat_xyzw = q_leg
        by[f"{side}_foot"].quat_xyzw = q_leg
        by[f"{side}_ankle"].quat_xyzw = q_ank
        lengths[f"{side}_thigh"] = float(np.linalg.norm(hip_j - knee_p))
        lengths[f"{side}_shin"] = float(np.linalg.norm(knee_p - ank_p))
    return by, lengths


NAMES = ("hip", "chest", "r_knee", "l_knee", "r_ankle", "l_ankle",
         "r_foot", "l_foot")


def _fed_wire(by):
    return {n: quat_to_slimevr_bone(bone_rotation(n, by)) for n in NAMES}


def _lengths(lengths):
    return {"hip_w": 0.2, "thigh": lengths["r_thigh"],
            "shin": lengths["r_shin"], "foot_len": 0.15, "waist": 0.35,
            "r_thigh": lengths["r_thigh"], "l_thigh": lengths["l_thigh"],
            "r_shin": lengths["r_shin"], "l_shin": lengths["l_shin"]}


def test_fk_round_trip_standing():
    by, lengths = _skeleton()
    joints = fk_skeleton(_fed_wire(by),
                         vec_to_slimevr(by["hip"].position),
                         _lengths(lengths))
    for side in ("r", "l"):
        assert np.allclose(joints[f"{side}_knee"],
                           vec_to_slimevr(by[f"{side}_knee"].position),
                           atol=2e-3)
        assert np.allclose(joints[f"{side}_ankle"],
                           vec_to_slimevr(by[f"{side}_ankle"].position),
                           atol=2e-3)
        # toes: bone along fed -Z == our horizontal facing * foot_len
        expected = vec_to_slimevr(by[f"{side}_ankle"].position) \
            + vec_to_slimevr([0.0, 0.0, 0.15])
        assert np.allclose(joints[f"{side}_toes"], expected, atol=2e-3)


def test_fk_round_trip_bent_knee():
    """Thigh flexed forward: the UPPER_LEG fed quat must drive the thigh
    (hip->knee), not the shin — otherwise the server's knee lands where
    ours isn't."""
    by, lengths = _skeleton(bent=True)
    joints = fk_skeleton(_fed_wire(by),
                         vec_to_slimevr(by["hip"].position),
                         _lengths(lengths))
    assert np.allclose(joints["r_knee"],
                       vec_to_slimevr(by["r_knee"].position), atol=2e-3)
    assert np.allclose(joints["r_ankle"],
                       vec_to_slimevr(by["r_ankle"].position), atol=2e-3)
    # the left leg stays straight and must not move
    assert np.allclose(joints["l_knee"],
                       vec_to_slimevr(by["l_knee"].position), atol=2e-3)


def test_oracle_reproduces_reported_bug_without_axes_comp():
    """The old wire format (frame mirror only): the server's AXES_OFFSET
    bends standing thighs backward-horizontal instead of down — knees at
    hip height, the 'legs have their own life' report. With the bone
    compensation they go straight down."""
    by, lengths = _skeleton()
    ln = {"hip_w": 0.2, "thigh": lengths["r_thigh"], "shin": lengths["r_shin"],
          "foot_len": 0.15, "waist": 0.35}
    hip_srv = vec_to_slimevr(by["hip"].position)
    fed_old = {n: quat_to_slimevr(by[n].quat_xyzw) for n in NAMES}
    joints_old = fk_skeleton(fed_old, hip_srv, ln)
    assert joints_old["r_knee"][1] > by["r_knee"].position[1] - 0.05

    joints_new = fk_skeleton(_fed_wire(by), hip_srv, ln)
    # with the compensation the FK replays our knee positions exactly
    assert np.allclose(joints_new["r_knee"][1], by["r_knee"].position[1],
                       atol=2e-3)
    assert np.allclose(joints_new["l_knee"][1], by["l_knee"].position[1],
                       atol=2e-3)
