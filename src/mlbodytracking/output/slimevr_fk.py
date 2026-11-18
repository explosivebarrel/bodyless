"""Oracle port of the SlimeVR-Server skeleton FK (legs + waist chain).

Ground truth for tests and scripts/probe_slimevr.py — what the LIVE
server does with our fed quaternions, no GUI guessing.

Server facts (SlimeVR/SlimeVR-Server, current main):
  TrackersUDPServer.kt:  rot17 = AXES_OFFSET * rot17   (every packet 17)
      AXES_OFFSET = fromRotationVector(-HALF_PI, 0, 0) = rotX(-90 deg)
  Bone.kt:               tailNode.translation = (0, -length, 0)
  HumanSkeleton.kt:      upperLeg/lowerLeg/foot bones take the fed
      UPPER_LEG/LOWER_LEG/FOOT tracker rotations verbatim (after the
      offset); hip joints sit at +/-hips_width/2 on the hip rotation's
      local X (left = -X); bone world rotation == fed rotation (the
      parent chain propagates positions only); leg positions fed over
      UDP are ignored (hasPosition=false).

So in the server frame (x right / y up / z BACKWARD):
  knee  = hip_joint + R_upper @ (0, -thigh, 0)
  ankle = knee      + R_lower @ (0, -shin, 0)
  toes  = ankle     + R_foot  @ (0, 0, -foot_len)
with R_* = AXES_OFFSET @ fed_rotation_matrix.
"""

import numpy as np
from scipy.spatial.transform import Rotation as Rot

# rotX(-90 deg): fed +Y -> server -Z (forward), fed +Z -> server +Y (up)
AXES_OFFSET = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def used_rotation(q_fed_xyzw) -> np.ndarray:
    """Server-frame rotation matrix the FK actually applies."""
    return AXES_OFFSET @ Rot.from_quat(
        np.asarray(q_fed_xyzw, dtype=float)).as_matrix()


def fk_skeleton(fed_q: dict, hip_pos, lengths: dict) -> dict:
    """Forward-kinematics fed wire quaternions exactly like the server.

    fed_q: tracker name -> quaternion (xyzw) as sent on the wire for
        hip, chest, r/l_knee (UPPER_LEG), r/l_ankle (LOWER_LEG),
        r/l_foot (FOOT).
    hip_pos: hip tracker position, SERVER frame (vec_to_slimevr output).
    lengths (m): hip_w, thigh, shin, foot_len, waist (hip->chest span).

    Returns server-frame joint positions keyed hip, chest, r/l_hip_joint,
    r/l_knee, r/l_ankle, r/l_toes. (The chest is placed on the hip
    rotation's up axis — its own quat is verified separately via the
    neutral-rotation tests; the server's waist/hip bone split differs
    from our torso model but consumes the same fed rotations.)
    """
    r = {k: used_rotation(q) for k, q in fed_q.items()}
    out = {"hip": np.asarray(hip_pos, dtype=float)}
    hw = float(lengths["hip_w"]) / 2.0
    out["chest"] = out["hip"] + r["hip"] @ np.array(
        [0.0, float(lengths["waist"]), 0.0])
    for side, sx in (("r", 1.0), ("l", -1.0)):
        thigh = float(lengths.get(f"{side}_thigh", lengths["thigh"]))
        shin = float(lengths.get(f"{side}_shin", lengths["shin"]))
        hip_j = out[f"{side}_hip_joint"] = out["hip"] + r["hip"] @ np.array(
            [sx * hw, 0.0, 0.0])
        out[f"{side}_knee"] = hip_j + r[f"{side}_knee"] @ np.array(
            [0.0, -thigh, 0.0])
        out[f"{side}_ankle"] = out[f"{side}_knee"] + r[f"{side}_ankle"] @ np.array(
            [0.0, -shin, 0.0])
        out[f"{side}_toes"] = out[f"{side}_ankle"] + r[f"{side}_foot"] @ np.array(
            [0.0, 0.0, -float(lengths["foot_len"])])
    return out
