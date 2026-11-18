"""Mesh-based solver strategy: trackers from Multi-HMR's metric SMPL-X
joints.

The detector (pose/multihmr.py) supplies camera-centric metric joints —
depth comes from the model itself, no voting, no dz heuristics. Feet/knees
are anatomically consistent because they are SMPL-X regression outputs, not
per-joint heatmap argmaxes. Coordinate fix: Multi-HMR uses the OpenCV
convention (Y down); our world is Unity-LH (Y up) — flip Y once here.
"""

import math
import time

import numpy as np
from scipy.spatial.transform import Rotation as R

from mlbodytracking.solve.contracts import Observation, SolverStrategy
from mlbodytracking.solve.ground import FootGroundConstraint
from mlbodytracking.solve.kinematic import _norm
from mlbodytracking.solve.skeleton import TrackerPose, _rot_from_triad

# SMPL-X (127) joint indices -> our COCO-WholeBody slots for last_metric
_SMPLX = {
    "pelvis": 0, "l_hip": 1, "r_hip": 2, "l_knee": 4, "r_knee": 5,
    "l_ankle": 7, "r_ankle": 8, "spine3": 9,
    "l_shoulder": 16, "r_shoulder": 17,
}


class MeshSolver(SolverStrategy):
    strategy = "mesh"

    def __init__(self, yaw_offset_deg: float = 0.0, scale_m: float = 1.0,
                 max_offset_m: float = 1.5, ground_constraint: bool = True):
        self.yaw_offset_deg = yaw_offset_deg
        self.scale_m = scale_m
        self.max_offset_m = max_offset_m
        self.ground_constraint = ground_constraint
        self._ground = FootGroundConstraint()
        self.last_metric: np.ndarray | None = None

    @classmethod
    def from_config(cls, cfg_solve, anthro):
        return cls(yaw_offset_deg=cfg_solve.yaw_offset_deg,
                   scale_m=cfg_solve.scale_m,
                   max_offset_m=cfg_solve.max_offset_m,
                   ground_constraint=getattr(cfg_solve,
                                             "ground_constraint", True))

    def reset(self) -> None:
        self._ground.reset()
        self.last_metric = None

    def apply_config(self, cfg) -> None:
        self.yaw_offset_deg = cfg.yaw_offset_deg
        self.scale_m = cfg.scale_m
        self.max_offset_m = cfg.max_offset_m

    def solve_obs(self, obs: Observation) -> list:
        j3d = obs.world_pts
        if j3d is None:
            return []
        # OpenCV (Y down) -> Unity-LH (Y up)
        pts = {name: np.array([j3d[i][0], -j3d[i][1], j3d[i][2]])
               for name, i in _SMPLX.items()}
        hip = pts["pelvis"]

        # metric skeleton (COCO-WholeBody slots SteamVR/calib read)
        metric = np.zeros((133, 3))
        metric[11], metric[12] = pts["l_hip"], pts["r_hip"]
        metric[13], metric[14] = pts["l_knee"], pts["r_knee"]
        metric[15], metric[16] = pts["l_ankle"], pts["r_ankle"]
        metric[5], metric[6] = pts["l_shoulder"], pts["r_shoulder"]
        self.last_metric = metric

        y_rot = math.radians(self.yaw_offset_deg)
        c, s = math.cos(y_rot), math.sin(y_rot)

        def place(name, pos, quat=None, absolute=False):
            # emit ABSOLUTE world positions (keypoint_dz emits hip_world +
            # offsets — mesh hips used to collapse to (0,0,0), which glued
            # the avatar to the origin and made foot metrics track real hip
            # motion instead of planted feet). scale_m scales the hip offset
            # of the non-absolute trackers.
            if not absolute and self.scale_m != 1.0:
                pos = hip + (pos - hip) * self.scale_m
            pos = np.array([c * pos[0] + s * pos[2], pos[1],
                            -s * pos[0] + c * pos[2]])
            if quat is not None:
                q = R.from_matrix(np.asarray(quat))
                q = R.from_euler("y", self.yaw_offset_deg) * q
                quat = q.as_quat()
            return TrackerPose(name, pos, quat)

        torso_vec = _norm(pts["l_shoulder"] + pts["r_shoulder"]
                          - pts["l_hip"] - pts["r_hip"])
        out = []
        hip_line = pts["r_hip"] - pts["l_hip"]
        out.append(place("hip", hip, _rot_from_triad(_norm(hip_line),
                                                     torso_vec),
                         absolute=True))
        chest = hip + torso_vec * float(np.linalg.norm(
            pts["l_shoulder"] + pts["r_shoulder"] - 2 * hip)) * 0.65
        out.append(place("chest", chest,
                         _rot_from_triad(_norm(pts["r_shoulder"]
                                               - pts["l_shoulder"]),
                                         torso_vec)))
        for side, ank, knee, hp in (("r", "r_ankle", "r_knee", "r_hip"),
                                    ("l", "l_ankle", "l_knee", "l_hip")):
            ankle_pt, knee_pt, hip_pt = pts[ank], pts[knee], pts[hp]
            y_shin = _norm(knee_pt - ankle_pt)
            leg_vec = _norm(hip_pt - ankle_pt)
            z_lat = np.cross(leg_vec, y_shin)
            if float(np.linalg.norm(z_lat)) < 1e-6:
                z_lat = _norm(hip_line)
            z_lat = _norm(z_lat)
            x_fwd = _norm(np.cross(y_shin, z_lat))
            rot = _rot_from_triad(x_fwd, y_shin)
            out.append(place(f"{side}_foot", ankle_pt, rot))
            out.append(place(f"{side}_ankle", ankle_pt, rot))
            out.append(place(f"{side}_knee", knee_pt, rot))

        if self.ground_constraint:
            # mutates the list in place (None return)
            self._ground.apply(out, time.monotonic())
        return out
