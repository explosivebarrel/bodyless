"""Mesh-based solver strategy: trackers from metric camera-space joints.

The detector supplies `Observation.world_pts` as a (133, 3) array in the
COCO-WholeBody slot layout (5/6 shoulders, 11/12 hips, 13/14 knees,
15/16 ankles), metres, camera frame, OpenCV Y-down — the same convention
`last_metric`/SteamVR already consume. Mesh detectors (Multi-HMR SMPL-X,
InstantHMR MHR) map their native indices into these slots at emit time, so
this solver is source-agnostic: depth comes from the model itself, no
voting, no dz heuristics; feet/knees are anatomically consistent regression
outputs, not per-joint heatmap argmaxes. Coordinate fix: OpenCV (Y down) →
Unity-LH (Y up) — flip Y once here.
"""

import math
import time
from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation as R

from mlbodytracking.solve.contracts import Observation, SolverStrategy
from mlbodytracking.solve.ground import FootGroundConstraint
from mlbodytracking.solve.kinematic import _norm
from mlbodytracking.solve.rig import (
    RigConfig, Skeleton3D, TrackerMounter, build_skeleton_from_world)
from mlbodytracking.solve.skeleton import (
    L_ANKLE, L_HIP, L_KNEE, L_SHOULDER, R_ANKLE, R_HIP, R_KNEE, R_SHOULDER,
    TrackerPose, _rot_from_triad)


def stabilize_world_limbs(
    world: np.ndarray,
    prev_world: np.ndarray | None,
    dt_s: float | None,
    *,
    user_height_m: float = 1.75,
    bone_len_tol: float = 0.45,
    limb_max_step_m: float = 0.28,
) -> np.ndarray:
    """Clamp implausible bone-length stretches and single-frame limb teleports."""
    h_u = float(user_height_m or 1.75)
    tol = float(bone_len_tol)
    s_min = max(0.10, 1.0 - tol)
    s_max = 1.0 + tol
    bones = (
        (11, 13, 0.245, ()),          # l_hip -> l_knee
        (12, 14, 0.245, ()),          # r_hip -> r_knee
        (13, 15, 0.245, (20, 22)),    # l_knee -> l_ankle (+ toes/heel)
        (14, 16, 0.245, (17, 19)),    # r_knee -> r_ankle (+ toes/heel)
        (5, 7, 0.185, ()),            # l_shoulder -> l_elbow
        (6, 8, 0.185, ()),            # r_shoulder -> r_elbow
        (7, 9, 0.155, ()),            # l_elbow -> l_wrist
        (8, 10, 0.155, ()),           # r_elbow -> r_wrist
    )
    if tol > 0.0:
        for p_idx, c_idx, ratio, followers in bones:
            p_pt = world[p_idx]
            c_pt = world[c_idx]
            if np.linalg.norm(p_pt) < 1e-4 or np.linalg.norm(c_pt) < 1e-4:
                continue
            vec = c_pt - p_pt
            d = float(np.linalg.norm(vec))
            nom = ratio * h_u
            lo, hi = nom * s_min, nom * s_max
            if 1e-4 < d < lo or d > hi:
                target_d = lo if d < lo else hi
                new_c = p_pt + (vec / d) * target_d
                delta_c = new_c - c_pt
                world[c_idx] = new_c
                for f_idx in followers:
                    if np.linalg.norm(world[f_idx]) > 1e-4:
                        world[f_idx] += delta_c

    base_step = float(limb_max_step_m)
    if base_step > 0.0 and prev_world is not None and dt_s is not None and 0.0 <= dt_s < 0.25:
        dt = max(dt_s, 1.0 / 60.0)
        max_step = max(base_step, (base_step / 0.043) * dt)
        limb_joints = (
            (7, ()), (8, ()), (9, ()), (10, ()),
            (13, ()), (14, ()),
            (15, (20, 22)), (16, (17, 19)),
        )
        for j_idx, followers in limb_joints:
            diff = world[j_idx] - prev_world[j_idx]
            dist = float(np.linalg.norm(diff))
            if dist > max_step:
                clamped = prev_world[j_idx] + (diff / dist) * max_step
                shift = clamped - world[j_idx]
                world[j_idx] = clamped
                for f_idx in followers:
                    if np.linalg.norm(world[f_idx]) > 1e-4:
                        world[f_idx] += shift
    return world


class MeshSolver(SolverStrategy):
    # place() yaw-rotates every emitted position (hip included)
    yaw_rotates_position = True
    yaw_rotates_quats = True
    strategy = "mesh"

    def __init__(self, yaw_offset_deg: float = 0.0, scale_m: float = 1.0,
                 max_offset_m: float = 1.5, ground_constraint: bool = True,
                 user_height_m: float = 1.75, fov_deg: float = 113.0,
                 hip_y_offset_m: float = 0.0,
                 rig_config: RigConfig | None = None):
        self.yaw_offset_deg = yaw_offset_deg
        self.scale_m = scale_m
        self.max_offset_m = max_offset_m
        self.ground_constraint = ground_constraint
        self.hip_y_offset = hip_y_offset_m   # calibrated floor alignment
        self.rig_config: RigConfig = rig_config if rig_config is not None else RigConfig.default()
        self.last_skeleton: Skeleton3D | None = None
        self.last_obs: Observation | None = None
        self.segments_m: dict = {}
        # status-payload compatible fields (the web UI reads the same solve
        # block for every strategy — missing fields crash /api/status).
        # Camera geometry comes from the config: mesh doesn't ray-cast for
        # depth, but the iso view / preview overlay visualize the setup
        self.user_height_m = user_height_m
        self.fov_deg = fov_deg
        self.depth_mode = "mesh"
        self.camera_height_m: float | None = None
        self.camera_pitch_deg: float | None = None
        self.camera_roll_deg: float | None = None
        self.hip_height_m = None
        self.hip_depth_m: float | None = None
        self.anchor_x_m: float = 0.0
        self.anchor_relative: bool = False
        self.floor_clamp: bool = False
        self.floor_min_y_m: float = 0.02
        self.limb_max_step_m: float = 0.28
        self.bone_len_tol: float = 0.45
        self.knee_blend_m: float = 0.10
        self._ground = FootGroundConstraint()
        self.last_metric: np.ndarray | None = None
        # FOV calibration inputs: the regressor's pelvis depth scales
        # linearly with the focal it was constructed with
        self._z_hist: deque[float] = deque(maxlen=60)
        self._last_frame_w: int | None = None
        self._last_frame_h: int | None = None
        self._prev_world: np.ndarray | None = None
        self._prev_world_t: float = 0.0

    @classmethod
    def from_config(cls, cfg_solve, anthro, rig_cfg: RigConfig | None = None):
        s = cls(yaw_offset_deg=cfg_solve.yaw_offset_deg,
                scale_m=cfg_solve.scale_m,
                max_offset_m=cfg_solve.max_offset_m,
                ground_constraint=getattr(cfg_solve,
                                          "ground_constraint", True),
                user_height_m=cfg_solve.user_height_m,
                fov_deg=cfg_solve.fov_deg,
                hip_y_offset_m=getattr(cfg_solve, "hip_y_offset_m", 0.0),
                rig_config=rig_cfg)
        s.segments_m = dict(getattr(anthro, "segments_m", {}) or {})
        s.anchor_relative = getattr(cfg_solve, "anchor_relative", False)
        s.anchor_x_m = float(getattr(cfg_solve, "anchor_x_m", 0.0))
        s.floor_clamp = bool(getattr(cfg_solve, "floor_clamp", False))
        s.floor_min_y_m = float(getattr(cfg_solve, "floor_min_y_m", 0.02))
        s.limb_max_step_m = float(getattr(cfg_solve, "limb_max_step_m", 0.28))
        s.bone_len_tol = float(getattr(cfg_solve, "bone_len_tol", 0.45))
        s.knee_blend_m = float(getattr(cfg_solve, "knee_blend_m", 0.10))
        s.apply_camera_geometry(cfg_solve)
        return s

    def apply_rig_config(self, rig_cfg: RigConfig) -> None:
        self.rig_config = rig_cfg

    @property
    def hip_height_eff(self) -> float:
        """Standing hip height above the floor — same derivation as
        SkeletonSolver (calibrate_scale reads it for the floor offset)."""
        if self.hip_height_m is not None:
            return self.hip_height_m
        leg = self.segments_m.get("leg") or 0.485 * self.user_height_m
        return leg + 0.039 * self.user_height_m

    def reset(self) -> None:
        self._ground.reset()
        self.last_metric = None
        self._prev_world = None
        self._prev_world_t = 0.0
        self.scale_m = 1.0
        self.yaw_offset_deg = 0.0
        self.hip_y_offset = 0.0

    def apply_camera_geometry(self, cfg) -> None:
        """Camera setup (visualization-only for mesh: no ray casting) —
        read by the iso view and the preview floor overlay."""
        self.camera_height_m = cfg.camera_height_m
        self.camera_pitch_deg = cfg.camera_pitch_deg
        self.camera_roll_deg = cfg.camera_roll_deg
        self.hip_depth_m = cfg.hip_depth_m

    def calibrate_fov(self, distance_m: float) -> dict:
        """FOV from a known distance: closed-form pinhole geometric calculation
        when 2D landmarks are available; fallback to pelvis depth when only 3D mesh
        points exist."""
        frame_w = (self.last_obs.frame_w if self.last_obs and self.last_obs.frame_w
                   else (self._last_frame_w or 1280))
        frame_h = (self.last_obs.frame_h if self.last_obs and self.last_obs.frame_h
                   else (self._last_frame_h or 720))
        if self.last_obs is not None and self.last_obs.k2d is not None and len(self.last_obs.k2d) >= 17:
            from mlbodytracking.solve.calib import calibrate_fov_geom
            res = calibrate_fov_geom(
                k2d=self.last_obs.k2d,
                frame_w=frame_w,
                frame_h=frame_h,
                anchor_dist_m=distance_m,
                user_height_m=self.user_height_m,
                cam_height_m=(self.camera_height_m or 1.2),
                cam_pitch_deg=(self.camera_pitch_deg or 0.0)
            )
            if "error" not in res:
                self.fov_deg = res["fov_deg"]
                self._z_hist.clear()
                return res

        w = self._last_frame_w or 1280
        h = self._last_frame_h or 720
        zs = [z for z in self._z_hist if z > 0.3]
        if not zs:
            return {"error": "no person measured yet — stand facing the "
                             "camera"}
        z = float(np.median(zs))
        from mlbodytracking.solve.geometry import focal_px, fov_from_focal
        f_assumed = focal_px(w, h, self.fov_deg)
        fov = fov_from_focal(w, h, f_assumed * distance_m / z)
        if not 30.0 <= fov <= 160.0:
            return {"error": f"implausible fov {fov:.0f}° — check the "
                             f"distance"}
        # spread: fov implied by the p10/p90 pelvis depths — a wide spread
        # means the user moved during the window
        spread = 0.0
        if len(zs) >= 10:
            lo = float(np.percentile(zs, 10))
            hi = float(np.percentile(zs, 90))
            spread = round(abs(
                fov_from_focal(w, h, f_assumed * distance_m / hi)
                - fov_from_focal(w, h, f_assumed * distance_m / lo)), 1)
        self.fov_deg = round(fov, 1)
        # the live-synced fov changes the model's depth predictions — the
        # history measured under the old focal is garbage now (mixing epochs
        # made consecutive calibrations spiral)
        self._z_hist.clear()
        return {"fov_deg": self.fov_deg, "depth_m": round(z, 2),
                "distance_m": distance_m, "samples": len(zs),
                "spread_deg": spread}

    @staticmethod
    def _fov_from_focal(frame_w: int, f: float) -> float:
        from mlbodytracking.solve.geometry import fov_from_focal
        return fov_from_focal(frame_w, frame_w, f)

    def apply_config(self, cfg) -> None:
        self.yaw_offset_deg = cfg.yaw_offset_deg
        self.scale_m = cfg.scale_m
        self.max_offset_m = cfg.max_offset_m
        self.user_height_m = cfg.user_height_m
        self.fov_deg = cfg.fov_deg
        self.hip_y_offset = getattr(cfg, "hip_y_offset_m", 0.0)
        self.anchor_x_m = float(getattr(cfg, "anchor_x_m", 0.0))
        self.anchor_relative = getattr(cfg, "anchor_relative", False)
        self.floor_clamp = bool(getattr(cfg, "floor_clamp", False))
        self.floor_min_y_m = float(getattr(cfg, "floor_min_y_m", 0.02))
        self.limb_max_step_m = float(getattr(cfg, "limb_max_step_m", 0.28))
        self.bone_len_tol = float(getattr(cfg, "bone_len_tol", 0.45))
        self.knee_blend_m = float(getattr(cfg, "knee_blend_m", 0.10))
        self.apply_camera_geometry(cfg)

    def _stabilize_limbs(self, world: np.ndarray, now_t: float) -> np.ndarray:
        """Clamp implausible bone-length stretches and single-frame limb teleports on occlusion."""
        dt = (now_t - self._prev_world_t) if self._prev_world is not None else None
        world = stabilize_world_limbs(
            world,
            self._prev_world,
            dt,
            user_height_m=float(self.user_height_m or 1.75),
            bone_len_tol=float(getattr(self, "bone_len_tol", 0.45)),
            limb_max_step_m=float(getattr(self, "limb_max_step_m", 0.28)),
        )
        self._prev_world = world.copy()
        self._prev_world_t = now_t
        return world

    def solve_obs(self, obs: Observation) -> list:
        j3d = obs.world_pts
        if j3d is None or np.size(j3d) == 0:
            return []
        # OpenCV (Y down) -> Unity-LH (Y up), then anchor the frame to the
        # FLOOR like SkeletonSolver's world (camera at camera_height_m above
        # y=0): the mesh regression is camera-centric, every other solver is
        # floor-anchored, and the calibrations/anthro/SteamVR read
        # last_metric expecting heights above the floor
        world = np.asarray(j3d, dtype=float).reshape(133, 3).copy()
        world[:, 1] *= -1.0

        # Rotate from tilted camera frame into true world gravity/floor frame
        if (self.camera_roll_deg or 0.0) != 0.0 or (self.camera_pitch_deg or 0.0) != 0.0:
            from mlbodytracking.solve.geometry import camera_rotation_matrix
            R_cam = camera_rotation_matrix(self.camera_pitch_deg or 0.0, self.camera_roll_deg or 0.0)
            world = world @ R_cam.T

        world[:, 1] += (self.camera_height_m or 0.0) + self.hip_y_offset
        world = self._stabilize_limbs(world, time.monotonic())
        self.last_metric = world
        self.last_obs = obs
        self._last_frame_w = obs.frame_w
        self._last_frame_h = obs.frame_h

        skeleton = build_skeleton_from_world(world, knee_blend_m=float(getattr(self, "knee_blend_m", 0.10)))
        self.last_skeleton = skeleton

        pts = {
            "l_shoulder": world[L_SHOULDER], "r_shoulder": world[R_SHOULDER],
            "l_hip": world[L_HIP], "r_hip": world[R_HIP],
            "l_knee": world[L_KNEE], "r_knee": world[R_KNEE],
            "l_ankle": world[L_ANKLE], "r_ankle": world[R_ANKLE],
        }
        # pelvis from the hips (both SMPL-X 0 and the MHR hip midpoint land
        # here; Multi-HMR emits SMPL-X 0 into slot 11/12 midpoints below)
        hip = (pts["l_hip"] + pts["r_hip"]) / 2.0
        z = (float(j3d[L_HIP][2]) + float(j3d[R_HIP][2])) / 2.0
        if z > 0.2:
            self._z_hist.append(z)

        y_rot = math.radians(self.yaw_offset_deg)
        c, s = math.cos(y_rot), math.sin(y_rot)
        anchor_z = float(self.hip_depth_m or 2.5)

        def place(name, pos, quat=None, absolute=False):
            # emit ABSOLUTE world positions (keypoint_dz emits hip_world +
            # offsets — mesh hips used to collapse to (0,0,0), which glued
            # the avatar to the origin and made foot metrics track real hip
            # motion instead of planted feet). scale_m scales the hip offset
            # of the non-absolute trackers.
            if not absolute and self.scale_m != 1.0:
                pos = hip + (pos - hip) * self.scale_m

            # Yaw rotation around the hip/anchor rather than around (0,0,0) camera
            if self.yaw_offset_deg != 0.0:
                rel = pos - hip
                rel_rot = np.array([c * rel[0] + s * rel[2], rel[1],
                                    -s * rel[0] + c * rel[2]])
                hip_rel_x = hip[0] - self.anchor_x_m
                hip_rel_z = hip[2] - anchor_z
                hip_rot_x = c * hip_rel_x + s * hip_rel_z + self.anchor_x_m
                hip_rot_z = -s * hip_rel_x + c * hip_rel_z + anchor_z
                hip_rot = np.array([hip_rot_x, hip[1], hip_rot_z])
                pos = hip_rot if absolute else hip_rot + rel_rot

            # Anchor-relative offset if enabled
            if self.anchor_relative:
                pos = np.array([pos[0] - self.anchor_x_m, pos[1], pos[2] - anchor_z])

            if quat is not None:
                q = R.from_quat(quat) if len(quat) == 4 else R.from_matrix(np.asarray(quat))
                if self.yaw_offset_deg != 0.0:
                    q = R.from_euler("y", self.yaw_offset_deg, degrees=True) * q
                quat = q.as_quat()
            return TrackerPose(name, pos, quat)

        if self.rig_config is not None:
            raw_trackers = TrackerMounter.mount(skeleton, self.rig_config)
            out = []
            for t in raw_trackers:
                out.append(place(t.name, t.position, quat=t.quat_xyzw, absolute=(t.name == "hip")))
        else:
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
            hip_lat = _norm(hip_line)
            for side, ank, knee, hp in (("r", "r_ankle", "r_knee", "r_hip"),
                                        ("l", "l_ankle", "l_knee", "l_hip")):
                ankle_pt, knee_pt, hip_pt = pts[ank], pts[knee], pts[hp]
                y_shin = _norm(knee_pt - ankle_pt)
                leg_vec = _norm(hip_pt - ankle_pt)
                z_lat = np.cross(leg_vec, y_shin)
                bend_mag = float(np.linalg.norm(z_lat))
                if bend_mag > 1e-4:
                    z_lat = z_lat / bend_mag
                    if float(np.dot(z_lat, hip_lat)) < 0.0:
                        z_lat = -z_lat
                else:
                    z_lat = hip_lat
                if bend_mag < 0.15:
                    w_bend = bend_mag / 0.15
                    z_lat = _norm(w_bend * z_lat + (1.0 - w_bend) * hip_lat)
                z_lat = _norm(z_lat - (z_lat @ y_shin) * y_shin)
                x_fwd = _norm(np.cross(y_shin, z_lat))
                rot = _rot_from_triad(x_fwd, y_shin)
                out.append(place(f"{side}_foot", ankle_pt, rot))
                out.append(place(f"{side}_ankle", ankle_pt, rot))
                out.append(place(f"{side}_knee", knee_pt, rot))

        if self.ground_constraint:
            # mutates the list in place (None return)
            self._ground.apply(out, time.monotonic())
        if self.floor_clamp:
            for t in out:
                if t.position[1] < self.floor_min_y_m:
                    t.position[1] = self.floor_min_y_m
        return out
