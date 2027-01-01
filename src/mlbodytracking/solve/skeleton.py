"""Map COCO-WholeBody 133 keypoints -> 6 VRChat trackers (metric, anchored).

RTMW3D output has mixed units (docs/03, rtmlib rtmpose3d.postprocess):
- x, y in model-crop pixel units, rescaled to original-image pixels (`kpt2d`)
- z in ROOT-RELATIVE meters (depth differences between joints; the absolute
  distance to the camera is NOT in the model output)

Absolute placement therefore comes from the ground plane (docs/07):
camera at known height (`camera_height_m`), level or pitched
(`camera_pitch_deg`), person's hips at known height above the floor
(`hip_height_m`). The hip pixel row then yields the hip depth every frame:

    Z_hip = t * d_world.z,  t = (hip_height_m - camera_height_m) / d_world.y

Walking toward/away from the camera moves the hip pixel row -> whole skeleton
slides along Z. Other keypoints are unprojected with depth Z_hip - dz (their
root-relative z), forming the metric skeleton used for rotations.

Coordinate frame: x-right, y-up, z-into-scene = Unity left-handed (docs/05),
positions pass to OSC unchanged; rotations are proper RH joint triads emitted
as VRChat Euler degrees (Z→X→Y).
"""

import logging
import math
import time
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation as R

from mlbodytracking.solve.anthro import priors as _anthro_priors
from mlbodytracking.solve.depth_vote import DepthVote
from mlbodytracking.solve.geometry import camera_rotation_matrix, focal_px, pixel_to_ray_dir
from mlbodytracking.solve.ground import FootGroundConstraint

log = logging.getLogger(__name__)

# COCO-WholeBody 133 (mmpose order): body 0-16, right foot 17-19,
# left foot 20-22 (big toe, small toe, heel), face 23-90, hands 91-132.
NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16
R_BIGTOE, R_SMALLTOE, R_HEEL = 17, 18, 19
L_BIGTOE, L_SMALLTOE, L_HEEL = 20, 21, 22


@dataclass(slots=True)
class TrackerPose:
    name: str
    position: np.ndarray  # (3,) meters, Unity-LH space
    quat_xyzw: np.ndarray  # (4,) scipy quaternion, x y z w

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "x": round(float(self.position[0]), 3),
            "y": round(float(self.position[1]), 3),
            "z": round(float(self.position[2]), 3),
            "qx": round(float(self.quat_xyzw[0]), 3),
            "qy": round(float(self.quat_xyzw[1]), 3),
            "qz": round(float(self.quat_xyzw[2]), 3),
            "qw": round(float(self.quat_xyzw[3]), 3),
        }


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else np.array([0.0, 1.0, 0.0])


def _rot_from_triad(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Orthonormal rotation basis from a forward axis x and a reference axis w:
    z = cross(x, w), y = cross(z, x). Degenerate input -> identity."""
    x = _unit(x)
    z = np.cross(x, _unit(w))
    if not np.isfinite(z).all() or np.linalg.norm(z) < 1e-6:
        return np.eye(3)
    z = _unit(z)
    y = np.cross(z, x)
    return np.vstack((x, y, z)).T  # columns = axes


class SkeletonSolver:
    name = "keypoint_dz"
    # yaw calibration rotates only the limb OFFSETS around the hip; the hip
    # position itself stays in the camera frame (the rig pivots in place)
    yaw_rotates_position = False

    @property
    def yaw_rotates_quats(self) -> bool:
        return self.rig_config is not None

    def apply_rig_config(self, rig_cfg) -> None:
        self.rig_config = rig_cfg

    def __init__(self, fov_deg: float = 113.0,
                 camera_height_m: float = 1.2, camera_pitch_deg: float = 0.0,
                 camera_roll_deg: float = 0.0,
                 hip_height_m: float | None = None, hip_depth_m: float = 2.5,
                 yaw_offset_deg: float = 0.0, swap_feet: bool = False,
                 max_offset_m: float = 1.5, max_depth_delta_m: float = 1.0,
                 scale_m: float = 1.0, user_height_m: float = 1.75,
                 depth_mode: str = "body_size", invert_z: bool = False,
                 flip_x: bool = False, depth_slew_mps: float = 1.2,
                 torso_len_m: float | None = None,
                 hip_y_offset_m: float = 0.0,
                 segment_lens_m: dict | None = None,
                 ground_constraint: bool = True,
                 dz_gain: float = 1.0,
                 leg_dz_gain: float = 1.0, leg_dz_max_m: float = 0.4,
                 rig_config=None,
                 anchor_relative: bool = False):
        self.rig_config = rig_config
        self.last_skeleton = None
        self.last_k2d = None
        self.last_frame_w = None
        self.last_frame_h = None
        self.fov_deg = fov_deg
        self.camera_height_m = camera_height_m
        self.camera_pitch_deg = camera_pitch_deg
        self.camera_roll_deg = camera_roll_deg   # rotation about view axis
        self.hip_height_m = hip_height_m       # hips above the floor, standing
        self.hip_depth_m = hip_depth_m         # fallback depth (mode "fixed")
        self.anchor_x_m = 0.0
        self.anchor_relative = anchor_relative
        self.floor_clamp = False
        self.floor_min_y_m = 0.02
        self.yaw_offset_deg = yaw_offset_deg
        self.swap_feet = swap_feet
        self.max_offset_m = max_offset_m       # clamp runaway extrapolation
        self.max_depth_delta_m = max_depth_delta_m  # clamp z outliers vs hip
        self.scale_m = scale_m                 # calibration multiplier on offsets
        self.user_height_m = user_height_m
        # measured torso length (anthro T-pose / manual): real_torso for the
        # body_size depth prior and chest placement; None -> height prior
        self.torso_len_m = torso_len_m
        self.hip_y_offset = hip_y_offset_m    # persisted standing floor offset
        # measured/manual segment lengths (anthro): drive the multi-segment
        # depth vote; missing entries fall back to height priors
        self.segments_m = dict(segment_lens_m) if segment_lens_m else {}
        self.ground_constraint = ground_constraint
        self._ground = FootGroundConstraint()
        # depth modes:
        #   "body_size" — hip distance from visible shoulder width vs
        #                 real width (0.20 * user_height); best for a desk
        #                 camera below hip level
        #   "ground"    — hip pixel row vs floor plane; needs camera above
        #                 hip level and known height/pitch
        #   "fixed"     — constant hip_depth_m (prototype behaviour)
        self.depth_mode = depth_mode
        self.invert_z = invert_z               # flip if skeleton moves opposite
        # mirror the world across the YZ plane: the canvas becomes a mirror
        # view (your left = canvas left) and the OSC X axis matches the
        # VRChat playspace (verify in game: raise left leg -> avatar left leg)
        self.flip_x = flip_x
        self.depth_median_window = 9           # frames; rejects depth spikes
        self._z_hist: deque[float] = deque(maxlen=self.depth_median_window)
        self.depth_slew_mps = depth_slew_mps   # max hip-depth change rate
        self.dz_gain = dz_gain                 # root-relative z multiplier
        # lower-body root-relative z is systematically biased in RTMW3D
        # (ankles/heels measure 13-20 cm off the hip plane even standing
        # still — scripts/diagnose_leg_z.py); a separate gain + hard cap
        # keeps the legs under the body while arms/head keep full dz
        self.leg_dz_gain = leg_dz_gain
        self.leg_dz_max_m = leg_dz_max_m
        self._last_torso_px: float | None = None   # fov calibration anchor
        self._last_frame_w: int | None = None
        self._last_frame_h: int | None = None
        # rolling torso-size samples (~3 s at 30 fps): single-frame fov
        # calibration swings with one lean/breath — the median is stable
        self._torso_px_hist: deque = deque(maxlen=90)
        # multi-segment depth vote + stabilization lives in DepthVote
        # (solve/depth_vote.py) — shared with the kinematic solver strategy
        self._dv = DepthVote(segment_lens_m or {}, user_height_m,
                             fallback_depth_m=hip_depth_m,
                             slew_mps=depth_slew_mps,
                             median_window=self.depth_median_window)
        self._torso_hist: deque[np.ndarray] = deque(maxlen=5)  # anti-Jackson
        self.last_metric: np.ndarray | None = None   # (133,3) world points
        self.last_hip_mid: np.ndarray | None = None
        self._prev_world: np.ndarray | None = None
        self._prev_world_t: float = 0.0
        self.limb_max_step_m: float = 0.28
        self.bone_len_tol: float = 0.45

    def reset(self) -> None:
        """Reset calibration and all smoothing/filter history."""
        self.scale_m = 1.0
        self.yaw_offset_deg = 0.0
        self.hip_y_offset = 0.0
        self._dv.reset()
        self._ground.reset()
        self._torso_hist.clear()

    @property
    def strategy(self) -> str:
        return "keypoint_dz"

    def apply_config(self, c) -> None:
        """Apply a SolveConfig onto the live solver — the single apply point
        for reload/strategy paths (was hand-copied per endpoint, new solver
        params silently missed the reload).

        History invalidation: changing camera geometry or depth scaling makes
        previously learned segment/depth references wrong (they were learned
        against the old fov/height/gain) — clear them so the estimator
        re-learns against the new geometry instead of blending old and new."""
        geometry_keys = ("fov_deg", "camera_height_m", "camera_pitch_deg",
                         "camera_roll_deg", "depth_mode")
        depth_keys = ("dz_gain", "leg_dz_gain", "leg_dz_max_m",
                      "max_depth_delta_m", "depth_slew_mps")
        invalidate = any(getattr(self, k, None) != getattr(c, k)
                         for k in geometry_keys + depth_keys)
        self.fov_deg = c.fov_deg
        self.depth_mode = c.depth_mode
        self.camera_height_m = c.camera_height_m
        self.camera_pitch_deg = c.camera_pitch_deg
        self.camera_roll_deg = c.camera_roll_deg
        self.hip_depth_m = c.hip_depth_m
        self.hip_height_m = c.hip_height_m
        self.yaw_offset_deg = c.yaw_offset_deg
        self.swap_feet = c.swap_feet
        self.max_offset_m = c.max_offset_m
        self.max_depth_delta_m = c.max_depth_delta_m
        self.user_height_m = c.user_height_m
        self.hip_y_offset = c.hip_y_offset_m
        self.invert_z = c.invert_z
        self.flip_x = c.flip_x
        self.depth_slew_mps = c.depth_slew_mps
        self.dz_gain = c.dz_gain
        self.leg_dz_gain = c.leg_dz_gain
        self.leg_dz_max_m = c.leg_dz_max_m
        self.anchor_relative = getattr(c, "anchor_relative", False)
        self.anchor_x_m = float(getattr(c, "anchor_x_m", 0.0))
        self.floor_clamp = bool(getattr(c, "floor_clamp", False))
        self.floor_min_y_m = float(getattr(c, "floor_min_y_m", 0.02))
        self.limb_max_step_m = float(getattr(c, "limb_max_step_m", 0.28))
        self.bone_len_tol = float(getattr(c, "bone_len_tol", 0.45))
        # scale_m is calibration state, NOT applied here: reload must not
        # wipe an in-session scale/yaw calibration
        # keep the vote's anthropometry in sync with the applied config
        self._dv.segments_m = dict(self.segments_m)
        self._dv.user_height_m = self.user_height_m
        self._dv.slew_mps = self.depth_slew_mps
        self._dv.fallback_depth_m = self.hip_depth_m
        if invalidate:
            self._dv.invalidate()
        self._torso_hist.clear()

    @property
    def _z_out(self) -> float | None:
        """Slew-limited hip depth (metrics/tests read this)."""
        return self._dv._z_out

    def solve_obs(self, obs) -> list:
        """SolverStrategy adapter: solve() from an Observation."""
        if obs is None or obs.keypoints is None or obs.k2d is None:
            return []
        if getattr(obs, "body_score", None) is not None and obs.body_score < 0.25:
            return []
        return self.solve(
            obs.keypoints,
            obs.k2d,
            obs.frame_w,
            obs.frame_h,
            world_pts=getattr(obs, "world_pts", None),
        )

    # ---- geometry helpers -------------------------------------------------

    @property
    def hip_height_eff(self) -> float:
        """Standing hip height above the floor: an explicit override or the
        derived value — measured leg (hip→ankle) + ankle joint height
        (0.039*H per Drillis-Contini), falling back to the leg prior."""
        if self.hip_height_m is not None:
            return self.hip_height_m
        leg = self.segments_m.get("leg") or 0.485 * self.user_height_m
        return leg + 0.039 * self.user_height_m

    def calibrate_fov(self, distance_m: float) -> dict:
        """FOV from an anchor point: the user stands at a KNOWN distance,
        the current torso pixel height then pins the focal length
        (px = torso_m * fx / distance). Auto-compensates any camera zoom —
        the fov_deg guess (113 for the ultrawide at zoom 0.6) is replaced
        by a measurement."""
        if self.last_k2d is not None and len(self.last_k2d) >= 17:
            from mlbodytracking.solve.calib import calibrate_fov_geom
            res = calibrate_fov_geom(
                k2d=self.last_k2d,
                frame_w=self.last_frame_w or (self._last_frame_w or 1280),
                frame_h=self.last_frame_h or 720,
                anchor_dist_m=distance_m,
                user_height_m=self.user_height_m,
                cam_height_m=self.camera_height_m,
                cam_pitch_deg=self.camera_pitch_deg
            )
            if "error" not in res:
                self.fov_deg = res["fov_deg"]
                self._torso_px_hist.clear()
                return res

        w = self.last_frame_w or (self._last_frame_w or 1280)
        h = self.last_frame_h or (self._last_frame_h or 720)
        px = self._last_torso_px
        samples = [s for s in self._torso_px_hist if s >= 12]
        if len(samples) >= 10:
            px = float(np.median(samples))
        if px is None or px < 12 or w is None:
            return {"error": "no torso measured yet — stand facing the camera"}
        real_m = (self.segments_m.get("torso_len") or self.torso_len_m
                  or _anthro_priors(self.user_height_m)["torso_len"])
        fx = px * distance_m / real_m
        from mlbodytracking.solve.geometry import fov_from_focal
        fov = fov_from_focal(w, h, fx)
        if not 30.0 <= fov <= 160.0:
            return {"error": f"implausible fov {fov:.0f}° — check the distance"}
        # spread: fov implied by the p10/p90 torso samples — a wide spread
        # means the user moved/leaned during the window; treat as suspect
        spread = 0.0
        if len(samples) >= 10:
            lo = float(np.percentile(samples, 10))
            hi = float(np.percentile(samples, 90))
            f_lo = fov_from_focal(w, h, lo * distance_m / real_m)
            f_hi = fov_from_focal(w, h, hi * distance_m / real_m)
            spread = round(abs(f_lo - f_hi), 1)
        self.fov_deg = round(fov, 1)
        return {"fov_deg": self.fov_deg, "torso_px": round(px, 1),
                "distance_m": distance_m, "torso_m": round(real_m, 3),
                "samples": len(samples), "spread_deg": spread}

    def _ray_dir(self, u: float, v: float, frame_w: int, frame_h: int,
                 fx: float, fy: float) -> np.ndarray:
        """Camera ray through pixel (u,v), in world axes (handles roll + pitch)."""
        return pixel_to_ray_dir(u, v, frame_w, frame_h, fx, fy,
                                self.camera_pitch_deg, self.camera_roll_deg)

    def _unproject(self, u: float, v: float, depth_z: float,
                   frame_w: int, frame_h: int, fx: float, fy: float) -> np.ndarray:
        """World point at given z-depth (into scene) along the pixel ray.
        t is clamped: with a steep camera pitch the horizon-row rays run
        nearly parallel to the floor (d[2] ~ 0) and would explode the
        position to infinity — a degenerate frame, not real motion."""
        d = self._ray_dir(u, v, frame_w, frame_h, fx, fy)
        t = depth_z / d[2] if abs(d[2]) > 1e-6 else 0.0
        t = float(np.clip(t, -25.0, 25.0))
        return np.array([t * d[0],
                         self.camera_height_m + t * d[1],
                         t * d[2]])

    # ---- main entry -------------------------------------------------------

    def solve(self, k3: np.ndarray, k2: np.ndarray,
              frame_w: int, frame_h: int,
              world_pts: np.ndarray | None = None) -> list[TrackerPose]:
        """k3: (133,3) RTMW3D keypoints (crop px xy + root-relative meters z);
        k2: (133,2) original-image pixel coords. Returns 6 trackers."""
        fx = fy = focal_px(frame_w, frame_h, self.fov_deg)

        z_ref = (k3[L_HIP][2] + k3[R_HIP][2]) / 2.0
        # dz_gain compensates RTMW3D root-relative z underestimating real
        # depth offsets (measured 2-4x low on footage); clip AFTER the gain
        dz = k3[:, 2] - z_ref
        # knees..heels (indices 13-22): damp toward the hip plane + cap —
        # the raw values carry the systematic bias measured by
        # scripts/diagnose_leg_z.py; applied BEFORE the global gain
        dz[13:23] = np.clip(dz[13:23] * self.leg_dz_gain,
                            -self.leg_dz_max_m, self.leg_dz_max_m)
        dz *= self.dz_gain
        dz = np.clip(dz, -self.max_depth_delta_m,
                     self.max_depth_delta_m)          # + = closer to camera
        if not self.invert_z:
            dz = -dz                                  # depth = hip_depth - dz

        u_hip = (k2[L_HIP][0] + k2[R_HIP][0]) / 2.0
        v_hip = (k2[L_HIP][1] + k2[R_HIP][1]) / 2.0

        z_raw = None
        torso_px = None
        if self.depth_mode == "body_size":
            # distance from TORSO LENGTH (shoulder mid -> hip mid), NOT from
            # shoulder width: raising arms changes the apparent shoulder span
            # but never moves the shoulder/hip landmarks themselves
            # (user report: arm waves threw all trackers forward and back)
            sh_mid = (k2[L_SHOULDER] + k2[R_SHOULDER]) / 2.0
            hp_mid = (k2[L_HIP] + k2[R_HIP]) / 2.0
            torso_px = float(np.linalg.norm(sh_mid - hp_mid))
            self._last_torso_px = torso_px            # fov calibration anchor
            self._last_frame_w = frame_w
            self._last_frame_h = frame_h
            self._torso_px_hist.append(torso_px)
            if torso_px > 12:
                # multi-segment depth vote (see _depth_from_segments): the
                # torso alone is thrown by bow/lean/sit foreshortening
                z_raw = self._dv.vote(k2, torso_px, fx)
        elif self.depth_mode == "ground":
            d = self._ray_dir(u_hip, v_hip, frame_w, frame_h, fx, fy)
            if d[1] < -1e-4:
                z_raw = (self.hip_height_eff - self.camera_height_m) / d[1] \
                        * d[2]
        Z_hip = float(np.clip(
            self._dv.stabilize(z_raw, time.monotonic(),
                               fallback_m=self.hip_depth_m), 0.3, 8.0))

        hip_world = self._unproject(u_hip, v_hip, Z_hip,
                                    frame_w, frame_h, fx, fy)
        hip_world[1] += self.hip_y_offset

        # metric world positions for every keypoint
        pts = np.zeros((133, 3))
        for i in range(133):
            pts[i] = self._unproject(k2[i][0], k2[i][1],
                                     max(Z_hip - dz[i], 0.3),
                                     frame_w, frame_h, fx, fy)
        pts[:, 1] += self.hip_y_offset
        if world_pts is not None and np.size(world_pts) > 0:
            wp = np.asarray(world_pts, dtype=float).reshape(-1, 3)
            n_wp = min(len(wp), 133)
            valid_wp = np.linalg.norm(wp[:n_wp], axis=1) > 1e-4
            if np.any(valid_wp):
                w = wp[:n_wp][valid_wp].copy()
                w[:, 1] *= -1.0
                if (self.camera_roll_deg or 0.0) != 0.0 or (self.camera_pitch_deg or 0.0) != 0.0:
                    R_cam = camera_rotation_matrix(self.camera_pitch_deg or 0.0, self.camera_roll_deg or 0.0)
                    w = w @ R_cam.T
                w[:, 1] += (self.camera_height_m or 0.0) + self.hip_y_offset
                # Shift monocular fallback points to align with triangulated 3D space
                # so occluded/un-triangulated joints don't tear away from the pelvis.
                delta_wp = np.median(w - pts[:n_wp][valid_wp], axis=0)
                pts += delta_wp
                pts[:n_wp][valid_wp] = w
                from mlbodytracking.solve.mesh_solver import stabilize_world_limbs
                now_t = time.monotonic()
                dt = (now_t - self._prev_world_t) if self._prev_world is not None else None
                pts = stabilize_world_limbs(
                    pts,
                    self._prev_world,
                    dt,
                    user_height_m=float(self.user_height_m or 1.75),
                    bone_len_tol=float(getattr(self, "bone_len_tol", 0.45)),
                    limb_max_step_m=float(getattr(self, "limb_max_step_m", 0.28)),
                )
                self._prev_world = pts.copy()
                self._prev_world_t = now_t
                if L_HIP < n_wp and R_HIP < n_wp and valid_wp[L_HIP] and valid_wp[R_HIP]:
                    hip_world = (pts[L_HIP] + pts[R_HIP]) / 2.0
        shoulder_mid = (pts[L_SHOULDER] + pts[R_SHOULDER]) / 2.0
        self.last_metric = pts
        self.last_hip_mid = hip_world.copy()
        self.last_k2d = k2.copy() if k2 is not None else None
        self.last_frame_w = frame_w
        self.last_frame_h = frame_h

        from mlbodytracking.solve.rig import build_skeleton_from_world, TrackerMounter
        skeleton = build_skeleton_from_world(pts, knee_blend_m=float(getattr(self, "knee_blend_m", 0.10)))
        self.last_skeleton = skeleton

        # torso vector, median-filtered and pitch-clamped: RTMW3D shoulder z
        # is noisy per frame, which swung the chest forward and back like
        # Michael Jackson (user-reported)
        self._torso_hist.append(shoulder_mid - hip_world)
        torso = np.median(np.array(self._torso_hist), axis=0)

        yaw = math.radians(self.yaw_offset_deg)
        c, s = math.cos(yaw), math.sin(yaw)

        def _yaw_rot(v: np.ndarray) -> np.ndarray:
            return np.array([c * v[0] + s * v[2], v[1],
                             -s * v[0] + c * v[2]])

        def off(*idxs: int) -> np.ndarray:
            p = np.mean([pts[i] for i in idxs], axis=0)
            v = (p - hip_world) * self.scale_m
            n = np.linalg.norm(v)
            if n > self.max_offset_m:
                v = v / n * self.max_offset_m
            return _yaw_rot(v)

        out: list[TrackerPose] = []

        if self.rig_config is not None:
            raw_trackers = TrackerMounter.mount(skeleton, self.rig_config)
            for t in raw_trackers:
                if t.name == "hip":
                    p = hip_world.copy()
                else:
                    v = (t.position - hip_world) * self.scale_m
                    n = np.linalg.norm(v)
                    if n > self.max_offset_m:
                        v = v / n * self.max_offset_m
                    p = hip_world + _yaw_rot(v)
                q = R.from_quat(t.quat_xyzw)
                if self.yaw_offset_deg != 0.0:
                    q = R.from_euler("y", self.yaw_offset_deg, degrees=True) * q
                out.append(TrackerPose(t.name, p, q.as_quat()))
        else:
            # hips
            hips_rot = _rot_from_triad(pts[R_HIP] - pts[L_HIP], torso)
            out.append(TrackerPose("hip", hip_world.copy(),
                                   R.from_matrix(hips_rot).as_quat()))

            # chest: sternum — 65% of the way UP from hips to shoulders
            chest_pos = hip_world + _yaw_rot(torso * 0.65 * self.scale_m)
            n = np.linalg.norm(chest_pos - hip_world)
            if n > self.max_offset_m:
                chest_pos = hip_world + (chest_pos - hip_world) / n * self.max_offset_m
            chest_rot = _rot_from_triad(pts[R_SHOULDER] - pts[L_SHOULDER], torso)
            out.append(TrackerPose("chest", chest_pos,
                                   R.from_matrix(chest_rot).as_quat()))

            # feet: position = ankle, rotation derived from stable leg plane
            # (eliminates spinning caused by 5px heel-toe noise!)
            feet = ((R_ANKLE, R_KNEE, R_HIP, "r_foot"),
                    (L_ANKLE, L_KNEE, L_HIP, "l_foot"))
            if self.swap_feet:
                feet = tuple(reversed(feet))
            lateral = _unit(pts[R_HIP] - pts[L_HIP])    # body lateral (right)
            for ankle_i, knee_i, hip_i, name in feet:
                y_shin = _unit(pts[knee_i] - pts[ankle_i])  # shin vector (up)
                leg_vec = _unit(pts[hip_i] - pts[ankle_i])
                z_lat = np.cross(leg_vec, y_shin)
                bend_mag = float(np.linalg.norm(z_lat))
                if bend_mag > 1e-4:
                    z_lat = z_lat / bend_mag
                    # A human knee cannot hyperextend 180 deg backward; keep same hemisphere as hips
                    if float(np.dot(z_lat, lateral)) < 0.0:
                        z_lat = -z_lat
                else:
                    z_lat = lateral
                # Smoothly blend toward hip lateral axis when the leg is nearly straight
                # so 1-2 cm knee depth noise cannot spin the foot.
                if bend_mag < 0.15:
                    w_bend = bend_mag / 0.15
                    z_lat = _unit(w_bend * z_lat + (1.0 - w_bend) * lateral)
                z_lat = _unit(z_lat - (z_lat @ y_shin) * y_shin)
                x_fwd = _unit(np.cross(y_shin, z_lat))      # forward along knee bend plane
                foot_rot = np.vstack((x_fwd, y_shin, z_lat)).T
                out.append(TrackerPose(name, hip_world + off(ankle_i),
                                       R.from_matrix(foot_rot).as_quat()))

            # knees: position = knee joint, rotation from the leg plane
            knees = ((R_HIP, R_KNEE, R_ANKLE, "r_knee"),
                     (L_HIP, L_KNEE, L_ANKLE, "l_knee"))
            lateral = _unit(pts[R_HIP] - pts[L_HIP])    # body lateral (right)
            for hip_i, knee_i, ankle_i, name in knees:
                y = _unit(pts[knee_i] - pts[ankle_i])
                w = _unit(pts[hip_i] - pts[ankle_i])
                z = np.cross(w, y)
                if np.linalg.norm(z) < 1e-4:
                    # straight leg: the knee plane degenerates — fall back to
                    # the hip line so the triad stays in the same family as the
                    # bent path (a 90 deg flip here swung the knee sideways
                    # every time the leg straightened)
                    z = lateral
                z = _unit(z - (z @ y) * y)
                x = _unit(np.cross(y, z))
                knee_rot = np.vstack((x, y, z)).T
                out.append(TrackerPose(name, hip_world + off(knee_i),
                                       R.from_matrix(knee_rot).as_quat()))

            # ankles (lower leg): SlimeVR's x8 "Enhanced Core Set" slot — same
            # joint as the foot tracker, orientation follows the shin. VRChat has
            # no ankle role; these ride only to SlimeVR/SteamVR (OSC drops them).
            # Degenerate geometry (missing/overlapping landmarks) must never
            # crash the pipeline: fall back to identity.
            ankles = ((R_KNEE, R_ANKLE, "r_ankle"),
                      (L_KNEE, L_ANKLE, "l_ankle"))
            for knee_i, ankle_i, name in ankles:
                ankle_rot = np.eye(3)
                try:
                    y = _unit(pts[knee_i] - pts[ankle_i])
                    z = _unit(lateral - (lateral @ y) * y)
                    x = _unit(np.cross(y, z))    # posterior: same triad family
                    cand = np.vstack((x, y, z)).T  # as the foot/knee emitters
                    if np.isfinite(cand).all() \
                            and np.linalg.det(cand) > 0.9:
                        ankle_rot = cand
                except Exception:
                    pass
                out.append(TrackerPose(name, hip_world + off(ankle_i),
                                       R.from_matrix(ankle_rot).as_quat()))

        if self.flip_x:
            # mirror positions and rotations across the YZ plane. Rotations
            # must be conjugated by the reflection matrix (M·R·M stays a
            # proper rotation); negating quaternion components directly is
            # the classic left/right-swap bug.
            M = np.diag([-1.0, 1.0, 1.0])
            for t in out:
                t.position = M @ t.position
                Rm = R.from_quat(t.quat_xyzw).as_matrix()
                t.quat_xyzw = R.from_matrix(M @ Rm @ M).as_quat()

        if self.anchor_relative:
            for t in out:
                t.position[0] -= self.anchor_x_m
                t.position[2] -= self.hip_depth_m

        if self.ground_constraint:
            self._ground.apply(out, time.monotonic())

        if self.floor_clamp:
            for t in out:
                if t.position[1] < self.floor_min_y_m:
                    t.position[1] = self.floor_min_y_m

        return out
