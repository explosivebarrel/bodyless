"""Kinematic solver strategy — mocap-style solving from 2D + anthropometry.

Philosophy: monocular NN depth (root-relative z) is unreliable — especially
for the lower body (docs/ROADMAP accuracy section; Nature 2025: depth error
is field-wide). This solver treats the network's z as a WEAK prior only and
reconstructs 3D from what is actually reliable:

1. hip depth from multi-segment anthropometric voting (DepthVote — same as
   keypoint_dz, pure 2D + known segment lengths);
2. every joint's world point is projected onto the sphere of its expected
   bone length around its parent (bone-length constraint): the 2D pixel ray
   fixes the direction, the anthropometric length fixes the magnitude;
3. knees/elbows via two-bone IK in a plane chosen by a FLIP-HYSTERESIS rule
   (keep the previous frame's bend side; switch only when the model's z prior
   confidently says the joint moved to the other side — kin_z_prior weight,
   0 disables the prior entirely).

Result: joints stay anatomically consistent and cannot drift along the view
ray — the failure mode that produced "legs far off the body axis".
"""

import logging
import math
import time

import numpy as np
from scipy.spatial.transform import Rotation as R

from mlbodytracking.solve.anthro import priors as _anthro_priors
from mlbodytracking.solve.contracts import Observation, SolverStrategy
from mlbodytracking.solve.depth_vote import DepthVote
from mlbodytracking.solve.skeleton import (
    L_ANKLE, L_HIP, L_KNEE, L_SHOULDER, R_ANKLE, R_HIP, R_KNEE, R_SHOULDER,
    TrackerPose, _rot_from_triad)

log = logging.getLogger(__name__)

# COCO-WholeBody indices for the joints this solver reconstructs
_LIMBS = {
    "r_knee": (R_HIP, R_KNEE, R_ANKLE, "thigh", "shin"),
    "l_knee": (L_HIP, L_KNEE, L_ANKLE, "thigh", "shin"),
}


def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([0.0, 1.0, 0.0])


class KinematicSolver(SolverStrategy):
    # place() yaw-rotates every emitted position (hip included)
    yaw_rotates_position = True
    yaw_rotates_quats = True
    strategy = "kinematic"

    def __init__(self, segments_m: dict, user_height_m: float = 1.75,
                 fallback_depth_m: float = 2.5, slew_mps: float = 1.2,
                 kin_z_prior: float = 0.2, kin_flip_deg: float = 25.0,
                 fov_deg: float = 113.0, rig_config=None):
        self.segments_m = dict(segments_m)
        self.user_height_m = user_height_m
        self.fallback_depth_m = fallback_depth_m
        self.hip_depth_m = fallback_depth_m
        self.slew_mps = slew_mps
        # status-payload compatible fields (the web UI reads the same solve
        # block for every strategy)
        self.fov_deg = fov_deg
        self.depth_mode = "body_size"
        self.camera_height_m = 1.2
        self.camera_pitch_deg = 0.0
        self.camera_roll_deg = 0.0
        self.hip_height_m = None
        self.hip_y_offset = 0.0
        self.dz_gain = 1.0
        self.leg_dz_gain = 1.0
        self.leg_dz_max_m = 0.4
        self.kin_z_prior = kin_z_prior          # 0..1 weight of the NN z prior
        self.kin_flip_deg = kin_flip_deg        # prior angle needed to flip
        self._dv = DepthVote(segments_m, user_height_m,
                             fallback_depth_m=fallback_depth_m,
                             slew_mps=slew_mps)
        self._bend: dict[str, float] = {}       # joint -> last bend sign (+1/-1)
        self.last_metric: np.ndarray | None = None
        self.last_skeleton = None
        self._rig = None
        if rig_config is not None:
            self.apply_rig_config(rig_config)
        self.scale_m = 1.0
        self.yaw_offset_deg = 0.0

    def apply_rig_config(self, rig_cfg) -> None:
        if rig_cfg is None:
            self._rig = None
            return
        from mlbodytracking.solve.rig import RigModel
        self._rig = RigModel(rig_cfg)

    @property
    def hip_height_eff(self) -> float:
        if self.hip_height_m is not None:
            return self.hip_height_m
        leg = self.segments_m.get("leg") or 0.485 * self.user_height_m
        return leg + 0.039 * self.user_height_m

    @classmethod
    def from_config(cls, cfg_solve, anthro, rig_config=None):
        return cls(segments_m=dict(anthro.segments_m),
                   user_height_m=cfg_solve.user_height_m,
                   fallback_depth_m=cfg_solve.hip_depth_m,
                   slew_mps=cfg_solve.depth_slew_mps,
                   kin_z_prior=cfg_solve.kin_z_prior,
                   kin_flip_deg=cfg_solve.kin_flip_deg,
                   fov_deg=getattr(cfg_solve, "fov_deg", 113.0),
                   rig_config=rig_config)

    def reset(self) -> None:
        self._dv.reset()
        self._bend.clear()
        self.last_metric = None
        self.last_skeleton = None

    def apply_config(self, cfg) -> None:
        self.user_height_m = cfg.user_height_m
        self.fallback_depth_m = cfg.hip_depth_m
        self.slew_mps = cfg.depth_slew_mps
        self.fov_deg = getattr(cfg, "fov_deg", self.fov_deg)
        self.kin_z_prior = getattr(cfg, "kin_z_prior", self.kin_z_prior)
        self.kin_flip_deg = getattr(cfg, "kin_flip_deg", self.kin_flip_deg)
        self.scale_m = cfg.scale_m
        self.yaw_offset_deg = cfg.yaw_offset_deg
        self._dv.user_height_m = cfg.user_height_m
        self._dv.fallback_depth_m = cfg.hip_depth_m
        self._dv.slew_mps = cfg.depth_slew_mps
        self._dv.invalidate()

    # -- geometry helpers -----------------------------------------------------

    @staticmethod
    def _ray_dir(u, v, w, h, fov_deg):
        """Camera ray through pixel (u,v) in world axes (level camera)."""
        from mlbodytracking.solve.geometry import focal_px
        fx = fy = focal_px(w, h, fov_deg)
        return np.array([(u - w / 2.0) / fx, -(v - h / 2.0) / fy, 1.0])

    def _point_on_ray(self, hip_world: np.ndarray, u: float, v: float,
                      frame_w: int, frame_h: int, fov_deg: float,
                      length_m: float, z_hint: float | None,
                      z_weight: float) -> np.ndarray:
        """World point at bone `length_m` from hip_world, in the pixel-ray
        direction. The NN z hint shifts the point along the ray (weak prior):
        ray*t is the only direction; t solved from the z offset, then the
        result is projected back onto the bone-length sphere."""
        d = self._ray_dir(u, v, frame_w, frame_h, fov_deg)
        dn = _norm(d)
        p = hip_world + dn * length_m
        if z_hint is not None and z_weight > 0 and abs(d[2]) > 1e-6:
            # the hint shifts along the ray; the sphere projection keeps only
            # its directional part (weak prior: direction, not magnitude)
            p = p + d * (-(z_hint * z_weight) / d[2])
            p = hip_world + _norm(p - hip_world) * length_m
        return p

    @staticmethod
    def _two_bone(parent: np.ndarray, child: np.ndarray, l1: float, l2: float,
                  pole: np.ndarray) -> np.ndarray:
        """Standard two-bone IK: returns the middle joint (knee/elbow)."""
        axis = child - parent
        dist = float(np.linalg.norm(axis))
        if dist < 1e-6:
            return parent + np.array([0.0, -l1, 0.0])
        axis = axis / dist
        dist = min(max(dist, abs(l1 - l2) + 1e-3), l1 + l2 - 1e-3)
        a = (l1 * l1 - l2 * l2 + dist * dist) / (2.0 * dist)
        h = math.sqrt(max(l1 * l1 - a * a, 0.0))
        p = pole - axis * float(np.dot(pole, axis))
        pn = float(np.linalg.norm(p))
        if pn < 1e-6:
            p = np.array([0.0, 0.0, 1.0])
            p = p - axis * float(np.dot(p, axis))
            pn = float(np.linalg.norm(p))
        return parent + axis * a + (p / pn) * h

    def _bend_pole(self, name: str, cam_fwd: np.ndarray,
                   z_bend_hint: float | None) -> np.ndarray:
        """Pole direction for knee IK: keep the last bend side (hysteresis);
        switch only when the NN z prior confidently says the joint crossed
        over (|dz| > tan(kin_flip_deg) scaled by kin_z_prior)."""
        last = self._bend.get(name, 1.0)   # default: knee forward (human)
        if z_bend_hint is not None and self.kin_z_prior > 0:
            thresh = math.tan(math.radians(self.kin_flip_deg)) \
                * max(self.kin_z_prior, 1e-3)
            if abs(z_bend_hint) > thresh:
                last = math.copysign(1.0, z_bend_hint)
        self._bend[name] = last
        return cam_fwd * last

    # -- main entry -----------------------------------------------------------

    def solve_obs(self, obs: Observation) -> list:
        k2 = obs.k2d
        if k2 is None or obs.keypoints is None:
            return []
        k3 = obs.keypoints
        w, h = obs.frame_w, obs.frame_h
        fov = self.fov_deg
        pri = _anthro_priors(self.user_height_m)
        seg = self.segments_m
        leg = float(seg.get("leg") or pri["leg"])
        thigh = float(seg.get("thigh") or pri["thigh"])
        shin = float(seg.get("shin") or pri["shin"])
        torso = float(seg.get("torso_len")
                      or self._torso_len() or pri["torso_len"])

        # hip depth: pure 2D + anthropometry (no NN z), same as keypoint_dz
        sh_mid2d = (k2[L_SHOULDER] + k2[R_SHOULDER]) / 2.0
        hp_mid2d = (k2[L_HIP] + k2[R_HIP]) / 2.0
        torso_px = float(np.linalg.norm(sh_mid2d - hp_mid2d))
        z_raw = self._dv.vote(k2, torso_px,
                              self._fx(w, h, fov)) if torso_px > 12 else None
        Z_hip = self._dv.stabilize(z_raw, time.monotonic(),
                                   fallback_m=self.fallback_depth_m)
        u_hip, v_hip = float(hp_mid2d[0]), float(hp_mid2d[1])
        d_hip = self._ray_dir(u_hip, v_hip, w, h, fov)
        t = Z_hip / d_hip[2] if abs(d_hip[2]) > 1e-6 else 0.0
        hip_world = np.array([t * d_hip[0], t * d_hip[1], t * d_hip[2]])

        z_ref = (k3[L_HIP][2] + k3[R_HIP][2]) / 2.0
        cam_fwd = np.array([0.0, 0.0, 1.0])

        pts = {}
        # torso: shoulders at torso_len from hip, along the shoulder-mid ray
        sh_dir = self._ray_dir(float(sh_mid2d[0]), float(sh_mid2d[1]), w, h,
                               fov)
        dz_t = ((k3[L_SHOULDER][2] + k3[R_SHOULDER][2]) / 2.0 - z_ref) \
            * self.kin_z_prior
        t_s = -(dz_t) / sh_dir[2] if abs(sh_dir[2]) > 1e-6 else 0.0
        shoulders = hip_world + sh_dir * t_s
        shoulders = hip_world + _norm(shoulders - hip_world) * torso
        # shoulder line orientation from the 2D shoulder width direction:
        # the line itself IS the lateral axis toward the person's right.
        # cross(sh_line3, up) here produced FORWARD — hips/shoulders were
        # placed fore-aft, hip/chest trackers got a -90 deg yaw and the
        # whole skeleton collapsed into the camera plane (IK-strategy bug)
        sh_line = (k2[R_SHOULDER] - k2[L_SHOULDER]).astype(float)
        sh_line3 = np.array([sh_line[0], -sh_line[1], 0.0])
        sw = float(seg.get("shoulder_w") or pri["shoulder_w"])
        n = float(np.linalg.norm(sh_line3))
        if n > 1e-6:
            hl = sh_line3 / n
            self._hl = hl
        else:
            hl = getattr(self, "_hl", np.array([1.0, 0.0, 0.0]))
        pts[R_SHOULDER] = shoulders + hl * (sw / 2)
        pts[L_SHOULDER] = shoulders - hl * (sw / 2)
        pts[R_HIP] = hip_world + hl * (float(seg.get("hip_w") or pri["hip_w"]) / 2)
        pts[L_HIP] = hip_world - hl * (float(seg.get("hip_w") or pri["hip_w"]) / 2)

        # legs: ankle on the bone-length sphere (weak z hint along the ray),
        # knee from two-bone IK with bend hysteresis
        z_leg_weight = self.kin_z_prior
        for name, (hip_i, knee_i, ank_i, bone1, bone2) in _LIMBS.items():
            hip_pt = pts[hip_i]
            dz_a = k3[ank_i][2] - z_ref
            ankle = self._point_on_ray(hip_pt, float(k2[ank_i][0]),
                                       float(k2[ank_i][1]), w, h, fov,
                                       leg, dz_a, z_leg_weight)
            dz_k = k3[knee_i][2] - z_ref
            pole = self._bend_pole(name, cam_fwd,
                                   dz_k if z_leg_weight > 0 else None)
            knee = self._two_bone(hip_pt, ankle,
                                  float(seg.get(bone1) or pri[bone1]),
                                  float(seg.get(bone2) or pri[bone2]), pole)
            pts[ank_i] = ankle
            pts[knee_i] = knee

        # metric skeleton for calib/SteamVR consumers
        metric = np.zeros((133, 3))
        for i, p in pts.items():
            metric[i] = p
        self.last_metric = metric
        from mlbodytracking.solve.rig import build_skeleton_from_world
        self.last_skeleton = build_skeleton_from_world(metric)

        y_rot = math.radians(self.yaw_offset_deg)
        c, s = math.cos(y_rot), math.sin(y_rot)

        def place(name, pos, quat, absolute=False):
            # all trackers are ABSOLUTE world positions (keypoint_dz emits
            # hip_world + offset); scale_m scales the offset from the hip
            if not absolute and self.scale_m != 1.0:
                pos = hip_world + (pos - hip_world) * self.scale_m
            pos = np.array([c * pos[0] + s * pos[2], pos[1],
                            -s * pos[0] + c * pos[2]])
            q = R.from_quat(quat) if len(quat) == 4 else R.from_matrix(np.asarray(quat))
            q = R.from_euler("y", self.yaw_offset_deg) * q
            return TrackerPose(name, pos, q.as_quat())

        if self._rig is not None and self.last_skeleton is not None:
            rig_trackers = self._rig.compute_trackers(self.last_skeleton)
            return [place(t.name, t.position, t.quat_xyzw, absolute=(t.name == "hip"))
                    for t in rig_trackers]

        out = []
        torso_vec = _norm(shoulders - hip_world)
        hip_line = pts[R_HIP] - pts[L_HIP]
        out.append(place("hip", hip_world,
                         _rot_from_triad(_norm(hip_line), torso_vec),
                         absolute=True))
        chest_pos = hip_world + torso_vec * 0.65 * torso
        out.append(place("chest", chest_pos,
                         _rot_from_triad(_norm(pts[R_SHOULDER]
                                               - pts[L_SHOULDER]),
                                         torso_vec)))
        for side, ankle_i, knee_i, hip_i in (
                ("r", R_ANKLE, R_KNEE, R_HIP),
                ("l", L_ANKLE, L_KNEE, L_HIP)):
            ankle_pt = pts[ankle_i]
            knee_pt = pts[knee_i]
            y_shin = _norm(knee_pt - ankle_pt)
            leg_vec = pts[hip_i] - ankle_pt
            z_lat = np.cross(_norm(leg_vec), y_shin)
            if float(np.linalg.norm(z_lat)) < 1e-6:
                z_lat = hl
            x_fwd = np.cross(y_shin, _norm(z_lat))
            rot = _rot_from_triad(_norm(x_fwd), y_shin)
            # r_foot = the ankle joint under the OSC/SlimeVR/ground-constraint
            # names (keypoint_dz emits the same pair; ankles ride only to
            # SlimeVR/SteamVR, feet get the ground constraint)
            out.append(place(f"{side}_foot", ankle_pt, rot))
            out.append(place(f"{side}_ankle", ankle_pt, rot))
            out.append(place(f"{side}_knee", knee_pt, rot))
        return out

    def _torso_len(self) -> float | None:
        return self.segments_m.get("torso_len")

    def _fx(self, frame_w: int, frame_h: int, fov_deg: float) -> float:
        from mlbodytracking.solve.geometry import focal_px
        return focal_px(frame_w, frame_h, fov_deg)
