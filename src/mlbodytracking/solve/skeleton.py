"""Map COCO-WholeBody 133 keypoints -> 6 VRChat trackers (metric, anchored).

RTMW3D output has mixed units (docs/03, rtmlib rtmpose3d.postprocess):
- x, y in model-crop pixel units, rescaled to original-image pixels (`kpt2d`)
- z in root-relative meters (±z_range normalization)

We rebuild a metric skeleton by pinhole-unprojecting the image-space 2D
keypoints with per-keypoint depth:

    Z_kp = hip_depth_m + (z_kp - z_hip)

i.e. assuming the hips sit at a configurable distance from the camera. The
resulting frame is x-right / y-up / z-into-scene — exactly Unity's left-handed
convention (docs/05), so positions pass to OSC unchanged. Rotations are built
as proper (det=+1) joint triads following the prototype's get_rot_mediapipe
math, then emitted as VRChat Euler degrees (Z→X→Y applied order).
"""

import logging
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation as R

log = logging.getLogger(__name__)

# COCO-WholeBody 133 (mmpose order): body 0-16, right foot 17-19,
# left foot 20-22 (big toe, small toe, heel), face 23-90, hands 91-132.
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16
R_BIGTOE, R_SMALLTOE, R_HEEL = 17, 18, 19
L_BIGTOE, L_SMALLTOE, L_HEEL = 20, 21, 22


@dataclass
class TrackerPose:
    name: str
    position: np.ndarray  # (3,) meters, Unity-LH space
    quat_xyzw: np.ndarray  # (4,) scipy quaternion, x y z w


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
    def __init__(self, fov_deg: float = 113.0, hip_depth_m: float = 2.5,
                 hip_height_m: float = 1.0, yaw_offset_deg: float = 0.0,
                 swap_feet: bool = False, max_offset_m: float = 1.5,
                 max_depth_delta_m: float = 1.0, scale_m: float = 1.0,
                 user_height_m: float = 1.75):
        self.fov_deg = fov_deg
        self.hip_depth_m = hip_depth_m
        self.hip_anchor = np.array([0.0, hip_height_m, 0.0])
        self.yaw_offset_deg = yaw_offset_deg
        self.swap_feet = swap_feet
        # safety clamps: the model extrapolates 2D keypoints outside the frame
        # when the person is partially visible, and z outliers blow up the
        # unprojection — without clamps trackers end up tens of meters away
        self.max_offset_m = max_offset_m
        self.max_depth_delta_m = max_depth_delta_m
        # calibration tunables (web UI / snapshot calibration)
        self.scale_m = scale_m              # multiplier on all offsets
        self.user_height_m = user_height_m
        self.last_metric: np.ndarray | None = None   # (133,3) metric points
        self.last_hip_mid: np.ndarray | None = None

    def solve(self, k3: np.ndarray, k2: np.ndarray,
              frame_w: int, frame_h: int) -> list[TrackerPose]:
        """k3: (133,3) RTMW3D keypoints (crop px xy + meters z);
        k2: (133,2) original-image pixel coords. Returns 6 trackers."""
        fx = fy = (frame_w / 2.0) / np.tan(np.radians(self.fov_deg / 2.0))
        cx, cy = frame_w / 2.0, frame_h / 2.0

        z_ref = (k3[L_HIP][2] + k3[R_HIP][2]) / 2.0
        delta_z = np.clip(k3[:, 2] - z_ref, -self.max_depth_delta_m,
                          self.max_depth_delta_m)
        depth = self.hip_depth_m + delta_z                     # (133,) meters
        x_m = (k2[:, 0] - cx) / fx * depth
        y_m = -(k2[:, 1] - cy) / fy * depth                    # image y down -> up
        pts = np.stack([x_m, y_m, depth], axis=1)              # (133,3) metric

        hip_mid = (pts[L_HIP] + pts[R_HIP]) / 2.0
        shoulder_mid = (pts[L_SHOULDER] + pts[R_SHOULDER]) / 2.0
        self.last_metric = pts
        self.last_hip_mid = hip_mid.copy()

        if self.yaw_offset_deg:
            yaw = np.radians(self.yaw_offset_deg)
            c, s = np.cos(yaw), np.sin(yaw)
            # rotate offsets around Y: Unity yaw, left-handed
            pts = hip_mid + np.stack(
                [c * (pts[:, 0] - hip_mid[0]) + s * (pts[:, 2] - hip_mid[2]),
                 pts[:, 1] - hip_mid[1],
                 -s * (pts[:, 0] - hip_mid[0]) + c * (pts[:, 2] - hip_mid[2])],
                axis=1)

        def off(i: int, j: int = None, j2: int = None) -> np.ndarray:
            p = (pts[i] + pts[j]) / 2.0 if j is not None else pts[i]
            if j2 is not None:
                p = (p + pts[j2]) / 2.0
            v = (p - hip_mid) * self.scale_m
            n = np.linalg.norm(v)
            if n > self.max_offset_m:  # clamp runaway extrapolation
                v = v / n * self.max_offset_m
            return v

        r_foot_i, l_foot_i = (R_ANKLE, L_ANKLE) if not self.swap_feet \
            else (L_ANKLE, R_ANKLE)
        r_toe_i, l_toe_i = ((R_BIGTOE, R_SMALLTOE), (L_BIGTOE, L_SMALLTOE)) \
            if not self.swap_feet else ((L_BIGTOE, L_SMALLTOE), (R_BIGTOE, R_SMALLTOE))
        r_heel_i, l_heel_i = (R_HEEL, L_HEEL) if not self.swap_feet \
            else (L_HEEL, R_HEEL)

        out: list[TrackerPose] = []

        # hips
        hips_rot = _rot_from_triad(pts[R_HIP] - pts[L_HIP],
                                   shoulder_mid - hip_mid)
        out.append(TrackerPose("hip", self.hip_anchor.copy(),
                               R.from_matrix(hips_rot).as_quat()))

        # chest: sternum = 25% of the way from shoulders down to hips
        sternum_off = 0.75 * off(L_SHOULDER, R_SHOULDER)
        chest_rot = _rot_from_triad(pts[R_SHOULDER] - pts[L_SHOULDER],
                                    hip_mid - shoulder_mid)
        out.append(TrackerPose("chest", self.hip_anchor + sternum_off,
                               R.from_matrix(chest_rot).as_quat()))

        # feet: position = ankle, rotation from heel -> toe, ankle up
        for side, ankle_i, toe_ij, heel_i in (
                ("r_foot", r_foot_i, r_toe_i, r_heel_i),
                ("l_foot", l_foot_i, l_toe_i, l_heel_i)):
            toe = (pts[toe_ij[0]] + pts[toe_ij[1]]) / 2.0
            foot_rot = _rot_from_triad(toe - pts[heel_i],
                                       pts[ankle_i] - pts[heel_i])
            out.append(TrackerPose(side, self.hip_anchor + off(ankle_i),
                                   R.from_matrix(foot_rot).as_quat()))

        # knees: position = knee joint, rotation from the leg plane
        # (prototype get_rot math: y = knee-ankle, z = cross(hip-ankle, y),
        #  x = cross(y, z); degenerates when the leg is perfectly straight)
        for side, hip_i, knee_i, ankle_i in (
                ("r_knee", R_HIP, R_KNEE, R_ANKLE),
                ("l_knee", L_HIP, L_KNEE, L_ANKLE)):
            y = _unit(pts[knee_i] - pts[ankle_i])
            w = _unit(pts[hip_i] - pts[ankle_i])
            z = np.cross(w, y)
            if np.linalg.norm(z) < 1e-6:
                knee_rot = np.eye(3)
            else:
                x = _unit(np.cross(y, _unit(z)))
                knee_rot = np.vstack((x, y, _unit(z))).T
            out.append(TrackerPose(side, self.hip_anchor + off(knee_i),
                                   R.from_matrix(knee_rot).as_quat()))

        return out
