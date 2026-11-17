r"""SteamVR driver output via named pipe (\\.\pipe\ApriltagPipeIn).

Provides rock-solid, drift-free tracking by anchoring the skeleton to the VR
headset (HMD) position and rotation received directly from SteamVR every frame.
Zero OSC needed; VRChat natively recognizes the virtual trackers.
"""

import logging
import os
import sys
import time
from typing import Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation as R

log = logging.getLogger(__name__)

PIPE_NAME = r"\\.\pipe\ApriltagPipeIn"


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else np.array([0.0, 1.0, 0.0])


class SteamVRDriver:
    """Interface to the apriltagtrackers SteamVR driver via named pipe."""

    def __init__(self, pipe_name: str = PIPE_NAME, latency: float = 0.04,
                 scale: float = 1.0, yaw_deg: float = 0.0):
        self.pipe_name = pipe_name
        self.latency = latency
        self.connected = False
        self.last_hmd_pos: Optional[np.ndarray] = None
        self.last_hmd_rot: Optional[R] = None
        self.scale: float = scale
        self.yaw_deg: float = yaw_deg
        self.calibrated: bool = False
        self._last_connect_try: float = 0.0
        self._connect_retry_interval: float = 3.0
        self.num_trackers: int = 0

    def send_cmd(self, text: str) -> list[str]:
        """Send command over named pipe and read space-separated response."""
        if not sys.platform.startswith("win32"):
            return ["error", "not_windows"]
        try:
            with open(self.pipe_name, "rb+", buffering=0) as pipe:
                data = text.encode("utf-8") + b"\0"
                pipe.write(data)
                resp = pipe.read(1024)
                string = resp.decode("utf-8").strip("\x00").strip()
                return string.split()
        except FileNotFoundError:
            return ["error", "steamvr_offline"]
        except Exception as e:
            return ["error", str(e)]

    def reconnect(self) -> None:
        """Drop the connection state: ensure_connected() re-initializes on
        the next update (wired to a UI button)."""
        self.connected = False
        self._last_connect_try = 0.0

    def is_available(self) -> bool:
        """Check if the SteamVR driver named pipe is currently listening."""
        if not sys.platform.startswith("win32"):
            return False
        res = self.send_cmd("numtrackers")
        return "error" not in res

    def ensure_connected(self) -> bool:
        """Connect and initialize trackers if not already connected."""
        if self.connected:
            return True
        now = time.time()
        if now - self._last_connect_try < self._connect_retry_interval:
            return False
        self._last_connect_try = now

        res = self.send_cmd("numtrackers")
        if "error" in res or len(res) < 3:
            return False

        try:
            existing = int(res[2])
        except (ValueError, IndexError):
            existing = 0

        roles = ["TrackerRole_Waist", "TrackerRole_RightFoot", "TrackerRole_LeftFoot"]
        target_count = len(roles)

        for i in range(existing, target_count):
            resp = self.send_cmd(f"addtracker MPTracker{i} {roles[i]}")
            if "error" in resp:
                log.warning("failed to add tracker %s: %s", i, resp)

        self.send_cmd("settings 50 0.5 0.7")
        self.connected = True
        self.num_trackers = target_count
        log.info("Connected to SteamVR driver (%s trackers ready)", target_count)
        return True

    def get_hmd_pose(self) -> Optional[Tuple[np.ndarray, R]]:
        """Query real-time 6DoF HMD position and rotation from SteamVR."""
        res = self.send_cmd("getdevicepose 0")
        log.debug("SteamVR driver response for getdevicepose 0: %s", res)
        if not res or "error" in res or len(res) < 10:
            return None
        # ...

        try:
            pos = np.array([float(res[3]), float(res[4]), float(res[5])])
            # SteamVR tokens 6..9: qw, qx, qy, qz -> scipy expects [qx, qy, qz, qw]
            quat_xyzw = [float(res[7]), float(res[8]), float(res[9]), float(res[6])]
            rot = R.from_quat(quat_xyzw)
            self.last_hmd_pos = pos
            self.last_hmd_rot = rot
            return pos, rot
        except Exception as e:
            log.debug("error parsing HMD pose: %s", e)
            return None

    def update_trackers(self, pts_camera: np.ndarray, hmd_to_neck: list = None) -> bool:
        """Drive the 3 virtual trackers (Waist, RightFoot, LeftFoot) anchored to HMD.

        pts_camera: (133, 3) metric keypoints from RTMW3D.
        """
        if not self.ensure_connected():
            return False

        hmd_pose = self.get_hmd_pose()
        if hmd_pose is None:
            return False

        headset_pos, headset_rot = hmd_pose
        if hmd_to_neck is None:
            hmd_to_neck = [0.0, -0.10, -0.08]

        neck_offset = headset_rot.apply(np.array(hmd_to_neck))
        neck_hmd_world = headset_pos + neck_offset

        # Landmarks indices:
        # Neck is midpoint between shoulders (5, 6)
        neck_cam = (pts_camera[5] + pts_camera[6]) / 2.0
        # Hip center is midpoint between hips (11, 12)
        hip_cam = (pts_camera[11] + pts_camera[12]) / 2.0
        # Right / Left leg
        r_knee = pts_camera[14]
        r_ankle = pts_camera[16]
        l_knee = pts_camera[13]
        l_ankle = pts_camera[15]

        # Apply scale and yaw rotation to camera skeleton
        # In camera frame: x right, y up, z into scene.
        # In SteamVR frame: x right, y up, -z forward.
        pts_rel = (pts_camera - neck_cam) * self.scale
        # Convert z to SteamVR convention (-z forward)
        pts_rel[:, 2] = -pts_rel[:, 2]

        yaw_rot = R.from_euler("y", self.yaw_deg, degrees=True)
        pts_rot = yaw_rot.apply(pts_rel)

        # Joint positions anchored directly to the HMD neck in SteamVR space
        waist_pos = neck_hmd_world + (pts_rot[11] + pts_rot[12]) / 2.0
        r_foot_pos = neck_hmd_world + pts_rot[16]
        l_foot_pos = neck_hmd_world + pts_rot[15]

        # Stable rotations from body and leg planes (NO 5-pixel heel-toe noise!)
        hip_rot_quat, hip_fwd = self._compute_hip_rotation(pts_rot[11], pts_rot[12], pts_rot[5], pts_rot[6])
        r_foot_quat = self._compute_leg_rotation(pts_rot[12], pts_rot[14], pts_rot[16], hip_forward=hip_fwd)
        l_foot_quat = self._compute_leg_rotation(pts_rot[11], pts_rot[13], pts_rot[15], hip_forward=hip_fwd)

        # Send to SteamVR driver: updatepose <id> <x> <y> <z> <qw> <qx> <qy> <qz> <latency> 0.8
        # MPTracker0: Waist
        self._send_pose(0, waist_pos, hip_rot_quat)
        # MPTracker1: Right Foot
        self._send_pose(1, r_foot_pos, r_foot_quat)
        # MPTracker2: Left Foot
        self._send_pose(2, l_foot_pos, l_foot_quat)

        return True

    def _send_pose(self, tracker_id: int, pos: np.ndarray, quat_xyzw: np.ndarray):
        # Driver takes qw first: quat_xyzw is [qx, qy, qz, qw]
        qx, qy, qz, qw = quat_xyzw
        cmd = f"updatepose {tracker_id} {pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f} {qw:.5f} {qx:.5f} {qy:.5f} {qz:.5f} {self.latency:.3f} 0.8"
        self.send_cmd(cmd)

    def calibrate(self, pts_camera: np.ndarray, config: Optional[object] = None) -> dict:
        """Calibrate scale and yaw alignment against live SteamVR HMD."""
        hmd_pose = self.get_hmd_pose()
        if hmd_pose is None:
            return {"error": "SteamVR HMD pose not available — is SteamVR running and headset awake?"}

        headset_pos, headset_rot = hmd_pose
        if headset_pos is None:
             log.warning("SteamVR pose returned None (headset likely not tracking)")
             return {"error": "SteamVR pose empty - check if VR is active"}
        hmd_y = float(headset_pos[1])

        if abs(hmd_y) < 0.1:
            log.warning("SteamVR HMD height is suspiciously low: %f", hmd_y)
            return {"error": f"HMD height too low ({hmd_y:.2f}m) - check tracking"}

        # Skeleton height in camera space (from ankles to head)
        ankle_y = (pts_camera[15][1] + pts_camera[16][1]) / 2.0
        nose_y = pts_camera[0][1]
        skel_height = abs(nose_y - ankle_y) + 0.10  # include top of head

        if skel_height > 0.4:
            self.scale = float(np.clip(hmd_y / skel_height, 0.5, 2.0))

        # Yaw alignment: align camera lateral axis to HMD forward/lateral
        feet_vec = pts_camera[16] - pts_camera[15]
        cam_yaw = float(np.degrees(np.arctan2(feet_vec[2], feet_vec[0])))
        hmd_mat = headset_rot.as_matrix()
        hmd_yaw = float(np.degrees(np.arctan2(hmd_mat[0, 0], hmd_mat[2, 0])))

        self.yaw_deg = float(-(cam_yaw - hmd_yaw))
        self.calibrated = True

        if config is not None:
            config.scale = self.scale
            config.yaw_deg = self.yaw_deg

        log.info("Calibrated SteamVR: scale=%.3f, yaw=%.1f deg (HMD height=%.2f m)",
                 self.scale, self.yaw_deg, hmd_y)
        return {
            "scale": round(self.scale, 3),
            "yaw_deg": round(self.yaw_deg, 1),
            "hmd_height_m": round(hmd_y, 2),
            "success": True,
        }

    @staticmethod
    def _compute_hip_rotation(l_hip: np.ndarray, r_hip: np.ndarray,
                              l_sh: np.ndarray, r_sh: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = _unit(r_hip - l_hip)
        torso = _unit(((r_sh + l_sh) / 2.0) - ((r_hip + l_hip) / 2.0))
        z = _unit(np.cross(x, torso))
        y = _unit(np.cross(z, x))
        rot_mat = np.vstack((x, y, z)).T
        return R.from_matrix(rot_mat).as_quat(), z

    @staticmethod
    def _compute_leg_rotation(hip: np.ndarray, knee: np.ndarray,
                              ankle: np.ndarray, is_right: bool = True,
                              hip_forward: Optional[np.ndarray] = None) -> np.ndarray:
        y = _unit(knee - ankle)   # shin vector pointing up
        v_leg = hip - ankle
        leg_len_sq = float(np.dot(v_leg, v_leg))

        # Knee bend vector (points anteriorly when knee flexes)
        if leg_len_sq > 1e-4:
            v_shin = knee - ankle
            proj = (float(np.dot(v_shin, v_leg)) / leg_len_sq) * v_leg
            bend = v_shin - proj
            bend_norm = float(np.linalg.norm(bend))
        else:
            bend = np.zeros(3)
            bend_norm = 0.0

        if hip_forward is not None and np.linalg.norm(hip_forward) > 1e-4:
            fwd_base = _unit(hip_forward)
        else:
            fwd_base = np.array([0.0, 0.0, 1.0])

        if bend_norm > 0.02:
            fwd_knee = bend / bend_norm
            if float(np.dot(fwd_knee, fwd_base)) < -0.2:
                fwd_knee = fwd_base
            alpha = float(np.clip((bend_norm - 0.02) / 0.06, 0.0, 0.8))
            fwd = (1.0 - alpha) * fwd_base + alpha * fwd_knee
        else:
            fwd = fwd_base

        # Gram-Schmidt: y is up, z is forward, x is right
        z = fwd - float(np.dot(fwd, y)) * y
        if np.linalg.norm(z) < 1e-4:
            z = np.array([0.0, 0.0, 1.0]) - float(np.dot(np.array([0.0, 0.0, 1.0]), y)) * y
            if np.linalg.norm(z) < 1e-4:
                z = np.array([1.0, 0.0, 0.0])
        z = _unit(z)
        x = _unit(np.cross(y, z))

        rot_mat = np.vstack((x, y, z)).T
        return R.from_matrix(rot_mat).as_quat()
