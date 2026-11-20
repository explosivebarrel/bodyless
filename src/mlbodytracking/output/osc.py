"""VRChat OSC tracker output (docs/05).

Position convention: meters, Unity left-handed (+Y up). Our camera-metric
frame is built x-right / y-up / z-into-scene (see solve/skeleton.py), which is
already Unity's handedness — positions pass through unchanged.

Rotation convention: VRChat expects Euler angles in DEGREES applied Z→X→Y,
i.e. the final orientation is R = Ry(y) · Rx(x) · Rz(z). scipy's extrinsic
'zxy' sequence matches this composition exactly.
"""

import numpy as np
from pythonosc.osc_bundle_builder import IMMEDIATELY, OscBundleBuilder
from pythonosc.osc_message_builder import OscMessageBuilder
from pythonosc.udp_client import UDPClient
from scipy.spatial.transform import Rotation as R


# Standard VRChat OSC tracker mapping (docs/05 and VRChat OSC documentation):
# 1: Hip
# 2: Chest
# 3: Right Foot
# 4: Left Foot
# 5: Right Knee
# 6: Left Knee
# 7: Right Elbow (optional)
# 8: Left Elbow (optional)
# Note: VRChat does NOT have ankle slots; ankles must not be sent over OSC.
VRCHAT_TRACKER_SLOTS = {
    "hip": 1,
    "chest": 2,
    "r_foot": 3,
    "l_foot": 4,
    "r_knee": 5,
    "l_knee": 6,
    "r_elbow": 7,
    "l_elbow": 8,
}


def quat_to_vrc_euler(q_xyzw: np.ndarray) -> np.ndarray:
    """scipy quaternion (x,y,z,w) -> [pitch_x, yaw_y, roll_z] in degrees for VRChat OSC.

    VRChat expects world Euler angles in degrees as (pitch_x, yaw_y, roll_z).
    Internally, Unity constructs the rotation in ZXY order:
        R = Ry(yaw) * Rx(pitch) * Rz(roll).
    In scipy, R.from_euler('zxy', [z, x, y], degrees=True) produces:
        R = Ry(y) * Rx(x) * Rz(z).
    Therefore, scipy's returned tuple is (z=roll, x=pitch, y=yaw).
    We unpack and reorder as [x, y, z] so VRChat receives (X=pitch, Y=yaw, Z=roll).
    """
    z, x, y = R.from_quat(q_xyzw).as_euler("zxy", degrees=True)
    return np.array([x, y, z], dtype=float)


class OSCTrackerSender:
    """Sends VRChat body trackers as an OSC bundle per frame."""

    def __init__(self, ip: str = "127.0.0.1", port: int = 9000,
                 send_head: bool = False):
        self.ip = ip
        self.port = port
        self.client = UDPClient(ip, port)
        self.send_head = send_head
        self.sent_frames = 0

    def reconnect(self, ip: str, port: int) -> None:
        self.ip = ip
        self.port = port
        self.client = UDPClient(ip, port)

    def send(self, trackers: list) -> None:
        """Send trackers mapped to their canonical VRChat OSC slots (1..6)."""
        bundle = OscBundleBuilder(IMMEDIATELY)

        if self.send_head:
            head = OscMessageBuilder("/tracking/trackers/head/position")
            for _ in range(3):
                head.add_arg(0.0)
            bundle.add_content(head.build())

        by_name = {t.name: t for t in trackers}
        # If any tracker has a recognized canonical name, use strict slot mapping
        if any(t.name in VRCHAT_TRACKER_SLOTS for t in trackers):
            for name, slot_id in sorted(VRCHAT_TRACKER_SLOTS.items(), key=lambda kv: kv[1]):
                t = by_name.get(name)
                if t is None:
                    continue
                pos = OscMessageBuilder(f"/tracking/trackers/{slot_id}/position")
                for v in t.position:
                    pos.add_arg(float(v))
                bundle.add_content(pos.build())

                rot = OscMessageBuilder(f"/tracking/trackers/{slot_id}/rotation")
                for v in quat_to_vrc_euler(t.quat_xyzw):
                    rot.add_arg(float(v))
                bundle.add_content(rot.build())
        else:
            # Fallback for anonymous tracker lists (e.g. testing)
            for i, t in enumerate(trackers[:6], start=1):
                pos = OscMessageBuilder(f"/tracking/trackers/{i}/position")
                for v in t.position:
                    pos.add_arg(float(v))
                bundle.add_content(pos.build())

                rot = OscMessageBuilder(f"/tracking/trackers/{i}/rotation")
                for v in quat_to_vrc_euler(t.quat_xyzw):
                    rot.add_arg(float(v))
                bundle.add_content(rot.build())

        self.client.send(bundle.build())
        self.sent_frames += 1
