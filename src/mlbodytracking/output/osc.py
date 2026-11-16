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


def quat_to_vrc_euler(q_xyzw: np.ndarray) -> np.ndarray:
    """scipy quaternion (x,y,z,w) -> [z_deg, x_deg, y_deg] such that
    R.from_euler('zxy', result, degrees=True) reproduces the quaternion."""
    return R.from_quat(q_xyzw).as_euler("zxy", degrees=True)


class OSCTrackerSender:
    """Sends up to N trackers as an OSC bundle per frame."""

    def __init__(self, ip: str = "127.0.0.1", port: int = 9000,
                 send_head: bool = True):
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
        """trackers: sequence of solve.skeleton.TrackerPose, id = index+1."""
        bundle = OscBundleBuilder(IMMEDIATELY)

        if self.send_head:
            head = OscMessageBuilder("/tracking/trackers/head/position")
            for _ in range(3):
                head.add_arg(0.0)
            bundle.add_content(head.build())

        for i, t in enumerate(trackers, start=1):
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
