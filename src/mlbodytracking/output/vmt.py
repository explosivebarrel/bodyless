"""Virtual Motion Tracker (VMT) OSC output for SteamVR / OpenVR games.

Sends trackers over UDP OSC to gpsnmeajp/VirtualMotionTracker (default
127.0.0.1:39570) using the `/VMT/Room/Unity` endpoint:

    /VMT/Room/Unity (index, enable, timeoffset, x, y, z, qx, qy, qz, qw)

Because our metric tracker frame is already Unity left-handed (+X right, +Y up,
+Z forward) with quaternions in (x, y, z, w) order, `/VMT/Room/Unity` lets the
VMT C++ OpenVR driver perform the Unity -> OpenVR coordinate conversion directly.
"""

from __future__ import annotations

from pythonosc.osc_bundle_builder import IMMEDIATELY, OscBundleBuilder
from pythonosc.osc_message_builder import OscMessageBuilder
from pythonosc.udp_client import UDPClient

VMT_TRACKER_SLOTS: dict[str, int] = {
    "hip": 0,      # Waist
    "chest": 1,    # Chest
    "r_foot": 2,   # Right Foot
    "l_foot": 3,   # Left Foot
    "r_knee": 4,   # Right Knee
    "l_knee": 5,   # Left Knee
    "r_elbow": 6,  # Right Elbow
    "l_elbow": 7,  # Left Elbow
}


class VMTTrackerSender:
    """Sends body trackers as a `/VMT/Room/Unity` OSC bundle per frame."""

    def __init__(
        self,
        ip: str = "127.0.0.1",
        port: int = 39570,
        time_offset: float = 0.0,
    ) -> None:
        self.ip = ip
        self.port = int(port)
        self.time_offset = float(time_offset)
        self.client = UDPClient(self.ip, self.port)
        self.sent_frames = 0

    def reconnect(self, ip: str, port: int) -> None:
        self.ip = ip
        self.port = int(port)
        self.client = UDPClient(self.ip, self.port)

    def send(self, trackers: list) -> None:
        """Send recognized trackers to VMT `/VMT/Room/Unity`."""
        bundle = OscBundleBuilder(IMMEDIATELY)
        by_name = {t.name: t for t in trackers}
        sent_any = False

        if any(t.name in VMT_TRACKER_SLOTS for t in trackers):
            for name, slot_id in sorted(VMT_TRACKER_SLOTS.items(), key=lambda kv: kv[1]):
                t = by_name.get(name)
                if t is None:
                    continue
                msg = OscMessageBuilder("/VMT/Room/Unity")
                msg.add_arg(int(slot_id))
                msg.add_arg(1)
                msg.add_arg(self.time_offset)
                for v in t.position:
                    msg.add_arg(float(v))
                for v in t.quat_xyzw:
                    msg.add_arg(float(v))
                bundle.add_content(msg.build())
                sent_any = True
        else:
            for i, t in enumerate(trackers[:8]):
                msg = OscMessageBuilder("/VMT/Room/Unity")
                msg.add_arg(int(i))
                msg.add_arg(1)
                msg.add_arg(self.time_offset)
                for v in t.position:
                    msg.add_arg(float(v))
                for v in t.quat_xyzw:
                    msg.add_arg(float(v))
                bundle.add_content(msg.build())
                sent_any = True

        if sent_any:
            self.client.send(bundle.build())
            self.sent_frames += 1

    def disable_all(self) -> None:
        """Send enable=0 for all canonical VMT slots so SteamVR disables them cleanly."""
        bundle = OscBundleBuilder(IMMEDIATELY)
        for slot_id in range(len(VMT_TRACKER_SLOTS)):
            msg = OscMessageBuilder("/VMT/Room/Unity")
            msg.add_arg(int(slot_id))
            msg.add_arg(0)
            msg.add_arg(0.0)
            for _ in range(6):
                msg.add_arg(0.0)
            msg.add_arg(1.0)  # qw = 1
            bundle.add_content(msg.build())
        try:
            self.client.send(bundle.build())
        except Exception:
            pass

    def close(self) -> None:
        self.disable_all()
