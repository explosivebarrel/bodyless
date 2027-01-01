"""SlimeVR feeder: 6DoF trackers to SlimeVR Server over UDP 6969.

SlimeVR Server relays them to the SteamVR driver (\\.\pipe\SlimeVRDriver),
so VRChat sees real SteamVR trackers — the output path chosen after the
aprilTag-trackers driver was deprecated (docs/00 history, 2026-11-17).

Wire protocol (verified against SlimeVR-Server v21.1.0 source, big-endian):
  packet = u32 packet id + u64 sequential packet number + payload
  handshake (3):  boardType u32, imuType u32, mcuType u32, imu info 12B,
                  protocolVersion u32, u8 len + nul-terminated fw string,
                  MAC 6B. The server only answers for MACs in
                  `knownDevices` (vrconfig.yml / GUI trust dialog) — until
                  the device is trusted, handshakes are silently ignored.
  sensorInfo (15): sensorId u8, status u8 (1 = OK), sensorType u8,
                  sensorConfig u16, restCalibration u8, trackerPosition u8,
                  trackerDataType u8
  rotation (17):  sensorId u8, dataType u8 (1 = normal),
                  quaternion x y z w f32, calibrationInfo u8
  position (27):  sensorId u8, x y z f32 (meters)

Coordinates: the server consumes OpenVR/SteamVR-style poses — the
official SlimeVR-Feeder-App sends HmdVector3/HmdQuaternion components
unconverted (src/main.cpp: set_x(v[0]); set_y(v[1]); set_z(v[2])). That
frame is OpenGL-style: x right / y up / z BACKWARD, right-handed. Our
solver space is x right / y up / z FORWARD, so positions map through
the mirror S = diag(1, 1, -1): pos_sv = S @ pos_ours.

Rotations are subtler: the UDP path assumes raw-IMU data — the server
pre-multiplies EVERY packet-17 quaternion by AXES_OFFSET = rotX(-90 deg)
("IMU axes -> OpenGL/SteamVR axes", TrackersUDPServer.kt), i.e. the fed
frame is X right / Y forward / Z up (SlimeVR-Sender-Example README).
quat_to_slimevr_bone pre-applies that offset's inverse and expects the
bone-true triad built by bone_rotation (local +X lateral-right, +Y
up-chain, -Z anterior; bones extend along fed local -Y, feet along -Z,
hip joints along +/-X). The skeleton is rotation-only on this path: UDP
trackers have hasPosition=false, fed leg positions are ignored, and a
world-frame axis permutation (feeding Y-up quats uncompensated) cannot
be absorbed by Full/Mounting resets — they only fix yaw — so body roll
arrives as pitch (the live bug report). The previous y/z swap assumed
"y forward, z up" and never met a live server: an upward leg motion
(our +y) arrived as forward (sv y).
"""

import logging
import secrets  # noqa: F401  (kept for real-MAC setups)
import socket
import struct
import time

import numpy as np
from scipy.spatial.transform import Rotation as Rot

log = logging.getLogger(__name__)

# SlimeVR TrackerPosition ids (TrackerPosition.kt)
POSITION_HIP = 6
POSITION_CHEST = 4
POSITION_LEFT_UPPER_LEG = 7
POSITION_RIGHT_UPPER_LEG = 8
POSITION_LEFT_LOWER_LEG = 9
POSITION_RIGHT_LOWER_LEG = 10
POSITION_LEFT_FOOT = 11
POSITION_RIGHT_FOOT = 12

# our tracker name -> (sensor id, SlimeVR TrackerPosition)
TRACKER_MAP = {
    "hip": (0, POSITION_HIP),
    "chest": (1, POSITION_CHEST),
    "r_foot": (2, POSITION_RIGHT_FOOT),
    "l_foot": (3, POSITION_LEFT_FOOT),
    "r_knee": (4, POSITION_RIGHT_UPPER_LEG),
    "l_knee": (5, POSITION_LEFT_UPPER_LEG),
    "r_ankle": (6, POSITION_RIGHT_LOWER_LEG),
    "l_ankle": (7, POSITION_LEFT_LOWER_LEG),
}

# coordinate map: our (x right, y up, z forward) -> OpenVR-consumed
# (x right, y up, z backward): mirror in the XY plane
FRAME_MAP = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])

PACKET_HEARTBEAT = 0
PACKET_HANDSHAKE = 3
PACKET_SENSOR_INFO = 15
PACKET_ROTATION = 17
PACKET_POSITION = 27
PACKET_PING_PONG = 10
PROTOCOL_VERSION = 7

# Fixed source port: the server keys the device by source address — an
# ephemeral port made every OUR restart look like a NEW device (stale
# "Disconnected" cards piling up in the GUI, tracker assignments lost).
# With a constant port the device identity is stable across restarts.
SOURCE_PORT = 21110


def quat_to_slimevr(q_xyzw: np.ndarray) -> np.ndarray:
    """Express a solver-space rotation in the OpenVR frame the server
    consumes: mirror in the XY plane (axis flips sign for x/y, angle
    reverses -> quaternion (-qx, -qy, qz, qw))."""
    mat = Rot.from_quat(np.asarray(q_xyzw, dtype=float)).as_matrix()
    return Rot.from_matrix(FRAME_MAP @ mat @ FRAME_MAP).as_quat()


def vec_to_slimevr(v: np.ndarray) -> np.ndarray:
    return FRAME_MAP @ np.asarray(v, dtype=float)


# Inverse of the server's AXES_OFFSET (rotX(-90 deg)): without this the
# server applies an un-absorbable world-axis permutation to our quats.
AXES_COMP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def _unit(v: np.ndarray) -> np.ndarray | None:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else None


def bone_rotation(name: str, by_name: dict) -> np.ndarray | None:
    """Bone-true world rotation for a tracker (our frame, columns = local
    axes: lateral-right / up-chain / anterior).

    The server's skeleton is rotation-only for UDP trackers (fed leg
    positions are ignored) and its bones extend along fed local -Y (feet
    along -Z, hip joints along +/-X), so the wire quats must encode the
    bone geometry our positions imply — not raw sensor triads. Torso
    trackers already emit the right triad; legs are rebuilt from
    positions: the thigh from hip->knee (NOT the shin — the old shin
    triad twisted the thigh by the knee angle), the shin from
    knee->ankle, the foot facing from the hip yaw."""
    tr = by_name.get(name)
    if tr is None:
        return None
    mat = Rot.from_quat(tr.quat_xyzw).as_matrix()
    if name in ("hip", "chest"):
        return mat
    side = name[0]
    if name.endswith("_foot"):
        # fed -Z carries ankle->toes: anterior column = horizontal facing
        y = mat[:, 1]                                   # shin direction
        hip_tr = by_name.get("hip")
        if hip_tr is None:
            z_raw = -mat[:, 0]                          # posterior -> anterior
        else:
            z_raw = Rot.from_quat(hip_tr.quat_xyzw).as_matrix()[:, 2].copy()
            z_raw[1] = 0.0                              # project horizontal
    elif name.endswith("_ankle"):
        knee = by_name.get(f"{side}_knee")
        if knee is None:
            return mat
        y = knee.position - tr.position                 # ankle -> knee
        z_raw = Rot.from_quat(knee.quat_xyzw).as_matrix()[:, 2]
    else:  # _knee -> UPPER_LEG: the thigh bone, not the shin
        hip_tr = by_name.get("hip")
        if hip_tr is None:
            return mat
        z_raw = mat[:, 2]                               # leg-plane lateral
        v = hip_tr.position - tr.position               # knee -> pelvis
        # the hip JOINT lies in the leg plane: the up-chain thigh dir is
        # the in-plane component (drops the pelvis-center lateral offset)
        y = v - (v @ z_raw) * z_raw
    y = _unit(y)
    z_raw = _unit(z_raw)
    if y is None or z_raw is None:
        return mat
    if name.endswith("_foot"):
        z = _unit(z_raw - (z_raw @ y) * y)              # facing, orth to shin
        if z is None:
            return mat
        x = np.cross(y, z)                              # up x anterior = right
    else:
        x = _unit(z_raw - (z_raw @ y) * y)              # lateral, orth to bone
        if x is None:
            return mat
        z = np.cross(x, y)                              # right x up = anterior
    return np.column_stack((x, y, z))


def quat_to_slimevr_bone(r_ours: np.ndarray) -> np.ndarray:
    """Wire quaternion for a bone-true orientation (see bone_rotation):
    pre-applies the inverse of the server's AXES_OFFSET and mirrors into
    the OpenVR frame. A standing neutral bone arrives as rotX(+90 deg) —
    never identity."""
    return Rot.from_matrix(
        AXES_COMP @ (FRAME_MAP @ r_ours @ FRAME_MAP)).as_quat()


class SlimeVRFeeder:
    """Sends our 6 trackers to the SlimeVR server. With the default zero MAC
    the server treats us as an anonymous legacy device and skips the GUI
    trust gate; a real MAC would need one-time approval in the GUI."""

    def __init__(self, host: str = "127.0.0.1", port: int = 6969,
                 mac: str | None = None, name: str = "MLBT"):
        self.host = host
        self.port = port
        self.mac = mac or "00:00:00:00:00:00"
        self.name = name
        self.connected = False
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self._sock.bind(("127.0.0.1", SOURCE_PORT))
        except OSError:
            # another instance holds the identity port; fall back
            log.warning("slimevr: source port %s busy — using ephemeral "
                        "(device will re-register in the GUI)", SOURCE_PORT)
            self._sock.bind(("127.0.0.1", 0))
        self._sock.setblocking(False)
        self._packet_number = 0
        self._last_connect_try = 0.0
        self._last_heartbeat = 0.0
        self._last_server_rx = 0.0

    SERVER_TIMEOUT = 8.0   # no rx for this long -> server restarted/gone

    # -- packet framing ------------------------------------------------------

    def _packet(self, packet_id: int, payload: bytes) -> bytes:
        self._packet_number += 1
        return struct.pack(">iq", packet_id, self._packet_number) + payload

    def _send(self, packet_id: int, payload: bytes) -> None:
        try:
            self._sock.sendto(self._packet(packet_id, payload),
                              (self.host, self.port))
        except OSError as e:
            log.warning("slimevr: send failed: %s", e)

    # -- handshake / sensors -------------------------------------------------

    def handshake_payload(self) -> bytes:
        fw = f"{self.name}\x00".encode("ascii")
        # boardType=0 (unknown), imuType=0, mcuType=0, 12B imu info,
        # protocolVersion, fw string, MAC
        mac_bytes = bytes.fromhex(self.mac.replace(":", ""))
        return (struct.pack(">III", 0, 0, 0) + b"\x00" * 12 +
                struct.pack(">I", PROTOCOL_VERSION) +
                bytes([len(fw)]) + fw + mac_bytes)

    def sensor_info_payload(self, sensor_id: int, position: int) -> bytes:
        # status 1 = OK, sensorType 0 = UNKNOWN, config 0, restCalibration 1,
        # trackerPosition, trackerDataType 0 (rotation; positions are taken
        # from packet 27 regardless)
        return bytes([sensor_id, 1, 0, 0, 0, 1, position, 0])

    def connect(self, timeout: float = 2.0) -> bool:
        """Send the handshake and wait for the server magic response."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            self._packet_number = 0
            self._send(PACKET_HANDSHAKE, self.handshake_payload())
            time.sleep(0.3)
            if self._pump_rx(expect_handshake=True):
                self.connected = True
                for _name, (sid, pos) in TRACKER_MAP.items():
                    self._send(PACKET_SENSOR_INFO,
                               self.sensor_info_payload(sid, pos))
                log.info("slimevr: connected to %s:%s as %s (%s trackers)",
                         self.host, self.port, self.mac, len(TRACKER_MAP))
                return True
        log.warning("slimevr: no handshake response — server offline?")
        return False

    # -- runtime -------------------------------------------------------------

    def send(self, trackers: list, t: float | None = None) -> None:
        """TrackerSender protocol adapter forwarding to update(trackers, t)."""
        self.update(trackers, time.time() if t is None else t)

    def update(self, trackers, t: float) -> None:
        """Send rotation+position for every mapped tracker. Reconnects if
        the handshake never happened or the server went silent too long.

        Non-blocking: connect() used to sleep up to 2 s inside
        pipeline.process_frame — with SlimeVR offline the whole frame loop
        (preview, WS, OSC) froze for 2 s every 3 s. Now the handshake is
        fire-and-forget and the response is picked up on the next frames."""
        if not self.connected:
            if self._pump_rx(expect_handshake=True):
                self.connected = True
                for _name, (sid, pos) in TRACKER_MAP.items():
                    self._send(PACKET_SENSOR_INFO,
                               self.sensor_info_payload(sid, pos))
                log.info("slimevr: connected to %s:%s as %s (%s trackers)",
                         self.host, self.port, self.mac, len(TRACKER_MAP))
            else:
                if t - self._last_connect_try >= 3.0:
                    self._last_connect_try = t
                    self._packet_number = 0
                    self._send(PACKET_HANDSHAKE, self.handshake_payload())
                return
        self._pump_rx()
        # liveness: the server pings regularly; silence means it restarted
        # and forgot us (its GUI would show no trackers) -> re-handshake
        if self._last_server_rx and t - self._last_server_rx > self.SERVER_TIMEOUT:
            log.warning("slimevr: server silent for %.0fs — re-handshaking",
                        t - self._last_server_rx)
            self.connected = False
            self._last_server_rx = 0.0
            return
        # heartbeat every second on top of the data packets
        if t - self._last_heartbeat > 1.0:
            self._last_heartbeat = t
            self._send(PACKET_HEARTBEAT, b"")
        by_name = {t.name: t for t in trackers}
        for tr in trackers:
            mapping = TRACKER_MAP.get(tr.name)
            if mapping is None:
                continue
            sid, _pos = mapping
            # wire quats are bone-true: the server FKs its skeleton from
            # rotations only, raw sensor triads arrive scrambled
            r_bone = bone_rotation(tr.name, by_name)
            q = (quat_to_slimevr_bone(r_bone) if r_bone is not None
                 else quat_to_slimevr(tr.quat_xyzw))
            self._send(PACKET_ROTATION,
                       bytes([sid, 1]) + struct.pack(">ffff", *q) + b"\x00")
            p = vec_to_slimevr(tr.position)
            self._send(PACKET_POSITION,
                       bytes([sid]) + struct.pack(">fff", *p))

    def _pump_rx(self, expect_handshake: bool = False) -> bool:
        """Drain the socket; answers pings, detects the handshake magic."""
        got_handshake = False
        for _ in range(50):
            try:
                data, _addr = self._sock.recvfrom(4096)
            except (BlockingIOError, InterruptedError, OSError):
                break
            self._last_server_rx = time.time()
            if b"Hey OVR =D 5" in data:
                got_handshake = True
                continue
            if len(data) >= 16:
                packet_id = struct.unpack(">i", data[:4])[0]
                if packet_id == PACKET_PING_PONG:
                    # ping: echo the ping id back
                    self._sock.sendto(
                        struct.pack(">iq", PACKET_PING_PONG, 0) +
                        data[12:16], (self.host, self.port))
        return got_handshake or not expect_handshake

    def reconnect(self) -> None:
        """Drop the connection state: the next update() re-handshakes and
        re-registers the trackers (also wired to a UI button)."""
        self.connected = False
        self._last_connect_try = 0.0
        self._last_server_rx = 0.0

    def close(self) -> None:
        self._sock.close()
