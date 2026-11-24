"""SlimeVR feeder: coordinate conversion + packet framing tests."""

import struct

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

from mlbodytracking.output.slimevr import (
    PACKET_HANDSHAKE, PACKET_POSITION, PACKET_ROTATION, SlimeVRFeeder,
    TRACKER_MAP, bone_rotation, quat_to_slimevr, quat_to_slimevr_bone,
    vec_to_slimevr)
from mlbodytracking.solve.skeleton import TrackerPose

HOLE = BlockingIOError()


class FakeSock:
    """Records sendto, replays canned recvfrom data."""

    def __init__(self, recv=()):
        self.sent: list[bytes] = []
        self._recv = list(recv)

    def sendto(self, data, addr):
        self.sent.append(bytes(data))

    def recvfrom(self, n):
        if self._recv:
            return self._recv.pop(0), ("127.0.0.1", 6969)
        raise HOLE


def _rot_close(q1, q2):
    """Quaternions double-cover: compare rotations, not component signs."""
    m1 = Rot.from_quat(np.asarray(q1, dtype=float)).as_matrix()
    m2 = Rot.from_quat(np.asarray(q2, dtype=float)).as_matrix()
    return np.allclose(m1, m2, atol=1e-6)


def test_coordinate_relabel():
    # identity stays identity
    assert _rot_close(quat_to_slimevr([0, 0, 0, 1]), [0, 0, 0, 1])
    # our yaw +90 (forward z rotates toward right x) becomes yaw -90 in the
    # OpenVR frame (z backward, right-handed): mirror flips the yaw sign
    q = quat_to_slimevr(Rot.from_euler("y", 90).as_quat())
    assert _rot_close(q, Rot.from_euler("y", -90).as_quat())
    # positions: our (x, y up, z forward) -> OpenVR (x, y up, z backward)
    assert np.allclose(vec_to_slimevr([0.1, 1.0, 2.0]), [0.1, 1.0, -2.0])
    # a leg lifted UP stays UP in sv coordinates (the old y/z swap made it
    # forward — the live bug report)
    assert np.allclose(vec_to_slimevr([0.0, 0.5, 0.0]), [0.0, 0.5, 0.0])
    # pitch rotation about x flips sign under the mirror (handedness)
    q = quat_to_slimevr(Rot.from_euler("x", 30).as_quat())
    assert _rot_close(q, Rot.from_euler("x", -30).as_quat())


def test_packet_framing_is_u32_id_plus_u64_number():
    feeder = SlimeVRFeeder(mac="01:02:03:04:05:06")
    p1 = feeder._packet(17, b"abc")
    p2 = feeder._packet(17, b"abc")
    assert p1 == struct.pack(">iq", 17, 1) + b"abc"
    assert p2 == struct.pack(">iq", 17, 2) + b"abc"


def test_handshake_payload_layout():
    feeder = SlimeVRFeeder(mac="01:02:03:04:05:06", name="MLBT")
    p = feeder.handshake_payload()
    board, imu, mcu = struct.unpack(">III", p[0:12])
    proto = struct.unpack(">I", p[24:28])[0]
    str_len = p[28]
    fw = p[29:29 + str_len]
    mac = p[29 + str_len:35 + str_len]
    assert (board, imu, mcu) == (0, 0, 0)
    assert proto == 7
    assert fw == b"MLBT\x00"
    assert mac == bytes.fromhex("010203040506")
    assert len(p) == 35 + str_len


def test_connect_and_update_stream(monkeypatch):
    feeder = SlimeVRFeeder(mac="01:02:03:04:05:06")
    magic = b"\x03Hey OVR =D 5" + b"\x00" * 52
    fake = FakeSock(recv=[magic])
    feeder._sock = fake
    assert feeder.connect() is True
    # 6 sensor info packets after the handshake
    infos = [d for d in fake.sent
             if struct.unpack(">i", d[:4])[0] == 15]
    assert len(infos) == len(TRACKER_MAP)

    fake.sent.clear()
    trackers = [
        TrackerPose("hip", np.array([0.0, 1.0, 2.0]),
                    Rot.from_euler("y", 10, degrees=True).as_quat()),
        TrackerPose("r_foot", np.array([0.15, 0.05, 2.0]),
                    Rot.from_euler("y", -5, degrees=True).as_quat()),
    ]
    feeder.update(trackers, t=1.0)
    rotations = [d for d in fake.sent
                 if struct.unpack(">i", d[:4])[0] == PACKET_ROTATION]
    positions = [d for d in fake.sent
                 if struct.unpack(">i", d[:4])[0] == PACKET_POSITION]
    assert len(rotations) == 2 and len(positions) == 2
    # sensor id + data type prefix of the first rotation packet
    assert rotations[0][12:14] == bytes([0, 1])
    # position payload: sensor id + xyz, our z (forward 2.0) becomes sv -z
    xyz = struct.unpack(">fff", positions[0][13:25])
    assert np.allclose(xyz, [0.0, 1.0, -2.0], atol=1e-6)


def test_ping_gets_ponged():
    feeder = SlimeVRFeeder(mac="01:02:03:04:05:06")
    ping = struct.pack(">iq", 10, 5) + struct.pack(">i", 1234)
    fake = FakeSock(recv=[ping])
    feeder._sock = fake
    feeder._pump_rx()
    pongs = [d for d in fake.sent if struct.unpack(">i", d[:4])[0] == 10]
    assert len(pongs) == 1
    assert struct.unpack(">i", pongs[0][12:16])[0] == 1234


def test_untrusted_handshake_fails_cleanly():
    feeder = SlimeVRFeeder(mac="01:02:03:04:05:06")
    feeder._sock = FakeSock()               # server ignores us: nothing back
    assert feeder.connect(timeout=0.2) is False
    assert feeder.connected is False
    # and update() does not stream until connected
    fake2 = FakeSock()
    feeder._sock = fake2
    feeder.update([], t=1.0)
    feeder.update([], t=1.1)
    assert all(struct.unpack(">i", d[:4])[0] != PACKET_ROTATION
               for d in fake2.sent)


def test_handshake_never_blocks_frame_loop():
    """update() must fire-and-forget the handshake: with the server absent
    it returns fast (the old connect() slept up to 2 s inside
    pipeline.process_frame — the whole frame loop froze every 3 s)."""
    import time as _t
    feeder = SlimeVRFeeder(mac="01:02:03:04:05:06")
    feeder._sock = FakeSock()   # server absent: no response ever
    t0 = _t.monotonic()
    feeder.update([], 1.0)      # within the 3 s retry window: nothing yet
    feeder.update([], 3.0)      # window elapsed: fires handshake
    feeder.update([], 3.03)     # within retry window: nothing
    feeder.update([], 6.5)      # window elapsed: re-fire
    assert _t.monotonic() - t0 < 0.5
    assert feeder.connected is False
    hs = [d for d in feeder._sock.sent
          if struct.unpack(">i", d[:4])[0] == PACKET_HANDSHAKE]
    assert len(hs) == 2  # t=3.0 and t=6.5 only


def test_handshake_completes_on_next_frame():
    """The server reply lands after the send frame; a later update() must
    promote to connected and register the sensors — no blocking wait."""
    feeder = SlimeVRFeeder(mac="01:02:03:04:05:06")
    magic = b"\x03Hey OVR =D 5" + b"\x00" * 52
    fake = FakeSock()
    feeder._sock = fake
    feeder.update([], 3.0)          # handshake sent, reply not there yet
    assert feeder.connected is False
    fake._recv.append(magic)        # server answers between frames
    feeder.update([], 3.03)
    assert feeder.connected is True
    infos = [d for d in fake.sent if struct.unpack(">i", d[:4])[0] == 15]
    assert len(infos) == len(TRACKER_MAP)


def test_tracker_map_has_ankle_slots():
    from mlbodytracking.output.slimevr import (
        POSITION_LEFT_LOWER_LEG, POSITION_RIGHT_LOWER_LEG)
    assert TRACKER_MAP["r_ankle"] == (6, POSITION_RIGHT_LOWER_LEG)
    assert TRACKER_MAP["l_ankle"] == (7, POSITION_LEFT_LOWER_LEG)


def test_solver_emits_ankle_trackers():
    """SlimeVR x8 set: ankle trackers share the foot joint but carry a
    shin-aligned orientation."""
    import numpy as np
    from mlbodytracking.solve.skeleton import SkeletonSolver
    solver = SkeletonSolver(user_height_m=1.75)
    k3 = np.zeros((133, 3))
    k2 = np.zeros((133, 2))
    k2[11] = (600, 460)   # L_HIP
    k2[12] = (660, 460)   # R_HIP
    k2[13] = (602, 560)   # L_KNEE
    k2[14] = (658, 560)   # R_KNEE
    k2[15] = (600, 660)   # L_ANKLE
    k2[16] = (660, 660)   # R_ANKLE
    trackers = solver.solve(k3, k2, 1280, 720)
    by_name = {t.name: t for t in trackers}
    assert {"hip", "chest", "r_foot", "l_foot", "r_knee", "l_knee",
            "r_ankle", "l_ankle"} <= set(by_name)
    for side in ("r", "l"):
        assert np.allclose(by_name[f"{side}_ankle"].position,
                           by_name[f"{side}_foot"].position)
        q = by_name[f"{side}_ankle"].quat_xyzw
        assert abs(np.linalg.norm(q) - 1.0) < 1e-6


def test_liveness_flip_and_reconnect(monkeypatch):
    """Server silence (restart) must flip connected off; reconnect() forces
    an immediate re-handshake."""
    feeder = SlimeVRFeeder()
    feeder._sock = FakeSock()   # nothing to receive: server absent
    feeder.connected = True
    feeder._last_server_rx = 0.0

    import time as _t
    t = _t.time()
    feeder._last_server_rx = t - feeder.SERVER_TIMEOUT - 1
    feeder.update([], t)
    assert feeder.connected is False

    feeder.reconnect()
    assert feeder.connected is False
    assert feeder._last_connect_try == 0.0


def test_ping_keeps_liveness(monkeypatch):
    """A received packet (ping) refreshes the server-rx stamp: no flip."""
    import struct as _s
    import time as _t
    feeder = SlimeVRFeeder()
    ping = _s.pack(">iq", 10, 1) + b"\xde\xad\xbe\xef"
    feeder._sock = FakeSock(recv=[ping])
    feeder.connected = True
    feeder._last_server_rx = _t.time() - 60
    feeder.update([], _t.time())
    assert feeder.connected is True
    # pong was sent back with the same ping id
    assert any(_s.unpack(">i", s[:4])[0] == 10 and s[12:16] == b"\xde\xad\xbe\xef"
               for s in feeder._sock.sent)


def _standing_set():
    """Standing skeleton facing +z (post-calibration). Leg triads exactly
    as the solvers emit them: feet/knees (posterior, up-chain, lateral),
    ankles (lateral, up-chain, forward)."""
    fwd = np.array([0.0, 0.0, 1.0])
    up = np.array([0.0, 1.0, 0.0])
    right = np.array([1.0, 0.0, 0.0])
    q_leg = Rot.from_matrix(np.column_stack((-fwd, up, right))).as_quat()
    q_ank = Rot.from_matrix(np.column_stack((right, up, fwd))).as_quat()
    ident = np.array([0.0, 0.0, 0.0, 1.0])

    def mk(name, pos, q):
        return TrackerPose(name, np.array(pos, dtype=float), q)

    by = {
        "hip": mk("hip", (0, 1.0, 0), ident),
        "chest": mk("chest", (0, 1.35, 0), ident),
        "r_knee": mk("r_knee", (0.1, 0.55, 0), q_leg),
        "l_knee": mk("l_knee", (-0.1, 0.55, 0), q_leg),
        "r_ankle": mk("r_ankle", (0.1, 0.1, 0), q_ank),
        "l_ankle": mk("l_ankle", (-0.1, 0.1, 0), q_ank),
        "r_foot": mk("r_foot", (0.1, 0.1, 0), q_leg),
        "l_foot": mk("l_foot", (-0.1, 0.1, 0), q_leg),
    }
    lengths = {"hip_w": 0.2, "thigh": 0.45, "shin": 0.45,
               "foot_len": 0.15, "waist": 0.35}
    return by, lengths


def test_wire_quat_undoes_server_axes_offset():
    """quat_to_slimevr_bone pre-applies the server's AXES_OFFSET inverse:
    R_used (what the FK sees) == frame-mirrored bone rotation."""
    from mlbodytracking.output.slimevr import FRAME_MAP
    from mlbodytracking.output.slimevr_fk import AXES_OFFSET
    m = Rot.from_euler("y", 30, degrees=True).as_matrix()
    fed = quat_to_slimevr_bone(m)
    used = AXES_OFFSET @ Rot.from_quat(fed).as_matrix()
    assert np.allclose(used, FRAME_MAP @ m @ FRAME_MAP, atol=1e-9)


def test_bone_neutral_standing_is_rotx90():
    """Standing neutral: every fed bone quat is rotX(+90) — the server's
    AXES_OFFSET undoes it to identity (bones straight down, toes forward).
    Feeding identity instead arrives rotated -90 about X (the reported
    roll-into-pitch bug)."""
    by, _ = _standing_set()
    neutral = Rot.from_euler("x", 90, degrees=True).as_quat()
    for name in by:
        r = bone_rotation(name, by)
        assert r is not None
        assert _rot_close(quat_to_slimevr_bone(r), neutral), name


def test_undo_yaw_roundtrip():
    """The SlimeVR feed gets RAW data: unyaw inverts the solver yaw on
    positions AND quats (mesh/kinematic style) or pivots the position
    offsets back around the hip with quats untouched (skeleton style —
    its quats were never rotated)."""
    from mlbodytracking.solve.pipeline import undo_yaw
    yaw = 178.0
    hip = TrackerPose("hip", np.array([0.0, 1.0, 2.0]),
                      Rot.from_euler("y", 5, degrees=True).as_quat())
    foot = TrackerPose("r_foot", np.array([0.3, 0.1, 1.7]),
                       Rot.from_euler("xyz", [10, 20, 30],
                                      degrees=True).as_quat())
    fwd = Rot.from_euler("y", yaw, degrees=True)
    mesh = [TrackerPose(hip.name, fwd.apply(hip.position),
                        (fwd * Rot.from_quat(hip.quat_xyzw)).as_quat()),
            TrackerPose(foot.name, fwd.apply(foot.position),
                        (fwd * Rot.from_quat(foot.quat_xyzw)).as_quat())]
    back = undo_yaw(mesh, yaw, True)
    assert np.allclose(back[0].position, hip.position, atol=1e-9)
    assert _rot_close(back[0].quat_xyzw, hip.quat_xyzw)
    assert np.allclose(back[1].position, foot.position, atol=1e-9)
    assert _rot_close(back[1].quat_xyzw, foot.quat_xyzw)

    skel = [TrackerPose(hip.name, hip.position.copy(), hip.quat_xyzw),
            TrackerPose(foot.name,
                        hip.position
                        + fwd.apply(foot.position - hip.position),
                        foot.quat_xyzw)]
    back2 = undo_yaw(skel, yaw, False)
    assert np.allclose(back2[1].position, foot.position, atol=1e-9)
    assert np.allclose(back2[1].quat_xyzw, foot.quat_xyzw)
    assert undo_yaw(skel, 0.0, False) is skel
