"""Tests for native BodyLess OpenVR C++ driver UDP sender."""

import numpy as np

from mlbodytracking.output.openvr_native import (
    OPENVR_TRACKER_SLOTS,
    PACKET_MAGIC,
    PACKET_STRUCT,
    OpenVRNativeSender,
)
from mlbodytracking.solve.skeleton import TrackerPose


class _CaptureSock:
    def __init__(self) -> None:
        self.packets: list[tuple[bytes, tuple[str, int]]] = []
        self.closed = False

    def sendto(self, data: bytes, addr: tuple[str, int]) -> int:
        self.packets.append((data, addr))
        return len(data)

    def close(self) -> None:
        self.closed = True


def test_openvr_native_packs_36_byte_structs():
    sender = OpenVRNativeSender(ip="127.0.0.1", port=39571)
    cap = _CaptureSock()
    sender._sock = cap

    trackers = [
        TrackerPose("hip", np.array([0.1, 0.9, 1.5]), np.array([0.0, 0.7071, 0.0, 0.7071])),
        TrackerPose("l_foot", np.array([-0.2, 0.05, 1.4]), np.array([0.0, 0.0, 0.0, 1.0])),
    ]
    sender.send(trackers)
    assert sender.sent_frames == 1
    assert len(cap.packets) == 1
    data, addr = cap.packets[0]
    assert addr == ("127.0.0.1", 39571)
    assert len(data) == 2 * PACKET_STRUCT.size

    p0 = PACKET_STRUCT.unpack(data[:PACKET_STRUCT.size])
    assert p0[0] == PACKET_MAGIC
    assert p0[1] == OPENVR_TRACKER_SLOTS["hip"] == 0
    assert p0[2] == 1
    assert np.allclose(p0[4:7], [0.1, 0.9, 1.5], atol=1e-6)
    assert np.allclose(p0[7:11], [0.0, 0.7071, 0.0, 0.7071], atol=1e-6)

    p1 = PACKET_STRUCT.unpack(data[PACKET_STRUCT.size:])
    assert p1[0] == PACKET_MAGIC
    assert p1[1] == OPENVR_TRACKER_SLOTS["l_foot"] == 3
    assert p1[2] == 1


def test_openvr_native_disable_all_and_close():
    sender = OpenVRNativeSender()
    cap = _CaptureSock()
    sender._sock = cap
    sender.close()
    assert cap.closed is True
    assert len(cap.packets) == 1
    data, _ = cap.packets[0]
    assert len(data) == len(OPENVR_TRACKER_SLOTS) * PACKET_STRUCT.size
    for i in range(len(OPENVR_TRACKER_SLOTS)):
        chunk = data[i * PACKET_STRUCT.size:(i + 1) * PACKET_STRUCT.size]
        unpacked = PACKET_STRUCT.unpack(chunk)
        assert unpacked[0] == PACKET_MAGIC
        assert unpacked[1] == i
        assert unpacked[2] == 0
