"""Tests for Virtual Motion Tracker (VMT) OSC output."""

import numpy as np

from mlbodytracking.output.vmt import VMT_TRACKER_SLOTS, VMTTrackerSender
from mlbodytracking.solve.skeleton import TrackerPose


class _CaptureClient:
    def __init__(self) -> None:
        self.bundles = []

    def send(self, bundle) -> None:
        self.bundles.append(bundle)


def _decode_bundle(bundle) -> list[tuple[str, list]]:
    out = []
    for item in bundle._contents:
        out.append((item.address, list(item.params)))
    return out


def test_vmt_sender_canonical_slots_and_unity_format():
    sender = VMTTrackerSender(ip="127.0.0.1", port=39570, time_offset=0.01)
    cap = _CaptureClient()
    sender.client = cap

    trackers = [
        TrackerPose("hip", np.array([0.1, 0.9, 1.5]), np.array([0.0, 0.7071, 0.0, 0.7071])),
        TrackerPose("r_foot", np.array([0.2, 0.1, 1.4]), np.array([0.0, 0.0, 0.0, 1.0])),
    ]
    sender.send(trackers)
    assert sender.sent_frames == 1
    assert len(cap.bundles) == 1

    msgs = _decode_bundle(cap.bundles[0])
    assert len(msgs) == 2

    addr0, args0 = msgs[0]
    assert addr0 == "/VMT/Room/Unity"
    assert args0[0] == VMT_TRACKER_SLOTS["hip"] == 0
    assert args0[1] == 1
    assert np.isclose(args0[2], 0.01)
    assert np.allclose(args0[3:6], [0.1, 0.9, 1.5])
    assert np.allclose(args0[6:10], [0.0, 0.7071, 0.0, 0.7071])

    addr1, args1 = msgs[1]
    assert addr1 == "/VMT/Room/Unity"
    assert args1[0] == VMT_TRACKER_SLOTS["r_foot"] == 2


def test_vmt_disable_all_sends_zero_enable():
    sender = VMTTrackerSender()
    cap = _CaptureClient()
    sender.client = cap
    sender.disable_all()
    assert len(cap.bundles) == 1
    msgs = _decode_bundle(cap.bundles[0])
    assert len(msgs) == len(VMT_TRACKER_SLOTS)
    for idx, (addr, args) in enumerate(msgs):
        assert addr == "/VMT/Room/Unity"
        assert args[0] == idx
        assert args[1] == 0
        assert args[9] == 1.0
