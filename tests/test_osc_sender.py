import numpy as np
import pytest
from unittest.mock import MagicMock
from mlbodytracking.output.osc import OSCTrackerSender, VRCHAT_TRACKER_SLOTS
from mlbodytracking.solve.skeleton import TrackerPose

def test_osc_sender_slots_mapping():
    sender = OSCTrackerSender(ip="127.0.0.1", port=9000, send_head=False)
    sender.client = MagicMock()

    # Pass 8 trackers with ankles in middle
    trackers = [
        TrackerPose("hip", np.array([0.0, 1.0, 2.0]), np.array([0.0, 0.0, 0.0, 1.0])),
        TrackerPose("chest", np.array([0.0, 1.4, 2.0]), np.array([0.0, 0.0, 0.0, 1.0])),
        TrackerPose("r_foot", np.array([0.1, 0.1, 2.0]), np.array([0.0, 0.0, 0.0, 1.0])),
        TrackerPose("r_ankle", np.array([0.1, 0.15, 2.0]), np.array([0.0, 0.0, 0.0, 1.0])),
        TrackerPose("r_knee", np.array([0.1, 0.5, 2.0]), np.array([0.0, 0.0, 0.0, 1.0])),
        TrackerPose("l_foot", np.array([-0.1, 0.1, 2.0]), np.array([0.0, 0.0, 0.0, 1.0])),
        TrackerPose("l_ankle", np.array([-0.1, 0.15, 2.0]), np.array([0.0, 0.0, 0.0, 1.0])),
        TrackerPose("l_knee", np.array([-0.1, 0.5, 2.0]), np.array([0.0, 0.0, 0.0, 1.0])),
    ]

    sender.send(trackers)
    assert sender.client.send.called
    bundle = sender.client.send.call_args[0][0]

    # Verify messages in bundle
    addresses = [msg.address for msg in bundle]
    # Head position not sent
    assert "/tracking/trackers/head/position" not in addresses

    # Standard 6 slots
    assert "/tracking/trackers/1/position" in addresses  # hip
    assert "/tracking/trackers/2/position" in addresses  # chest
    assert "/tracking/trackers/3/position" in addresses  # r_foot
    assert "/tracking/trackers/4/position" in addresses  # l_foot
    assert "/tracking/trackers/5/position" in addresses  # r_knee
    assert "/tracking/trackers/6/position" in addresses  # l_knee

    # Ankles must NOT be mapped to slots 7 and 8 (which are elbows)
    assert "/tracking/trackers/7/position" not in addresses
    assert "/tracking/trackers/8/position" not in addresses

    # Verify positions of slot 3 (r_foot: x=0.1) and slot 4 (l_foot: x=-0.1)
    msg_slot3 = next(m for m in bundle if m.address == "/tracking/trackers/3/position")
    msg_slot4 = next(m for m in bundle if m.address == "/tracking/trackers/4/position")
    assert pytest.approx(msg_slot3.params[0]) == 0.1   # r_foot
    assert pytest.approx(msg_slot4.params[0]) == -0.1  # l_foot


def test_mirrored_trackers_keep_slot_semantics():
    """mirror_tracker swaps r_/l_ names together with the reflection: the
    mirrored right foot must land in the l_foot slot (4) with flipped x,
    so the avatar's limbs do not cross."""
    from mlbodytracking.solve.pipeline import mirror_tracker

    sender = OSCTrackerSender(ip="127.0.0.1", port=9000, send_head=False)
    sender.client = MagicMock()
    trackers = [
        TrackerPose("r_foot", np.array([0.1, 0.1, 2.0]),
                    np.array([0.0, 0.3, 0.0, 0.95])),
        TrackerPose("l_foot", np.array([-0.1, 0.1, 2.0]),
                    np.array([0.0, 0.3, 0.0, 0.95])),
    ]
    mirrored = [mirror_tracker(t) for t in trackers]
    assert mirrored[0].name == "l_foot" and mirrored[1].name == "r_foot"

    sender.send(mirrored)
    bundle = sender.client.send.call_args[0][0]
    msg_slot3 = next(m for m in bundle
                     if m.address == "/tracking/trackers/3/position")
    msg_slot4 = next(m for m in bundle
                     if m.address == "/tracking/trackers/4/position")
    assert pytest.approx(msg_slot4.params[0]) == -0.1   # mirrored r -> slot 4
    assert pytest.approx(msg_slot3.params[0]) == 0.1    # mirrored l -> slot 3
