"""Tests for multi-camera Record & Replay manager."""

import time
import numpy as np

from mlbodytracking.capture.multi import MultiCameraHub
from mlbodytracking.capture.replay import ReplayManager
from mlbodytracking.capture.source import SourceHub


class _DummyCam:
    kind = "dummy"
    opened = True
    fps = 30.0
    mirror_input = False

    def __init__(self, val: int) -> None:
        self._val = val
        self._t = time.time()

    def latest(self):
        self._t += 0.01
        return np.full((64, 64, 3), self._val, dtype=np.uint8), self._t

    def meta(self):
        return (64, 64), self._t

    def actual_size(self):
        return (64, 64)

    def info(self):
        return {"kind": "dummy"}

    def close(self):
        pass


def test_record_and_replay_roundtrip(tmp_path):
    cam0 = _DummyCam(40)
    cam1 = _DummyCam(120)
    hub0 = SourceHub(cam0)
    multi = MultiCameraHub(hub0, secondary=cam1)
    mgr = ReplayManager(replays_dir=tmp_path)

    res = mgr.start_recording(hub0, multi_hub=multi, duration_s=2.0, name="test_clip")
    assert res["started"] is True
    deadline = time.time() + 2.0
    while time.time() < deadline:
        if mgr.status().get("record_frames", 0) >= 2:
            break
        time.sleep(0.02)
    stop_res = mgr.stop_recording()
    assert stop_res["stopped"] is True

    clips = mgr.list_clips()
    assert len(clips) == 1
    assert clips[0]["name"] == "test_clip"
    assert clips[0]["slots"] == [0, 1]
    assert clips[0]["frames"] >= 2

    play_res = mgr.start_replay("test_clip", hub0, multi_hub=multi)
    assert play_res["replaying"] is True
    assert hub0.kind == "replay"
    assert multi.secondary.kind == "replay"

    p_res = mgr.set_paused(True)
    assert p_res["paused"] is True

    mgr.stop_replay_driver_only()
    assert mgr.status()["replaying"] is False

    del_res = mgr.delete_clip("test_clip")
    assert del_res["deleted"] == "test_clip"
    assert mgr.list_clips() == []
