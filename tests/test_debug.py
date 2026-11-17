"""Telemetry ring + test pattern sanity."""

import time

from mlbodytracking.debug import Telemetry, TestPattern


def test_telemetry_ring_and_recording():
    tel = Telemetry(maxlen=5)
    for i in range(8):
        tel.record({"i": i})
    rec = tel.recent()
    assert len(rec) == 5                      # maxlen respected
    assert rec[-1]["i"] == 7 and rec[0]["i"] == 3
    assert tel.recording is False
    tel.enable_jsonl("debug/test_telemetry.jsonl")
    tel.record({"i": 99})
    assert tel.recording is True
    tel.disable()
    assert tel.recording is False


def test_telemetry_seq_and_since():
    tel = Telemetry(maxlen=10)
    for i in range(4):
        tel.record({"i": i})
    assert tel.last_seq == 4
    assert [r["i"] for r in tel.since(2)] == [2, 3]
    assert tel.since(99) == []
    tel.record({"i": 4})
    assert [r["i"] for r in tel.since(4)] == [4]


def test_test_pattern_motion():
    p = TestPattern(duration_s=1.0)
    assert p.active() is False
    assert p.trackers(("hip",)) == []         # nothing before start
    p.start()
    assert p.active() is True
    tr = p.trackers(("hip", "chest", "r_foot", "l_foot", "r_knee", "l_knee"))
    assert len(tr) == 6
    hip = next(t for t in tr if t["name"] == "hip")
    assert 0.7 < hip["y"] < 1.3               # around hip height, bobbing
    time.sleep(1.2)
    assert p.active() is False                # duration expired


def test_telemetry_percentiles():
    tel = Telemetry()
    for i in range(100):
        tel.record({"infer_ms": i + 1, "solve_ms": 1.0, "e2e_ms": 0.0})
    p = tel.percentiles()
    assert p["infer_ms"]["p50"] == 51  # median of 1..100
    assert p["infer_ms"]["p99"] == 100  # index int(0.99*n)=99 -> largest value
    assert p["infer_ms"]["n"] == 100
    assert p["solve_ms"]["p50"] == 1.0
    assert "e2e_ms" not in p          # all-zero values are skipped
    assert "frame_ms" not in p        # not recorded here
