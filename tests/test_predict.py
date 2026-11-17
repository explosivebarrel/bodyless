"""Predictive compensation: extrapolation, rotation, clamps, disable."""

import numpy as np

from mlbodytracking.solve.predict import (
    MAX_SHIFT_M, PosePredictor)
from mlbodytracking.solve.skeleton import TrackerPose


def _tp(name, pos, quat=(0.0, 0.0, 0.0, 1.0)):
    return TrackerPose(name, np.array(pos, dtype=float),
                       np.array(quat, dtype=float))


def test_disabled_is_passthrough_but_tracks_history():
    p = PosePredictor()
    t = _tp("hip", [0.1, 1.0, 0.0])
    out = p.apply([t], now=1.0, predict_ms=0.0)
    assert out[0].position[0] == 0.1  # nothing added
    # second frame still passthrough
    t2 = _tp("hip", [0.2, 1.0, 0.0])
    out2 = p.apply([t2], now=1.033, predict_ms=0.0)
    assert out2[0].position[0] == 0.2


def test_linear_motion_extrapolates_forward():
    p = PosePredictor()
    # 1 m/s along x, 30 fps cadence
    p.apply([_tp("hip", [0.0, 1.0, 2.0])], now=1.0, predict_ms=0)
    out = p.apply([_tp("hip", [0.0333, 1.0, 2.0])], now=1.0333,
                  predict_ms=20.0)
    # measured velocity ~1 m/s, horizon 20 ms -> +~0.02 m
    assert 0.045 < out[0].position[0] < 0.06


def test_stationary_tracker_does_not_drift():
    p = PosePredictor()
    p.apply([_tp("hip", [0.5, 1.0, 2.0])], now=1.0, predict_ms=0)
    out = p.apply([_tp("hip", [0.5, 1.0, 2.0])], now=1.033, predict_ms=20.0)
    assert np.linalg.norm(out[0].position - [0.5, 1.0, 2.0]) < 1e-6


def test_shift_is_clamped():
    p = PosePredictor(alpha=1.0)
    # teleport: instant velocity is huge
    p.apply([_tp("hip", [0.0, 1.0, 2.0])], now=1.0, predict_ms=0)
    out = p.apply([_tp("hip", [5.0, 1.0, 2.0])], now=1.033, predict_ms=20.0)
    shift = np.linalg.norm(out[0].position[:3] - np.array([5.0, 1.0, 2.0]))
    assert shift <= MAX_SHIFT_M + 1e-6


def test_rotation_extrapolates():
    p = PosePredictor(alpha=1.0)
    # 90 deg/s spin about Y: 3 deg per 33ms frame
    q0 = (0.0, 0.0, 0.0, 1.0)
    q1 = (0.0, np.sin(np.deg2rad(1.5)), 0.0, np.cos(np.deg2rad(1.5)))
    p.apply([_tp("hip", [0.0, 1.0, 0.0], q0)], now=1.0, predict_ms=0)
    out = p.apply([_tp("hip", [0.0, 1.0, 0.0], q1)], now=1.0333,
                  predict_ms=20.0)
    yaw = 2 * np.arctan2(out[0].quat_xyzw[1], out[0].quat_xyzw[3])
    # 3 deg measured + 20 ms * 90 deg/s = 1.8 deg -> 4.8 deg total
    assert 4.3 < np.rad2deg(yaw) < 5.3


def test_history_updated_on_disabled_frames():
    p = PosePredictor()
    p.apply([_tp("hip", [0.0, 1.0, 0.0])], now=1.0, predict_ms=0)
    p.apply([_tp("hip", [1.0, 1.0, 0.0])], now=2.0, predict_ms=0)
    out = p.apply([_tp("hip", [1.033, 1.0, 0.0])], now=2.033, predict_ms=20.0)
    # velocity computed from the disabled frames' history
    assert out[0].position[0] > 1.033
