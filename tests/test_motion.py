"""Unit tests for motion predictors, interpolators, and MotionEngine."""

import time
import numpy as np
import pytest

from mlbodytracking.solve.skeleton import TrackerPose
from mlbodytracking.solve.motion import (
    LinearEmaPredictor,
    DampedTaylorPredictor,
    KalmanPredictor,
    PassthroughPredictor,
    HermiteSlerpInterpolator,
    DeadReckoningInterpolator,
    LerpInterpolator,
    MotionEngine,
    HighRateEmitter,
    build_predictor,
    build_interpolator,
)


def _make_pose(name: str, x: float, y: float, z: float) -> TrackerPose:
    return TrackerPose(name, np.array([x, y, z]), np.array([0.0, 0.0, 0.0, 1.0]))


def test_linear_ema_predictor():
    pred = LinearEmaPredictor(alpha=0.5)
    p0 = np.array([0.0, 1.0, 0.0])
    p1 = np.array([0.1, 1.0, 0.0])
    q = np.array([0.0, 0.0, 0.0, 1.0])

    pred.update("hip", p0, q, t=0.0)
    pred.update("hip", p1, q, t=0.1)  # v_x ~ 1.0 m/s

    # Predict 50ms ahead
    pred_pos, pred_quat = pred.predict("hip", p1, q, now=0.1, horizon_s=0.05, damping=1.0)
    assert pred_pos[0] > p1[0]  # advanced forward along x
    assert abs(pred_pos[0] - 0.15) < 0.02


def test_damped_taylor_predictor():
    pred = DampedTaylorPredictor()
    p0 = np.array([0.0, 0.0, 0.0])
    p1 = np.array([0.05, 0.0, 0.0])
    p2 = np.array([0.15, 0.0, 0.0])  # accelerating
    q = np.array([0.0, 0.0, 0.0, 1.0])

    pred.update("hand", p0, q, t=0.0)
    pred.update("hand", p1, q, t=0.1)
    pred.update("hand", p2, q, t=0.2)

    pred_pos, _ = pred.predict("hand", p2, q, now=0.2, horizon_s=0.05, damping=0.9)
    assert pred_pos[0] > p2[0]


def test_kalman_predictor():
    pred = KalmanPredictor()
    q = np.array([0.0, 0.0, 0.0, 1.0])
    # Constant velocity: x(t) = 1.0 * t over 25 steps (~0.8s)
    for i in range(25):
        t = i * 0.033
        pos = np.array([1.0 * t, 0.0, 0.0])
        pred.update("foot", pos, q, t=t)

    now = 24 * 0.033
    cur_pos = np.array([1.0 * now, 0.0, 0.0])
    pred_pos, _ = pred.predict("foot", cur_pos, q, now=now, horizon_s=0.05, damping=1.0)
    assert pred_pos[0] > cur_pos[0]
    # Prediction with v ~ 1.0 m/s should advance by ~0.05 m
    assert abs((pred_pos[0] - cur_pos[0]) - 0.05) < 0.02


def test_hermite_slerp_interpolator():
    interp = HermiteSlerpInterpolator()
    pred = PassthroughPredictor()
    q = np.array([0.0, 0.0, 0.0, 1.0])

    interp.push("hip", np.array([0.0, 1.0, 0.0]), q, t=0.0)
    interp.push("hip", np.array([1.0, 1.0, 0.0]), q, t=1.0)

    # Sample exactly midway at t = 0.5
    pos_mid, quat_mid = interp.sample("hip", now=0.5, predictor=pred, horizon_s=0.0, damping=1.0)
    assert abs(pos_mid[0] - 0.5) < 0.02
    assert abs(pos_mid[1] - 1.0) < 0.01


def test_motion_engine_update_and_sample():
    engine = MotionEngine(
        predict_method="linear_ema",
        interp_method="hermite_slerp",
        predict_ms=30.0,
        interp_rate_hz=90,
    )

    t0 = 100.0
    poses1 = [_make_pose("hip", 0.0, 1.0, 0.0), _make_pose("head", 0.0, 1.7, 0.0)]
    engine.update_observation(poses1, t=t0)

    poses2 = [_make_pose("hip", 0.05, 1.0, 0.0), _make_pose("head", 0.05, 1.7, 0.0)]
    engine.update_observation(poses2, t=t0 + 0.033)

    # Sample at high rate
    sampled = engine.sample(t=t0 + 0.040)
    assert len(sampled) == 2
    hip = next(p for p in sampled if p.name == "hip")
    assert hip.position[0] > 0.0  # smooth interpolation forward


def test_high_rate_emitter_lifecycle():
    engine = MotionEngine(interp_rate_hz=100)
    engine.update_observation([_make_pose("hip", 0.0, 1.0, 0.0)], t=time.time())

    class MockSender:
        def __init__(self):
            self.sent_count = 0
        def send(self, trackers):
            self.sent_count += 1

    sender = MockSender()
    emitter = HighRateEmitter(motion_engine=engine, sender=sender)
    emitter.start()
    time.sleep(0.08)  # at 100 Hz, ~6-8 packets
    emitter.stop()
    assert sender.sent_count >= 3


def test_motion_engine_resets_after_long_gap():
    engine = MotionEngine(predict_method="linear_ema", interp_method="hermite_slerp", predict_ms=50.0)
    engine.update_observation([_make_pose("hip", 0.0, 1.0, 0.0)], t=10.0)
    engine.update_observation([_make_pose("hip", 0.2, 1.0, 0.0)], t=10.1)
    # Gap > 1.0s: person re-acquired at x=1.5 should not extrapolate from old x=0.2 velocity
    engine.update_observation([_make_pose("hip", 1.5, 1.0, 0.0)], t=12.0)
    sampled = engine.sample(t=12.01)
    assert abs(sampled[0].position[0] - 1.5) < 1e-6


def test_motion_engine_freeze_holds_pose_and_ignores_updates():
    engine = MotionEngine(predict_method="none", interp_method="lerp", predict_ms=0.0)
    now = time.time()
    engine.update_observation([_make_pose("hip", 0.25, 1.0, 2.0)], t=now)
    assert engine.set_frozen(True) is True

    # New observations while frozen must not alter the sampled pose
    engine.update_observation([_make_pose("hip", 9.9, 1.0, 2.0)], t=now + 0.05)
    frozen_sample = engine.sample(t=now + 0.1)
    assert frozen_sample[0].position[0] == pytest.approx(0.25)

    assert engine.set_frozen(False) is False
    engine.update_observation([_make_pose("hip", 0.75, 1.0, 2.0)], t=now + 0.2)
    live_sample = engine.sample(t=now + 0.21)
    assert live_sample[0].position[0] == pytest.approx(0.75)
