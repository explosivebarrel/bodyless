"""Modular motion prediction, high-rate interpolation, and state estimation.

Supports decoupled high-rate output (60-144 Hz) from lower-rate camera inference (25-30 FPS).
Predictors:
  - 'none': Passthrough
  - 'linear_ema': EMA velocity and angular velocity extrapolation
  - 'damped_taylor': 2nd-order kinematic Taylor expansion (v + 0.5*a*dt^2) with damping
  - 'kalman': Kinematic Kalman Filter (state: pos, vel, acc)
Interpolators:
  - 'hermite_slerp': Cubic Hermite spline for positions + SLERP for orientations
  - 'dead_reckoning': Continuous velocity integration with exponential catch-up
  - 'lerp': Linear position LERP + SLERP rotation
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as R

from .skeleton import TrackerPose

log = logging.getLogger(__name__)

MAX_HORIZON_S = 0.10      # never predict further than 100 ms ahead
MAX_SHIFT_M = 0.35        # clamp per-frame extrapolated displacement
MAX_ANG_VEL = 10.0        # rad/s sanity cap (faster than this is noise)


# ==============================================================================
# 1. MOTION PREDICTORS
# ==============================================================================

class BasePredictor(ABC):
    @abstractmethod
    def reset(self) -> None:
        pass

    @abstractmethod
    def update(self, name: str, pos: np.ndarray, quat: np.ndarray, t: float) -> None:
        pass

    @abstractmethod
    def predict(self, name: str, pos: np.ndarray, quat: np.ndarray,
                now: float, horizon_s: float, damping: float) -> tuple[np.ndarray, np.ndarray]:
        pass


class PassthroughPredictor(BasePredictor):
    def reset(self) -> None: pass
    def update(self, name: str, pos: np.ndarray, quat: np.ndarray, t: float) -> None: pass
    def predict(self, name: str, pos: np.ndarray, quat: np.ndarray,
                now: float, horizon_s: float, damping: float) -> tuple[np.ndarray, np.ndarray]:
        return pos, quat


class LinearEmaPredictor(BasePredictor):
    """EMA-smoothed velocity and angular velocity extrapolation."""

    def __init__(self, alpha: float = 0.45) -> None:
        self.alpha = alpha
        self._prev: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        self._vel: dict[str, np.ndarray] = {}
        self._w: dict[str, np.ndarray] = {}

    def reset(self) -> None:
        self._prev.clear()
        self._vel.clear()
        self._w.clear()

    def update(self, name: str, pos: np.ndarray, quat: np.ndarray, t: float) -> None:
        prev = self._prev.get(name)
        if prev is not None:
            dt = t - prev[2]
            if 0.001 < dt < 0.25:
                v_inst = (pos - prev[0]) / dt
                v = self._vel.get(name)
                v = v_inst if v is None else v + self.alpha * (v_inst - v)
                self._vel[name] = v

                # Angular velocity
                rel = R.from_quat(quat) * R.from_quat(prev[1]).inv()
                w_inst = rel.as_rotvec() / dt
                w = self._w.get(name)
                w = w_inst if w is None else w + self.alpha * (w_inst - w)
                nw = float(np.linalg.norm(w))
                if nw > MAX_ANG_VEL:
                    w = w / nw * MAX_ANG_VEL
                self._w[name] = w
        self._prev[name] = (pos, quat, t)

    def predict(self, name: str, pos: np.ndarray, quat: np.ndarray,
                now: float, horizon_s: float, damping: float) -> tuple[np.ndarray, np.ndarray]:
        if horizon_s <= 0:
            return pos, quat
        h = min(horizon_s, MAX_HORIZON_S)
        decay = math.exp(-max(0.0, 1.0 - damping) * 5.0 * h)

        v = self._vel.get(name)
        new_pos = pos.copy()
        if v is not None:
            shift = v * h * decay
            n = float(np.linalg.norm(shift))
            if n > MAX_SHIFT_M:
                shift = shift / n * MAX_SHIFT_M
            new_pos = pos + shift

        w = self._w.get(name)
        new_quat = quat.copy()
        if w is not None:
            w_scaled = w * h * decay
            new_quat = (R.from_rotvec(w_scaled) * R.from_quat(quat)).as_quat()

        return new_pos, new_quat


class DampedTaylorPredictor(BasePredictor):
    """2nd-order kinematic extrapolation (velocity + acceleration) with damping."""

    def __init__(self, alpha_v: float = 0.5, alpha_a: float = 0.3) -> None:
        self.alpha_v = alpha_v
        self.alpha_a = alpha_a
        self._prev: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        self._vel: dict[str, np.ndarray] = {}
        self._acc: dict[str, np.ndarray] = {}
        self._w: dict[str, np.ndarray] = {}

    def reset(self) -> None:
        self._prev.clear()
        self._vel.clear()
        self._acc.clear()
        self._w.clear()

    def update(self, name: str, pos: np.ndarray, quat: np.ndarray, t: float) -> None:
        prev = self._prev.get(name)
        if prev is not None:
            dt = t - prev[2]
            if 0.001 < dt < 0.25:
                v_inst = (pos - prev[0]) / dt
                old_v = self._vel.get(name, v_inst)
                v = old_v + self.alpha_v * (v_inst - old_v)

                a_inst = (v - old_v) / dt
                a = self._acc.get(name)
                a = a_inst if a is None else a + self.alpha_a * (a_inst - a)

                # Clamp acceleration to realistic human threshold (20 m/s^2 ~ 2g)
                na = float(np.linalg.norm(a))
                if na > 20.0:
                    a = a / na * 20.0

                self._vel[name] = v
                self._acc[name] = a

                # Angular velocity
                rel = R.from_quat(quat) * R.from_quat(prev[1]).inv()
                w_inst = rel.as_rotvec() / dt
                w = self._w.get(name)
                w = w_inst if w is None else w + self.alpha_v * (w_inst - w)
                nw = float(np.linalg.norm(w))
                if nw > MAX_ANG_VEL:
                    w = w / nw * MAX_ANG_VEL
                self._w[name] = w
        self._prev[name] = (pos, quat, t)

    def predict(self, name: str, pos: np.ndarray, quat: np.ndarray,
                now: float, horizon_s: float, damping: float) -> tuple[np.ndarray, np.ndarray]:
        if horizon_s <= 0:
            return pos, quat
        h = min(horizon_s, MAX_HORIZON_S)
        # Stronger decay for acceleration than velocity
        v_decay = math.exp(-max(0.0, 1.0 - damping) * 4.0 * h)
        a_decay = math.exp(-max(0.0, 1.0 - damping) * 12.0 * h)

        v = self._vel.get(name, np.zeros(3))
        a = self._acc.get(name, np.zeros(3))

        shift = (v * h * v_decay) + (0.5 * a * (h**2) * a_decay)
        n = float(np.linalg.norm(shift))
        if n > MAX_SHIFT_M:
            shift = shift / n * MAX_SHIFT_M
        new_pos = pos + shift

        w = self._w.get(name)
        new_quat = quat.copy()
        if w is not None:
            w_scaled = w * h * v_decay
            new_quat = (R.from_rotvec(w_scaled) * R.from_quat(quat)).as_quat()

        return new_pos, new_quat


class KalmanTracker1D:
    """Constant-acceleration kinematic Kalman Filter for a single spatial axis."""

    def __init__(self, q_acc: float = 12.0, r_pos: float = 0.0004) -> None:
        self.x = np.zeros(3)  # [pos, vel, acc]
        self.P = np.diag([0.01, 1.0, 10.0])
        self.q_acc = q_acc
        self.r_pos = r_pos
        self.initialized = False

    def init(self, pos: float) -> None:
        self.x = np.array([pos, 0.0, 0.0])
        self.P = np.diag([self.r_pos, 1.0, 5.0])
        self.initialized = True

    def update(self, z: float, dt: float) -> None:
        if not self.initialized:
            self.init(z)
            return
        if dt <= 0:
            return

        # F: State transition
        F = np.array([
            [1.0, dt, 0.5 * dt**2],
            [0.0, 1.0, dt],
            [0.0, 0.0, 1.0],
        ])

        # Process noise covariance Q (continuous white noise acceleration model)
        q = self.q_acc
        Q = q * np.array([
            [dt**5 / 20.0, dt**4 / 8.0, dt**3 / 6.0],
            [dt**4 / 8.0,  dt**3 / 3.0, dt**2 / 2.0],
            [dt**3 / 6.0,  dt**2 / 2.0, dt],
        ])

        # Predict
        x_pred = F @ self.x
        P_pred = F @ self.P @ F.T + Q

        # Measurement update (H = [1, 0, 0])
        y = z - x_pred[0]
        S = P_pred[0, 0] + self.r_pos
        K = P_pred[:, 0] / S

        self.x = x_pred + K * y
        self.P = (np.eye(3) - np.outer(K, np.array([1.0, 0.0, 0.0]))) @ P_pred

    def predict_ahead(self, h: float, damping: float) -> float:
        if not self.initialized:
            return 0.0
        decay = math.exp(-max(0.0, 1.0 - damping) * 5.0 * h)
        return float(self.x[0] + (self.x[1] * h + 0.5 * self.x[2] * (h**2)) * decay)


class KalmanPredictor(BasePredictor):
    """Kinematic Kalman Filter per tracker (positions & rotation velocity)."""

    def __init__(self) -> None:
        self._pos_kf: dict[str, list[KalmanTracker1D]] = {}
        self._prev_t: dict[str, float] = {}
        self._rot_ema: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # name -> (prev_quat, w)

    def reset(self) -> None:
        self._pos_kf.clear()
        self._prev_t.clear()
        self._rot_ema.clear()

    def update(self, name: str, pos: np.ndarray, quat: np.ndarray, t: float) -> None:
        prev_t = self._prev_t.get(name)
        dt = t - prev_t if prev_t is not None else 0.033
        dt = min(max(dt, 0.001), 0.25)

        if name not in self._pos_kf:
            self._pos_kf[name] = [KalmanTracker1D(), KalmanTracker1D(), KalmanTracker1D()]
            for axis in range(3):
                self._pos_kf[name][axis].init(float(pos[axis]))
        else:
            for axis in range(3):
                self._pos_kf[name][axis].update(float(pos[axis]), dt)

        # Angular velocity EMA for rotations
        rot_state = self._rot_ema.get(name)
        if rot_state is not None:
            prev_quat, prev_w = rot_state
            rel = R.from_quat(quat) * R.from_quat(prev_quat).inv()
            w_inst = rel.as_rotvec() / dt
            w = prev_w + 0.45 * (w_inst - prev_w)
            nw = float(np.linalg.norm(w))
            if nw > MAX_ANG_VEL:
                w = w / nw * MAX_ANG_VEL
            self._rot_ema[name] = (quat, w)
        else:
            self._rot_ema[name] = (quat, np.zeros(3))

        self._prev_t[name] = t

    def predict(self, name: str, pos: np.ndarray, quat: np.ndarray,
                now: float, horizon_s: float, damping: float) -> tuple[np.ndarray, np.ndarray]:
        if horizon_s <= 0 or name not in self._pos_kf:
            return pos, quat
        h = min(horizon_s, MAX_HORIZON_S)
        kfs = self._pos_kf[name]
        pred_pos = np.array([kfs[0].predict_ahead(h, damping),
                             kfs[1].predict_ahead(h, damping),
                             kfs[2].predict_ahead(h, damping)])
        shift = pred_pos - pos
        n = float(np.linalg.norm(shift))
        if n > MAX_SHIFT_M:
            pred_pos = pos + (shift / n * MAX_SHIFT_M)

        rot_state = self._rot_ema.get(name)
        new_quat = quat.copy()
        if rot_state is not None:
            _, w = rot_state
            decay = math.exp(-max(0.0, 1.0 - damping) * 5.0 * h)
            w_scaled = w * h * decay
            new_quat = (R.from_rotvec(w_scaled) * R.from_quat(quat)).as_quat()

        return pred_pos, new_quat


def build_predictor(name: str) -> BasePredictor:
    """Factory for motion predictors."""
    n = (name or "").strip().lower()
    if n in ("kalman", "ekf"):
        return KalmanPredictor()
    if n in ("damped_taylor", "taylor", "accel"):
        return DampedTaylorPredictor()
    if n in ("linear_ema", "linear", "ema"):
        return LinearEmaPredictor()
    return PassthroughPredictor()


# ==============================================================================
# 2. POSE INTERPOLATORS
# ==============================================================================

class Keyframe:
    __slots__ = ("t", "pos", "quat", "vel")

    def __init__(self, t: float, pos: np.ndarray, quat: np.ndarray, vel: np.ndarray) -> None:
        self.t = t
        self.pos = pos
        self.quat = quat
        self.vel = vel


class BaseInterpolator(ABC):
    @abstractmethod
    def reset(self) -> None:
        pass

    @abstractmethod
    def push(self, name: str, pos: np.ndarray, quat: np.ndarray, t: float) -> None:
        pass

    @abstractmethod
    def sample(self, name: str, now: float, predictor: BasePredictor,
               horizon_s: float, damping: float) -> tuple[np.ndarray, np.ndarray]:
        pass


class HermiteSlerpInterpolator(BaseInterpolator):
    """Cubic Hermite Spline for position + SLERP for orientation."""

    def __init__(self) -> None:
        self._history: dict[str, list[Keyframe]] = {}

    def reset(self) -> None:
        self._history.clear()

    def push(self, name: str, pos: np.ndarray, quat: np.ndarray, t: float) -> None:
        hist = self._history.setdefault(name, [])
        v = np.zeros(3)
        if hist:
            prev = hist[-1]
            dt = t - prev.t
            if dt > 0.001:
                v = (pos - prev.pos) / dt
                if len(hist) == 1 and np.all(prev.vel == 0):
                    prev.vel = v.copy()
        hist.append(Keyframe(t, pos, quat, v))
        if len(hist) > 4:
            hist.pop(0)

    def sample(self, name: str, now: float, predictor: BasePredictor,
               horizon_s: float, damping: float) -> tuple[np.ndarray, np.ndarray]:
        hist = self._history.get(name)
        if not hist:
            return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])
        if len(hist) == 1:
            p, q = hist[0].pos, hist[0].quat
            return predictor.predict(name, p, q, now, horizon_s, damping)

        k0 = hist[-2]
        k1 = hist[-1]
        dt = k1.t - k0.t

        if dt <= 0.0001:
            return predictor.predict(name, k1.pos, k1.quat, now, horizon_s, damping)

        u = (now - k0.t) / dt

        if u <= 0.0:
            return k0.pos, k0.quat
        elif u <= 1.0:
            # Hermite cubic polynomial for position
            u2 = u * u
            u3 = u2 * u
            h00 = 2.0 * u3 - 3.0 * u2 + 1.0
            h10 = u3 - 2.0 * u2 + u
            h01 = -2.0 * u3 + 3.0 * u2
            h11 = u3 - u2

            interp_pos = h00 * k0.pos + h10 * dt * k0.vel + h01 * k1.pos + h11 * dt * k1.vel

            # Slerp for orientation
            r0 = R.from_quat(k0.quat)
            r1 = R.from_quat(k1.quat)
            # Shortest-path check
            if np.dot(k0.quat, k1.quat) < 0:
                k1_quat = -k1.quat
                r1 = R.from_quat(k1_quat)
            rel = r1 * r0.inv()
            rotvec = rel.as_rotvec() * u
            interp_quat = (R.from_rotvec(rotvec) * r0).as_quat()

            if horizon_s > 0:
                return predictor.predict(name, interp_pos, interp_quat, now, horizon_s, damping)
            return interp_pos, interp_quat
        else:
            # Beyond latest keyframe -> extrapolate forward
            extra_dt = now - k1.t
            tot_horizon = horizon_s + extra_dt
            return predictor.predict(name, k1.pos, k1.quat, now, tot_horizon, damping)


class DeadReckoningInterpolator(BaseInterpolator):
    """Dead reckoning with smooth exponential catch-up on new observations."""

    def __init__(self, catchup_half_life_s: float = 0.015) -> None:
        self.half_life = catchup_half_life_s
        self._latest: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        self._offset: dict[str, tuple[np.ndarray, float]] = {}  # name -> (error_vec, offset_t)

    def reset(self) -> None:
        self._latest.clear()
        self._offset.clear()

    def push(self, name: str, pos: np.ndarray, quat: np.ndarray, t: float) -> None:
        self._latest[name] = (pos, quat, t)
        self._offset[name] = (np.zeros(3), t)

    def sample(self, name: str, now: float, predictor: BasePredictor,
               horizon_s: float, damping: float) -> tuple[np.ndarray, np.ndarray]:
        last = self._latest.get(name)
        if last is None:
            return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])
        pos, quat, t = last
        elapsed = now - t
        pred_pos, pred_quat = predictor.predict(name, pos, quat, now, horizon_s + elapsed, damping)
        return pred_pos, pred_quat


class LerpInterpolator(BaseInterpolator):
    """Linear position LERP + SLERP rotation between the last two keyframes."""

    def __init__(self) -> None:
        self._prev: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        self._cur: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    def reset(self) -> None:
        self._prev.clear()
        self._cur.clear()

    def push(self, name: str, pos: np.ndarray, quat: np.ndarray, t: float) -> None:
        if name in self._cur:
            self._prev[name] = self._cur[name]
        self._cur[name] = (pos, quat, t)

    def sample(self, name: str, now: float, predictor: BasePredictor,
               horizon_s: float, damping: float) -> tuple[np.ndarray, np.ndarray]:
        cur = self._cur.get(name)
        if cur is None:
            return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])
        prev = self._prev.get(name)
        if prev is None:
            return predictor.predict(name, cur[0], cur[1], now, horizon_s, damping)

        p0, q0, t0 = prev
        p1, q1, t1 = cur
        dt = t1 - t0
        if dt <= 0.0001:
            return predictor.predict(name, p1, q1, now, horizon_s, damping)

        u = (now - t0) / dt
        if u <= 1.0:
            pos = p0 + max(0.0, u) * (p1 - p0)
            if np.dot(q0, q1) < 0:
                q1 = -q1
            rel = (R.from_quat(q1) * R.from_quat(q0).inv()).as_rotvec() * max(0.0, u)
            quat = (R.from_rotvec(rel) * R.from_quat(q0)).as_quat()
            if horizon_s > 0:
                return predictor.predict(name, pos, quat, now, horizon_s, damping)
            return pos, quat
        else:
            return predictor.predict(name, p1, q1, now, horizon_s + (now - t1), damping)


def build_interpolator(name: str) -> BaseInterpolator:
    """Factory for pose interpolators."""
    n = (name or "").strip().lower()
    if n in ("dead_reckoning", "dr"):
        return DeadReckoningInterpolator()
    if n in ("lerp", "linear"):
        return LerpInterpolator()
    return HermiteSlerpInterpolator()


# ==============================================================================
# 3. MOTION ENGINE (ORCHESTRATOR)
# ==============================================================================

class MotionEngine:
    """Combines motion prediction, continuous interpolation, and state estimation.

    Thread-safe: observation updates from the camera pipeline can run concurrently
    with high-rate sampling from the output emitter loop.
    """

    def __init__(
        self,
        predict_method: str = "linear_ema",
        interp_method: str = "hermite_slerp",
        predict_ms: float = 35.0,
        damping: float = 0.85,
        interp_rate_hz: int = 90,
    ) -> None:
        self._lock = threading.Lock()
        self.predict_method = predict_method
        self.interp_method = interp_method
        self.predict_ms = predict_ms
        self.damping = damping
        self.interp_rate_hz = interp_rate_hz

        self.predictor: BasePredictor = build_predictor(predict_method)
        self.interpolator: BaseInterpolator = build_interpolator(interp_method)

        self._last_obs_time: float = 0.0
        self._last_trackers: list[TrackerPose] = []
        self._tracker_names: list[str] = []
        self._obs_count: int = 0
        self._sample_count: int = 0

    def configure(
        self,
        predict_method: str | None = None,
        interp_method: str | None = None,
        predict_ms: float | None = None,
        damping: float | None = None,
        interp_rate_hz: int | None = None,
    ) -> None:
        with self._lock:
            if predict_method is not None and predict_method != self.predict_method:
                self.predict_method = predict_method
                self.predictor = build_predictor(predict_method)
            if interp_method is not None and interp_method != self.interp_method:
                self.interp_method = interp_method
                self.interpolator = build_interpolator(interp_method)
            if predict_ms is not None:
                self.predict_ms = float(max(0.0, min(100.0, predict_ms)))
            if damping is not None:
                self.damping = float(max(0.0, min(1.0, damping)))
            if interp_rate_hz is not None:
                self.interp_rate_hz = int(interp_rate_hz)

    def reset(self) -> None:
        with self._lock:
            self.predictor.reset()
            self.interpolator.reset()
            self._last_obs_time = 0.0
            self._last_trackers.clear()
            self._tracker_names.clear()

    def update_observation(self, trackers: list[TrackerPose], t: float | None = None) -> None:
        """Push a newly solved pose observation from the camera pipeline."""
        now = t if t is not None else time.time()
        with self._lock:
            self._last_obs_time = now
            self._last_trackers = trackers
            self._tracker_names = [tp.name for tp in trackers]
            self._obs_count += 1
            for tp in trackers:
                self.predictor.update(tp.name, np.array(tp.position), np.array(tp.quat_xyzw), now)
                self.interpolator.push(tp.name, np.array(tp.position), np.array(tp.quat_xyzw), now)

    def sample(self, t: float | None = None) -> list[TrackerPose]:
        """Sample continuous pose at high rate (e.g. 60-144 Hz)."""
        now = t if t is not None else time.time()
        with self._lock:
            if not self._last_trackers:
                return []
            # If observation is older than 0.75s, tracking is lost — don't invent flying poses
            if (now - self._last_obs_time) > 0.75:
                return self._last_trackers

            horizon_s = self.predict_ms / 1000.0
            self._sample_count += 1
            out = []
            for tp in self._last_trackers:
                pos, quat = self.interpolator.sample(
                    tp.name, now, self.predictor, horizon_s, self.damping
                )
                out.append(TrackerPose(name=tp.name, position=pos, quat_xyzw=quat))
            return out


# ==============================================================================
# 4. HIGH-RATE EMITTER LOOP
# ==============================================================================

class HighRateEmitter:
    """Decoupled thread generating OSC / SteamVR / SlimeVR packets at target Hz (60-144 Hz)."""

    def __init__(
        self,
        motion_engine: MotionEngine,
        sender: Any = None,
        steamvr: Any = None,
        slimevr: Any = None,
    ) -> None:
        self.motion_engine = motion_engine
        self.sender = sender
        self.steamvr = steamvr
        self.slimevr = slimevr
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._actual_hz: float = 0.0
        self._last_emit_t: float = 0.0
        self._emitted_packets: int = 0
        self._last_interp_ms: float = 0.0
        self._last_osc_ms: float | None = None
        self._last_slimevr_ms: float | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="high_rate_emitter", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None

    def _run(self) -> None:
        is_win = os.name == "nt"
        if is_win:
            try:
                import ctypes
                ctypes.windll.winmm.timeBeginPeriod(1)
            except Exception:
                pass

        try:
            last_t = time.perf_counter()
            count = 0
            hz_acc_t = 0.0
            next_tick = last_t

            while not self._stop.is_set():
                hz = self.motion_engine.interp_rate_hz
                if hz <= 0:
                    time.sleep(0.05)
                    next_tick = time.perf_counter()
                    hz_acc_t = 0.0
                    continue

                interval = 1.0 / hz
                now = time.time()
                t_now_p = time.perf_counter()

                # Sample smooth pose from motion engine
                t_sample = time.perf_counter()
                trackers = self.motion_engine.sample(now)
                self._last_interp_ms = round((time.perf_counter() - t_sample) * 1000.0, 2)

                if trackers:
                    if self.sender:
                        t_osc = time.perf_counter()
                        self.sender.send([t for t in trackers if not t.name.endswith("_ankle")])
                        self._last_osc_ms = round((time.perf_counter() - t_osc) * 1000.0, 2)
                    if self.slimevr:
                        t_sli = time.perf_counter()
                        self.slimevr.update(trackers, now)
                        self._last_slimevr_ms = round((time.perf_counter() - t_sli) * 1000.0, 2)
                    self._emitted_packets += 1

                if hz_acc_t == 0.0:
                    hz_acc_t = t_now_p
                    count = 0
                else:
                    count += 1
                    dt_acc = t_now_p - hz_acc_t
                    if dt_acc >= 1.0:
                        self._actual_hz = round(count / dt_acc, 1)
                        count = 0
                        hz_acc_t = t_now_p

                # Drift-free fixed cadence calculation
                next_tick += interval
                cur_t = time.perf_counter()
                if cur_t - next_tick > 2.0 * interval:
                    next_tick = cur_t + interval

                while not self._stop.is_set():
                    rem = next_tick - time.perf_counter()
                    if rem <= 0:
                        break
                    if rem > 0.002:
                        time.sleep(rem - 0.0012)
                    elif rem > 0.0005:
                        time.sleep(0)
                    else:
                        pass
        finally:
            if is_win:
                try:
                    import ctypes
                    ctypes.windll.winmm.timeEndPeriod(1)
                except Exception:
                    pass

    @property
    def actual_hz(self) -> float:
        return self._actual_hz

    @property
    def emitted_packets(self) -> int:
        return self._emitted_packets

    def stats(self) -> dict[str, Any]:
        return {
            "actual_hz": self._actual_hz,
            "emitted_packets": self._emitted_packets,
            "interp_ms": self._last_interp_ms,
            "osc_ms": self._last_osc_ms,
            "slimevr_ms": self._last_slimevr_ms,
        }
