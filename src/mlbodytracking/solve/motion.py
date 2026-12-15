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


def _apply_vel_deadband(v: np.ndarray, v_min: float = 0.015, v_max: float = 0.040) -> np.ndarray:
    """Suppresses stationary tracker vibration while preserving fluid motion."""
    nv = float(np.linalg.norm(v))
    if nv < v_min:
        return np.zeros_like(v)
    if nv >= v_max:
        return v
    t = (nv - v_min) / (v_max - v_min)
    return v * (t * t * (3.0 - 2.0 * t))


def _apply_ang_deadband(w: np.ndarray, w_min: float = 0.05, w_max: float = 0.15) -> np.ndarray:
    """Suppresses stationary orientation jitter while preserving fluid rotations."""
    nw = float(np.linalg.norm(w))
    if nw < w_min:
        return np.zeros_like(w)
    if nw >= w_max:
        return w
    t = (nw - w_min) / (w_max - w_min)
    return w * (t * t * (3.0 - 2.0 * t))


def _update_ang_vel(
    prev_quat: np.ndarray,
    quat: np.ndarray,
    dt: float,
    prev_w: np.ndarray | None,
    alpha: float,
) -> np.ndarray:
    """Compute EMA-smoothed, clamped angular velocity vector from two quaternions."""
    rel = R.from_quat(quat) * R.from_quat(prev_quat).inv()
    w_inst = rel.as_rotvec() / dt
    w = w_inst if prev_w is None else prev_w + alpha * (w_inst - prev_w)
    nw = float(np.linalg.norm(w))
    if nw > MAX_ANG_VEL:
        w = w / nw * MAX_ANG_VEL
    return w


def _predict_quat(
    quat: np.ndarray,
    w: np.ndarray | None,
    horizon_s: float,
    decay: float,
) -> np.ndarray:
    """Extrapolate orientation quaternion forward along angular velocity with deadband."""
    if w is None:
        return quat.copy()
    w_scaled = _apply_ang_deadband(w) * horizon_s * decay
    return (R.from_rotvec(w_scaled) * R.from_quat(quat)).as_quat()


def _smooth_catchup(
    curr_map: dict[str, tuple[np.ndarray, np.ndarray]],
    last_t_map: dict[str, float],
    name: str,
    target_pos: np.ndarray,
    target_quat: np.ndarray,
    now: float,
    tau: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Critically damped exponential + SLERP catch-up preventing boundary snaps."""
    if name not in curr_map:
        curr_map[name] = (target_pos.copy(), target_quat.copy())
        last_t_map[name] = now
        return target_pos, target_quat

    curr_p, curr_q = curr_map[name]
    dt_s = max(0.001, min(0.1, now - last_t_map.get(name, now)))
    last_t_map[name] = now

    alpha = float(np.clip(1.0 - math.exp(-dt_s / tau), 0.02, 1.0))
    new_p = curr_p + alpha * (target_pos - curr_p)

    q1 = -target_quat if np.dot(curr_q, target_quat) < 0 else target_quat
    rel = R.from_quat(q1) * R.from_quat(curr_q).inv()
    new_q = (R.from_rotvec(rel.as_rotvec() * alpha) * R.from_quat(curr_q)).as_quat()

    curr_map[name] = (new_p, new_q)
    return new_p, new_q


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

                self._w[name] = _update_ang_vel(prev[1], quat, dt, self._w.get(name), self.alpha)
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
            v_eff = _apply_vel_deadband(v)
            shift = v_eff * h * decay
            n = float(np.linalg.norm(shift))
            if n > MAX_SHIFT_M:
                shift = shift / n * MAX_SHIFT_M
            new_pos = pos + shift

        new_quat = _predict_quat(quat, self._w.get(name), h, decay)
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

                self._w[name] = _update_ang_vel(prev[1], quat, dt, self._w.get(name), self.alpha_v)
        self._prev[name] = (pos, quat, t)

    def predict(self, name: str, pos: np.ndarray, quat: np.ndarray,
                now: float, horizon_s: float, damping: float) -> tuple[np.ndarray, np.ndarray]:
        if horizon_s <= 0:
            return pos, quat
        h = min(horizon_s, MAX_HORIZON_S)
        # Stronger decay for acceleration than velocity
        v_decay = math.exp(-max(0.0, 1.0 - damping) * 4.0 * h)
        a_decay = math.exp(-max(0.0, 1.0 - damping) * 12.0 * h)

        v = _apply_vel_deadband(self._vel.get(name, np.zeros(3)))
        a = self._acc.get(name, np.zeros(3))

        shift = (v * h * v_decay) + (0.5 * a * (h**2) * a_decay)
        n = float(np.linalg.norm(shift))
        if n > MAX_SHIFT_M:
            shift = shift / n * MAX_SHIFT_M
        new_pos = pos + shift

        new_quat = _predict_quat(quat, self._w.get(name), h, v_decay)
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
            self._rot_ema[name] = (quat, _update_ang_vel(prev_quat, quat, dt, prev_w, 0.45))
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
        shift = _apply_vel_deadband(shift, v_min=0.001, v_max=0.004)
        n = float(np.linalg.norm(shift))
        if n > MAX_SHIFT_M:
            pred_pos = pos + (shift / n * MAX_SHIFT_M)
        else:
            pred_pos = pos + shift

        rot_state = self._rot_ema.get(name)
        decay = math.exp(-max(0.0, 1.0 - damping) * 5.0 * h)
        new_quat = _predict_quat(quat, rot_state[1] if rot_state is not None else None, h, decay)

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
    """Cubic Hermite Spline for position + SLERP for orientation with buffer-delay lookahead."""

    def __init__(self, tau: float = 0.035) -> None:
        self.tau = tau
        self._history: dict[str, list[Keyframe]] = {}
        self._curr: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._last_sample_t: dict[str, float] = {}

    def reset(self) -> None:
        self._history.clear()
        self._curr.clear()
        self._last_sample_t.clear()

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
        dt = max(0.001, k1.t - k0.t)

        if now <= k1.t:
            # Replay or unit test within historical frame bounds
            u = (now - k0.t) / dt
            buffer_delay = 0.0
        else:
            # Real-time streaming: now > k1.t
            # Buffer by observation interval so t_interp smoothly traverses [k0.t, k1.t]
            buffer_delay = min(0.100, max(0.020, dt))
            t_interp = now - buffer_delay
            u = (t_interp - k0.t) / dt

        if u <= 0.0:
            target_pos, target_quat = k0.pos.copy(), k0.quat.copy()
        elif u <= 1.0:
            u2 = u * u
            u3 = u2 * u
            h00 = 2.0 * u3 - 3.0 * u2 + 1.0
            h10 = u3 - 2.0 * u2 + u
            h01 = -2.0 * u3 + 3.0 * u2
            h11 = u3 - u2

            target_pos = h00 * k0.pos + h10 * dt * k0.vel + h01 * k1.pos + h11 * dt * k1.vel

            r0 = R.from_quat(k0.quat)
            r1 = R.from_quat(k1.quat)
            if np.dot(k0.quat, k1.quat) < 0:
                k1_quat = -k1.quat
                r1 = R.from_quat(k1_quat)
            rel = r1 * r0.inv()
            rotvec = rel.as_rotvec() * u
            target_quat = (R.from_rotvec(rotvec) * r0).as_quat()
        else:
            # Beyond buffer delay: extrapolate forward continuously along k1.vel
            extra = t_interp - k1.t if now > k1.t else now - k1.t
            target_pos = k1.pos + k1.vel * min(extra, 0.100)
            target_quat = k1.quat.copy()

        # Add lookahead prediction to cancel buffer delay + apply user predict_ms
        tot_horizon = horizon_s + buffer_delay
        pred_pos, pred_quat = predictor.predict(name, target_pos, target_quat, now, tot_horizon, damping)

        # For static unit tests (where now <= k1.t and buffer_delay == 0.0), return directly
        if buffer_delay == 0.0:
            return pred_pos, pred_quat

        return _smooth_catchup(self._curr, self._last_sample_t, name, pred_pos, pred_quat, now, self.tau)


class DeadReckoningInterpolator(BaseInterpolator):
    """Dead reckoning with smooth continuous exponential catch-up on new observations.

    Zero buffer delay: smoothly converges to the predicted trajectory at high rate
    without snapping when new observations arrive.
    """

    def __init__(self, catchup_tau_s: float = 0.035) -> None:
        self.tau = catchup_tau_s
        self._latest: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        self._curr: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._last_sample_t: dict[str, float] = {}

    def reset(self) -> None:
        self._latest.clear()
        self._curr.clear()
        self._last_sample_t.clear()

    def push(self, name: str, pos: np.ndarray, quat: np.ndarray, t: float) -> None:
        self._latest[name] = (pos, quat, t)

    def sample(self, name: str, now: float, predictor: BasePredictor,
               horizon_s: float, damping: float) -> tuple[np.ndarray, np.ndarray]:
        last = self._latest.get(name)
        if last is None:
            return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])

        pos, quat, t = last
        elapsed = max(0.0, now - t)
        target_pos, target_quat = predictor.predict(name, pos, quat, now, horizon_s + elapsed, damping)
        return _smooth_catchup(self._curr, self._last_sample_t, name, target_pos, target_quat, now, self.tau)


class LerpInterpolator(BaseInterpolator):
    """Linear position LERP + SLERP rotation between the last two keyframes with buffer-delay lookahead."""

    def __init__(self, tau: float = 0.035) -> None:
        self.tau = tau
        self._prev: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        self._cur: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        self._curr: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._last_sample_t: dict[str, float] = {}

    def reset(self) -> None:
        self._prev.clear()
        self._cur.clear()
        self._curr.clear()
        self._last_sample_t.clear()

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
        dt = max(0.001, t1 - t0)

        if now <= t1:
            u = (now - t0) / dt
            buffer_delay = 0.0
        else:
            buffer_delay = min(0.100, max(0.020, dt))
            t_interp = now - buffer_delay
            u = (t_interp - t0) / dt

        if u <= 0.0:
            target_pos, target_quat = p0.copy(), q0.copy()
        elif u <= 1.0:
            target_pos = p0 + u * (p1 - p0)
            if np.dot(q0, q1) < 0:
                q1 = -q1
            rel = (R.from_quat(q1) * R.from_quat(q0).inv()).as_rotvec() * u
            target_quat = (R.from_rotvec(rel) * R.from_quat(q0)).as_quat()
        else:
            extra = t_interp - t1 if now > t1 else now - t1
            v = (p1 - p0) / dt
            target_pos = p1 + v * min(extra, 0.100)
            target_quat = q1.copy()

        tot_horizon = horizon_s + buffer_delay
        pred_pos, pred_quat = predictor.predict(name, target_pos, target_quat, now, tot_horizon, damping)

        if buffer_delay == 0.0:
            return pred_pos, pred_quat

        return _smooth_catchup(self._curr, self._last_sample_t, name, pred_pos, pred_quat, now, self.tau)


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
        self._frozen: bool = False
        self._frozen_trackers: list[TrackerPose] = []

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
            self._frozen = False
            self._frozen_trackers.clear()

    def set_frozen(self, frozen: bool, fallback_trackers: list[TrackerPose] | None = None) -> bool:
        """Freeze or unfreeze high-rate tracker output on the current interpolated pose."""
        now = time.time()
        with self._lock:
            if frozen:
                if not self._frozen:
                    snap = self._sample_unlocked(now) or list(self._last_trackers) or list(fallback_trackers or [])
                    self._frozen_trackers = [
                        TrackerPose(
                            tp.name,
                            np.array(tp.position, dtype=float),
                            np.array(tp.quat_xyzw, dtype=float) if tp.quat_xyzw is not None else None,
                        )
                        for tp in snap
                    ]
                    self._frozen = True
            else:
                self._frozen = False
                self._frozen_trackers.clear()
                # Reset timestamp so unfreezing does not compute a huge dt velocity spike
                self._last_obs_time = 0.0
                self.predictor.reset()
                self.interpolator.reset()
            return self._frozen

    def update_observation(self, trackers: list[TrackerPose], t: float | None = None) -> None:
        """Push a newly solved pose observation from the camera pipeline."""
        now = t if t is not None else time.time()
        with self._lock:
            if self._frozen:
                return
            # Drop stale history after long tracking gaps (>1.0s) so re-acquisition does not spike velocity
            if self._last_obs_time > 0.0 and (now - self._last_obs_time) > 1.0:
                self.predictor.reset()
                self.interpolator.reset()
            self._last_obs_time = now
            self._last_trackers = trackers
            self._tracker_names = [tp.name for tp in trackers]
            self._obs_count += 1
            for tp in trackers:
                self.predictor.update(tp.name, np.array(tp.position), np.array(tp.quat_xyzw), now)
                self.interpolator.push(tp.name, np.array(tp.position), np.array(tp.quat_xyzw), now)

    def _sample_unlocked(self, now: float) -> list[TrackerPose]:
        if not self._last_trackers:
            return []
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

    def sample(self, t: float | None = None) -> list[TrackerPose]:
        """Sample continuous pose at high rate (e.g. 60-144 Hz)."""
        now = t if t is not None else time.time()
        with self._lock:
            if self._frozen:
                return self._frozen_trackers
            return self._sample_unlocked(now)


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
        vmt: Any = None,
        openvr_native: Any = None,
        runtime: dict[str, Any] | None = None,
    ) -> None:
        self.motion_engine = motion_engine
        self.sender = sender
        self.steamvr = steamvr
        self.slimevr = slimevr
        self.vmt = vmt
        self.openvr_native = openvr_native
        self._runtime = runtime
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._actual_hz: float = 0.0
        self._last_emit_t: float = 0.0
        self._emitted_packets: int = 0
        self._last_interp_ms: float = 0.0
        self._last_osc_ms: float | None = None
        self._last_slimevr_ms: float | None = None
        self._last_vmt_ms: float | None = None
        self._last_openvr_native_ms: float | None = None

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
        win_timer = None
        if is_win:
            try:
                import ctypes
                ctypes.windll.winmm.timeBeginPeriod(1)
                win_timer = ctypes.windll.kernel32.CreateWaitableTimerExW(None, None, 0x00000002, 0x1F0003)
            except Exception:
                win_timer = None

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

                sender = self._runtime.get("sender") if self._runtime else self.sender
                slimevr = self._runtime.get("slimevr") if self._runtime else self.slimevr
                vmt = self._runtime.get("vmt") if self._runtime else self.vmt
                openvr_native = self._runtime.get("openvr_native") if self._runtime else self.openvr_native

                if trackers:
                    if sender:
                        t_osc = time.perf_counter()
                        sender.send([t for t in trackers if not t.name.endswith("_ankle")])
                        self._last_osc_ms = round((time.perf_counter() - t_osc) * 1000.0, 2)
                    if vmt:
                        t_vmt = time.perf_counter()
                        vmt.send([t for t in trackers if not t.name.endswith("_ankle")])
                        self._last_vmt_ms = round((time.perf_counter() - t_vmt) * 1000.0, 2)
                    if openvr_native:
                        t_ovn = time.perf_counter()
                        openvr_native.send([t for t in trackers if not t.name.endswith("_ankle")])
                        self._last_openvr_native_ms = round((time.perf_counter() - t_ovn) * 1000.0, 2)
                    if slimevr:
                        t_sli = time.perf_counter()
                        feed = trackers
                        solver = self._runtime.get("solver") if self._runtime else None
                        yaw = float(getattr(solver, "yaw_offset_deg", 0.0) if solver else 0.0)
                        if yaw and feed:
                            from mlbodytracking.solve.pipeline import undo_yaw
                            feed = undo_yaw(feed, yaw,
                                            getattr(solver, "yaw_rotates_position", True),
                                            getattr(solver, "yaw_rotates_quats", True))
                        slimevr.update(feed, now)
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
                    if rem <= 0.0001:
                        break
                    if rem > 0.0015:
                        if win_timer:
                            sleep_ticks = int((rem - 0.0008) * 10_000_000)
                            due = ctypes.c_int64(-sleep_ticks)
                            ctypes.windll.kernel32.SetWaitableTimer(win_timer, ctypes.byref(due), 0, None, None, False)
                            ctypes.windll.kernel32.WaitForSingleObject(win_timer, 1000)
                        else:
                            time.sleep(rem - 0.0012)
                    elif rem > 0.0004:
                        time.sleep(0)
                    else:
                        pass
        finally:
            if is_win:
                try:
                    if win_timer:
                        import ctypes
                        ctypes.windll.kernel32.CloseHandle(win_timer)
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
            "vmt_ms": self._last_vmt_ms,
            "openvr_native_ms": self._last_openvr_native_ms,
        }
