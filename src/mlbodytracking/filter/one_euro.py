"""One Euro filter (adaptive low-pass) — the standard anti-jitter filter for
mocap/pointing: strong smoothing at rest, low lag in fast motion.

References: Casiez et al. 2012 (1euro filter). Applied per tracker position;
rotations use slerp toward the newest quaternion (docs/06 pipeline stage 5).
"""

import math

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp


class _LowPass:
    def __init__(self):
        self.y = None

    def filter(self, x: float, alpha: float) -> float:
        self.y = x if self.y is None else alpha * x + (1 - alpha) * self.y
        return self.y


class OneEuro1D:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.02,
                 d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x = _LowPass()
        self._dx = _LowPass()
        self._t = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def filter(self, x: float, t: float) -> float:
        if self._t is None:
            self._t = t
            self._x.filter(x, 1.0)
            return x
        # t must be monotonic (time.monotonic): a wall-clock jump would
        # otherwise spike the velocity estimate through the roof
        dt = float(np.clip(t - self._t, 1e-4, 0.5))
        self._t = t
        prev_x = self._x.y
        dx = (x - prev_x) / dt
        edx = self._dx.filter(dx, self._alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(edx)
        return self._x.filter(x, self._alpha(cutoff, dt))


class OneEuroVec3:
    """Three coupled 1D filters sharing one timestamp."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.02):
        self.f = [OneEuro1D(min_cutoff, beta) for _ in range(3)]

    def filter(self, v: np.ndarray, t: float) -> np.ndarray:
        return np.array([f.filter(float(c), t) for f, c in zip(self.f, v)])


class RotationSmoother:
    """Slerp toward the newest quaternion; alpha adapts to angular speed so
    slow motion is smooth and fast snaps stay snappy."""

    def __init__(self, base_alpha: float = 0.35, speed_gain: float = 0.04,
                 max_alpha: float = 1.0):
        self.base_alpha = base_alpha
        self.speed_gain = speed_gain
        self.max_alpha = max_alpha
        self._prev = {}  # name -> quat

    def filter(self, name: str, q_xyzw: np.ndarray, t: float) -> np.ndarray:
        q_prev = self._prev.get(name)
        if q_prev is None:
            self._prev[name] = q_xyzw
            return q_xyzw
        dot = float(np.clip(np.dot(q_prev, q_xyzw), -1.0, 1.0))
        angle = 2.0 * math.acos(abs(dot))
        if angle < 1e-4:
            self._prev[name] = q_xyzw
            return q_xyzw
        # faster rotation -> larger alpha (less smoothing)
        alpha = min(self.max_alpha, self.base_alpha + self.speed_gain * angle)
        if dot < 0:  # shortest path
            q_xyzw = -q_xyzw
        sm = Slerp([0.0, 1.0], R.from_quat([q_prev, q_xyzw]))
        q = sm([min(max(alpha, 0.0), 1.0)]).as_quat()[0]
        self._prev[name] = q
        return q


class TrackerFilterSet:
    """Per-tracker position filter + rotation smoother. Filter state for
    trackers absent from a frame is dropped, so re-acquisition after a
    lost person snaps instead of gliding from stale coordinates.

    Leg trackers (feet/ankles) take scaled filter params: they must sit
    still when the body stands, so they tolerate stronger smoothing than
    hands without feeling laggy."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.02,
                 rot_base_alpha: float = 0.35,
                 foot_min_cutoff_scale: float = 1.0,
                 foot_beta_scale: float = 1.0):
        self.pos: dict[str, OneEuroVec3] = {}
        self.rot = RotationSmoother(rot_base_alpha)
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.foot_min_cutoff_scale = foot_min_cutoff_scale
        self.foot_beta_scale = foot_beta_scale
        self.drop_after_s = 1.0
        self._last_seen: dict[str, float] = {}

    def _params(self, name: str) -> tuple[float, float]:
        if name.endswith("_foot") or name.endswith("_ankle"):
            return (self.min_cutoff * self.foot_min_cutoff_scale,
                    self.beta * self.foot_beta_scale)
        return self.min_cutoff, self.beta

    def apply(self, trackers: list, t: float) -> list:
        import copy
        # drop state for trackers absent longer than the grace window
        # (person lost): stale One Euro history would glide on re-acquisition.
        # Grace matters: callers may feed per-name subsets (footage metrics)
        out = []
        now = t
        for tr in trackers:
            self._last_seen[tr.name] = now
            f = self.pos.get(tr.name)
            if f is None:
                mc, beta = self._params(tr.name)
                f = OneEuroVec3(mc, beta)
                self.pos[tr.name] = f
            pos = f.filter(tr.position, t)
            quat = self.rot.filter(tr.name, tr.quat_xyzw, t)
            nt = copy.copy(tr)
            nt.position = pos
            nt.quat_xyzw = quat
            out.append(nt)
        for gone in [n for n, seen in self._last_seen.items()
                     if now - seen > self.drop_after_s]:
            self.pos.pop(gone, None)
            self._last_seen.pop(gone, None)
            self.rot._prev.pop(gone, None)
        return out

    def reset(self) -> None:
        self.pos.clear()
        self._last_seen.clear()
        self.rot = RotationSmoother(self.rot.base_alpha, self.rot.speed_gain)
