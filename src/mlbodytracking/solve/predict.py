"""Predictive compensation: extrapolate tracker poses forward by the measured
pipeline latency (~20 ms e2e) so VRChat receives the pose for the moment the
body is THERE, not where it was when the frame was captured.

Velocity is EMA-smoothed per tracker; extrapolation horizon and displacement
are clamped so a bad frame cannot fling a tracker. predict_ms <= 0 disables
everything (single dict lookup per frame).
"""

import numpy as np
from scipy.spatial.transform import Rotation

from .skeleton import TrackerPose

MAX_HORIZON_S = 0.10      # never predict further than 100 ms ahead
MAX_SHIFT_M = 0.25        # clamp per-frame extrapolated displacement
MAX_ANG_VEL = 8.0         # rad/s sanity cap (a spin faster than this is noise)


class PosePredictor:
    def __init__(self, alpha: float = 0.4):
        self.alpha = alpha
        self._prev: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        self._vel: dict[str, np.ndarray] = {}
        self._w: dict[str, np.ndarray] = {}

    def reset(self) -> None:
        self._prev.clear()
        self._vel.clear()
        self._w.clear()

    def apply(self, trackers: list[TrackerPose], now: float,
              predict_ms: float) -> list[TrackerPose]:
        if predict_ms <= 0:
            for t in trackers:
                self._prev[t.name] = (np.array(t.position),
                                      np.array(t.quat_xyzw), now)
            return trackers
        horizon = min(predict_ms / 1000.0, MAX_HORIZON_S)
        out = []
        for t in trackers:
            pos = np.array(t.position)
            quat = np.array(t.quat_xyzw)
            prev = self._prev.get(t.name)
            if prev is not None:
                dt = now - prev[2]
                if 0.0 < dt < 0.2:
                    v_inst = (pos - prev[0]) / dt
                    v = self._vel.get(t.name)
                    v = v_inst if v is None else \
                        v + self.alpha * (v_inst - v)
                    self._vel[t.name] = v
                    shift = v * horizon
                    n = float(np.linalg.norm(shift))
                    if n > MAX_SHIFT_M:
                        shift = shift / n * MAX_SHIFT_M

                    w_inst = self._ang_vel(prev[1], quat, dt)
                    w = self._w.get(t.name)
                    w = w_inst if w is None else w + self.alpha * (w_inst - w)
                    if np.linalg.norm(w) > MAX_ANG_VEL:
                        w = w / np.linalg.norm(w) * MAX_ANG_VEL
                    self._w[t.name] = w

                    pos = pos + shift
                    quat = (Rotation.from_rotvec(w * horizon)
                            * Rotation.from_quat(quat)).as_quat()
            self._prev[t.name] = (pos, quat, now)
            out.append(TrackerPose(t.name, pos, quat))
        return out

    @staticmethod
    def _ang_vel(prev_quat: np.ndarray, quat: np.ndarray,
                 dt: float) -> np.ndarray:
        """World-frame angular velocity (rad/s) between two orientations.
        Per-frame rotations are small, so the short-way rotvec is correct."""
        rel = Rotation.from_quat(quat) * Rotation.from_quat(prev_quat).inv()
        return rel.as_rotvec() / dt
