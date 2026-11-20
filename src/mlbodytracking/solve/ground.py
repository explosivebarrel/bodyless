"""Foot ground constraint (ZUPT-style stance gating).

A foot whose velocity stays near zero is planted on the floor: freeze its
position jitter and yaw spin instead of letting landmark noise rotate it
(user report: "feet spin and twirl although they obviously have their own
direction"). Release on fast motion — a step, a jump, or a depth-correction
jump of the whole skeleton.

Applied to the final tracker list (after flip_x), per foot.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R


class _FootState:
    __slots__ = ("prev", "t", "planted", "counter", "smooth", "rot", "ema",
                 "anchor")

    def __init__(self):
        self.prev: np.ndarray | None = None
        self.t: float | None = None
        self.planted = False
        self.counter = 0
        self.smooth: np.ndarray | None = None
        self.rot: np.ndarray | None = None
        # stance detection runs on this EMA, not on the raw reading: raw
        # landmark jitter is itself ~1 m/s of per-frame velocity, which would
        # make a planted foot look like it is moving
        self.ema: np.ndarray | None = None
        # position where the foot was planted (release anchor)
        self.anchor: np.ndarray | None = None


class FootGroundConstraint:
    def __init__(self, stance_v: float = 0.35, release_v: float = 0.6,
                 confirm_frames: int = 5, pos_alpha: float = 0.15,
                 rot_alpha: float = 0.05, detect_alpha: float = 0.25,
                 yaw_clamp_deg: float = 30.0, release_dist_m: float = 0.12):
        # stance/release thresholds in m/s with hysteresis; a foot must hold
        # near-zero velocity for `confirm_frames` before it is considered
        # planted (filters single noisy frames)
        self.stance_v = stance_v
        self.release_v = release_v
        self.confirm_frames = confirm_frames
        self.pos_alpha = pos_alpha    # slow follow while planted (weight drift)
        self.rot_alpha = rot_alpha    # near-frozen orientation while planted
        self.detect_alpha = detect_alpha
        # in-air foot yaw may not stray further than this from the hip yaw:
        # the foot is attached to the leg, landmark noise must not spin it
        self.yaw_clamp_deg = yaw_clamp_deg
        # a planted foot whose RAW reading drifts this far from its anchor
        # is actually moving (a slow leg lift never crosses release_v) —
        # stop freezing it
        self.release_dist_m = release_dist_m
        self._feet: dict[str, _FootState] = {}

    def reset(self) -> None:
        self._feet.clear()

    def apply(self, trackers, t: float) -> None:
        hip_yaw = None
        hip_y = None
        for tr in trackers:
            if tr.name == "hip":
                hip_yaw = float(R.from_quat(tr.quat_xyzw).as_euler("xyz")[1])
                hip_y = float(tr.position[1])
                break
        for tr in trackers:
            if not tr.name.endswith("_foot"):
                continue
            st = self._feet.setdefault(tr.name, _FootState())
            p = np.asarray(tr.position, dtype=float)
            if st.ema is None:
                st.ema = p.copy()
            st.ema = st.ema + self.detect_alpha * (p - st.ema)
            dt = (t - st.t) if st.t is not None else 0.0
            v = (float(np.linalg.norm(st.ema - st.prev) / dt)
                 if st.prev is not None and dt > 1e-3 else 0.0)
            st.prev = st.ema.copy()
            st.t = t

            if st.planted and (v > self.release_v
                               or (st.anchor is not None
                                   and float(np.linalg.norm(p - st.anchor))
                                   > self.release_dist_m)):
                st.planted = False
                st.counter = 0
                st.smooth = None
                st.anchor = None
            elif not st.planted:
                if v < self.stance_v:
                    st.counter += 1
                    if st.counter >= self.confirm_frames:
                        st.planted = True
                        st.smooth = p.copy()
                        st.anchor = p.copy()
                        st.rot = np.asarray(tr.quat_xyzw, dtype=float)
                else:
                    st.counter = 0

            if not st.planted:
                # in-air foot: clamp yaw to the hip yaw (the foot cannot
                # spin freely relative to the body). When sitting on the floor
                # (hip_y < 0.55 m) or folding legs (lotus), relax clamp to 85°
                # so the natural cross-legged angle is not fought.
                if hip_yaw is not None:
                    clamp = 85.0 if (hip_y is not None and hip_y < 0.55) else self.yaw_clamp_deg
                    e = R.from_quat(np.asarray(tr.quat_xyzw, dtype=float)) \
                        .as_euler("xyz")
                    e[1] = float(np.clip(e[1], hip_yaw - clamp, hip_yaw + clamp))
                    tr.quat_xyzw = R.from_euler("xyz", e).as_quat()
                continue

            # planted: heavy smoothing toward the raw reading — kills jitter
            # and yaw spin while still following slow weight shifts
            st.smooth = st.smooth + self.pos_alpha * (p - st.smooth)
            tr.position = st.smooth.copy()

            q_prev = np.asarray(st.rot, dtype=float)
            q_raw = np.asarray(tr.quat_xyzw, dtype=float)
            if float(np.dot(q_prev, q_raw)) < 0:
                q_raw = -q_raw                      # shortest path
            q = (1.0 - self.rot_alpha) * q_prev + self.rot_alpha * q_raw
            n = float(np.linalg.norm(q))
            st.rot = q / n if n > 1e-9 else q_raw
            tr.quat_xyzw = st.rot.copy()
