"""Multi-segment hip-depth voting, shared by solver strategies.

Monocular keypoints carry no absolute depth; this module estimates the hip
distance from the 2D lengths of anthropometric segments (z = real_m * fx / px)
with three defenses against pose-induced lies:

- per-segment trust gate: a segment whose 2D length drifts >TRUST_GATE from
  its own EMA reference is in a pose change and must not vote. The two
  vertical segments (torso, leg) are the primary voters: they survive yaw;
  their failure mode is pitch (bow/lean/sit, leg lifts). The widths survive
  pitch but shrink together under yaw AND when the body is seen edge-on —
  a stable but consistently biased voter poisons a mixed median (measured:
  turns regressed 0.06 -> 0.23 m), so they vote only when BOTH verticals
  failed.
- knee-bend detector (view-invariant): a straight 3D segment projects to a
  straight 2D one; a bend in ANY plane makes the 2D path longer. Both knees
  bent = sit/tuck: hold depth.
- median window + slew limit on the final output.
"""

import math
import time
from collections import deque

import numpy as np

from .anthro import priors as _anthro_priors

TRUST_GATE = 0.20


class DepthVote:
    def __init__(self, segments_m: dict, user_height_m: float,
                 fallback_depth_m: float = 2.5, slew_mps: float = 1.2,
                 median_window: int = 9):
        self.segments_m = dict(segments_m)
        self.user_height_m = user_height_m
        self.fallback_depth_m = fallback_depth_m
        self.slew_mps = slew_mps
        self.median_window = median_window
        self._seg_refs: dict[str, float | None] = {
            k: None for k in ("torso", "leg", "shw", "hipw")}
        self._distrust_frames: dict[str, int] = {
            k: 0 for k in self._seg_refs}
        self._seg_boot: dict[str, deque] = {
            k: deque(maxlen=10) for k in self._seg_refs}
        self._seg_boot_frames = 0
        self._seg_boot_done = False
        self._z_hist: deque[float] = deque(maxlen=median_window)
        self._z_out: float | None = None
        self._last_t: float | None = None

    def reset(self) -> None:
        self._seg_refs = {k: None for k in self._seg_refs}
        self._distrust_frames = {k: 0 for k in self._seg_refs}
        for b in self._seg_boot.values():
            b.clear()
        self._seg_boot_frames = 0
        self._seg_boot_done = False
        self._z_hist.clear()
        self._z_out = None
        self._last_t = None

    # -- anthropometry -------------------------------------------------------

    def _segment_real_m(self, name: str) -> float:
        seg = self.segments_m
        h = self.user_height_m
        if name == "torso":
            return float(seg.get("torso_len")
                         or _anthro_priors(h)["torso_len"])
        if name == "shw":
            return float(seg.get("shoulder_w") or 0.259 * h)
        if name == "hipw":
            return float(seg.get("hip_w") or 0.155 * h)
        return float(seg.get("leg") or 0.485 * h)

    # -- per-segment voting ---------------------------------------------------

    def _segment_depth(self, name: str, px: float, fx: float) -> float | None:
        """Depth implied by one segment's 2D length, or None while the segment
        is in a pose change. The reference EMA-tracks slow distance changes."""
        real_m = self._segment_real_m(name)
        if px < 6:
            return None
        ref = self._seg_refs[name]
        if ref is None:
            # lost trust (bootstrap clearance / pose change): adopt only when
            # the reading agrees with the stabilized depth — a real distance
            # change the other segments already confirmed. No z_out yet (very
            # first frame): adopt eagerly, the boot-window consensus check
            # clears wrong adoptions a few frames later
            z = real_m * fx / px
            if self._z_out is None \
                    or abs(z - self._z_out) <= 0.25 * self._z_out:
                self._seg_refs[name] = px
                self._distrust_frames[name] = 0
                return z
            return None
        if abs(px - ref) > TRUST_GATE * ref:
            self._distrust_frames[name] += 1
            # sustained distrust: same adoption rule as above; a held bow
            # must NOT re-adopt the shrunk torso (old relearn bug)
            z = real_m * fx / px
            if self._distrust_frames[name] > 40 and self._z_out is not None \
                    and abs(z - self._z_out) <= 0.25 * self._z_out:
                self._seg_refs[name] = px
                self._distrust_frames[name] = 0
                return z
            return None
        self._distrust_frames[name] = 0
        self._seg_refs[name] = ref + 0.05 * (px - ref)
        return real_m * fx / px

    def _clear_inconsistent_refs(self, fx: float) -> None:
        """After the boot window, drop references whose implied depth
        disagrees with the cross-segment consensus (mid-pose start baked a
        wrong reference into a segment)."""
        implied = {
            name: self._segment_real_m(name) * fx / float(np.median(buf))
            for name, buf in self._seg_boot.items() if len(buf) > 0
        }
        if len(implied) < 2:
            return
        med = float(np.median(list(implied.values())))
        for name, z in implied.items():
            if abs(z - med) > 0.4 * med:
                self._seg_refs[name] = None

    # -- main entry -----------------------------------------------------------

    def vote(self, k2: np.ndarray, torso_px: float, fx: float,
             hip_idxs=(11, 12), knee_idxs=(13, 14), ankle_idxs=(15, 16),
             shoulder_idxs=(5, 6)) -> float | None:
        """Raw (pre-stabilization) hip depth from the segment votes; None
        means hold (all voters unreliable this frame)."""
        def d(a, b):
            return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))

        legs = []
        for hip_i, knee_i, ank_i in zip(hip_idxs, knee_idxs, ankle_idxs):
            path = d(k2[hip_i], k2[knee_i]) + d(k2[knee_i], k2[ank_i])
            direct = d(k2[hip_i], k2[ank_i])
            if path > 1e-3:
                legs.append((direct / path, direct))

        self._seg_boot_frames += 1
        if not self._seg_boot_done and self._seg_boot_frames >= 10:
            self._clear_inconsistent_refs(fx)
            self._seg_boot_done = True

        straight = [lg for lg in legs if lg[0] >= 0.98]
        if not straight:
            # BOTH knees bent = sit / jump tuck in progress: hold depth
            return None

        def vote(name, px):
            z = self._segment_depth(name, px, fx)
            if not self._seg_boot_done and z is not None:
                self._seg_boot[name].append(px)
            return z

        torso_c = vote("torso", torso_px)
        leg_px = max(straight, key=lambda lg: lg[0])[1]
        leg_c = vote("leg", leg_px)
        if leg_c is not None:
            if torso_c is not None:
                return float(np.median([torso_c, leg_c]))
            return leg_c
        if torso_c is not None:
            return torso_c
        widths = [v for v in (vote("shw", d(k2[shoulder_idxs[0]],
                                            k2[shoulder_idxs[1]])),
                              vote("hipw", d(k2[hip_idxs[0]],
                                             k2[hip_idxs[1]])))
                  if v is not None]
        return float(np.median(widths)) if widths else None

    def stabilize(self, z_raw: float | None, t: float | None = None,
                  fallback_m: float | None = None) -> float:
        """Median window + slew limit on the voted depth; falls back to the
        configured hip depth when no samples exist yet."""
        now = t if t is not None else time.monotonic()
        fb = self.fallback_depth_m if fallback_m is None else fallback_m
        if z_raw is not None and 0.3 < z_raw < 8.0:
            self._z_hist.append(z_raw)
        if not self._z_hist:
            return fb
        z_med = float(np.median(self._z_hist))
        if self._z_out is None:
            self._z_out = z_med
        else:
            dt = float(np.clip(now - (self._last_t or now), 0.01, 0.5))
            max_step = self.slew_mps * dt
            self._z_out = float(np.clip(z_med, self._z_out - max_step,
                                        self._z_out + max_step))
        self._last_t = now
        return self._z_out

    def invalidate(self) -> None:
        """Drop learned references (geometry/depth params changed)."""
        self._z_hist.clear()
        self._z_out = None
        self._last_t = None
        self._seg_refs = {k: None for k in self._seg_refs}
        self._seg_boot_frames = 0
        self._seg_boot_done = False
