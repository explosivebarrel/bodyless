"""Map COCO-WholeBody 133 keypoints -> 6 VRChat trackers (metric, anchored).

RTMW3D output has mixed units (docs/03, rtmlib rtmpose3d.postprocess):
- x, y in model-crop pixel units, rescaled to original-image pixels (`kpt2d`)
- z in ROOT-RELATIVE meters (depth differences between joints; the absolute
  distance to the camera is NOT in the model output)

Absolute placement therefore comes from the ground plane (docs/07):
camera at known height (`camera_height_m`), level or pitched
(`camera_pitch_deg`), person's hips at known height above the floor
(`hip_height_m`). The hip pixel row then yields the hip depth every frame:

    Z_hip = t * d_world.z,  t = (hip_height_m - camera_height_m) / d_world.y

Walking toward/away from the camera moves the hip pixel row -> whole skeleton
slides along Z. Other keypoints are unprojected with depth Z_hip - dz (their
root-relative z), forming the metric skeleton used for rotations.

Coordinate frame: x-right, y-up, z-into-scene = Unity left-handed (docs/05),
positions pass to OSC unchanged; rotations are proper RH joint triads emitted
as VRChat Euler degrees (Z→X→Y).
"""

import logging
import math
import time
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation as R

from mlbodytracking.solve.anthro import priors as _anthro_priors
from mlbodytracking.solve.ground import FootGroundConstraint

log = logging.getLogger(__name__)

# COCO-WholeBody 133 (mmpose order): body 0-16, right foot 17-19,
# left foot 20-22 (big toe, small toe, heel), face 23-90, hands 91-132.
NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16
R_BIGTOE, R_SMALLTOE, R_HEEL = 17, 18, 19
L_BIGTOE, L_SMALLTOE, L_HEEL = 20, 21, 22


@dataclass
class TrackerPose:
    name: str
    position: np.ndarray  # (3,) meters, Unity-LH space
    quat_xyzw: np.ndarray  # (4,) scipy quaternion, x y z w


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else np.array([0.0, 1.0, 0.0])


def _rot_from_triad(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Orthonormal rotation basis from a forward axis x and a reference axis w:
    z = cross(x, w), y = cross(z, x). Degenerate input -> identity."""
    x = _unit(x)
    z = np.cross(x, _unit(w))
    if not np.isfinite(z).all() or np.linalg.norm(z) < 1e-6:
        return np.eye(3)
    z = _unit(z)
    y = np.cross(z, x)
    return np.vstack((x, y, z)).T  # columns = axes


class SkeletonSolver:
    def __init__(self, fov_deg: float = 113.0,
                 camera_height_m: float = 1.2, camera_pitch_deg: float = 0.0,
                 camera_roll_deg: float = 0.0,
                 hip_height_m: float | None = None, hip_depth_m: float = 2.5,
                 yaw_offset_deg: float = 0.0, swap_feet: bool = False,
                 max_offset_m: float = 1.5, max_depth_delta_m: float = 1.0,
                 scale_m: float = 1.0, user_height_m: float = 1.75,
                 depth_mode: str = "body_size", invert_z: bool = False,
                 flip_x: bool = False, depth_slew_mps: float = 1.2,
                 torso_len_m: float | None = None,
                 hip_y_offset_m: float = 0.0,
                 segment_lens_m: dict | None = None,
                 ground_constraint: bool = True,
                 dz_gain: float = 1.0,
                 leg_dz_gain: float = 1.0, leg_dz_max_m: float = 0.4):
        self.fov_deg = fov_deg
        self.camera_height_m = camera_height_m
        self.camera_pitch_deg = camera_pitch_deg
        self.camera_roll_deg = camera_roll_deg   # rotation about view axis
        self.hip_height_m = hip_height_m       # hips above the floor, standing
        self.hip_depth_m = hip_depth_m         # fallback depth (mode "fixed")
        self.yaw_offset_deg = yaw_offset_deg
        self.swap_feet = swap_feet
        self.max_offset_m = max_offset_m       # clamp runaway extrapolation
        self.max_depth_delta_m = max_depth_delta_m  # clamp z outliers vs hip
        self.scale_m = scale_m                 # calibration multiplier on offsets
        self.user_height_m = user_height_m
        # measured torso length (anthro T-pose / manual): real_torso for the
        # body_size depth prior and chest placement; None -> height prior
        self.torso_len_m = torso_len_m
        self.hip_y_offset = hip_y_offset_m    # persisted standing floor offset
        # measured/manual segment lengths (anthro): drive the multi-segment
        # depth vote; missing entries fall back to height priors
        self.segments_m = dict(segment_lens_m) if segment_lens_m else {}
        self.ground_constraint = ground_constraint
        self._ground = FootGroundConstraint()
        # depth modes:
        #   "body_size" — hip distance from visible shoulder width vs
        #                 real width (0.20 * user_height); best for a desk
        #                 camera below hip level
        #   "ground"    — hip pixel row vs floor plane; needs camera above
        #                 hip level and known height/pitch
        #   "fixed"     — constant hip_depth_m (prototype behaviour)
        self.depth_mode = depth_mode
        self.invert_z = invert_z               # flip if skeleton moves opposite
        # mirror the world across the YZ plane: the canvas becomes a mirror
        # view (your left = canvas left) and the OSC X axis matches the
        # VRChat playspace (verify in game: raise left leg -> avatar left leg)
        self.flip_x = flip_x
        self.depth_median_window = 9           # frames; rejects depth spikes
        self._z_hist: deque[float] = deque(maxlen=self.depth_median_window)
        self.depth_slew_mps = depth_slew_mps   # max hip-depth change rate
        self.dz_gain = dz_gain                 # root-relative z multiplier
        # lower-body root-relative z is systematically biased in RTMW3D
        # (ankles/heels measure 13-20 cm off the hip plane even standing
        # still — scripts/diagnose_leg_z.py); a separate gain + hard cap
        # keeps the legs under the body while arms/head keep full dz
        self.leg_dz_gain = leg_dz_gain
        self.leg_dz_max_m = leg_dz_max_m
        self._last_torso_px: float | None = None   # fov calibration anchor
        self._last_frame_w: int | None = None
        # rolling torso-size samples (~3 s at 30 fps): single-frame fov
        # calibration swings with one lean/breath — the median is stable
        self._torso_px_hist: deque = deque(maxlen=90)
        self._z_out: float | None = None       # slew-limited output depth
        self._last_t: float | None = None
        # plausibility gate on the depth measurement: a sudden large jump of
        # the measured size is a POSE change (turning, sitting), not a
        # distance change — discard it instead of throwing the skeleton
        # per-segment depth references for the multi-segment depth vote
        self._seg_refs: dict[str, float | None] = {
            "torso": None, "shw": None, "hipw": None, "leg": None}
        self._distrust_frames: dict[str, int] = {k: 0 for k in self._seg_refs}
        # bootstrap: the first 10 frames also buffer measurements; afterwards
        # segments whose implied depth disagrees with the cross-segment
        # consensus lose their reference (starting the app mid-bow must not
        # bake a wrong torso reference that poisons the vote)
        self._seg_boot: dict[str, deque] = {
            k: deque(maxlen=10) for k in self._seg_refs}
        self._seg_boot_frames = 0
        self._seg_boot_done = False
        self._torso_hist: deque[np.ndarray] = deque(maxlen=5)  # anti-Jackson
        self.last_metric: np.ndarray | None = None   # (133,3) world points
        self.last_hip_mid: np.ndarray | None = None

    def reset(self) -> None:
        """Reset calibration and all smoothing/filter history."""
        self.scale_m = 1.0
        self.yaw_offset_deg = 0.0
        self.hip_y_offset = 0.0
        self._z_hist.clear()
        self._z_out = None
        self._last_t = None
        self._seg_refs = {k: None for k in self._seg_refs}
        self._distrust_frames = {k: 0 for k in self._distrust_frames}
        for b in self._seg_boot.values():
            b.clear()
        self._seg_boot_frames = 0
        self._seg_boot_done = False
        self._ground.reset()
        self._torso_hist.clear()

    def apply_config(self, c) -> None:
        """Apply a SolveConfig onto the live solver — the single apply point
        for reload/strategy paths (was hand-copied per endpoint, new solver
        params silently missed the reload).

        History invalidation: changing camera geometry or depth scaling makes
        previously learned segment/depth references wrong (they were learned
        against the old fov/height/gain) — clear them so the estimator
        re-learns against the new geometry instead of blending old and new."""
        geometry_keys = ("fov_deg", "camera_height_m", "camera_pitch_deg",
                         "camera_roll_deg", "depth_mode")
        depth_keys = ("dz_gain", "leg_dz_gain", "leg_dz_max_m",
                      "max_depth_delta_m", "depth_slew_mps")
        invalidate = any(getattr(self, k, None) != getattr(c, k)
                         for k in geometry_keys + depth_keys)
        self.fov_deg = c.fov_deg
        self.depth_mode = c.depth_mode
        self.camera_height_m = c.camera_height_m
        self.camera_pitch_deg = c.camera_pitch_deg
        self.camera_roll_deg = c.camera_roll_deg
        self.hip_depth_m = c.hip_depth_m
        self.hip_height_m = c.hip_height_m
        self.yaw_offset_deg = c.yaw_offset_deg
        self.swap_feet = c.swap_feet
        self.max_offset_m = c.max_offset_m
        self.max_depth_delta_m = c.max_depth_delta_m
        self.user_height_m = c.user_height_m
        self.hip_y_offset = c.hip_y_offset_m
        self.invert_z = c.invert_z
        self.flip_x = c.flip_x
        self.depth_slew_mps = c.depth_slew_mps
        self.dz_gain = c.dz_gain
        self.leg_dz_gain = c.leg_dz_gain
        self.leg_dz_max_m = c.leg_dz_max_m
        # scale_m is calibration state, NOT applied here: reload must not
        # wipe an in-session scale/yaw calibration
        if invalidate:
            self._z_hist.clear()
            self._z_out = None
            self._seg_refs = {k: None for k in self._seg_refs}
            self._seg_boot_frames = 0
            self._seg_boot_done = False
            self._torso_hist.clear()

    def _push_depth(self, z_raw: float | None,
                    t: float | None = None) -> float:
        """Hip depth with three stabilizers against pose-induced throws:
        1. median over the accepted depth history
        2. slew limit (depth_slew_mps) on the final output
        (the old single-torso plausibility gate is gone: it only ran on
        measure_px, which solve() stopped passing when the per-segment trust
        gates superseded it — dead path kept alive by tests, audit 3.2)
        """
        now = t if t is not None else time.monotonic()
        if z_raw is not None and 0.3 < z_raw < 8.0:
            self._z_hist.append(z_raw)
        if not self._z_hist:
            return self.hip_depth_m
        z_med = float(np.median(self._z_hist))

        if self._z_out is None:
            self._z_out = z_med
        else:
            dt = float(np.clip(now - (self._last_t or now), 0.01, 0.5))
            max_step = self.depth_slew_mps * dt
            self._z_out = float(np.clip(z_med, self._z_out - max_step,
                                        self._z_out + max_step))
        self._last_t = now
        return self._z_out

    # ---- depth from body segments -----------------------------------------

    # a segment whose 2D length drifts >20% from its own reference is in a
    # pose change and must not vote this frame. The two vertical segments
    # (torso, leg) are the primary voters: they survive yaw; their failure
    # mode is pitch (bow/lean/sit, leg lifts). The widths survive pitch but
    # shrink together under yaw AND when the body is seen edge-on — a stable
    # but consistently biased voter poisons a mixed median (measured: turns
    # regressed 0.06 -> 0.23 m), so they vote only when BOTH verticals failed
    TRUST_GATE = 0.20

    def _segment_real_m(self, name: str) -> float:
        seg = self.segments_m
        h = self.user_height_m
        if name == "torso":
            return float(seg.get("torso_len") or self.torso_len_m
                       or _anthro_priors(h)["torso_len"])
        if name == "shw":
            return float(seg.get("shoulder_w") or 0.259 * h)
        if name == "hipw":
            return float(seg.get("hip_w") or 0.155 * h)
        return float(seg.get("leg") or 0.485 * h)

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
        if abs(px - ref) > self.TRUST_GATE * ref:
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

    def _depth_from_segments(self, k2: np.ndarray, torso_px: float,
                             fx: float) -> float | None:
        def d(a, b):
            return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))

        # knee-bend detector, view-invariant: a straight 3D segment projects
        # to a straight 2D one (direct == path), while a bend in ANY plane
        # makes the 2D path longer. Measured on footage: walking never drops
        # below 0.98, sitting falls to 0.6. An EMA trust gate alone cannot
        # catch slow pose changes — the reference tracks them and the segment
        # stays "trusted" with a shrinking length (sitting drifted z by
        # ~0.35 m through exactly this hole)
        legs = []                     # (straightness, hip->ankle px) per leg
        for hip_i, knee_i, ank_i in ((R_HIP, R_KNEE, R_ANKLE),
                                     (L_HIP, L_KNEE, L_ANKLE)):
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
            # BOTH knees bent = sit / jump tuck in progress: every 2D length
            # voter is pitch/bend-biased and these poses do not change the
            # distance — hold depth (z_out slew-stands still). A single bent
            # leg (lift / step) keeps the straight one voting, so depth
            # tracks: freezing on any knee bend killed forward motions.
            return None

        def vote(name, px):
            z = self._segment_depth(name, px, fx)
            if not self._seg_boot_done and z is not None:
                self._seg_boot[name].append(px)
            return z

        torso_c = vote("torso", torso_px)
        # vote with the straightest leg's hip->ankle distance (the min-ratio
        # variant froze depth whenever EITHER knee bent — a lifted-forward
        # leg or a soft knee during a lean stalled every depth update)
        leg_px = max(straight, key=lambda lg: lg[0])[1]
        leg_c = vote("leg", leg_px)
        if leg_c is not None:
            # the leg is the stable voter; median with the torso when both
            # are live
            if torso_c is not None:
                return float(np.median([torso_c, leg_c]))
            return leg_c
        if torso_c is not None:
            return torso_c
        # both verticals lost (deep bow: torso collapsed, gate caught): the
        # widths survive pitch — vote with them
        widths = [v for v in (vote("shw", d(k2[L_SHOULDER], k2[R_SHOULDER])),
                              vote("hipw", d(k2[L_HIP], k2[R_HIP])))
                  if v is not None]
        return float(np.median(widths)) if widths else None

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

    # ---- geometry helpers -------------------------------------------------

    @property
    def hip_height_eff(self) -> float:
        """Standing hip height above the floor: an explicit override or the
        derived value — measured leg (hip→ankle) + ankle joint height
        (0.039*H per Drillis-Contini), falling back to the leg prior."""
        if self.hip_height_m is not None:
            return self.hip_height_m
        leg = self.segments_m.get("leg") or 0.485 * self.user_height_m
        return leg + 0.039 * self.user_height_m

    def calibrate_fov(self, distance_m: float) -> dict:
        """FOV from an anchor point: the user stands at a KNOWN distance,
        the current torso pixel height then pins the focal length
        (px = torso_m * fx / distance). Auto-compensates any camera zoom —
        the fov_deg guess (113 for the ultrawide at zoom 0.6) is replaced
        by a measurement."""
        px, w = self._last_torso_px, self._last_frame_w
        samples = [s for s in self._torso_px_hist if s >= 12]
        if len(samples) >= 10:
            px = float(np.median(samples))
        if px is None or px < 12 or w is None:
            return {"error": "no torso measured yet — stand facing the camera"}
        real_m = (self.segments_m.get("torso_len") or self.torso_len_m
                  or _anthro_priors(self.user_height_m)["torso_len"])
        fx = px * distance_m / real_m
        fov = 2.0 * math.degrees(math.atan((w / 2.0) / fx))
        if not 30.0 <= fov <= 160.0:
            return {"error": f"implausible fov {fov:.0f}° — check the distance"}
        # spread: fov implied by the p10/p90 torso samples — a wide spread
        # means the user moved/leaned during the window; treat as suspect
        spread = 0.0
        if len(samples) >= 10:
            lo = float(np.percentile(samples, 10))
            hi = float(np.percentile(samples, 90))
            f_lo = 2.0 * math.degrees(math.atan((w / 2.0)
                          / (lo * distance_m / real_m)))
            f_hi = 2.0 * math.degrees(math.atan((w / 2.0)
                          / (hi * distance_m / real_m)))
            spread = round(abs(f_lo - f_hi), 1)
        self.fov_deg = round(fov, 1)
        return {"fov_deg": self.fov_deg, "torso_px": round(px, 1),
                "distance_m": distance_m, "torso_m": round(real_m, 3),
                "samples": len(samples), "spread_deg": spread}

    def _ray_dir(self, u: float, v: float, frame_w: int, frame_h: int,
                 fx: float, fy: float) -> np.ndarray:
        """Camera ray through pixel (u,v), in world axes (handles roll +
        pitch: roll rotates the transverse components about the view axis,
        then pitch about the camera x axis)."""
        d = np.array([(u - frame_w / 2.0) / fx,
                      -(v - frame_h / 2.0) / fy,
                      1.0])
        r = math.radians(self.camera_roll_deg)
        if r:
            c, s = math.cos(r), math.sin(r)
            d = np.array([d[0] * c - d[1] * s, d[0] * s + d[1] * c, d[2]])
        p = math.radians(self.camera_pitch_deg)
        if p:
            c, s = math.cos(p), math.sin(p)
            d = np.array([d[0], d[1] * c - d[2] * s, d[1] * s + d[2] * c])
        return d

    def _unproject(self, u: float, v: float, depth_z: float,
                   frame_w: int, frame_h: int, fx: float, fy: float) -> np.ndarray:
        """World point at given z-depth (into scene) along the pixel ray.
        t is clamped: with a steep camera pitch the horizon-row rays run
        nearly parallel to the floor (d[2] ~ 0) and would explode the
        position to infinity — a degenerate frame, not real motion."""
        d = self._ray_dir(u, v, frame_w, frame_h, fx, fy)
        t = depth_z / d[2] if abs(d[2]) > 1e-6 else 0.0
        t = float(np.clip(t, -25.0, 25.0))
        return np.array([t * d[0],
                         self.camera_height_m + t * d[1],
                         t * d[2]])

    # ---- main entry -------------------------------------------------------

    def solve(self, k3: np.ndarray, k2: np.ndarray,
              frame_w: int, frame_h: int) -> list[TrackerPose]:
        """k3: (133,3) RTMW3D keypoints (crop px xy + root-relative meters z);
        k2: (133,2) original-image pixel coords. Returns 6 trackers."""
        fx = fy = (frame_w / 2.0) / math.tan(math.radians(self.fov_deg / 2.0))

        z_ref = (k3[L_HIP][2] + k3[R_HIP][2]) / 2.0
        # dz_gain compensates RTMW3D root-relative z underestimating real
        # depth offsets (measured 2-4x low on footage); clip AFTER the gain
        dz = k3[:, 2] - z_ref
        # knees..heels (indices 13-22): damp toward the hip plane + cap —
        # the raw values carry the systematic bias measured by
        # scripts/diagnose_leg_z.py; applied BEFORE the global gain
        dz[13:23] = np.clip(dz[13:23] * self.leg_dz_gain,
                            -self.leg_dz_max_m, self.leg_dz_max_m)
        dz *= self.dz_gain
        dz = np.clip(dz, -self.max_depth_delta_m,
                     self.max_depth_delta_m)          # + = closer to camera
        if not self.invert_z:
            dz = -dz                                  # depth = hip_depth - dz

        u_hip = (k2[L_HIP][0] + k2[R_HIP][0]) / 2.0
        v_hip = (k2[L_HIP][1] + k2[R_HIP][1]) / 2.0

        z_raw = None
        torso_px = None
        if self.depth_mode == "body_size":
            # distance from TORSO LENGTH (shoulder mid -> hip mid), NOT from
            # shoulder width: raising arms changes the apparent shoulder span
            # but never moves the shoulder/hip landmarks themselves
            # (user report: arm waves threw all trackers forward and back)
            sh_mid = (k2[L_SHOULDER] + k2[R_SHOULDER]) / 2.0
            hp_mid = (k2[L_HIP] + k2[R_HIP]) / 2.0
            torso_px = float(np.linalg.norm(sh_mid - hp_mid))
            self._last_torso_px = torso_px            # fov calibration anchor
            self._last_frame_w = frame_w
            self._torso_px_hist.append(torso_px)
            if torso_px > 12:
                # multi-segment depth vote (see _depth_from_segments): the
                # torso alone is thrown by bow/lean/sit foreshortening
                z_raw = self._depth_from_segments(k2, torso_px, fx)
        elif self.depth_mode == "ground":
            d = self._ray_dir(u_hip, v_hip, frame_w, frame_h, fx, fy)
            if d[1] < -1e-4:
                z_raw = (self.hip_height_eff - self.camera_height_m) / d[1] \
                        * d[2]
        Z_hip = float(np.clip(self._push_depth(z_raw, time.monotonic()),
                              0.3, 8.0))

        hip_world = self._unproject(u_hip, v_hip, Z_hip,
                                    frame_w, frame_h, fx, fy)
        hip_world[1] += self.hip_y_offset

        # metric world positions for every keypoint
        pts = np.zeros((133, 3))
        for i in range(133):
            pts[i] = self._unproject(k2[i][0], k2[i][1],
                                     max(Z_hip - dz[i], 0.3),
                                     frame_w, frame_h, fx, fy)
        pts[:, 1] += self.hip_y_offset
        shoulder_mid = (pts[L_SHOULDER] + pts[R_SHOULDER]) / 2.0
        self.last_metric = pts
        self.last_hip_mid = hip_world.copy()

        # torso vector, median-filtered and pitch-clamped: RTMW3D shoulder z
        # is noisy per frame, which swung the chest forward and back like
        # Michael Jackson (user-reported)
        self._torso_hist.append(shoulder_mid - hip_world)
        torso = np.median(np.array(self._torso_hist), axis=0)

        yaw = math.radians(self.yaw_offset_deg)
        c, s = math.cos(yaw), math.sin(yaw)

        def _yaw_rot(v: np.ndarray) -> np.ndarray:
            return np.array([c * v[0] + s * v[2], v[1],
                             -s * v[0] + c * v[2]])

        def off(*idxs: int) -> np.ndarray:
            p = np.mean([pts[i] for i in idxs], axis=0)
            v = (p - hip_world) * self.scale_m
            n = np.linalg.norm(v)
            if n > self.max_offset_m:
                v = v / n * self.max_offset_m
            return _yaw_rot(v)

        out: list[TrackerPose] = []

        # hips
        hips_rot = _rot_from_triad(pts[R_HIP] - pts[L_HIP], torso)
        out.append(TrackerPose("hip", hip_world.copy(),
                               R.from_matrix(hips_rot).as_quat()))

        # chest: sternum — 65% of the way UP from hips to shoulders
        chest_pos = hip_world + _yaw_rot(torso * 0.65 * self.scale_m)
        n = np.linalg.norm(chest_pos - hip_world)
        if n > self.max_offset_m:
            chest_pos = hip_world + (chest_pos - hip_world) / n * self.max_offset_m
        chest_rot = _rot_from_triad(pts[R_SHOULDER] - pts[L_SHOULDER], torso)
        out.append(TrackerPose("chest", chest_pos,
                               R.from_matrix(chest_rot).as_quat()))

        # feet: position = ankle, rotation derived from stable leg plane
        # (eliminates spinning caused by 5px heel-toe noise!)
        feet = ((R_ANKLE, R_KNEE, R_HIP, "r_foot"),
                (L_ANKLE, L_KNEE, L_HIP, "l_foot"))
        if self.swap_feet:
            feet = tuple(reversed(feet))
        for ankle_i, knee_i, hip_i, name in feet:
            y_shin = _unit(pts[knee_i] - pts[ankle_i])  # shin vector (up)
            leg_vec = _unit(pts[hip_i] - pts[ankle_i])
            z_lat = np.cross(leg_vec, y_shin)
            if np.linalg.norm(z_lat) < 1e-4:
                z_lat = _unit(pts[R_HIP] - pts[L_HIP])
            z_lat = _unit(z_lat)
            x_fwd = _unit(np.cross(y_shin, z_lat))      # forward along knee bend plane
            foot_rot = np.vstack((x_fwd, y_shin, z_lat)).T
            out.append(TrackerPose(name, hip_world + off(ankle_i),
                                   R.from_matrix(foot_rot).as_quat()))

        # knees: position = knee joint, rotation from the leg plane
        knees = ((R_HIP, R_KNEE, R_ANKLE, "r_knee"),
                 (L_HIP, L_KNEE, L_ANKLE, "l_knee"))
        for hip_i, knee_i, ankle_i, name in knees:
            y = _unit(pts[knee_i] - pts[ankle_i])
            w = _unit(pts[hip_i] - pts[ankle_i])
            z = np.cross(w, y)
            if np.linalg.norm(z) < 1e-4:
                # Leg is straight: knee plane is degenerate.
                # Use body lateral axis (hip line) to define knee orientation
                lateral = _unit(pts[R_HIP] - pts[L_HIP])
                z_straight = _unit(np.cross(lateral, y))
                if np.linalg.norm(z_straight) < 1e-4:
                    knee_rot = np.eye(3)
                else:
                    x = _unit(np.cross(y, z_straight))
                    knee_rot = np.vstack((x, y, z_straight)).T
            else:
                x = _unit(np.cross(y, _unit(z)))
                knee_rot = np.vstack((x, y, _unit(z))).T
            out.append(TrackerPose(name, hip_world + off(knee_i),
                                   R.from_matrix(knee_rot).as_quat()))

        # ankles (lower leg): SlimeVR's x8 "Enhanced Core Set" slot — same
        # joint as the foot tracker, orientation follows the shin. VRChat has
        # no ankle role; these ride only to SlimeVR/SteamVR (OSC drops them).
        # Degenerate geometry (missing/overlapping landmarks) must never
        # crash the pipeline: fall back to identity.
        ankles = ((R_KNEE, R_ANKLE, "r_ankle"),
                  (L_KNEE, L_ANKLE, "l_ankle"))
        lateral = _unit(pts[R_HIP] - pts[L_HIP])
        for knee_i, ankle_i, name in ankles:
            ankle_rot = np.eye(3)
            try:
                y = _unit(pts[knee_i] - pts[ankle_i])
                z = _unit(np.cross(lateral, y))
                x = _unit(np.cross(y, z))
                cand = np.vstack((x, y, z)).T
                if np.isfinite(cand).all() \
                        and np.linalg.det(cand) > 0.9:
                    ankle_rot = cand
            except Exception:
                pass
            out.append(TrackerPose(name, hip_world + off(ankle_i),
                                   R.from_matrix(ankle_rot).as_quat()))

        if self.flip_x:
            # mirror positions and rotations across the YZ plane. Rotations
            # must be conjugated by the reflection matrix (M·R·M stays a
            # proper rotation); negating quaternion components directly is
            # the classic left/right-swap bug.
            M = np.diag([-1.0, 1.0, 1.0])
            for t in out:
                t.position = M @ t.position
                Rm = R.from_quat(t.quat_xyzw).as_matrix()
                t.quat_xyzw = R.from_matrix(M @ Rm @ M).as_quat()

        if self.ground_constraint:
            self._ground.apply(out, time.monotonic())

        return out
