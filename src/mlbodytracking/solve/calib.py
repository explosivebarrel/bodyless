"""Snapshot calibration from a standing pose (docs/01 user scenario).

Flow: stand straight, face the camera, press the web-UI buttons.
- Scale: measure hip->ankle in the metric skeleton, match it to the
  anthropometric prior (leg ≈ 48% of height × user_height_m).
- Yaw: zero the shoulder-axis depth component, i.e. make shoulders parallel
  to the camera X axis for a frontal stance.
"""

import numpy as np

from mlbodytracking.solve.geometry import fov_from_focal
from mlbodytracking.solve.skeleton import (
    L_ANKLE, L_HIP, L_SHOULDER, R_ANKLE, R_HIP, R_SHOULDER, SkeletonSolver)

LEG_FRACTION_OF_HEIGHT = 0.48  # hip->ankle standing, anthropometric prior


def calibrate_scale(solver: SkeletonSolver) -> dict:
    pts = solver.last_metric
    if pts is None:
        return {"error": "no pose detected yet — stand in frame first"}
    hip_mid = (pts[L_HIP] + pts[R_HIP]) / 2.0
    ankle_mid = (pts[L_ANKLE] + pts[R_ANKLE]) / 2.0
    leg = float(np.linalg.norm(ankle_mid - hip_mid))
    if leg < 0.15:
        return {"error": "legs too close to hips — stand up straight",
                "leg_m": round(leg, 3)}
    expected = LEG_FRACTION_OF_HEIGHT * solver.user_height_m
    factor = expected / leg
    if not 0.5 <= factor <= 2.0:
        # the metric skeleton is >2x off: the depth vote believes a wrong
        # distance — almost always a wrong fov_deg for this camera (zoom /
        # different lens). Baking a clamped scale would just poison every
        # offset; the fix is measuring the real focal length first.
        return {
            "error": (f"depth estimate is {1.0 / factor:.1f}x off — run FOV "
                      "calibration (stand at a known distance) first, then "
                      "scale again"),
            "leg_m": round(leg, 3), "expected_m": round(expected, 3),
            "factor": round(factor, 3),
        }
    # SET, not multiply: last_metric is raw (scale-independent), so each
    # measure computes the same factor — accumulating multiplied the same
    # noise factor on every click and the value never converged
    solver.scale_m = float(np.clip(factor, 0.3, 3.0))
    # Align standing hip height to expected hip height (this one DOES
    # converge by accumulation: current_hip_y already includes the offset)
    current_hip_y = float(hip_mid[1])
    solver.hip_y_offset += (solver.hip_height_eff - current_hip_y)
    return {"leg_m": round(leg, 3), "expected_m": round(expected, 3),
            "factor": round(factor, 3), "scale_m": round(solver.scale_m, 3),
            "hip_y_offset": round(solver.hip_y_offset, 3)}


def calibrate_yaw(solver: SkeletonSolver) -> dict:
    pts = solver.last_metric
    if pts is None:
        return {"error": "no pose detected yet — stand in frame first"}
    d = pts[R_SHOULDER] - pts[L_SHOULDER]
    # When facing camera: R_SHOULDER has x < 0, L_SHOULDER has x > 0, so d[0] < 0.
    # Deviation from facing camera (which is -X axis) is arctan2(d[2], -d[0]).
    ang = float(np.degrees(np.arctan2(d[2], -d[0])))
    # SET, not add: last_metric is pre-yaw, so the measured correction is
    # the same on every click (accumulating re-added ~180 each time and
    # the value never converged)
    solver.yaw_offset_deg = ang
    return {"shoulder_axis_deg": round(ang, 1),
            "yaw_offset_deg": round(solver.yaw_offset_deg, 1)}


def reset_calibration(solver: SkeletonSolver) -> dict:
    solver.reset()
    return {"scale_m": 1.0, "yaw_offset_deg": 0.0, "hip_y_offset": 0.0}


def calibrate_fov_geom(k2d: np.ndarray, frame_w: int, frame_h: int,
                       anchor_dist_m: float, user_height_m: float,
                       cam_height_m: float = 1.2,
                       cam_pitch_deg: float = 0.0) -> dict:
    """Closed-form pinhole FOV calibration from 2D pixel height at a known anchor distance.

    Eliminates circular feedback loops by computing focal length directly from
    pinhole ray geometry: f = delta_v / delta_eta, where delta_eta is the
    theoretical slope span in camera coordinates for anatomical landmarks.
    Independent of previous solver FOV state; stable across repeated calls.
    """
    import math
    if k2d is None or len(k2d) < 17:
        return {"error": "no 2D keypoints available — stand in frame first"}

    if not 0.3 <= anchor_dist_m <= 10.0:
        return {"error": f"invalid anchor distance {anchor_dist_m}m (must be 0.3..10m)"}

    # Camera coordinate transform helper
    # Camera is at (0, cam_height_m, 0), tilted down by cam_pitch_deg
    pitch_rad = math.radians(cam_pitch_deg)
    cos_p = math.cos(pitch_rad)
    sin_p = math.sin(pitch_rad)

    def cam_slope(y_world: float) -> float:
        # y_world is height above floor (m). Anchor is at horizontal distance anchor_dist_m
        y_rel = y_world - cam_height_m
        z_rel = anchor_dist_m
        # OpenCV camera space: Yc down, Zc forward
        yc = -(y_rel * cos_p + z_rel * sin_p)
        zc = -y_rel * sin_p + z_rel * cos_p
        if zc <= 0.1:
            zc = 0.1
        return yc / zc

    # Landmark validity check (points at (0, 0) or off-screen are unobserved)
    def is_valid_pt(idx: int) -> bool:
        if idx >= len(k2d):
            return False
        u, v = float(k2d[idx][0]), float(k2d[idx][1])
        return not (abs(u) < 1.0 and abs(v) < 1.0) and (-20 <= v <= frame_h + 20)

    def pt_v(idx: int) -> float:
        return float(k2d[idx][1])

    # Anthropometric vertical heights above floor (m)
    h = user_height_m
    pairs = []

    # Shoulders to Ankles
    if is_valid_pt(5) and is_valid_pt(6) and is_valid_pt(15) and is_valid_pt(16):
        pairs.append(("shoulders_to_ankles",
                      (pt_v(5) + pt_v(6)) / 2.0, 0.80 * h,
                      (pt_v(15) + pt_v(16)) / 2.0, 0.04 * h))

    # Shoulders to Knees
    if is_valid_pt(5) and is_valid_pt(6) and is_valid_pt(13) and is_valid_pt(14):
        pairs.append(("shoulders_to_knees",
                      (pt_v(5) + pt_v(6)) / 2.0, 0.80 * h,
                      (pt_v(13) + pt_v(14)) / 2.0, 0.28 * h))

    # Hips to Ankles
    if is_valid_pt(11) and is_valid_pt(12) and is_valid_pt(15) and is_valid_pt(16):
        pairs.append(("hips_to_ankles",
                      (pt_v(11) + pt_v(12)) / 2.0, 0.52 * h,
                      (pt_v(15) + pt_v(16)) / 2.0, 0.04 * h))

    # Shoulders to Hips (Torso length = 0.28 * h)
    if is_valid_pt(5) and is_valid_pt(6) and is_valid_pt(11) and is_valid_pt(12):
        pairs.append(("shoulders_to_hips",
                      (pt_v(5) + pt_v(6)) / 2.0, 0.80 * h,
                      (pt_v(11) + pt_v(12)) / 2.0, 0.52 * h))

    # Nose to Ankles
    if is_valid_pt(0) and is_valid_pt(15) and is_valid_pt(16):
        pairs.append(("nose_to_ankles",
                      pt_v(0), 0.93 * h,
                      (pt_v(15) + pt_v(16)) / 2.0, 0.04 * h))

    focals = []
    for name, v_top, y_top, v_bot, y_bot in pairs:
        dv = abs(v_bot - v_top)
        d_eta = abs(cam_slope(y_bot) - cam_slope(y_top))
        if dv < 10 or d_eta < 1e-4:
            continue
        f_cand = dv / d_eta
        focals.append(f_cand)

    if not focals:
        return {"error": "cannot measure body landmarks in 2D image"}

    f_med = float(np.median(focals))
    fov_deg = fov_from_focal(frame_w, frame_h, f_med)

    if not 30.0 <= fov_deg <= 160.0:
        return {"error": f"implausible fov {fov_deg:.0f}° — check distance and camera setup",
                "fov_deg": round(fov_deg, 1)}

    spread = 0.0
    if len(focals) > 1:
        fovs = [fov_from_focal(frame_w, frame_h, f) for f in focals]
        spread = float(max(fovs) - min(fovs))

    return {
        "fov_deg": round(fov_deg, 1),
        "focal_px": round(f_med, 1),
        "distance_m": round(anchor_dist_m, 2),
        "samples": len(focals),
        "spread_deg": round(spread, 1),
        "method": "geometric"
    }
