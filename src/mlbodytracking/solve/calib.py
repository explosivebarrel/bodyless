"""Snapshot calibration from a standing pose (docs/01 user scenario).

Flow: stand straight, face the camera, press the web-UI buttons.
- Scale: measure hip->ankle in the metric skeleton, match it to the
  anthropometric prior (leg ≈ 48% of height × user_height_m).
- Yaw: zero the shoulder-axis depth component, i.e. make shoulders parallel
  to the camera X axis for a frontal stance.
"""

import numpy as np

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
    ang = float(np.degrees(np.arctan2(d[2], d[0])))
    # SET, not add: last_metric is pre-yaw, so the measured correction is
    # the same on every click (accumulating re-added ~180 each time and
    # the value never converged)
    solver.yaw_offset_deg = ang
    return {"shoulder_axis_deg": round(ang, 1),
            "yaw_offset_deg": round(solver.yaw_offset_deg, 1)}


def reset_calibration(solver: SkeletonSolver) -> dict:
    solver.reset()
    return {"scale_m": 1.0, "yaw_offset_deg": 0.0, "hip_y_offset": 0.0}
