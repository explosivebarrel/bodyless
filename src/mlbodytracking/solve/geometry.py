"""Centralized projective and camera geometry functions.

Handles:
- Orientation-invariant pinhole focal length (portrait vs landscape)
- Pixel-to-ray direction in world coordinates (pitch and roll extrinsics)
- World-to-pixel projection (inverse pitch and roll)
- Ground plane geometry and camera preview overlays
"""

import math

import cv2
import numpy as np

from mlbodytracking.overlay import apply_overlay, dashed_line, hex_bgr


def focal_px(frame_w: int, frame_h: int, fov_deg: float) -> float:
    """Pinhole focal length in pixels, invariant to camera orientation (portrait/landscape)."""
    sensor_w = max(frame_w, frame_h)
    return (sensor_w / 2.0) / math.tan(math.radians(fov_deg / 2.0))


def fov_from_focal(frame_w: int, frame_h: int, f_px: float) -> float:
    """Field of view in degrees derived from pixel focal length and sensor width."""
    sensor_w = max(frame_w, frame_h)
    return 2.0 * math.degrees(math.atan((sensor_w / 2.0) / f_px))


def pixel_to_ray_dir(u: float, v: float, frame_w: int, frame_h: int,
                     fx: float, fy: float,
                     pitch_deg: float = 0.0, roll_deg: float = 0.0) -> np.ndarray:
    """Camera ray through pixel (u,v), in world axes.

    Roll rotates transverse components around the view axis;
    Pitch tilts around the camera x-axis:
        v_world = R_pitch * R_roll * v_camera
    """
    d = np.array([(u - frame_w / 2.0) / fx,
                  -(v - frame_h / 2.0) / fy,
                  1.0])
    r = math.radians(roll_deg)
    if r:
        c, s = math.cos(r), math.sin(r)
        d = np.array([d[0] * c - d[1] * s, d[0] * s + d[1] * c, d[2]])
    p = math.radians(pitch_deg)
    if p:
        c, s = math.cos(p), math.sin(p)
        d = np.array([d[0], d[1] * c - d[2] * s, d[1] * s + d[2] * c])
    return d


def world_to_pixel(x: float, y_up: float, z_fwd: float,
                   frame_w: int, frame_h: int,
                   fx: float, fy: float | None = None,
                   pitch_deg: float = 0.0, roll_deg: float = 0.0) -> tuple[int, int] | None:
    """Project a world point (x right, y up, z horizontal-forward) to pixel (u, v).

    Applies inverse pitch, then inverse roll (exact inverse of pixel_to_ray_dir).
    Returns None if the point lies behind the camera (z < 0.05).
    """
    if fy is None:
        fy = fx
    cx, cy = frame_w / 2.0, frame_h / 2.0
    p = math.radians(pitch_deg)
    sp, cp = math.sin(p), math.cos(p)
    r = math.radians(roll_deg)
    sr, cr = math.sin(r), math.cos(r)

    z = -y_up * sp + z_fwd * cp          # pre-roll ray z (unpitched last)
    if z < 0.05:
        return None
    c2y = y_up * cp + z_fwd * sp         # pre-roll ray y (Y-up)
    c1x = x * cr + c2y * sr
    c1y = -x * sr + c2y * cr
    return (int(round(cx + fx * c1x / z)),
            int(round(cy - fy * c1y / z)))


def draw_floor_geometry(img: np.ndarray | None, solver,
                        overlay: dict | None = None) -> np.ndarray | None:
    """Preview overlay: the configured anchor (circle or axes) + the dashed
    floor line from the camera's ground projection to it.

    World points are projected through the pinhole with inverse pitch and roll,
    so the floor mark tilts with the physical camera tilt.
    """
    if img is None:
        return None
    ov = apply_overlay(None, overlay)
    h_cam = getattr(solver, "camera_height_m", None)
    anchor = getattr(solver, "hip_depth_m", None)
    ax = float(getattr(solver, "anchor_x_m", 0.0) or 0.0)
    if not h_cam or not anchor or anchor <= 0.2:
        return img

    fh, fw = img.shape[:2]
    fov = getattr(solver, "fov_deg", None) or 100.0
    fx = focal_px(fw, fh, fov)
    pitch = getattr(solver, "camera_pitch_deg", 0.0) or 0.0
    roll = getattr(solver, "camera_roll_deg", 0.0) or 0.0

    def floor_pt(d: float, x: float = ax) -> tuple[int, int] | None:
        return world_to_pixel(x, -h_cam, d, fw, fh, fx, fx, pitch, roll)

    va = floor_pt(anchor, ax)
    if va is None or not (0 <= va[1] < fh):
        return img

    a_color = hex_bgr(ov["cam_anchor_color"], (0, 165, 255))
    f_color = hex_bgr(ov["cam_floor_color"])
    f_w = max(1, int(ov["cam_floor_width"]))
    size_m = float(ov["cam_anchor_size_cm"]) / 100.0

    if ov["cam_anchor_style"] == "axes":
        # floor axes at the anchor: forward (long, arrowed), right, up — rotated
        # by -yaw_offset_deg so forward reflects the calibrated person heading
        yaw_rad = math.radians(float(getattr(solver, "yaw_offset_deg", 0.0) or 0.0))
        c_y, s_y = math.cos(yaw_rad), math.sin(yaw_rad)
        f_len = size_m * 2
        vf = floor_pt(anchor + c_y * f_len, x=ax - s_y * f_len)
        vr = floor_pt(anchor + s_y * size_m, x=ax + c_y * size_m)
        up = world_to_pixel(ax, -h_cam + size_m, anchor, fw, fh, fx, fx, pitch, roll)
        w = f_w + 1
        if vf:
            cv2.arrowedLine(img, va, vf, a_color, w, cv2.LINE_AA, tipLength=0.12)
        if vr:
            cv2.line(img, va, vr, a_color, w, cv2.LINE_AA)
        if up and 0 <= up[1] < fh:
            cv2.line(img, va, up, a_color, w, cv2.LINE_AA)
    else:
        # circle ON the floor plane: sample the world circle and project
        n = 28
        pts = [floor_pt(anchor + size_m * math.sin(t),
                        x=ax + size_m * math.cos(t))
               for t in (2 * math.pi * i / n for i in range(n))]
        if all(pts):
            cv2.polylines(img, [np.array(pts, dtype=np.int32)], True,
                          a_color, f_w + 1, cv2.LINE_AA)

    pr = floor_pt(anchor, x=ax + size_m)
    rad = max(8, int(math.hypot(pr[0] - va[0], pr[1] - va[1]))) if pr else 12
    cv2.putText(img, "anchor", (va[0] + rad + 4, va[1] + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, a_color, 1, cv2.LINE_AA)

    # dashed floor line: camera ground point -> anchor
    v0 = floor_pt(0.15, 0.0)
    cx = fw / 2.0
    y0 = fh - 1 if v0 is None else min(v0[1], fh - 1)
    dashed_line(img, (int(round(cx)), int(round(y0))), va, f_color, f_w,
                int(ov["cam_floor_dash_on"]), int(ov["cam_floor_dash_off"]))
    return img
