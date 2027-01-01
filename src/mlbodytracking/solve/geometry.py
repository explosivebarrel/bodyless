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


def camera_rotation_matrix(pitch_deg: float = 0.0, roll_deg: float = 0.0) -> np.ndarray:
    """Return 3x3 rotation matrix ``R = R_pitch @ R_roll`` from camera frame to world gravity frame."""
    p = math.radians(pitch_deg or 0.0)
    r = math.radians(roll_deg or 0.0)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    return np.array([
        [cr, -sr, 0.0],
        [cp * sr, cp * cr, -sp],
        [sp * sr, sp * cr, cp],
    ], dtype=float)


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


def _world_to_cam_cv(x: float, y_up: float, z_fwd: float,
                     pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Convert camera-relative world point (x right, y up, z fwd) to OpenCV camera coords."""
    p = math.radians(pitch_deg)
    sp, cp = math.sin(p), math.cos(p)
    r = math.radians(roll_deg)
    sr, cr = math.sin(r), math.cos(r)
    z = -y_up * sp + z_fwd * cp
    c2y = y_up * cp + z_fwd * sp
    c1x = x * cr + c2y * sr
    c1y = -x * sr + c2y * cr
    return np.array([c1x, -c1y, z], dtype=float)


def _clip_and_project_cv_segment(
    p0_cv: np.ndarray, p1_cv: np.ndarray, fw: int, fh: int, fx: float,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Clip a 3D OpenCV-space segment to z >= 0.05 and project/clip to image bounds."""
    z0, z1 = float(p0_cv[2]), float(p1_cv[2])
    if z0 < 0.05 and z1 < 0.05:
        return None
    a, b = p0_cv.copy(), p1_cv.copy()
    if z0 < 0.05:
        t = (0.05 - z0) / (z1 - z0)
        a = a + t * (b - a)
    elif z1 < 0.05:
        t = (0.05 - z1) / (z0 - z1)
        b = b + t * (a - b)
    cx, cy = fw / 2.0, fh / 2.0
    pa = (int(round(cx + fx * a[0] / a[2])), int(round(cy + fx * a[1] / a[2])))
    pb = (int(round(cx + fx * b[0] / b[2])), int(round(cy + fx * b[1] / b[2])))
    ok, qa, qb = cv2.clipLine((0, 0, fw, fh), pa, pb)
    return (qa, qb) if ok else None


def _draw_anchor_axes(img: np.ndarray, va: tuple[int, int],
                      vf: tuple[int, int] | None, vr: tuple[int, int] | None,
                      up: tuple[int, int] | None, w: int) -> None:
    """Draw equal-length positive local anchor axes (right, up, fwd) in BGR."""
    axes = (
        (vr, (182, 114, 244), "right"),  # magenta (#f472b6)
        (up, (238, 211, 34), "up"),      # cyan (#22d3ee)
        (vf, (21, 204, 250), "fwd"),     # yellow (#facc15)
    )
    for pt, col, lbl in axes:
        if pt is None:
            continue
        cv2.line(img, va, pt, col, w, cv2.LINE_AA)
        cv2.putText(img, lbl, (pt[0] + 3, pt[1] + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)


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
        # Equal-length positive local anchor axes (right, up, fwd)
        yaw_rad = math.radians(float(getattr(solver, "yaw_offset_deg", 0.0) or 0.0))
        c_y, s_y = math.cos(yaw_rad), math.sin(yaw_rad)
        a_len = size_m * 1.8
        vf = floor_pt(anchor + c_y * a_len, x=ax - s_y * a_len)
        vr = floor_pt(anchor + s_y * a_len, x=ax + c_y * a_len)
        up = world_to_pixel(ax, -h_cam + a_len, anchor, fw, fh, fx, fx, pitch, roll)
        if up is not None and not (0 <= up[1] < fh):
            up = None
        _draw_anchor_axes(img, va, vf, vr, up, f_w + 1)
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

    # dashed floor line: camera ground point -> anchor (exact 3D-clipped perspective)
    p0_cv = _world_to_cam_cv(0.0, -h_cam, 0.0, pitch, roll)
    p1_cv = _world_to_cam_cv(ax, -h_cam, anchor, pitch, roll)
    seg = _clip_and_project_cv_segment(p0_cv, p1_cv, fw, fh, fx)
    if seg is not None:
        dashed_line(img, seg[0], seg[1], f_color, f_w,
                    int(ov["cam_floor_dash_on"]), int(ov["cam_floor_dash_off"]))
    return img


def draw_secondary_floor_geometry(
    img: np.ndarray | None,
    solver,
    ext: tuple,
    overlay: dict | None = None,
) -> np.ndarray | None:
    """Draw the shared 3D floor anchor and Cam 1's own ground->anchor floor line."""
    if img is None or not ext or len(ext) < 4:
        return img
    ov = apply_overlay(None, overlay)
    h_cam = getattr(solver, "camera_height_m", None)
    anchor = getattr(solver, "hip_depth_m", None)
    ax = float(getattr(solver, "anchor_x_m", 0.0) or 0.0)
    if not h_cam or not anchor or anchor <= 0.2:
        return img

    R_1to0, t_1to0, _, fov1 = ext[:4]
    R10 = np.asarray(R_1to0, dtype=float).reshape(3, 3)
    t10 = np.asarray(t_1to0, dtype=float).reshape(3)
    R01 = R10.T

    pitch = float(getattr(solver, "camera_pitch_deg", 0.0) or 0.0)
    roll = float(getattr(solver, "camera_roll_deg", 0.0) or 0.0)
    fh, fw = img.shape[:2]
    fx1 = focal_px(fw, fh, float(fov1 or 80.0))

    def to_cam1_cv(x: float, y_up: float, z_fwd: float) -> np.ndarray:
        p0_cv = _world_to_cam_cv(x, y_up, z_fwd, pitch, roll)
        return R01 @ (p0_cv - t10)

    def proj1(p_cv: np.ndarray) -> tuple[int, int] | None:
        if p_cv[2] < 0.05:
            return None
        return (
            int(round(fw / 2.0 + fx1 * p_cv[0] / p_cv[2])),
            int(round(fh / 2.0 + fx1 * p_cv[1] / p_cv[2])),
        )

    pa_cv = to_cam1_cv(ax, -h_cam, anchor)
    va = proj1(pa_cv)
    if va is None or not (0 <= va[0] < fw and 0 <= va[1] < fh):
        return img

    a_color = hex_bgr(ov["cam_anchor_color"], (0, 165, 255))
    f_color = hex_bgr(ov["cam_floor_color"])
    f_w = max(1, int(ov["cam_floor_width"]))
    size_m = float(ov["cam_anchor_size_cm"]) / 100.0

    if ov["cam_anchor_style"] == "axes":
        yaw_rad = math.radians(float(getattr(solver, "yaw_offset_deg", 0.0) or 0.0))
        c_y, s_y = math.cos(yaw_rad), math.sin(yaw_rad)
        a_len = size_m * 1.8
        vf = proj1(to_cam1_cv(ax - s_y * a_len, -h_cam, anchor + c_y * a_len))
        vr = proj1(to_cam1_cv(ax + c_y * a_len, -h_cam, anchor + s_y * a_len))
        up = proj1(to_cam1_cv(ax, -h_cam + a_len, anchor))
        _draw_anchor_axes(img, va, vf, vr, up, f_w + 1)
    else:
        n = 28
        pts = [
            proj1(to_cam1_cv(ax + size_m * math.cos(t), -h_cam, anchor + size_m * math.sin(t)))
            for t in (2 * math.pi * i / n for i in range(n))
        ]
        if all(pts):
            cv2.polylines(img, [np.array(pts, dtype=np.int32)], True, a_color, f_w + 1, cv2.LINE_AA)

    pr = proj1(to_cam1_cv(ax + size_m, -h_cam, anchor))
    rad = max(8, int(math.hypot(pr[0] - va[0], pr[1] - va[1]))) if pr else 12
    cv2.putText(img, "anchor", (va[0] + rad + 4, va[1] + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, a_color, 1, cv2.LINE_AA)

    # Cam 1's ground projection in Cam 0 world space:
    # Cam 1 origin in Cam 0 OpenCV space is t10; convert t10 -> Cam 0 world -> y = -h_cam -> Cam 1 OpenCV
    R_cam = camera_rotation_matrix(pitch_deg=pitch, roll_deg=roll)
    cam1_w = R_cam @ np.array([t10[0], -t10[1], t10[2]], dtype=float)
    pg1_cv = to_cam1_cv(float(cam1_w[0]), -h_cam, float(cam1_w[2]))
    seg = _clip_and_project_cv_segment(pg1_cv, pa_cv, fw, fh, fx1)
    if seg is not None:
        dashed_line(img, seg[0], seg[1], f_color, f_w,
                    int(ov["cam_floor_dash_on"]), int(ov["cam_floor_dash_off"]))
    return img


draw_slot_floor_geometry = draw_secondary_floor_geometry
