"""Preview overlay style: shared defaults + hex->BGR + dashed lines.

The overlay section of config.json is user-tunable (colors/widths/dash/
anchor style — accessibility: tuned for the user's color vision) and is
consumed by the server-side preview drawing (main.draw_floor_geometry,
pose detector skeletons) and the frontend iso view.
"""

import math
import re

import cv2

DEFAULT_OVERLAY = {
    # camera preview overlay
    "cam_skel_color": "#00c800", "cam_skel_width": 2,
    "cam_anchor_style": "circle", "cam_anchor_color": "#ffa500",
    "cam_anchor_size_cm": 15.0,
    "cam_floor_color": "#aaaaaa", "cam_floor_width": 1,
    "cam_floor_dash_on": 4, "cam_floor_dash_off": 4,
    # isometric view overlay
    "iso_skel_color": "#99aadd", "iso_skel_width": 3,
    "iso_anchor_style": "circle", "iso_anchor_color": "#ffa500",
    "iso_anchor_size_cm": 15.0,
    "iso_floor_color": "#aaaaaa", "iso_floor_width": 1,
    "iso_floor_dash_on": 4, "iso_floor_dash_off": 4,
    "iso_camera_color": "#4488ff",
}


def hex_bgr(hex_color: str, fallback=(170, 170, 170)) -> tuple:
    """'#rrggbb' -> BGR tuple for cv2 (config stores RGB hex)."""
    m = re.fullmatch(r"#?([0-9a-fA-F]{6})", str(hex_color or ""))
    if not m:
        return fallback
    v = bytes.fromhex(m.group(1))
    return (v[2], v[1], v[0])


def dashed_line(img, p0, p1, color, width: int, on: int, off: int) -> None:
    """Dash pattern in pixels along the segment; on<=0 -> solid."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length < 1 or on <= 0 or off <= 0:
        cv2.line(img, p0, p1, color, width, cv2.LINE_AA)
        return
    ux, uy = dx / length, dy / length
    t = 0.0
    drawing = True
    while t < length:
        t1 = min(t + (on if drawing else off), length)
        if drawing:
            cv2.line(img, (int(round(p0[0] + ux * t)),
                           int(round(p0[1] + uy * t))),
                     (int(round(p0[0] + ux * t1)),
                      int(round(p0[1] + uy * t1))),
                     color, width, cv2.LINE_AA)
        t = t1
        drawing = not drawing


def apply_overlay(base: dict | None, patch: dict | None) -> dict:
    return {**DEFAULT_OVERLAY, **(base or {}), **(patch or {})}
