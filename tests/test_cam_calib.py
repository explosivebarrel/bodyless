"""Unit tests for marker (ArUco) and markerless (verticals) optical camera calibration."""

import math
import cv2
import numpy as np

from mlbodytracking.solve.cam_calib import (
    calibrate_from_aruco_floor,
    calibrate_from_verticals,
    generate_aruco_sheet_png,
    up_vec_to_pitch_roll,
)
from mlbodytracking.solve.geometry import focal_px, world_to_pixel


def test_up_vec_to_pitch_roll_matches_world_to_pixel():
    for pitch_exp, roll_exp in [(0.0, 0.0), (28.5, 4.0), (20.0, -7.5), (15.0, 90.0)]:
        p, r = math.radians(pitch_exp), math.radians(roll_exp)
        ux = math.cos(p) * math.sin(r)
        uy = -math.cos(p) * math.cos(r)
        uz = -math.sin(p)
        pitch_got, roll_got = up_vec_to_pitch_roll(ux, uy, uz)
        assert abs(pitch_got - pitch_exp) < 0.05
        assert abs(roll_got - roll_exp) < 0.05


def test_aruco_floor_calibration_recovers_pitch_roll_and_height():
    w, h, fov = 1280, 720, 100.0
    fx = focal_px(w, h, fov)
    cam_h = 2.0
    pitch_exp = 30.0
    roll_exp = 5.0
    size_m = 0.35

    # Render synthetic DICT_4X4_50 ID 0 marker flat on floor at z=2.5m
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(dictionary, 0, 200)
    half = size_m / 2.0
    z_m = 2.5
    # Project 4 outer corners of marker on floor (y_up = -cam_h)
    world_corners = [
        (-half, -cam_h, z_m + half),
        (half, -cam_h, z_m + half),
        (half, -cam_h, z_m - half),
        (-half, -cam_h, z_m - half),
    ]
    dst_pts = np.array(
        [world_to_pixel(x, y, z, w, h, fx, fx, pitch_exp, roll_exp) for x, y, z in world_corners],
        dtype=np.float32,
    )
    src_pts = np.array([[0, 0], [199, 0], [199, 199], [0, 199]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    frame = np.full((h, w, 3), 240, dtype=np.uint8)
    warped = cv2.warpPerspective(cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR), H, (w, h), borderValue=(240, 240, 240))
    mask = cv2.warpPerspective(np.full((200, 200), 255, dtype=np.uint8), H, (w, h))
    frame[mask > 128] = warped[mask > 128]

    res = calibrate_from_aruco_floor(frame, fov_deg=fov, marker_size_m=size_m)
    assert "error" not in res, res
    assert res["method"] == "aruco"
    assert res["marker_id"] == 0
    assert abs(res["pitch_deg"] - pitch_exp) < 1.0, res
    assert abs(res["roll_deg"] - roll_exp) < 1.0, res
    assert abs(res["camera_height_m"] - cam_h) < 0.08, res


def test_verticals_calibration_recovers_pitch_and_roll():
    w, h, fov = 1280, 720, 100.0
    fx = focal_px(w, h, fov)
    pitch_exp, roll_exp = 25.0, 4.0

    frame = np.full((h, w, 3), 230, dtype=np.uint8)
    # Draw several vertical world pillars at different (x, z)
    for x_w, z_w in [(-1.4, 3.0), (-0.7, 3.5), (0.8, 3.2), (1.5, 2.8)]:
        p_bot = world_to_pixel(x_w, -1.5, z_w, w, h, fx, fx, pitch_exp, roll_exp)
        p_top = world_to_pixel(x_w, 1.0, z_w, w, h, fx, fx, pitch_exp, roll_exp)
        if p_bot and p_top:
            cv2.line(frame, p_bot, p_top, (20, 20, 20), 4, cv2.LINE_AA)

    res = calibrate_from_verticals(frame, fov_deg=fov)
    assert "error" not in res, res
    assert res["method"] == "verticals"
    assert abs(res["pitch_deg"] - pitch_exp) < 2.0, res
    assert abs(res["roll_deg"] - roll_exp) < 1.5, res


def test_generate_aruco_sheet_png():
    png = generate_aruco_sheet_png(marker_id=0)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png) > 1000


def test_calibrate_multiview_aruco_multi_markers():
    import math
    from mlbodytracking.solve.cam_calib import calibrate_multiview_aruco
    from mlbodytracking.solve.geometry import focal_px

    w, h, fov = 1280, 720, 90.0
    f = focal_px(w, h, fov)
    K = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    def _render_multi(rvec, tvec, offsets):
        frame = np.full((h, w, 3), 240, dtype=np.uint8)
        half = 0.30 / 2.0
        for mid, (ox, oy) in offsets:
            obj = np.array([
                [ox - half, oy + half, 0.0],
                [ox + half, oy + half, 0.0],
                [ox + half, oy - half, 0.0],
                [ox - half, oy - half, 0.0],
            ], dtype=np.float64)
            img_pts, _ = cv2.projectPoints(obj, rvec, tvec, K, np.zeros(5))
            dst = img_pts.reshape(4, 2).astype(np.float32)
            marker = cv2.aruco.generateImageMarker(dictionary, mid, 240)
            src = np.array([[0, 0], [239, 0], [239, 239], [0, 239]], dtype=np.float32)
            H = cv2.getPerspectiveTransform(src, dst)
            warped = cv2.warpPerspective(cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR), H, (w, h), borderValue=(240, 240, 240))
            mask = cv2.warpPerspective(np.full((240, 240), 255, dtype=np.uint8), H, (w, h))
            frame[mask > 128] = warped[mask > 128]
        return frame

    offsets = [(0, (0.0, 0.0)), (1, (0.8, 0.2)), (2, (-0.7, -0.2))]
    R0 = cv2.Rodrigues(np.array([math.radians(130.0), 0.0, 0.0]))[0]
    rvec0, _ = cv2.Rodrigues(R0)
    tvec0 = np.array([0.0, 0.2, 2.8], dtype=np.float64)

    Ry = cv2.Rodrigues(np.array([0.0, math.radians(-38.0), 0.0]))[0]
    R1 = Ry @ R0
    rvec1, _ = cv2.Rodrigues(R1)
    tvec1 = np.array([-0.1, 0.2, 2.9], dtype=np.float64)

    f0 = _render_multi(rvec0, tvec0, offsets)
    f1 = _render_multi(rvec1, tvec1, offsets)

    res = calibrate_multiview_aruco(
        frames_by_slot={0: f0, 1: f1},
        fovs_by_slot={0: fov, 1: fov},
        marker_size_m=0.30,
    )
    assert "error" not in res, res
    assert res["markers_used"] == [0, 1, 2]
    assert 33.0 < res["convergence_deg"] < 43.0, res
    assert res["baseline_m"] > 1.2, res
