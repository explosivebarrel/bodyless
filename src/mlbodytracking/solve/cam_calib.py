"""Automatic optical camera extrinsics calibration (pitch, roll, height) without IMU.

Supports two complementary methods for webcams (single or multi-camera):
1. ArUco floor marker (cv2.solvePnP with IPPE_SQUARE): +-0.1 deg pitch/roll + exact height.
   Also yields camera-to-marker extrinsics (rvec/tvec) for multi-camera alignment.
2. Room vertical vanishing point (markerless): estimates pitch and roll from vertical
   room edges (doorframes, walls, wardrobes) when no marker is on the floor.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from mlbodytracking.solve.geometry import focal_px


def up_vec_to_pitch_roll(ux: float, uy: float, uz: float) -> tuple[float, float]:
    """Convert world-UP unit vector (ux, uy, uz) in OpenCV camera frame (X right, Y down, Z fwd)
    into (camera_pitch_deg, camera_roll_deg) matching geometry.world_to_pixel.

    pitch_deg > 0 means camera tilted downward toward the floor.
    roll_deg is rotation around the optical axis (+90 deg = portrait CW).
    """
    n = math.sqrt(ux * ux + uy * uy + uz * uz)
    if n < 1e-8:
        return 0.0, 0.0
    ux, uy, uz = ux / n, uy / n, uz / n
    pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, -uz))))
    roll_deg = math.degrees(math.atan2(ux, -uy))
    return round(pitch_deg, 2), round(roll_deg, 2)


def _camera_matrix(w: int, h: int, fov_deg: float) -> np.ndarray:
    f = focal_px(w, h, fov_deg)
    return np.array(
        [
            [f, 0.0, w / 2.0],
            [0.0, f, h / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def calibrate_from_aruco_floor(
    frame_bgr: np.ndarray,
    fov_deg: float = 100.0,
    marker_size_m: float = 0.16,
    marker_id: int | None = None,
) -> dict[str, Any]:
    """Estimate camera pitch, roll, and height above floor from a flat ArUco marker on the floor."""
    if frame_bgr is None or frame_bgr.size == 0:
        return {"error": "empty frame"}
    if not hasattr(cv2, "aruco"):
        return {"error": "cv2.aruco is not available in this OpenCV build"}
    if marker_size_m <= 0.02 or marker_size_m > 2.0:
        return {"error": f"invalid marker size {marker_size_m} m"}

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    corners, ids, _ = detector.detectMarkers(gray)

    if ids is None or len(ids) == 0:
        return {"error": "ArUco marker (DICT_4X4_50) not found on floor"}

    idx = 0
    if marker_id is not None:
        matches = np.where(ids.ravel() == marker_id)[0]
        if len(matches) == 0:
            return {"error": f"ArUco marker ID {marker_id} not found (seen: {ids.ravel().tolist()})"}
        idx = int(matches[0])

    img_pts = corners[idx].reshape(4, 2).astype(np.float64)
    half = marker_size_m / 2.0
    # OpenCV ArUco corner order: top-left, top-right, bottom-right, bottom-left (+Z points up out of floor)
    obj_pts = np.array(
        [
            [-half, half, 0.0],
            [half, half, 0.0],
            [half, -half, 0.0],
            [-half, -half, 0.0],
        ],
        dtype=np.float64,
    )

    h, w = gray.shape[:2]
    K = _camera_matrix(w, h, fov_deg)
    dist = np.zeros(5, dtype=np.float64)

    flag = getattr(cv2, "SOLVEPNP_IPPE_SQUARE", cv2.SOLVEPNP_ITERATIVE)
    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=flag)
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return {"error": "solvePnP failed on detected marker"}

    R_m2c, _ = cv2.Rodrigues(rvec)
    t = tvec.ravel()
    # Marker +Z axis in camera frame; ensure it points from floor toward camera (dot(t, n) < 0)
    up_cam = R_m2c[:, 2].copy()
    if float(np.dot(t, up_cam)) > 0:
        up_cam = -up_cam

    height_m = float(abs(np.dot(t, up_cam)))
    dist_m = float(np.linalg.norm(t))
    pitch_deg, roll_deg = up_vec_to_pitch_roll(float(up_cam[0]), float(up_cam[1]), float(up_cam[2]))

    return {
        "method": "aruco",
        "marker_id": int(ids.ravel()[idx]),
        "pitch_deg": pitch_deg,
        "roll_deg": roll_deg,
        "camera_height_m": round(height_m, 3),
        "marker_dist_m": round(dist_m, 3),
        "rvec": [round(float(v), 5) for v in rvec.ravel()],
        "tvec": [round(float(v), 5) for v in t],
    }


def calibrate_from_verticals(
    frame_bgr: np.ndarray,
    fov_deg: float = 100.0,
    hint_roll_deg: float = 0.0,
) -> dict[str, Any]:
    """Estimate camera pitch and roll from vertical room edges (walls, doorframes) via vanishing point."""
    if frame_bgr is None or frame_bgr.size == 0:
        return {"error": "empty frame"}

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    h, w = gray.shape[:2]
    min_len = max(30.0, 0.08 * min(w, h))

    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    raw_lines = cv2.HoughLinesP(
        edges,
        rho=1.0,
        theta=np.pi / 180.0,
        threshold=max(40, int(min_len * 0.6)),
        minLineLength=int(min_len),
        maxLineGap=15,
    )
    if raw_lines is None or len(raw_lines) < 2:
        return {"error": "not enough vertical room edges detected"}

    # Expected 2D image up-direction given hint_roll_deg
    hr = math.radians(hint_roll_deg)
    ref_up = np.array([math.sin(hr), -math.cos(hr)], dtype=np.float64)

    # Filter segments within +-35 deg of expected vertical
    cos_thr = math.cos(math.radians(35.0))
    segs = []
    for line in np.asarray(raw_lines).reshape(-1, 4):
        x1, y1, x2, y2 = map(float, line)
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < min_len:
            continue
        u = np.array([dx / length, dy / length])
        if abs(float(np.dot(u, ref_up))) >= cos_thr:
            # Homogeneous line equation a*x + b*y + c = 0 (normalized a^2+b^2=1)
            a, b = -u[1], u[0]
            c = -(a * x1 + b * y1)
            segs.append((a, b, c, length))

    if len(segs) < 2:
        return {"error": "not enough near-vertical segments found (need at least 2)"}

    # Sort longest first and cap to keep pair search fast
    segs.sort(key=lambda s: s[3], reverse=True)
    segs = segs[:40]

    # RANSAC over pairwise intersections in homogeneous space
    best_vp = None
    best_score = -1.0
    n = len(segs)
    for i in range(n):
        l1 = np.array(segs[i][:3])
        for j in range(i + 1, n):
            l2 = np.array(segs[j][:3])
            vp = np.cross(l1, l2)
            # Reject parallel pairs? Actually near-parallel lines meet near infinity (pitch ~ 0), which IS valid!
            vp_norm = float(np.linalg.norm(vp))
            if vp_norm < 1e-9:
                continue
            vp_u = vp / vp_norm
            # Score by weighted inlier count: perpendicular pixel distance from segment midpoint/endpoints
            score = 0.0
            for a, b, c, length in segs:
                # Distance of homogeneous point to line when |vp_u[2]| > 1e-4, or angle alignment when at infinity
                if abs(vp_u[2]) > 1e-4:
                    px, py = vp_u[0] / vp_u[2], vp_u[1] / vp_u[2]
                    err = abs(a * px + b * py + c)
                    ang_err = abs(a * vp_u[0] + b * vp_u[1]) / max(1e-6, math.hypot(vp_u[0], vp_u[1]))
                    if err < max(25.0, 0.03 * max(w, h)) or ang_err < 0.035:
                        score += length
                else:
                    # Vanishing point at infinity: check alignment (a*vx + b*vy == 0)
                    ang_err = abs(a * vp_u[0] + b * vp_u[1])
                    if ang_err < 0.035:
                        score += length
            if score > best_score:
                best_score = score
                best_vp = vp_u

    if best_vp is None or best_score <= 0.0:
        return {"error": "failed to fit vertical vanishing point"}

    # Convert homogeneous vanishing point (vx, vy, vw) to 3D ray in OpenCV camera frame
    f = focal_px(w, h, fov_deg)
    cx, cy = w / 2.0, h / 2.0
    vx, vy, vw = float(best_vp[0]), float(best_vp[1]), float(best_vp[2])
    ray = np.array([(vx - cx * vw) / f, (vy - cy * vw) / f, vw], dtype=np.float64)
    ray_norm = float(np.linalg.norm(ray))
    if ray_norm < 1e-9:
        return {"error": "degenerate vanishing point ray"}
    ray /= ray_norm

    # Ensure ray points UP in the camera frame (matching ref_up)
    if float(ray[0] * ref_up[0] + ray[1] * ref_up[1]) < 0:
        ray = -ray

    pitch_deg, roll_deg = up_vec_to_pitch_roll(float(ray[0]), float(ray[1]), float(ray[2]))
    return {
        "method": "verticals",
        "pitch_deg": pitch_deg,
        "roll_deg": roll_deg,
        "segments_used": len(segs),
    }


def generate_aruco_sheet_png(marker_id: int = 0, size_px: int = 720) -> bytes:
    """Render a high-contrast printable PNG of a DICT_4X4_50 ArUco marker for floor calibration."""
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("cv2.aruco not available")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(dictionary, marker_id, size_px)

    pad = 120
    canvas = np.full((size_px + pad * 2 + 80, size_px + pad * 2, 3), 255, dtype=np.uint8)
    marker_bgr = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    canvas[pad : pad + size_px, pad : pad + size_px] = marker_bgr

    # Outer crop guide
    cv2.rectangle(canvas, (pad - 12, pad - 12), (pad + size_px + 12, pad + size_px + 12), (180, 180, 180), 2)
    cv2.putText(
        canvas,
        f"BodyLess Floor Marker | DICT_4X4_50 ID={marker_id} | Place flat on floor",
        (pad - 10, pad + size_px + 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (30, 30, 30),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Default size: 16.0 cm (measure black square width & enter in UI)",
        (pad - 10, pad + size_px + 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (90, 90, 90),
        1,
        cv2.LINE_AA,
    )

    ok, buf = cv2.imencode(".png", canvas)
    if not ok:
        raise RuntimeError("PNG encode failed")
    return buf.tobytes()


def calibrate_multicam_aruco(
    frame0_bgr: np.ndarray,
    frame1_bgr: np.ndarray,
    fov0_deg: float = 100.0,
    fov1_deg: float = 80.0,
    marker_size_m: float = 0.16,
    marker_id: int = 0,
) -> dict[str, Any]:
    """Calibrate two cameras simultaneously from a shared floor ArUco marker.

    Returns pitch/roll/height for both cameras plus relative baseline and convergence angle.
    """
    res0 = calibrate_from_aruco_floor(frame0_bgr, fov_deg=fov0_deg, marker_size_m=marker_size_m, marker_id=marker_id)
    if "error" in res0:
        return {"error": f"camera 0: {res0['error']}"}

    res1 = calibrate_from_aruco_floor(frame1_bgr, fov_deg=fov1_deg, marker_size_m=marker_size_m, marker_id=marker_id)
    if "error" in res1:
        return {"error": f"camera 1: {res1['error']}"}

    from mlbodytracking.solve.triangulate import relative_extrinsics
    _, _, baseline_m, convergence_deg = relative_extrinsics(
        res0["rvec"], res0["tvec"], res1["rvec"], res1["tvec"]
    )
    return {
        "method": "multicam_aruco",
        "marker_id": marker_id,
        "cam0": res0,
        "cam1": res1,
        "baseline_m": baseline_m,
        "convergence_deg": convergence_deg,
    }
