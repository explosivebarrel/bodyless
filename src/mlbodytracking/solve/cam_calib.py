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


def is_sane_distortion(dist: list[float] | np.ndarray | None) -> bool:
    """Reject physically exploded Brown-Conrady polynomial distortion fits (e.g. k3=-373)."""
    if dist is None or len(dist) < 4:
        return False
    d = np.asarray(dist, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(d)):
        return False
    k1, k2, p1, p2 = float(d[0]), float(d[1]), float(d[2]), float(d[3])
    k3 = float(d[4]) if len(d) >= 5 else 0.0
    if abs(k1) > 0.8 or abs(k2) > 2.0 or abs(p1) > 0.1 or abs(p2) > 0.1 or abs(k3) > 5.0:
        return False
    return True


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
    dist_coeffs: list[float] | np.ndarray | None = None,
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

    if marker_id is not None:
        matches = np.where(ids.ravel() == marker_id)[0]
        if len(matches) == 0:
            return {"error": f"ArUco marker ID {marker_id} not found (seen: {ids.ravel().tolist()})"}
        idx = int(max(matches, key=lambda i: cv2.contourArea(corners[int(i)].reshape(4, 2))))
    else:
        idx = int(max(range(len(ids)), key=lambda i: cv2.contourArea(corners[i].reshape(4, 2))))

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
    dist = (
        np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
        if dist_coeffs is not None and len(dist_coeffs) >= 4
        else np.zeros(5, dtype=np.float64)
    )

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


def detect_aruco_markers(frame_bgr: np.ndarray) -> dict[int, np.ndarray]:
    """Detect all DICT_4X4_50 ArUco markers in frame_bgr, returning {id: corners_4x2}."""
    if frame_bgr is None or frame_bgr.size == 0 or not hasattr(cv2, "aruco"):
        return {}
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        return {}
    out: dict[int, np.ndarray] = {}
    best_area: dict[int, float] = {}
    for i, mid in enumerate(ids.ravel()):
        k = int(mid)
        pts = corners[i].reshape(4, 2).astype(np.float64)
        area = float(cv2.contourArea(pts.astype(np.float32)))
        if k not in out or area > best_area[k]:
            out[k] = pts
            best_area[k] = area
    return out


def _solve_single_marker_pnp(
    img_pts: np.ndarray,
    w: int,
    h: int,
    fov_deg: float,
    marker_size_m: float,
    dist_coeffs: list[float] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    half = marker_size_m / 2.0
    obj_pts = np.array(
        [[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]],
        dtype=np.float64,
    )
    K = _camera_matrix(w, h, fov_deg)
    dist = (
        np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
        if dist_coeffs is not None and len(dist_coeffs) >= 4
        else np.zeros(5, dtype=np.float64)
    )
    flag = getattr(cv2, "SOLVEPNP_IPPE_SQUARE", cv2.SOLVEPNP_ITERATIVE)
    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=flag)
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    R_m2c, _ = cv2.Rodrigues(rvec)
    t = tvec.ravel()
    up_cam = R_m2c[:, 2].copy()
    if float(np.dot(t, up_cam)) > 0:
        up_cam = -up_cam
    height_m = float(abs(np.dot(t, up_cam)))
    dist_m = float(np.linalg.norm(t))
    pitch_deg, roll_deg = up_vec_to_pitch_roll(float(up_cam[0]), float(up_cam[1]), float(up_cam[2]))
    info = {
        "method": "aruco",
        "pitch_deg": pitch_deg,
        "roll_deg": roll_deg,
        "camera_height_m": round(height_m, 3),
        "marker_dist_m": round(dist_m, 3),
        "rvec": [round(float(v), 5) for v in rvec.ravel()],
        "tvec": [round(float(v), 5) for v in t],
    }
    return rvec, tvec, info


def calibrate_multiview_aruco(
    frames_by_slot: dict[int, np.ndarray],
    fovs_by_slot: dict[int, float],
    marker_size_m: float = 0.16,
    marker_ids: tuple[int, ...] = (0, 1, 2, 3),
    dists_by_slot: dict[int, list[float] | np.ndarray | None] | None = None,
) -> dict[str, Any]:
    """Calibrate 2..N cameras simultaneously using 1..4 shared floor ArUco markers (no tape measure needed).

    Cam 0 establishes the floor plane and 3D floor coordinates of every marker it sees.
    Each Cam s >= 1 then solves PnP against all shared marker corners simultaneously,
    expanding the effective baseline from 16 cm to 1-2 m when multiple markers are present.
    """
    if 0 not in frames_by_slot or frames_by_slot[0] is None:
        return {"error": "camera 0 frame missing"}

    markers_by_slot = {s: detect_aruco_markers(fr) for s, fr in frames_by_slot.items()}
    m0 = markers_by_slot[0]
    seen0 = [mid for mid in marker_ids if mid in m0]
    if not seen0:
        return {"error": f"camera 0: no ArUco markers from {list(marker_ids)} found (seen: {sorted(m0.keys())})"}

    # Pick reference marker visible on Cam 0 (preferring one also seen by the most other slots,
    # and breaking ties by largest pixel area so we never pick a tiny distant marker).
    ref_id = max(
        seen0,
        key=lambda mid: (
            sum(1 for s, ms in markers_by_slot.items() if s != 0 and mid in ms),
            float(cv2.contourArea(m0[mid].astype(np.float32))),
        ),
    )

    h0, w0 = frames_by_slot[0].shape[:2]
    fov0 = float(fovs_by_slot.get(0, 100.0))
    dist0_raw = (dists_by_slot or {}).get(0)
    pnp0 = _solve_single_marker_pnp(m0[ref_id], w0, h0, fov0, marker_size_m, dist_coeffs=dist0_raw)
    if pnp0 is None:
        return {"error": "camera 0: solvePnP failed on reference marker"}
    rvec0, tvec0, c0_info = pnp0
    c0_info["marker_id"] = ref_id

    # Project all Cam 0 visible markers onto Cam 0's floor plane in ref_id coordinates
    R_m2c0, _ = cv2.Rodrigues(rvec0)
    R_c02m = R_m2c0.T
    t0 = tvec0.ravel()
    K0 = _camera_matrix(w0, h0, fov0)
    K0_inv = np.linalg.inv(K0)

    half = marker_size_m / 2.0
    ref_obj = np.array(
        [[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]],
        dtype=np.float64,
    )
    floor_corners: dict[int, np.ndarray] = {ref_id: ref_obj}

    # Camera 0 center in ref_id marker space: C0 = -R_c02m @ t0
    cam0_pos_m = -(R_c02m @ t0)
    dist0 = (
        np.asarray(dist0_raw, dtype=np.float64).reshape(-1)
        if is_sane_distortion(dist0_raw)
        else None
    )
    for mid in seen0:
        if mid == ref_id:
            continue
        pts_px = m0[mid].astype(np.float64)
        if dist0 is not None:
            pts_px = cv2.undistortPoints(pts_px.reshape(-1, 1, 2), K0, dist0, P=K0).reshape(-1, 2)
        pts_3d = np.zeros((4, 3), dtype=np.float64)
        valid_proj = True
        for ci in range(4):
            ray_c0 = K0_inv @ np.array([pts_px[ci, 0], pts_px[ci, 1], 1.0], dtype=np.float64)
            ray_m = R_c02m @ ray_c0
            if abs(ray_m[2]) < 1e-5:
                valid_proj = False
                break
            lam = -cam0_pos_m[2] / ray_m[2]
            if lam <= 0.1 or lam > 20.0:
                valid_proj = False
                break
            pts_3d[ci] = cam0_pos_m + lam * ray_m
        if valid_proj:
            floor_corners[mid] = pts_3d

    c0_info["markers_used"] = sorted(floor_corners.keys())

    # Solve each slot >= 1 against all shared floor_corners
    from mlbodytracking.solve.triangulate import relative_extrinsics
    calibrated: dict[int, dict[str, Any]] = {0: c0_info}
    extrinsics: dict[int, tuple[np.ndarray, np.ndarray, float, float]] = {}
    errors: dict[int, str] = {}
    first_baseline = None
    first_conv = None

    for s in sorted(frames_by_slot.keys()):
        if s == 0:
            continue
        ms = markers_by_slot.get(s, {})
        shared_ids = [mid for mid in seen0 if mid in ms and mid in floor_corners]
        if not shared_ids:
            errors[s] = f"no shared ArUco markers with Cam 0 (seen: {sorted(ms.keys())})"
            continue

        hs, ws = frames_by_slot[s].shape[:2]
        fovs = float(fovs_by_slot.get(s, 80.0))
        Ks = _camera_matrix(ws, hs, fovs)
        dist_s_raw = (dists_by_slot or {}).get(s)
        dist = (
            np.asarray(dist_s_raw, dtype=np.float64).reshape(-1)
            if dist_s_raw is not None and len(dist_s_raw) >= 4
            else np.zeros(5, dtype=np.float64)
        )

        # Initial guess from first shared marker (using its local or floor_corners pose)
        seed_id = shared_ids[0]
        pnp_seed = _solve_single_marker_pnp(ms[seed_id], ws, hs, fovs, marker_size_m, dist_coeffs=dist)
        if len(shared_ids) == 1 or pnp_seed is None:
            if pnp_seed is None:
                errors[s] = "solvePnP failed"
                continue
            rvec_s, tvec_s, cs_info = pnp_seed
            # If seed_id != ref_id, re-solve against floor_corners[seed_id]
            if seed_id != ref_id:
                ok_r, rvec_s, tvec_s = cv2.solvePnP(
                    floor_corners[seed_id], ms[seed_id], Ks, dist, flags=cv2.SOLVEPNP_ITERATIVE
                )
                if not ok_r:
                    errors[s] = "solvePnP failed on non-ref marker"
                    continue
        else:
            obj_all = np.concatenate([floor_corners[mid] for mid in shared_ids], axis=0)
            img_all = np.concatenate([ms[mid] for mid in shared_ids], axis=0)
            ok_r, rvec_s, tvec_s, _inliers = cv2.solvePnPRansac(
                obj_all, img_all, Ks, dist,
                iterationsCount=150, reprojectionError=6.0,
                flags=cv2.SOLVEPNP_EPNP,
            )
            if not ok_r:
                ok_r, rvec_s, tvec_s = cv2.solvePnP(
                    obj_all, img_all, Ks, dist, flags=cv2.SOLVEPNP_ITERATIVE
                )
            else:
                ok_r, rvec_s, tvec_s = cv2.solvePnP(
                    obj_all, img_all, Ks, dist,
                    rvec=rvec_s, tvec=tvec_s, useExtrinsicGuess=True,
                    flags=cv2.SOLVEPNP_ITERATIVE,
                )
            if not ok_r:
                errors[s] = "multi-marker solvePnP failed"
                continue

        R_m2cs, _ = cv2.Rodrigues(rvec_s)
        ts = tvec_s.ravel()
        up_cs = R_m2cs[:, 2].copy()
        if float(np.dot(ts, up_cs)) > 0:
            up_cs = -up_cs
        pitch_s, roll_s = up_vec_to_pitch_roll(float(up_cs[0]), float(up_cs[1]), float(up_cs[2]))
        cs_info = {
            "method": "multicam_aruco",
            "marker_id": seed_id,
            "markers_used": shared_ids,
            "pitch_deg": pitch_s,
            "roll_deg": roll_s,
            "camera_height_m": round(float(abs(np.dot(ts, up_cs))), 3),
            "marker_dist_m": round(float(np.linalg.norm(ts)), 3),
            "rvec": [round(float(v), 5) for v in rvec_s.ravel()],
            "tvec": [round(float(v), 5) for v in ts],
        }
        R_s0, t_s0, baseline_m, conv_deg = relative_extrinsics(
            c0_info["rvec"], c0_info["tvec"], cs_info["rvec"], cs_info["tvec"]
        )
        calibrated[s] = cs_info
        extrinsics[s] = (R_s0, t_s0, fov0, fovs)
        if first_baseline is None:
            first_baseline, first_conv = baseline_m, conv_deg

    return {
        "method": "multicam_aruco",
        "ref_marker_id": ref_id,
        "markers_used": c0_info["markers_used"],
        "calibrated": calibrated,
        "extrinsics": extrinsics,
        "errors": errors,
        "baseline_m": first_baseline,
        "convergence_deg": first_conv,
    }


def calibrate_multiview_charuco(
    frames_by_slot: dict[int, np.ndarray],
    fovs_by_slot: dict[int, float],
    dists_by_slot: dict[int, list[float] | np.ndarray | None] | None = None,
) -> dict[str, Any]:
    """Calibrate 2..N cameras simultaneously using a ChArUco board laid flat on the floor.

    Uses all detected ChArUco chessboard corners (up to 12) per camera instead of a single
    4-corner ArUco square, eliminating planar PnP tilt ambiguity at 3-5 m distances.
    """
    if 0 not in frames_by_slot or frames_by_slot[0] is None:
        return {"error": "camera 0 frame missing"}

    from mlbodytracking.solve.triangulate import relative_extrinsics

    calibrated: dict[int, dict[str, Any]] = {}
    extrinsics: dict[int, tuple[np.ndarray, np.ndarray, float, float]] = {}
    errors: dict[int, str] = {}
    first_baseline = None
    first_conv = None

    for s in sorted(frames_by_slot.keys()):
        fr = frames_by_slot[s]
        if fr is None:
            errors[s] = "frame missing"
            continue
        sample = detect_lens_sample(fr, mode="charuco")
        if sample is None:
            msg = "ChArUco board not detected on floor"
            if s == 0:
                return {"error": f"camera 0: {msg}"}
            errors[s] = msg
            continue
        obj_pts, img_pts = sample
        hs, ws = fr.shape[:2]
        fovs = float(fovs_by_slot.get(s, 80.0))
        Ks = _camera_matrix(ws, hs, fovs)
        dist_raw = (dists_by_slot or {}).get(s)
        dist = (
            np.asarray(dist_raw, dtype=np.float64).reshape(-1)
            if dist_raw is not None and len(dist_raw) >= 4
            else np.zeros(5, dtype=np.float64)
        )
        ok, rvec, tvec = cv2.solvePnP(
            obj_pts.reshape(-1, 3).astype(np.float64),
            img_pts.reshape(-1, 2).astype(np.float64),
            Ks,
            dist,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            msg = "solvePnP failed on ChArUco board"
            if s == 0:
                return {"error": f"camera 0: {msg}"}
            errors[s] = msg
            continue

        R_m2c, _ = cv2.Rodrigues(rvec)
        t = tvec.ravel()
        up_cam = R_m2c[:, 2].copy()
        if float(np.dot(t, up_cam)) > 0:
            up_cam = -up_cam
        pitch_deg, roll_deg = up_vec_to_pitch_roll(float(up_cam[0]), float(up_cam[1]), float(up_cam[2]))
        info = {
            "method": "multicam_charuco",
            "corners_used": int(len(obj_pts)),
            "pitch_deg": pitch_deg,
            "roll_deg": roll_deg,
            "camera_height_m": round(float(abs(np.dot(t, up_cam))), 3),
            "marker_dist_m": round(float(np.linalg.norm(t)), 3),
            "rvec": [round(float(v), 5) for v in rvec.ravel()],
            "tvec": [round(float(v), 5) for v in t],
        }
        calibrated[s] = info
        if s >= 1 and 0 in calibrated:
            c0 = calibrated[0]
            R_s0, t_s0, baseline_m, conv_deg = relative_extrinsics(
                c0["rvec"], c0["tvec"], info["rvec"], info["tvec"]
            )
            extrinsics[s] = (R_s0, t_s0, float(fovs_by_slot.get(0, 80.0)), fovs)
            if first_baseline is None:
                first_baseline, first_conv = baseline_m, conv_deg

    return {
        "method": "multicam_charuco",
        "ref_marker_id": 0,
        "markers_used": [],
        "calibrated": calibrated,
        "extrinsics": extrinsics,
        "errors": errors,
        "baseline_m": first_baseline,
        "convergence_deg": first_conv,
    }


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


def generate_charuco_sheet_png(
    cols: int = 4,
    rows: int = 5,
    square_mm: float = 45.0,
    marker_mm: float = 34.0,
) -> bytes:
    """Render a printable A4-proportioned ChArUco calibration board PNG."""
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("cv2.aruco is not available")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board = cv2.aruco.CharucoBoard(
        (int(cols), int(rows)),
        float(square_mm) / 1000.0,
        float(marker_mm) / 1000.0,
        dictionary,
    )
    board_img = board.generateImage((1000, 1250), marginSize=40)
    canvas = np.full((1420, 1120), 255, dtype=np.uint8)
    canvas[50:1300, 60:1060] = board_img
    cv2.putText(
        canvas,
        f"ChArUco {cols}x{rows} | square={square_mm:.0f}mm marker={marker_mm:.0f}mm | Print 100% (A4)",
        (60, 1365),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        0,
        2,
        cv2.LINE_AA,
    )
    ok, buf = cv2.imencode(".png", canvas)
    if not ok:
        raise RuntimeError("failed to encode ChArUco PNG")
    return buf.tobytes()


def _has_valid_homography(obj_pts: np.ndarray, img_pts: np.ndarray) -> bool:
    """Return True if 2D planar object/image points are non-degenerate for calibrateCamera."""
    if obj_pts is None or img_pts is None or len(obj_pts) < 4 or len(img_pts) != len(obj_pts):
        return False
    o2 = np.asarray(obj_pts, dtype=np.float32).reshape(-1, 2) if obj_pts.shape[-1] == 2 else np.asarray(obj_pts, dtype=np.float32).reshape(-1, 3)[:, :2]
    i2 = np.asarray(img_pts, dtype=np.float32).reshape(-1, 2)
    # Require non-collinear spread in both object and image planes.
    if np.linalg.matrix_rank(o2 - o2.mean(axis=0)) < 2 or np.linalg.matrix_rank(i2 - i2.mean(axis=0)) < 2:
        return False
    H, _ = cv2.findHomography(o2, i2, 0)
    if H is None or H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return False
    return abs(float(np.linalg.det(H))) > 1e-8


def detect_lens_sample(
    frame_bgr: np.ndarray,
    mode: str = "charuco",
    cols: int = 4,
    rows: int = 5,
    square_mm: float = 45.0,
    marker_mm: float = 34.0,
    marker_size_m: float = 0.16,
    diag: dict[str, int] | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Detect 3D-2D calibration correspondences in one frame for ChArUco or single ArUco."""
    if frame_bgr is None or frame_bgr.size == 0 or not hasattr(cv2, "aruco"):
        return None
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.minMarkerPerimeterRate = 0.01
    params.adaptiveThreshWinSizeMin = 5
    params.adaptiveThreshWinSizeMax = 35
    params.adaptiveThreshWinSizeStep = 6

    if mode == "charuco":
        specs = [(int(cols), int(rows), float(square_mm), float(marker_mm))]
        if (int(cols), int(rows)) == (4, 5):
            # Also accept legacy 5x7 A4 sheets printed/opened before the 4x5 update.
            specs.append((5, 7, 35.0, 26.0))

        cp = cv2.aruco.CharucoParameters()
        cp.minMarkers = 1
        cp.tryRefineMarkers = True

        variants: list[np.ndarray] | None = None
        for b_cols, b_rows, b_sq, b_mk in specs:
            board = cv2.aruco.CharucoBoard(
                (b_cols, b_rows),
                b_sq / 1000.0,
                b_mk / 1000.0,
                dictionary,
            )
            detector = cv2.aruco.CharucoDetector(board, charucoParams=cp, detectorParams=params)
            if variants is None:
                variants = [gray]
            for idx in range(2):
                if idx == 1 and len(variants) < 2:
                    variants.append(cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray))
                img = variants[idx]
                cc, ci, mc, m_ids = detector.detectBoard(img)
                offset_xy = (0.0, 0.0)
                if (cc is None or ci is None or len(cc) < 4) and mc is not None and len(mc) >= 3:
                    # Room ArUco markers (e.g. ID 0..3) in the background create duplicate IDs
                    # that cause OpenCV's CharucoDetector to abort; isolate the densest cluster.
                    centers = np.array([c.reshape(4, 2).mean(axis=0) for c in mc], dtype=np.float32)
                    sizes = np.array(
                        [np.linalg.norm(c.reshape(4, 2)[0] - c.reshape(4, 2)[2]) for c in mc],
                        dtype=np.float32,
                    )
                    med_size = float(np.median(sizes))
                    if med_size > 1.0:
                        best_mask = None
                        best_count = 0
                        for k in range(len(centers)):
                            m = np.linalg.norm(centers - centers[k], axis=1) <= 6.5 * med_size
                            cnt = int(m.sum())
                            if cnt > best_count:
                                best_count = cnt
                                best_mask = m
                        if best_mask is not None and 2 <= best_count < len(mc):
                            pts = np.concatenate(
                                [mc[k].reshape(4, 2) for k in range(len(mc)) if best_mask[k]],
                                axis=0,
                            )
                            pad = int(round(2.5 * med_size))
                            x0 = max(0, int(np.floor(pts[:, 0].min())) - pad)
                            y0 = max(0, int(np.floor(pts[:, 1].min())) - pad)
                            x1 = min(img.shape[1], int(np.ceil(pts[:, 0].max())) + pad)
                            y1 = min(img.shape[0], int(np.ceil(pts[:, 1].max())) + pad)
                            if x1 - x0 > 16 and y1 - y0 > 16:
                                cc2, ci2, _, _ = detector.detectBoard(img[y0:y1, x0:x1])
                                if cc2 is not None and ci2 is not None and len(cc2) >= 4:
                                    cc, ci = cc2, ci2
                                    offset_xy = (float(x0), float(y0))
                if diag is not None:
                    if m_ids is not None and len(m_ids) > 0:
                        diag["aruco_hits"] = diag.get("aruco_hits", 0) + 1
                    n_cc = 0 if cc is None else len(cc)
                    if n_cc > diag.get("max_corners", 0):
                        diag["max_corners"] = n_cc
                if cc is not None and ci is not None and len(cc) >= 4:
                    obj_pts, img_pts = board.matchImagePoints(cc, ci)
                    if obj_pts is not None and img_pts is not None and len(obj_pts) >= 4:
                        obj_arr = np.asarray(obj_pts, dtype=np.float32)
                        img_arr = np.asarray(img_pts, dtype=np.float32).copy()
                        if offset_xy != (0.0, 0.0):
                            img_arr[..., 0] += offset_xy[0]
                            img_arr[..., 1] += offset_xy[1]
                        if _has_valid_homography(obj_arr, img_arr):
                            return obj_arr, img_arr
        return None

    # Fallback mode: single ArUco marker (any ID)
    det = cv2.aruco.ArucoDetector(dictionary, params)
    for img in (
        gray,
        cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray),
    ):
        corners, ids, _ = det.detectMarkers(img)
        if ids is not None and len(ids) > 0:
            if diag is not None:
                diag["aruco_hits"] = diag.get("aruco_hits", 0) + 1
            best_idx = int(np.argmax([cv2.contourArea(c.reshape(4, 2)) for c in corners]))
            img_pts = corners[best_idx].reshape(4, 1, 2).astype(np.float32)
            half = float(marker_size_m) / 2.0
            obj_pts = np.array(
                [[[-half, half, 0.0]], [[half, half, 0.0]], [[half, -half, 0.0]], [[-half, -half, 0.0]]],
                dtype=np.float32,
            )
            return obj_pts, img_pts
    return None


def calibrate_lens_from_samples(
    obj_pts_list: list[np.ndarray],
    img_pts_list: list[np.ndarray],
    frame_w: int,
    frame_h: int,
    min_frames: int = 8,
) -> dict[str, Any]:
    """Compute camera intrinsics (FOV + 5-param lens distortion) from multi-view samples."""
    from mlbodytracking.solve.geometry import fov_from_focal

    valid = [
        (o, i) for o, i in zip(obj_pts_list, img_pts_list) if _has_valid_homography(o, i)
    ]
    if len(valid) < min_frames:
        return {"error": f"too few valid frames ({len(valid)} < {min_frames})"}
    v_obj = [o for o, _ in valid]
    v_img = [i for _, i in valid]

    # Fix aspect ratio, principal point, k3, and tangential distortion to prevent
    # polynomial overfitting (e.g. k2=+59, k3=-373) on consumer webcams.
    # Also seed with a realistic intrinsic guess so Zhang's solver does not collapse
    # to FOV=150-170 deg on moderately tilted boards.
    flags = (
        cv2.CALIB_FIX_ASPECT_RATIO
        | cv2.CALIB_FIX_PRINCIPAL_POINT
        | cv2.CALIB_ZERO_TANGENT_DIST
        | cv2.CALIB_FIX_K3
        | cv2.CALIB_USE_INTRINSIC_GUESS
    )
    f_guess = float(max(frame_w, frame_h)) * 0.78  # ~65 deg horizontal FOV for 4:3/16:9
    K_init = np.array(
        [[f_guess, 0.0, frame_w / 2.0], [0.0, f_guess, frame_h / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        v_obj,
        v_img,
        (int(frame_w), int(frame_h)),
        K_init.copy(),
        None,
        flags=flags,
    )
    # Outlier pruning: drop views whose reprojection error is much worse than the median
    if len(v_obj) >= 8:
        per_view = []
        for vo, vi, rv, tv in zip(v_obj, v_img, rvecs, tvecs):
            proj, _ = cv2.projectPoints(vo, rv, tv, K, dist)
            err = float(np.sqrt(np.mean(np.sum((vi.reshape(-1, 2) - proj.reshape(-1, 2)) ** 2, axis=1))))
            per_view.append(err)
        med = float(np.median(per_view))
        thr = max(2.5, med * 3.0)
        keep_idx = [i for i, e in enumerate(per_view) if e <= thr]
        if len(keep_idx) >= max(min_frames, 6) and len(keep_idx) < len(v_obj):
            v_obj = [v_obj[i] for i in keep_idx]
            v_img = [v_img[i] for i in keep_idx]
            rms, K, dist, _, _ = cv2.calibrateCamera(
                v_obj,
                v_img,
                (int(frame_w), int(frame_h)),
                K_init.copy(),
                None,
                flags=flags,
            )
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    fov_deg = round(float(fov_from_focal(int(frame_w), int(frame_h), fx)), 1)
    dist_list = [round(float(v), 6) for v in dist.ravel()[:5]]
    if not (30.0 <= fov_deg <= 140.0):
        return {"error": f"implausible calibrated FOV ({fov_deg} deg); capture more tilted board views"}
    if not is_sane_distortion(dist_list):
        return {
            "error": f"unstable distortion fit {dist_list}; capture more evenly spread board angles across the frame"
        }
    return {
        "fov_deg": fov_deg,
        "fx": round(fx, 2),
        "fy": round(fy, 2),
        "cx": round(cx, 2),
        "cy": round(cy, 2),
        "dist_coeffs": dist_list,
        "rms_px": round(float(rms), 3),
        "frames_used": len(v_obj),
    }


def detect_markers_preview(
    frame_bgr: np.ndarray,
    mode: str = "aruco",
) -> dict[str, Any]:
    """Detect ArUco markers or ChArUco/checkerboard corners with 0..1 normalized coords."""
    if frame_bgr is None or frame_bgr.size == 0:
        return {"ids": [], "markers": [], "corners": [], "count": 0, "ready": False}

    h, w = frame_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return {"ids": [], "markers": [], "corners": [], "count": 0, "ready": False}

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    mode_l = (mode or "aruco").strip().lower()

    if mode_l == "charuco":
        if not hasattr(cv2, "aruco"):
            return {"ids": [], "markers": [], "corners": [], "count": 0, "ready": False}
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.minMarkerPerimeterRate = 0.01
        cp = cv2.aruco.CharucoParameters()
        cp.minMarkers = 1
        cp.tryRefineMarkers = True
        board = cv2.aruco.CharucoBoard((4, 5), 0.045, 0.034, dictionary)
        detector = cv2.aruco.CharucoDetector(board, charucoParams=cp, detectorParams=params)
        cc, ci, mc, m_ids = detector.detectBoard(gray)
        pts_norm: list[list[float]] = []
        found_ids: list[int] = []
        markers_out: list[dict[str, Any]] = []
        if cc is not None and len(cc) > 0:
            for pt in cc.reshape(-1, 2):
                pts_norm.append([round(float(pt[0] / w), 4), round(float(pt[1] / h), 4)])
        if m_ids is not None and mc is not None and len(m_ids) > 0:
            for c, mid in zip(mc, m_ids.ravel()):
                arr = np.asarray(c, dtype=np.float64).reshape(4, 2)
                mid_i = int(mid)
                found_ids.append(mid_i)
                norm_c = [[round(float(x / w), 4), round(float(y / h), 4)] for x, y in arr]
                markers_out.append({"id": mid_i, "corners": norm_c})
        return {
            "ids": sorted(set(found_ids)),
            "markers": markers_out,
            "corners": pts_norm,
            "count": len(pts_norm),
            "ready": len(pts_norm) >= 8,
            "width": w,
            "height": h,
        }

    # Default: ArUco floor markers (DICT_4X4_50)
    if not hasattr(cv2, "aruco"):
        return {"ids": [], "markers": [], "corners": [], "count": 0, "ready": False}
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    corners, ids, _ = detector.detectMarkers(gray)

    markers_out = []
    found_ids = []
    if ids is not None and len(ids) > 0:
        for c, mid in zip(corners, ids.ravel()):
            arr = np.asarray(c, dtype=np.float64).reshape(4, 2)
            mid_i = int(mid)
            found_ids.append(mid_i)
            norm_c = [[round(float(x / w), 4), round(float(y / h), 4)] for x, y in arr]
            markers_out.append({"id": mid_i, "corners": norm_c})

    return {
        "ids": sorted(set(found_ids)),
        "markers": markers_out,
        "corners": [],
        "count": len(found_ids),
        "ready": len(found_ids) >= 1,
        "width": w,
        "height": h,
    }


def _detect_aruco_corners_px(
    frame_bgr: np.ndarray,
    allowed_ids: set[int] | None = None,
) -> dict[int, np.ndarray]:
    if frame_bgr is None or frame_bgr.size == 0 or not hasattr(cv2, "aruco"):
        return {}
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    corners, ids, _ = detector.detectMarkers(gray)
    out: dict[int, np.ndarray] = {}
    if ids is None:
        return out
    for c, mid in zip(corners, ids.ravel()):
        mid_i = int(mid)
        if allowed_ids is not None and mid_i not in allowed_ids:
            continue
        arr = np.asarray(c, dtype=np.float64).reshape(4, 2)
        if mid_i not in out or cv2.contourArea(arr.astype(np.float32)) > cv2.contourArea(out[mid_i].astype(np.float32)):
            out[mid_i] = arr
    return out


def calibrate_multiview_aruco_median(
    samples_by_slot: dict[int, list[np.ndarray]],
    fovs_by_slot: dict[int, float],
    marker_size_m: float = 0.16,
    marker_ids: tuple[int, ...] = (0, 1, 2, 3),
    dists_by_slot: dict[int, list[float] | None] | None = None,
) -> dict[str, Any]:
    """Multi-frame median-corner ArUco calibration across cameras (reduces corner jitter)."""
    allowed = set(int(m) for m in marker_ids) if marker_ids else None
    median_markers: dict[int, dict[int, np.ndarray]] = {}
    frames_used: dict[int, int] = {}
    frame_shapes: dict[int, tuple[int, int]] = {}

    for s, frames in samples_by_slot.items():
        if not frames:
            continue
        h, w = frames[0].shape[:2]
        frame_shapes[s] = (h, w)
        per_id: dict[int, list[np.ndarray]] = {}
        for fr in frames:
            det = _detect_aruco_corners_px(fr, allowed)
            for mid, c in det.items():
                per_id.setdefault(mid, []).append(c)
        if per_id:
            median_markers[s] = {
                mid: np.median(np.stack(lst, axis=0), axis=0)
                for mid, lst in per_id.items()
            }
            frames_used[s] = max(len(lst) for lst in per_id.values())

    m0 = median_markers.get(0, {})
    if not m0:
        return {"error": "camera 0: no ArUco markers detected across sampled frames"}

    ref_id = max(
        m0.keys(),
        key=lambda mid: (
            sum(1 for s, ms in median_markers.items() if s != 0 and mid in ms),
            float(cv2.contourArea(m0[mid].astype(np.float32))),
        ),
    )

    h0, w0 = frame_shapes[0]
    fov0 = float(fovs_by_slot.get(0, 100.0))
    dist0_raw = (dists_by_slot or {}).get(0)
    pnp0 = _solve_single_marker_pnp(m0[ref_id], w0, h0, fov0, marker_size_m, dist_coeffs=dist0_raw)
    if pnp0 is None:
        return {"error": "camera 0: solvePnP failed on median reference marker"}
    rvec0, tvec0, c0_info = pnp0
    c0_info["marker_id"] = ref_id
    c0_info["markers_used"] = sorted(m0.keys())

    from mlbodytracking.solve.triangulate import relative_extrinsics

    calibrated: dict[int, dict[str, Any]] = {0: c0_info}
    extrinsics: dict[int, tuple[np.ndarray, np.ndarray, float, float]] = {}
    errors: dict[int, str] = {}
    first_baseline = None
    first_conv = None

    for s in sorted(median_markers.keys()):
        if s == 0:
            continue
        ms = median_markers[s]
        shared = [mid for mid in m0 if mid in ms]
        if not shared:
            errors[s] = f"no shared ArUco markers with Cam 0 (seen: {sorted(ms.keys())})"
            continue
        # Pick the shared marker with largest apparent area on slot s
        pick_id = max(shared, key=lambda mid: float(cv2.contourArea(ms[mid].astype(np.float32))))
        hs, ws = frame_shapes[s]
        fovs = float(fovs_by_slot.get(s, 80.0))
        dist_s_raw = (dists_by_slot or {}).get(s)
        pnp_s = _solve_single_marker_pnp(ms[pick_id], ws, hs, fovs, marker_size_m, dist_coeffs=dist_s_raw)
        if pnp_s is None:
            errors[s] = "solvePnP failed on median marker"
            continue
        rvec_s, tvec_s, cs_info = pnp_s
        cs_info["marker_id"] = pick_id
        cs_info["markers_used"] = shared
        calibrated[s] = cs_info
        # Relative transform against the same shared marker seen by Cam 0
        pnp0_pick = pnp0 if pick_id == ref_id else _solve_single_marker_pnp(
            m0[pick_id], w0, h0, fov0, marker_size_m, dist_coeffs=dist0_raw
        )
        r0_use, t0_use = (pnp0_pick[0], pnp0_pick[1]) if pnp0_pick is not None else (rvec0, tvec0)
        R_s0, t_s0, base_m, conv_deg = relative_extrinsics(r0_use, t0_use, rvec_s, tvec_s)
        extrinsics[s] = (R_s0, t_s0, fov0, fovs)
        if first_baseline is None:
            first_baseline = base_m
            first_conv = conv_deg

    return {
        "ref_marker_id": ref_id,
        "markers_used": sorted(m0.keys()),
        "calibrated": calibrated,
        "extrinsics": extrinsics,
        "errors": errors,
        "frames_used": frames_used,
        "baseline_m": first_baseline,
        "convergence_deg": first_conv,
    }
