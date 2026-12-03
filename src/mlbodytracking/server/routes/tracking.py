"""Tracking configuration, calibration, anthropometry, rig, filter and overlay routes."""

import asyncio
import math
import re
import time
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from mlbodytracking.server.state import (
    get_camera,
    get_config,
    get_solver,
    no_solver_response,
    persist_solver_calibration,
    swap_filters,
)

router = APIRouter()

_OVERLAY_COLOR_KEYS = (
    "cam_skel_color", "cam_anchor_color", "cam_floor_color",
    "iso_skel_color", "iso_anchor_color", "iso_floor_color", "iso_camera_color"
)
_OVERLAY_INT_KEYS = {
    "cam_skel_width": (1, 8),
    "cam_floor_width": (1, 6),
    "cam_floor_dash_on": (0, 12),
    "cam_floor_dash_off": (0, 12),
    "iso_skel_width": (1, 8),
    "iso_floor_width": (1, 6),
    "iso_floor_dash_on": (0, 12),
    "iso_floor_dash_off": (0, 12)
}
_OVERLAY_FLOAT_KEYS = {
    "cam_anchor_size_cm": (5.0, 40.0),
    "iso_anchor_size_cm": (5.0, 40.0)
}
_OVERLAY_ENUM_KEYS = {
    "cam_anchor_style": ("circle", "axes"),
    "iso_anchor_style": ("circle", "axes")
}


def _refresh_extrinsics_fov(runtime, slot: int, fov_deg: float) -> None:
    """Keep cached triangulation extrinsics FOV in sync when a camera's FOV changes."""
    if runtime is None:
        return
    fov = float(fov_deg)
    tri_map = runtime.get("triangulate_extrinsics_map")
    if isinstance(tri_map, dict):
        if slot == 0:
            for s, entry in list(tri_map.items()):
                if entry is not None and len(entry) >= 4:
                    tri_map[s] = (entry[0], entry[1], fov, entry[3])
        elif slot in tri_map and tri_map[slot] is not None and len(tri_map[slot]) >= 4:
            entry = tri_map[slot]
            tri_map[slot] = (entry[0], entry[1], entry[2], fov)
    tri_ext = runtime.get("triangulate_extrinsics")
    if tri_ext is not None and len(tri_ext) >= 4:
        if slot == 0:
            runtime["triangulate_extrinsics"] = (tri_ext[0], tri_ext[1], fov, tri_ext[3])
        elif slot == 1:
            runtime["triangulate_extrinsics"] = (tri_ext[0], tri_ext[1], tri_ext[2], fov)


@router.post("/api/calib/scale")
async def calib_scale(request: Request):
    from mlbodytracking.solve.calib import calibrate_scale
    solver = get_solver(request.app.state)
    if solver is None:
        return no_solver_response()
    res = calibrate_scale(solver)
    if "error" not in res:
        persist_solver_calibration(request.app.state)
    return res


@router.post("/api/calib/yaw")
async def calib_yaw(request: Request):
    from mlbodytracking.solve.calib import calibrate_yaw
    solver = get_solver(request.app.state)
    if solver is None:
        return no_solver_response()
    res = calibrate_yaw(solver)
    if "error" not in res:
        persist_solver_calibration(request.app.state)
    return res


@router.post("/api/calib/manual")
async def calib_manual(request: Request):
    """Manually override scale_m and/or yaw_offset_deg and persist to config."""
    solver = get_solver(request.app.state)
    if solver is None:
        return no_solver_response()
    try:
        body = await request.json()
    except Exception:
        body = {}
    body = body or {}
    if "scale_m" in body and body["scale_m"] is not None:
        sc = float(body["scale_m"])
        if not (0.3 <= sc <= 3.0):
            return JSONResponse({"error": "scale_m must be between 0.3 and 3.0"}, status_code=400)
        solver.scale_m = sc
    if "yaw_offset_deg" in body and body["yaw_offset_deg"] is not None:
        yw = float(body["yaw_offset_deg"])
        if not (-360.0 <= yw <= 360.0):
            return JSONResponse({"error": "yaw_offset_deg must be between -360 and 360"}, status_code=400)
        solver.yaw_offset_deg = yw
    persist_solver_calibration(request.app.state)
    return {
        "scale_m": round(float(solver.scale_m), 3),
        "yaw_offset_deg": round(float(solver.yaw_offset_deg), 1),
    }


@router.post("/api/calib/reset")
async def calib_reset(request: Request):
    from mlbodytracking.solve.calib import reset_calibration
    solver = get_solver(request.app.state)
    if solver is None:
        return no_solver_response()
    res = reset_calibration(solver)
    persist_solver_calibration(request.app.state)
    return res


@router.post("/api/calib/fov")
async def calib_fov(request: Request, distance_m: float = 0.0, slot: int = 0):
    """FOV from the anchor point: user stands at a KNOWN distance,
    the torso pixel height pins the focal length (zoom-independent)."""
    solver = get_solver(request.app.state)
    cfg_app = get_config(request.app.state)
    if solver is None:
        return no_solver_response()
    if not (0.5 <= distance_m <= 10.0):
        return JSONResponse({"error": "distance_m 0.5..10 required"}, status_code=400)
    if slot == 0:
        res = solver.calibrate_fov(float(distance_m))
        if "error" in res:
            return JSONResponse(res, status_code=409)
        if cfg_app is not None:
            cfg_app.solve.fov_deg = solver.fov_deg
            w = int(getattr(solver, "last_frame_w", None) or cfg_app.camera.width)
            h = int(getattr(solver, "last_frame_h", None) or cfg_app.camera.height)
            if cfg_app.solve.fov_profiles is None:
                cfg_app.solve.fov_profiles = {}
            cfg_app.solve.fov_profiles[f"slot0:{w}x{h}"] = float(solver.fov_deg)
            cfg_app.save()
        pw = getattr(request.app.state, "pose_worker", None)
        est = getattr(pw, "estimator", None) if pw is not None else None
        if est is not None and hasattr(est, "fov_deg") and cfg_app is not None:
            est.fov_deg = cfg_app.solve.fov_deg
        _refresh_extrinsics_fov(getattr(request.app.state, "runtime", None), 0, solver.fov_deg)
        return res

    # Secondary/extra camera slot FOV calibration
    runtime = getattr(request.app.state, "runtime", None)
    multi_hub = runtime.get("multi_hub") if runtime else None
    src = multi_hub.get_slot(slot) if multi_hub is not None else None
    if src is None:
        return JSONResponse({"error": f"camera slot {slot} not active"}, status_code=409)
    frame, _ = src.latest()
    if frame is None:
        return JSONResponse({"error": f"no frame yet from camera slot {slot}"}, status_code=409)
    pw = getattr(request.app.state, "pose_worker", None)
    est = getattr(pw, "estimator", None) if pw is not None else None
    if est is None:
        return JSONResponse({"error": "pose estimator not active"}, status_code=503)

    def _infer_slot():
        lock = getattr(pw, "_est_lock", None)
        if lock is not None:
            with lock:
                cur_est = getattr(pw, "estimator", None)
                return cur_est.process(frame, draw=False, slot=slot) if cur_est is not None else (None, {}, None)
        return est.process(frame, draw=False, slot=slot)

    _, _, obs = await asyncio.to_thread(_infer_slot)
    if obs is None or obs.k2d is None:
        return JSONResponse({"error": f"no person detected on camera slot {slot}"}, status_code=409)
    from mlbodytracking.solve.calib import calibrate_fov_geom
    fh, fw = frame.shape[:2]
    sc = (
        cfg_app.secondary_camera
        if (cfg_app is not None and slot == 1)
        else (cfg_app.extra_cameras[slot - 2] if (cfg_app is not None and 0 <= slot - 2 < len(cfg_app.extra_cameras)) else None)
    )
    res = calibrate_fov_geom(
        k2d=obs.k2d,
        frame_w=fw,
        frame_h=fh,
        anchor_dist_m=float(distance_m),
        user_height_m=float(solver.user_height_m),
        cam_height_m=float(sc.height_m if sc is not None else solver.camera_height_m),
        cam_pitch_deg=float(sc.pitch_deg if sc is not None else 0.0),
    )
    if "error" in res:
        return JSONResponse(res, status_code=409)
    if sc is not None and cfg_app is not None:
        sc.fov_deg = float(res["fov_deg"])
        cfg_app.solve.fov_profiles[f"slot{slot}:{fw}x{fh}"] = float(res["fov_deg"])
        cfg_app.save()
    _refresh_extrinsics_fov(runtime, slot, float(res["fov_deg"]))
    return res


@router.post("/api/calib/anchor_auto")
async def calib_anchor_auto(request: Request):
    """Compute optimal 3D floor anchor (anchor_x_m, hip_depth_m) from calibrated cameras."""
    import numpy as np
    solver = get_solver(request.app.state)
    cfg_app = get_config(request.app.state)
    runtime = getattr(request.app.state, "runtime", None)
    if solver is None or cfg_app is None:
        return no_solver_response()

    # Cam 0 in floor world frame (X right, Y up, Z fwd)
    h0 = float(solver.camera_height_m or 1.2)
    p0 = math.radians(float(solver.camera_pitch_deg or 0.0))
    r0 = math.radians(float(solver.camera_roll_deg or 0.0))
    cr, sr = math.cos(r0), math.sin(r0)
    cp, sp = math.cos(p0), math.sin(p0)
    right0 = np.array([cr, sr * cp, sr * sp])
    up0 = np.array([-sr, cr * cp, cr * sp])
    fwd0 = np.array([0.0, -sp, cp])
    cam0_pos = np.array([0.0, h0, 0.0])

    # Collect (origin_xz, dir_xz) on the horizontal plane for all calibrated cameras
    rays = [(cam0_pos, fwd0)]
    ext_map: dict[int, tuple] = {}
    if runtime:
        em = runtime.get("triangulate_extrinsics_map")
        if isinstance(em, dict) and em:
            ext_map = em
        elif (ext1 := runtime.get("triangulate_extrinsics")) is not None:
            ext_map = {1: ext1}
    for _slot, ext in sorted(ext_map.items()):
        if not ext or len(ext) < 2:
            continue
        R_ito0, t_ito0 = ext[0], ext[1]
        t_cv = np.asarray(t_ito0, dtype=float).ravel()
        f_cv = np.asarray(R_ito0[:, 2], dtype=float).ravel()
        cami_pos = cam0_pos + t_cv[0] * right0 - t_cv[1] * up0 + t_cv[2] * fwd0
        fwdi = f_cv[0] * right0 - f_cv[1] * up0 + f_cv[2] * fwd0
        rays.append((cami_pos, fwdi / max(1e-6, float(np.linalg.norm(fwdi)))))

    if len(rays) >= 2:
        # Closest point in XZ to all 2D ray lines
        A = np.zeros((2, 2), dtype=float)
        b = np.zeros(2, dtype=float)
        for o, d in rays:
            d2 = np.array([d[0], d[2]], dtype=float)
            nrm = float(np.linalg.norm(d2))
            if nrm < 1e-4:
                continue
            d2 /= nrm
            P = np.eye(2) - np.outer(d2, d2)
            o2 = np.array([o[0], o[2]], dtype=float)
            A += P
            b += P @ o2
        if np.linalg.cond(A) < 1e4:
            xz = np.linalg.solve(A, b)
            ax, az = float(xz[0]), float(xz[1])
        else:
            ax, az = 0.0, float(solver.hip_depth_m or 2.5)
    else:
        # Single camera: intersect ray with waist plane y=0.8m (or floor y=0)
        dy = float(fwd0[1])
        t_hit = (0.8 - h0) / dy if dy < -0.05 else 2.5
        t_hit = max(0.8, min(5.0, t_hit))
        ax = 0.0
        az = float(fwd0[2] * t_hit)

    ax = round(float(max(-4.0, min(4.0, ax))), 2)
    az = round(float(max(0.5, min(6.0, az))), 2)
    cfg_app.solve.anchor_x_m = ax
    cfg_app.solve.hip_depth_m = az
    solver.anchor_x_m = ax
    solver.hip_depth_m = az
    cfg_app.save()
    return {"anchor_x_m": ax, "hip_depth_m": az}


@router.get("/api/calib/aruco_marker.png")
async def calib_aruco_marker(marker_id: int = 0):
    """Printable ArUco floor marker (DICT_4X4_50) for optical camera calibration."""
    from fastapi.responses import Response
    from mlbodytracking.solve.cam_calib import generate_aruco_sheet_png
    png = generate_aruco_sheet_png(marker_id=max(0, min(49, int(marker_id))))
    return Response(content=png, media_type="image/png")


@router.get("/api/calib/charuco_board.png")
async def calib_charuco_board(cols: int = 4, rows: int = 5, square_mm: float = 45.0, marker_mm: float = 34.0):
    """Printable ChArUco calibration board PNG for lens FOV + distortion calibration."""
    from fastapi.responses import Response
    from mlbodytracking.solve.cam_calib import generate_charuco_sheet_png
    png = generate_charuco_sheet_png(
        cols=max(3, min(10, int(cols))),
        rows=max(3, min(12, int(rows))),
        square_mm=max(10.0, min(100.0, float(square_mm))),
        marker_mm=max(5.0, min(90.0, float(marker_mm))),
    )
    return Response(content=png, media_type="image/png")


@router.post("/api/calib/camera_auto")
async def calib_camera_auto(request: Request):
    """Auto-calibrate webcam pitch, roll (and height via ArUco) from the current frame."""
    from mlbodytracking.solve.cam_calib import (
        calibrate_from_aruco_floor,
        calibrate_from_verticals,
    )
    camera = get_camera(request.app.state)
    solver = get_solver(request.app.state)
    cfg_app = get_config(request.app.state)
    if camera is None:
        return JSONResponse({"error": "no camera"}, status_code=503)

    frame, _ = camera.latest()
    if frame is None:
        return JSONResponse({"error": "no camera frame yet"}, status_code=409)

    try:
        body = await request.json()
    except Exception:
        body = {}
    body = body or {}
    mode = str(body.get("mode", "auto")).strip().lower()
    marker_size_cm = float(body.get("marker_size_cm", 16.0))
    apply_res = bool(body.get("apply", True))
    slot = int(body.get("slot", 0))

    if slot > 0:
        runtime = getattr(request.app.state, "runtime", None)
        multi_hub = runtime.get("multi_hub") if runtime else None
        src = multi_hub.get_slot(slot) if multi_hub is not None else None
        if src is None:
            return JSONResponse({"error": f"camera slot {slot} not active"}, status_code=409)
        frame, _ = src.latest()
        if frame is None:
            return JSONResponse({"error": f"no frame yet from camera slot {slot}"}, status_code=409)

    fov_deg = float(getattr(solver, "fov_deg", None) or (cfg_app.solve.fov_deg if cfg_app else 100.0))
    hint_roll = float(getattr(solver, "camera_roll_deg", 0.0) or (cfg_app.solve.camera_roll_deg if cfg_app else 0.0))
    if slot == 1 and cfg_app is not None:
        fov_deg = float(cfg_app.secondary_camera.fov_deg)
        hint_roll = float(cfg_app.secondary_camera.roll_deg)
    elif slot >= 2 and cfg_app is not None and (slot - 2) < len(cfg_app.extra_cameras):
        ec = cfg_app.extra_cameras[slot - 2]
        fov_deg = float(ec.fov_deg)
        hint_roll = float(ec.roll_deg)

    res: dict = {"error": "unknown mode"}
    fh_f, fw_f = frame.shape[:2]
    dist_profs = getattr(getattr(cfg_app, "solve", None), "dist_profiles", None) or {}
    dist_s = dist_profs.get(f"slot{slot}:{fw_f}x{fh_f}")
    if mode in ("aruco", "auto"):
        res = calibrate_from_aruco_floor(
            frame, fov_deg=fov_deg, marker_size_m=marker_size_cm / 100.0, dist_coeffs=dist_s
        )
        if "error" in res and mode == "auto":
            res_v = calibrate_from_verticals(frame, fov_deg=fov_deg, hint_roll_deg=hint_roll)
            if "error" not in res_v:
                res = res_v
    elif mode == "verticals":
        res = calibrate_from_verticals(frame, fov_deg=fov_deg, hint_roll_deg=hint_roll)

    if "error" in res:
        return JSONResponse(res, status_code=409)

    if apply_res:
        if slot == 0:
            if cfg_app is not None:
                cfg_app.solve.camera_pitch_deg = float(res["pitch_deg"])
                cfg_app.solve.camera_roll_deg = float(res["roll_deg"])
                if "camera_height_m" in res:
                    cfg_app.solve.camera_height_m = float(res["camera_height_m"])
                cfg_app.save()
            if solver is not None:
                solver.camera_pitch_deg = float(res["pitch_deg"])
                solver.camera_roll_deg = float(res["roll_deg"])
                if "camera_height_m" in res:
                    solver.camera_height_m = float(res["camera_height_m"])
        elif slot == 1 and cfg_app is not None:
            cfg_app.secondary_camera.pitch_deg = float(res["pitch_deg"])
            cfg_app.secondary_camera.roll_deg = float(res["roll_deg"])
            if "camera_height_m" in res:
                cfg_app.secondary_camera.height_m = float(res["camera_height_m"])
            if "rvec" in res and "tvec" in res:
                cfg_app.secondary_camera.rvec = list(res["rvec"])
                cfg_app.secondary_camera.tvec = list(res["tvec"])
            cfg_app.save()
        elif slot >= 2 and cfg_app is not None and (slot - 2) < len(cfg_app.extra_cameras):
            ec = cfg_app.extra_cameras[slot - 2]
            ec.pitch_deg = float(res["pitch_deg"])
            ec.roll_deg = float(res["roll_deg"])
            if "camera_height_m" in res:
                ec.height_m = float(res["camera_height_m"])
            if "rvec" in res and "tvec" in res:
                ec.rvec = list(res["rvec"])
                ec.tvec = list(res["tvec"])
            cfg_app.save()
        res["applied"] = True
        res["slot"] = slot
    return res


@router.post("/api/calib/multicam_aruco")
async def calib_multicam_aruco(request: Request):
    """Calibrate all active cameras (0..N-1) from 1..4 shared floor ArUco markers (ID 0..3)."""
    from mlbodytracking.solve.cam_calib import calibrate_multiview_aruco

    runtime = getattr(request.app.state, "runtime", None)
    cfg_app = get_config(request.app.state)
    solver = get_solver(request.app.state)
    multi_hub = runtime.get("multi_hub") if runtime else None
    if multi_hub is None or multi_hub.secondary is None:
        return JSONResponse({"error": "secondary camera is not active"}, status_code=409)

    synced, all_frames, skews = (
        multi_hub.latest_synced_all(max_skew_ms=250.0)
        if hasattr(multi_hub, "latest_synced_all")
        else ({}, {}, {})
    )
    f0 = synced[0][0] if 0 in synced else None
    if f0 is None or len(all_frames) < 2:
        return JSONResponse({"error": "at least two cameras must deliver a frame"}, status_code=409)

    try:
        body = await request.json()
    except Exception:
        body = {}
    body = body or {}
    marker_size_cm = float(body.get("marker_size_cm", 16.0))
    marker_ids_raw = body.get("marker_ids")
    if isinstance(marker_ids_raw, list) and marker_ids_raw:
        marker_ids = tuple(int(m) for m in marker_ids_raw)
    else:
        marker_ids = (0, 1, 2, 3)
    marker_m = marker_size_cm / 100.0

    fov0 = float(getattr(solver, "fov_deg", None) or (cfg_app.solve.fov_deg if cfg_app else 100.0))
    frames_by_slot: dict[int, object] = {}
    fovs_by_slot: dict[int, float] = {0: fov0}
    dists_by_slot: dict[int, list[float] | None] = {}
    dist_profs = getattr(getattr(cfg_app, "solve", None), "dist_profiles", None) or {}
    for s in sorted(all_frames.keys()):
        fr_s = all_frames[s][0]
        frames_by_slot[s] = fr_s
        hs_s, ws_s = fr_s.shape[:2]
        dists_by_slot[s] = dist_profs.get(f"slot{s}:{ws_s}x{hs_s}")
        if s >= 1:
            sc_cfg = (
                cfg_app.secondary_camera
                if (cfg_app is not None and s == 1)
                else (cfg_app.extra_cameras[s - 2] if (cfg_app is not None and 0 <= s - 2 < len(cfg_app.extra_cameras)) else None)
            )
            fovs_by_slot[s] = float(sc_cfg.fov_deg if sc_cfg is not None else 80.0)

    mv = calibrate_multiview_aruco(
        frames_by_slot=frames_by_slot,  # type: ignore[arg-type]
        fovs_by_slot=fovs_by_slot,
        marker_size_m=marker_m,
        marker_ids=marker_ids,
        dists_by_slot=dists_by_slot,
    )
    if "error" in mv:
        return JSONResponse({"error": mv["error"]}, status_code=409)

    calibrated_slots: dict[int, dict] = mv["calibrated"]
    c0 = calibrated_slots[0]
    ext_map: dict[int, tuple] = mv["extrinsics"]
    errors: dict[int, str] = mv["errors"]

    if cfg_app is not None:
        cfg_app.solve.camera_pitch_deg = float(c0["pitch_deg"])
        cfg_app.solve.camera_roll_deg = float(c0["roll_deg"])
        cfg_app.solve.camera_height_m = float(c0["camera_height_m"])
    if solver is not None:
        solver.camera_pitch_deg = float(c0["pitch_deg"])
        solver.camera_roll_deg = float(c0["roll_deg"])
        solver.camera_height_m = float(c0["camera_height_m"])

    for s, cs in calibrated_slots.items():
        if s == 0:
            continue
        sc_cfg = (
            cfg_app.secondary_camera
            if (cfg_app is not None and s == 1)
            else (cfg_app.extra_cameras[s - 2] if (cfg_app is not None and 0 <= s - 2 < len(cfg_app.extra_cameras)) else None)
        )
        if sc_cfg is not None:
            sc_cfg.pitch_deg = float(cs["pitch_deg"])
            sc_cfg.roll_deg = float(cs["roll_deg"])
            sc_cfg.height_m = float(cs["camera_height_m"])
            sc_cfg.cam0_rvec = list(c0["rvec"])
            sc_cfg.cam0_tvec = list(c0["tvec"])
            sc_cfg.rvec = list(cs["rvec"])
            sc_cfg.tvec = list(cs["tvec"])

    if not ext_map:
        first_err = next(iter(errors.values()), "marker not visible on secondary cameras")
        return JSONResponse({"error": f"secondary camera: {first_err}"}, status_code=409)

    if runtime is not None:
        runtime["triangulate_extrinsics_map"] = ext_map
        if 1 in ext_map:
            runtime["triangulate_extrinsics"] = ext_map[1]
    if cfg_app is not None:
        cfg_app.save()

    return {
        "method": "multicam_aruco",
        "marker_id": mv["ref_marker_id"],
        "markers_used": mv["markers_used"],
        "cam0": c0,
        "cam1": calibrated_slots.get(1),
        "calibrated_slots": sorted(calibrated_slots.keys()),
        "errors": errors,
        "baseline_m": mv["baseline_m"],
        "convergence_deg": mv["convergence_deg"],
        "skew_ms": skews.get(1),
        "applied": True,
    }


@router.post("/api/calib/multicam-human-start")
async def calib_multicam_human_start(request: Request):
    """Start collecting synchronized 2D human keypoint pairs to refine multi-cam extrinsics."""
    runtime = getattr(request.app.state, "runtime", None)
    if runtime is None:
        return JSONResponse({"error": "no runtime"}, status_code=503)
    ext_map = runtime.get("triangulate_extrinsics_map")
    if not ext_map:
        return JSONResponse({"error": "calibrate multi-cam with ArUco first"}, status_code=409)
    try:
        body = await request.json()
    except Exception:
        body = {}
    dur = max(2.0, min(20.0, float((body or {}).get("duration_s", 5.0))))
    runtime["human_refine_collect"] = {
        "until": time.time() + dur,
        "samples": {},
        "sizes": {},
    }
    return {"started": True, "duration_s": dur}


@router.post("/api/calib/multicam-human-finish")
async def calib_multicam_human_finish(request: Request):
    """Run bundle adjustment on collected 2D keypoint pairs and update extrinsics."""
    import cv2
    import numpy as np
    from mlbodytracking.solve.triangulate import refine_extrinsics_bundle

    runtime = getattr(request.app.state, "runtime", None)
    cfg_app = get_config(request.app.state)
    if runtime is None:
        return JSONResponse({"error": "no runtime"}, status_code=503)
    hc = runtime.pop("human_refine_collect", None)
    ext_map = runtime.get("triangulate_extrinsics_map")
    if not isinstance(hc, dict) or not ext_map:
        return JSONResponse({"error": "no human refinement data collected"}, status_code=409)

    samples_map: dict[int, list] = hc.get("samples", {})
    sizes: dict[int, tuple[int, int]] = hc.get("sizes", {})
    w0, h0 = sizes.get(0, (640, 480))
    fov0 = float(next(iter(ext_map.values()))[2])

    results: dict[int, dict] = {}
    errors: dict[int, str] = {}
    for s, ext in list(ext_map.items()):
        s_samples = samples_map.get(s, [])
        if len(s_samples) < 5:
            errors[s] = f"only {len(s_samples)} synced frames collected"
            continue
        R_init, t_init, _, fovi = ext
        wi, hi = sizes.get(s, (w0, h0))
        res = refine_extrinsics_bundle(
            s_samples, R_init, t_init, w0, h0, fov0, wi, hi, float(fovi)
        )
        if "error" in res:
            errors[s] = res["error"]
            continue
        R_opt, t_opt = res["R"], res["t"]
        ext_map[s] = (R_opt, t_opt, ext[2], ext[3])
        if s == 1:
            runtime["triangulate_extrinsics"] = ext_map[s]
        results[s] = {
            "before_px": res["before_px"],
            "after_px": res["after_px"],
            "pairs_used": res["pairs_used"],
        }

        # Persist refined extrinsics into config relative to cam0
        if cfg_app is not None:
            sc_cfg = (
                cfg_app.secondary_camera
                if s == 1
                else (cfg_app.extra_cameras[s - 2] if 0 <= s - 2 < len(cfg_app.extra_cameras) else None)
            )
            if sc_cfg is not None:
                rvec0 = np.asarray(sc_cfg.cam0_rvec or [0.0, 0.0, 0.0], dtype=np.float64).reshape(3, 1)
                tvec0 = np.asarray(sc_cfg.cam0_tvec or [0.0, 0.0, 0.0], dtype=np.float64).reshape(3)
                R0_m, _ = cv2.Rodrigues(rvec0)
                R1_m = R_opt.T @ R0_m
                t1_m = R_opt.T @ (tvec0 - t_opt)
                rvec1, _ = cv2.Rodrigues(R1_m)
                sc_cfg.cam0_rvec = [float(v) for v in rvec0.ravel()]
                sc_cfg.cam0_tvec = [float(v) for v in tvec0.ravel()]
                sc_cfg.rvec = [float(v) for v in rvec1.ravel()]
                sc_cfg.tvec = [float(v) for v in t1_m.ravel()]

    if not results:
        return JSONResponse(
            {"error": next(iter(errors.values()), "refinement failed")},
            status_code=409,
        )
    if cfg_app is not None:
        cfg_app.save()
    return {"refined": results, "errors": errors, "applied": True}


@router.post("/api/calib/lens/start")
async def calib_lens_start(request: Request):
    """Collect multi-view ChArUco or ArUco frames from a camera slot and calibrate FOV + lens distortion."""
    import threading
    from mlbodytracking.solve.cam_calib import calibrate_lens_from_samples, detect_lens_sample

    runtime = getattr(request.app.state, "runtime", None)
    cfg_app = get_config(request.app.state)
    solver = get_solver(request.app.state)
    camera = get_camera(request.app.state)
    if runtime is None:
        return JSONResponse({"error": "no runtime"}, status_code=503)

    prev = runtime.get("lens_calib")
    if isinstance(prev, dict) and prev.get("active"):
        return JSONResponse({"error": "lens calibration already running"}, status_code=409)

    try:
        body = await request.json()
    except Exception:
        body = {}
    slot = int((body or {}).get("slot", 0))
    mode = str((body or {}).get("mode", "charuco")).strip().lower()
    if mode not in ("charuco", "aruco"):
        mode = "charuco"
    dur = max(4.0, min(20.0, float((body or {}).get("duration_s", 12.0))))
    marker_cm = float((body or {}).get("marker_size_cm", 16.0))
    square_mm = float((body or {}).get("square_mm", 45.0))
    marker_mm = float((body or {}).get("marker_mm", 34.0))

    multi_hub = runtime.get("multi_hub")
    src = camera if slot == 0 else (multi_hub.get_slot(slot) if multi_hub is not None else None)
    if src is None:
        return JSONResponse({"error": f"camera slot {slot} not active"}, status_code=409)

    stop_ev = threading.Event()
    state_dict: dict = {
        "active": True,
        "done": False,
        "slot": slot,
        "mode": mode,
        "collected": 0,
        "target": 24,
        "elapsed_s": 0.0,
        "duration_s": dur,
        "result": None,
        "_stop": stop_ev,
    }
    runtime["lens_calib"] = state_dict

    def _worker() -> None:
        obj_list = []
        img_list = []
        fw = fh = 0
        last_ts = 0.0
        t0 = time.monotonic()
        try:
            while not stop_ev.is_set() and (time.monotonic() - t0) < dur and len(obj_list) < 28:
                state_dict["elapsed_s"] = round(time.monotonic() - t0, 1)
                fr, ts = src.latest()
                if fr is None or ts == last_ts:
                    time.sleep(0.08)
                    continue
                last_ts = ts
                fh, fw = fr.shape[:2]
                sample = detect_lens_sample(
                    fr,
                    mode=mode,
                    square_mm=square_mm,
                    marker_mm=marker_mm,
                    marker_size_m=marker_cm / 100.0,
                )
                if sample is not None:
                    obj_list.append(sample[0])
                    img_list.append(sample[1])
                    state_dict["collected"] = len(obj_list)
                    time.sleep(0.22)
                else:
                    time.sleep(0.08)

            if fw == 0 or fh == 0:
                state_dict["result"] = {"error": "no frames received from camera"}
                return

            res = calibrate_lens_from_samples(
                obj_list, img_list, fw, fh, min_frames=6 if mode == "charuco" else 10
            )
            if "error" not in res and cfg_app is not None:
                fov_deg = float(res["fov_deg"])
                dist_coeffs = list(res["dist_coeffs"])
                prof_key = f"slot{slot}:{fw}x{fh}"
                if cfg_app.solve.fov_profiles is None:
                    cfg_app.solve.fov_profiles = {}
                if getattr(cfg_app.solve, "dist_profiles", None) is None:
                    cfg_app.solve.dist_profiles = {}
                cfg_app.solve.fov_profiles[prof_key] = fov_deg
                cfg_app.solve.dist_profiles[prof_key] = dist_coeffs

                if slot == 0:
                    cfg_app.solve.fov_deg = fov_deg
                    if solver is not None:
                        solver.fov_deg = fov_deg
                    pw = getattr(request.app.state, "pose_worker", None)
                    est = getattr(pw, "estimator", None) if pw is not None else None
                    if est is not None and hasattr(est, "fov_deg"):
                        est.fov_deg = fov_deg
                elif slot == 1:
                    cfg_app.secondary_camera.fov_deg = fov_deg
                elif 0 <= slot - 2 < len(cfg_app.extra_cameras):
                    cfg_app.extra_cameras[slot - 2].fov_deg = fov_deg
                _refresh_extrinsics_fov(runtime, slot, fov_deg)
                cfg_app.save()
                res["profile_key"] = prof_key
                res["applied"] = True
            state_dict["result"] = res
        finally:
            state_dict["active"] = False
            state_dict["done"] = True

    threading.Thread(target=_worker, name=f"lens-calib-{slot}", daemon=True).start()
    return {"started": True, "slot": slot, "mode": mode, "duration_s": dur}


@router.get("/api/calib/lens/status")
async def calib_lens_status(request: Request):
    runtime = getattr(request.app.state, "runtime", None) or {}
    st = runtime.get("lens_calib")
    if not isinstance(st, dict):
        return {"active": False, "done": False, "collected": 0, "target": 24}
    return {k: v for k, v in st.items() if k != "_stop"}


@router.post("/api/calib/lens/stop")
async def calib_lens_stop(request: Request):
    runtime = getattr(request.app.state, "runtime", None) or {}
    st = runtime.get("lens_calib")
    if isinstance(st, dict) and st.get("_stop") is not None:
        st["_stop"].set()
        return {"stopping": True}
    return {"stopping": False}


@router.post("/api/config/secondary-camera")
async def config_secondary_camera(request: Request):
    """Enable, disable, or reconfigure the secondary camera and hot-swap it live."""
    from mlbodytracking.capture.multi import build_secondary_source

    runtime = getattr(request.app.state, "runtime", None)
    cfg_app = get_config(request.app.state)
    if cfg_app is None:
        return JSONResponse({"error": "no config"}, status_code=503)

    body = (await request.json()) or {}
    sc = cfg_app.secondary_camera
    for k in ("enabled", "index", "width", "height", "dshow", "mirror_input",
              "rotate_deg", "autofocus", "focus", "fourcc", "fps", "fov_deg"):
        if k in body:
            setattr(sc, k, body[k])
    cfg_app.save()

    multi_hub = runtime.get("multi_hub") if runtime else None
    if multi_hub is not None:
        multi_hub.set_secondary(build_secondary_source(sc))
    return {"saved": True, "enabled": sc.enabled, "index": sc.index, "rotate_deg": sc.rotate_deg}


@router.post("/api/config/camera-options")
async def config_camera_options(request: Request):
    """Live update primary camera rotate_deg and autofocus lock."""
    camera = get_camera(request.app.state)
    cfg_app = get_config(request.app.state)
    body = (await request.json()) or {}
    out: dict = {}
    if "rotate_deg" in body:
        rot = int(body["rotate_deg"]) % 360
        if rot in (0, 90, 180, 270):
            if hasattr(camera, "rotate_deg"):
                camera.rotate_deg = rot
            if cfg_app is not None:
                cfg_app.camera.rotate_deg = rot
            out["rotate_deg"] = rot
    if "autofocus" in body:
        af = bool(body["autofocus"])
        if hasattr(camera, "set_autofocus"):
            camera.set_autofocus(af, body.get("focus"))
        if cfg_app is not None:
            cfg_app.camera.autofocus = af
            if "focus" in body:
                cfg_app.camera.focus = body["focus"]
        out["autofocus"] = af
    if cfg_app is not None and out:
        cfg_app.save()
    return {"saved": bool(out), **out}


@router.post("/api/config/cameras")
async def config_cameras(request: Request):
    """Unified N-camera management: update slot 0..N, add a new camera, or remove slot >= 1."""
    from mlbodytracking.capture.multi import build_secondary_source
    from mlbodytracking.capture.source import build_source
    from mlbodytracking.config import SecondaryCameraConfig

    camera = get_camera(request.app.state)
    cfg_app = get_config(request.app.state)
    solver = get_solver(request.app.state)
    runtime = getattr(request.app.state, "runtime", None)
    multi_hub = runtime.get("multi_hub") if runtime else None
    if cfg_app is None:
        return JSONResponse({"error": "no config"}, status_code=503)

    body = (await request.json()) or {}
    action = str(body.get("action", "update")).strip().lower()
    slot = int(body.get("slot", 0))

    def _active_slot_indices() -> dict[int, int]:
        used: dict[int, int] = {}
        if cfg_app.source.type == "opencv":
            used[0] = int(cfg_app.camera.index)
        if cfg_app.secondary_camera.enabled:
            used[1] = int(cfg_app.secondary_camera.index)
        for i, ec in enumerate(cfg_app.extra_cameras):
            if ec.enabled:
                used[i + 2] = int(ec.index)
        return used

    if action == "add":
        idx = int(body.get("index", 1))
        used = _active_slot_indices()
        conflict = next((s for s, cam_i in used.items() if cam_i == idx), None)
        if conflict is not None:
            return JSONResponse({"error": f"Camera #{idx} is already active in Cam #{conflict}"}, status_code=409)
        if not cfg_app.secondary_camera.enabled:
            cfg_app.secondary_camera.enabled = True
            cfg_app.secondary_camera.index = idx
            cfg_app.secondary_camera.rotate_deg = int(body.get("rotate_deg", 0))
            cfg_app.secondary_camera.fov_deg = float(body.get("fov_deg", 80.0))
            if multi_hub is not None:
                multi_hub.set_secondary(build_secondary_source(cfg_app.secondary_camera))
            new_slot = 1
        else:
            ec = SecondaryCameraConfig(
                enabled=True,
                index=idx,
                rotate_deg=int(body.get("rotate_deg", 0)),
                fov_deg=float(body.get("fov_deg", 80.0)),
            )
            cfg_app.extra_cameras.append(ec)
            if multi_hub is not None:
                multi_hub.add_slot(build_secondary_source(ec))
            new_slot = len(cfg_app.extra_cameras) + 1
        cfg_app.save()
        return {"saved": True, "action": "add", "slot": new_slot}

    if action == "remove":
        if slot <= 0:
            return JSONResponse({"error": "cannot remove primary camera"}, status_code=400)
        if slot == 1:
            cfg_app.secondary_camera.enabled = False
            if multi_hub is not None:
                multi_hub.set_secondary(None)
            if runtime is not None:
                runtime["triangulate_extrinsics"] = None
        else:
            e_idx = slot - 2
            if 0 <= e_idx < len(cfg_app.extra_cameras):
                cfg_app.extra_cameras.pop(e_idx)
                if multi_hub is not None:
                    multi_hub.remove_slot(slot)
        cfg_app.save()
        return {"saved": True, "action": "remove", "slot": slot}

    # action == "update"
    if "index" in body:
        req_idx = int(body["index"])
        used = _active_slot_indices()
        conflict = next((s for s, cam_i in used.items() if s != slot and cam_i == req_idx), None)
        if conflict is not None:
            return JSONResponse({"error": f"Camera #{req_idx} is already used by Cam #{conflict}"}, status_code=409)

    if slot == 0:
        need_switch = False
        if "index" in body and int(body["index"]) != cfg_app.camera.index:
            cfg_app.camera.index = int(body["index"])
            need_switch = True
        if "fourcc" in body and str(body["fourcc"]) != getattr(cfg_app.camera, "fourcc", "MJPG"):
            cfg_app.camera.fourcc = str(body["fourcc"])
            if not need_switch and getattr(camera, "kind", "opencv") == "opencv" and hasattr(camera, "apply_capture_settings"):
                camera.apply_capture_settings(fourcc=cfg_app.camera.fourcc)
            else:
                need_switch = True
        if "width" in body and "height" in body:
            w, h = int(body["width"]), int(body["height"])
            if w > 0 and h > 0:
                cfg_app.camera.width = w
                cfg_app.camera.height = h
                prof_key = f"slot0:{w}x{h}"
                if "fov_deg" not in body and prof_key in getattr(cfg_app.solve, "fov_profiles", {}):
                    restored = float(cfg_app.solve.fov_profiles[prof_key])
                    cfg_app.solve.fov_deg = restored
                    if solver is not None:
                        solver.fov_deg = restored
                    _refresh_extrinsics_fov(runtime, 0, restored)
                if not need_switch:
                    camera.apply_resolution(w, h)
        if "rotate_deg" in body:
            rot = int(body["rotate_deg"]) % 360
            cfg_app.camera.rotate_deg = rot
            if hasattr(camera, "rotate_deg"):
                camera.rotate_deg = rot
        if "autofocus" in body:
            af = bool(body["autofocus"])
            cfg_app.camera.autofocus = af
            if hasattr(camera, "set_autofocus"):
                camera.set_autofocus(af, body.get("focus"))
        if "manual_exposure" in body or "exposure" in body or "gain" in body:
            if "manual_exposure" in body:
                cfg_app.camera.manual_exposure = bool(body["manual_exposure"])
            if "exposure" in body:
                cfg_app.camera.exposure = float(body["exposure"])
            if "gain" in body:
                cfg_app.camera.gain = float(body["gain"])
            if hasattr(camera, "set_exposure"):
                camera.set_exposure(
                    bool(getattr(cfg_app.camera, "manual_exposure", False)),
                    float(getattr(cfg_app.camera, "exposure", -5.0)),
                    float(getattr(cfg_app.camera, "gain", 64.0)),
                )
        if "mirror_input" in body:
            mi = bool(body["mirror_input"])
            cfg_app.camera.mirror_input = mi
            camera.mirror_input = mi
        if "fov_deg" in body:
            fov = float(body["fov_deg"])
            cfg_app.solve.fov_deg = fov
            if solver is not None:
                solver.fov_deg = fov
            prof_key = f"slot0:{cfg_app.camera.width}x{cfg_app.camera.height}"
            cfg_app.solve.fov_profiles[prof_key] = fov
            _refresh_extrinsics_fov(runtime, 0, fov)
        if need_switch:
            cfg_app.source.type = "opencv"
            camera.switch(build_source(cfg_app))
        cfg_app.save()
        return {"saved": True, "slot": 0, "switched": need_switch}

    # slot >= 1
    sc = cfg_app.secondary_camera if slot == 1 else (
        cfg_app.extra_cameras[slot - 2] if 0 <= (slot - 2) < len(cfg_app.extra_cameras) else None
    )
    if sc is None:
        return JSONResponse({"error": f"camera slot {slot} not found"}, status_code=404)
    reopen_same = False
    switch_new = False
    for k in ("enabled", "index", "width", "height", "dshow", "mirror_input",
              "rotate_deg", "autofocus", "focus", "manual_exposure", "exposure",
              "gain", "fourcc", "fps", "fov_deg", "height_m", "pitch_deg", "roll_deg"):
        if k in body:
            if k in ("index", "enabled"):
                switch_new = True
            elif k in ("width", "height", "fps", "fourcc"):
                reopen_same = True
            val = float(body[k]) if k in ("fov_deg", "height_m", "pitch_deg", "roll_deg", "exposure", "gain", "fps") else body[k]
            setattr(sc, k, val)
    prof_key = f"slot{slot}:{int(sc.width)}x{int(sc.height)}"
    if "fov_deg" in body:
        cfg_app.solve.fov_profiles[prof_key] = float(sc.fov_deg)
        _refresh_extrinsics_fov(runtime, slot, float(sc.fov_deg))
    elif ("width" in body or "height" in body) and prof_key in getattr(cfg_app.solve, "fov_profiles", {}):
        sc.fov_deg = float(cfg_app.solve.fov_profiles[prof_key])
        _refresh_extrinsics_fov(runtime, slot, float(sc.fov_deg))
    cfg_app.save()
    if multi_hub is not None:
        src = multi_hub.get_slot(slot)
        if switch_new or src is None:
            multi_hub.set_slot(slot, build_secondary_source(sc))
        else:
            if reopen_same and hasattr(src, "apply_capture_settings"):
                src.apply_capture_settings(
                    width=int(sc.width),
                    height=int(sc.height),
                    fourcc=str(getattr(sc, "fourcc", "MJPG")),
                    target_fps=int(getattr(sc, "fps", 30)),
                )
            elif reopen_same:
                multi_hub.set_slot(slot, build_secondary_source(sc))
            if "rotate_deg" in body and hasattr(src, "rotate_deg"):
                src.rotate_deg = int(sc.rotate_deg) % 360
            if "mirror_input" in body:
                src.mirror_input = bool(sc.mirror_input)
            if "autofocus" in body and hasattr(src, "set_autofocus"):
                src.set_autofocus(bool(sc.autofocus), sc.focus)
            if ("manual_exposure" in body or "exposure" in body or "gain" in body) and hasattr(src, "set_exposure"):
                src.set_exposure(
                    bool(getattr(sc, "manual_exposure", False)),
                    float(getattr(sc, "exposure", -5.0)),
                    float(getattr(sc, "gain", 64.0)),
                )
    return {"saved": True, "slot": slot}


@router.post("/api/anthro/measure")
async def anthro_measure(request: Request):
    solver = get_solver(request.app.state)
    if solver is None:
        return no_solver_response()
    runtime = getattr(request.app.state, "runtime", None)
    if runtime is not None:
        runtime["anthro_collect"] = {
            "frames": [], "frames_needed": 45,
            "timeout_s": 6.0, "started": time.time(),
            "frames_n": 0
        }
        runtime["anthro_result"] = None
    return {
        "measuring": True, "frames_needed": 45,
        "hint": "stand in T-pose facing the camera, hold ~1.5 s"
    }


@router.get("/api/anthro")
async def anthro_get(request: Request):
    cfg = get_config(request.app.state)
    runtime = getattr(request.app.state, "runtime", None)
    if cfg is None:
        return JSONResponse({"error": "no config"}, status_code=503)
    ac = cfg.anthro
    collect = runtime.get("anthro_collect") if runtime else None
    return {
        "user_height_m": ac.user_height_m,
        "segments_m": ac.segments_m,
        "source": ac.source,
        "measuring": collect is not None,
        "frames": (collect.get("frames_n", 0) if collect is not None else None),
        "result": runtime.get("anthro_result") if runtime else None,
    }


@router.post("/api/anthro/manual")
async def anthro_manual(request: Request):
    from mlbodytracking.solve.anthro import SEGMENT_NAMES
    body = await request.json()
    cfg = get_config(request.app.state)
    solver = get_solver(request.app.state)
    if cfg is None:
        return JSONResponse({"error": "no config"}, status_code=503)
    ac = cfg.anthro
    saved = {}
    for k, v in (body or {}).items():
        if k in SEGMENT_NAMES:
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if 0.05 <= fv <= 1.0:
                ac.segments_m[k] = fv
                ac.source[k] = "manual"
                saved[k] = fv
    if not saved:
        return JSONResponse({"error": f"no valid segments in body (valid: {SEGMENT_NAMES})"},
                            status_code=400)
    if solver is not None and saved:
        solver.segments_m.update(saved)
        if saved.get("torso_len"):
            solver.torso_len_m = saved["torso_len"]
    cfg.save()
    return {"saved": saved, "segments_m": ac.segments_m, "source": ac.source}


@router.post("/api/anthro/reset")
async def anthro_reset(request: Request):
    from mlbodytracking.solve.anthro import apply_to_solver, priors
    solver = get_solver(request.app.state)
    cfg = get_config(request.app.state)
    if solver is None or cfg is None:
        return no_solver_response()
    ac = cfg.anthro
    ac.segments_m = priors(ac.user_height_m)
    ac.source = {k: "prior" for k in ac.segments_m}
    apply_to_solver(solver, ac.segments_m)
    cfg.save()
    return {"segments_m": ac.segments_m, "source": ac.source}


@router.post("/api/config/anthro")
async def config_anthro(request: Request, height: float | None = None):
    """Your real height: feeds the shoulder-width depth prior and the
    standing scale calibration. Applied live, persisted."""
    import numpy as np
    if height is None or math.isnan(height) or height <= 0:
        return JSONResponse({"error": "invalid height"}, status_code=400)
    h = float(np.clip(height, 1.2, 2.2))
    cfg = get_config(request.app.state)
    if cfg is not None:
        cfg.solve.user_height_m = h
        cfg.anthro.user_height_m = h
        cfg.save()
    solver = get_solver(request.app.state)
    if solver is not None:
        solver.user_height_m = h
    return {"user_height_m": h, "saved": True}


@router.post("/api/config/camera-geometry")
async def camera_geometry(request: Request):
    """Camera placement vs the person (the depth anchor): mode, camera
    height/pitch, hip height, assumed distance, dz gain. Applied live, persisted."""
    solver = get_solver(request.app.state)
    cfg_app = get_config(request.app.state)
    if solver is None or cfg_app is None:
        return no_solver_response()
    body = await request.json()
    cfg, s = cfg_app.solve, solver
    clamps = {
        "camera_height_m": (0.2, 3.0),
        "camera_pitch_deg": (-90.0, 90.0),
        "camera_roll_deg": (-90.0, 90.0),
        "hip_depth_m": (0.5, 8.0),
        "anchor_x_m": (-4.0, 4.0),
        "floor_min_y_m": (-0.2, 0.3),
        "dz_gain": (0.5, 4.0),
        "leg_dz_gain": (0.0, 2.0),
        "leg_dz_max_m": (0.05, 1.0),
        "kin_z_prior": (0.0, 1.0),
        "kin_flip_deg": (5.0, 60.0),
        "reproj_max_px": (5.0, 100.0),
        "limb_max_step_m": (0.0, 1.5),
        "bone_len_tol": (0.1, 1.0),
        "knee_blend_m": (0.0, 0.30),
    }
    applied = {}
    if "hip_height_m" in body:
        v = body["hip_height_m"]
        if v is None:
            cfg.hip_height_m = None
            s.hip_height_m = None
            applied["hip_height_m"] = None
        else:
            try:
                v = float(v)
            except (TypeError, ValueError):
                v = None
            if v is not None and not math.isnan(v):
                v = float(min(1.5, max(0.3, v)))
                cfg.hip_height_m = v
                s.hip_height_m = v
                applied["hip_height_m"] = v
    for k, (lo, hi) in clamps.items():
        if k in body:
            try:
                v = float(body[k])
            except (TypeError, ValueError):
                continue
            if math.isnan(v):
                continue
            v = float(min(hi, max(lo, v)))
            setattr(cfg, k, v)
            setattr(s, k, v)
            applied[k] = v
    if "hip_y_offset_m" in body and body["hip_y_offset_m"] is not None:
        try:
            hy = float(min(0.5, max(-0.5, float(body["hip_y_offset_m"]))))
            cfg.hip_y_offset_m = hy
            s.hip_y_offset = hy
            applied["hip_y_offset_m"] = hy
        except (TypeError, ValueError):
            pass
    if "floor_clamp" in body:
        fc = bool(body["floor_clamp"])
        cfg.floor_clamp = fc
        s.floor_clamp = fc
        applied["floor_clamp"] = fc
    if body.get("depth_mode") in ("body_size", "ground", "fixed"):
        cfg.depth_mode = body["depth_mode"]
        s.depth_mode = body["depth_mode"]
        applied["depth_mode"] = cfg.depth_mode
    cfg_app.save()
    return {"applied": applied, "saved": True}


@router.post("/api/config/filter")
async def config_filter(request: Request):
    """One Euro filter tuning: applied live and persisted."""
    body = await request.json()
    cfg_app = get_config(request.app.state)
    runtime = getattr(request.app.state, "runtime", None)
    if cfg_app is None:
        return JSONResponse({"error": "no config"}, status_code=503)
    cfg = cfg_app.filt
    applied = {}
    clamps = {
        "min_cutoff": (0.05, 5.0), "beta": (0.0, 2.5),
        "rot_alpha": (0.05, 1.0), "predict_ms": (0.0, 100.0),
        "damping_factor": (0.0, 1.0),
        "foot_min_cutoff_scale": (0.1, 2.0),
        "foot_beta_scale": (0.1, 2.0)
    }
    for k, (lo, hi) in clamps.items():
        if k in body:
            try:
                v = float(body[k])
            except (TypeError, ValueError):
                continue
            if v != v:
                continue
            v = float(min(hi, max(lo, v)))
            setattr(cfg, k, v)
            applied[k] = v
    if "enabled" in body:
        cfg.enabled = bool(body["enabled"])
        applied["enabled"] = cfg.enabled
    if "predict_method" in body:
        method = str(body["predict_method"]).strip().lower()
        if method in ("none", "linear_ema", "damped_taylor", "kalman"):
            cfg.predict_method = method
            applied["predict_method"] = method
    if "interp_method" in body:
        imethod = str(body["interp_method"]).strip().lower()
        if imethod in ("hermite_slerp", "dead_reckoning", "lerp"):
            cfg.interp_method = imethod
            applied["interp_method"] = imethod
    if "interp_enabled" in body:
        cfg.interp_enabled = bool(body["interp_enabled"])
        applied["interp_enabled"] = cfg.interp_enabled
    if "interp_rate_hz" in body:
        try:
            rate = int(body["interp_rate_hz"])
            if rate in (0, 30, 60, 72, 90, 120, 144):
                cfg.interp_rate_hz = rate
                applied["interp_rate_hz"] = rate
        except (ValueError, TypeError):
            pass

    cfg_app.save()

    motion_engine = runtime.get("motion_engine") if runtime else None
    emitter = runtime.get("emitter") if runtime else None
    if motion_engine is not None:
        motion_engine.configure(
            predict_method=cfg.predict_method,
            interp_method=cfg.interp_method,
            predict_ms=cfg.predict_ms,
            damping=cfg.damping_factor,
            interp_rate_hz=cfg.interp_rate_hz if cfg.interp_enabled else 0,
        )
    if emitter is not None:
        if cfg.interp_enabled and cfg.interp_rate_hz > 0:
            emitter.start()
        else:
            emitter.stop()

    from mlbodytracking.filter.one_euro import TrackerFilterSet
    filters_obj = (TrackerFilterSet(
        min_cutoff=cfg.min_cutoff, beta=cfg.beta,
        rot_base_alpha=cfg.rot_alpha,
        foot_min_cutoff_scale=cfg.foot_min_cutoff_scale,
        foot_beta_scale=cfg.foot_beta_scale) if cfg.enabled else None)
    swap_filters(request.app.state, filters_obj)
    return {"applied": applied, "saved": True}


@router.post("/api/config/mirror")
async def config_mirror(request: Request, enable: bool = True):
    camera = get_camera(request.app.state)
    camera_cfg = request.app.state.camera_cfg
    camera.mirror_input = enable
    camera_cfg.mirror_input = enable
    cfg_app = get_config(request.app.state)
    if cfg_app is not None:
        cfg_app.camera.mirror_input = enable
        cfg_app.save()
    return {"mirror_input": enable, "saved": True}


@router.post("/api/config/mirror_trackers")
async def config_mirror_trackers(request: Request, enable: bool = True):
    cfg_app = get_config(request.app.state)
    if cfg_app is None:
        return JSONResponse({"error": "no runtime config"}, status_code=503)
    cfg_app.solve.mirror_trackers = enable
    cfg_app.save()
    return {"mirror_trackers": enable, "saved": True}


@router.post("/api/config/anchor_relative")
async def config_anchor_relative(request: Request, enable: bool = True):
    cfg_app = get_config(request.app.state)
    if cfg_app is None:
        return JSONResponse({"error": "no runtime config"}, status_code=503)
    cfg_app.solve.anchor_relative = enable
    cfg_app.save()
    sv = get_solver(request.app.state)
    if sv is not None:
        sv.anchor_relative = enable
    return {"anchor_relative": enable, "saved": True}


@router.post("/api/config/outputs")
async def config_outputs(request: Request, osc: bool | None = None, slimevr: bool | None = None,
                         vmt: bool | None = None, openvr_native: bool | None = None):
    cfg_app = get_config(request.app.state)
    runtime = getattr(request.app.state, "runtime", None)
    pipe = runtime.get("pipeline") if runtime else None
    if cfg_app is None or pipe is None:
        return JSONResponse({"error": "pipeline not ready"}, status_code=503)
    changed = {}
    if osc is not None and osc != cfg_app.osc.enabled:
        cfg_app.osc.enabled = osc
        changed["osc"] = osc
    if slimevr is not None and slimevr != cfg_app.slimevr.enabled:
        cfg_app.slimevr.enabled = slimevr
        changed["slimevr"] = slimevr
    if vmt is not None and vmt != cfg_app.vmt.enabled:
        cfg_app.vmt.enabled = vmt
        changed["vmt"] = vmt
    if openvr_native is not None and openvr_native != cfg_app.openvr_native.enabled:
        cfg_app.openvr_native.enabled = openvr_native
        changed["openvr_native"] = openvr_native
    if not changed:
        return {
            "osc": cfg_app.osc.enabled,
            "slimevr": cfg_app.slimevr.enabled,
            "vmt": cfg_app.vmt.enabled,
            "openvr_native": cfg_app.openvr_native.enabled,
            "saved": False,
        }
    emitter = runtime.get("emitter") if runtime else None
    if "osc" in changed:
        if osc:
            from mlbodytracking.output.osc import OSCTrackerSender
            sender = OSCTrackerSender(cfg_app.osc.ip, cfg_app.osc.port, send_head=cfg_app.osc.send_head)
            runtime["sender"] = sender
            pipe.sender = sender
            if emitter is not None:
                emitter.sender = sender
        else:
            pipe.sender = None
            runtime["sender"] = None
            if emitter is not None:
                emitter.sender = None
    if "slimevr" in changed:
        if slimevr:
            from mlbodytracking.output.slimevr import SlimeVRFeeder
            feeder = SlimeVRFeeder(host=cfg_app.slimevr.host, port=cfg_app.slimevr.port, mac=cfg_app.slimevr.mac)
            runtime["slimevr"] = feeder
            pipe.slimevr = feeder
            if emitter is not None:
                emitter.slimevr = feeder
        else:
            old = runtime.get("slimevr")
            if old is not None and hasattr(old, "close"):
                old.close()
            pipe.slimevr = None
            runtime["slimevr"] = None
            if emitter is not None:
                emitter.slimevr = None
    if "vmt" in changed:
        if vmt:
            from mlbodytracking.output.vmt import VMTTrackerSender
            vmt_sender = VMTTrackerSender(
                ip=cfg_app.vmt.ip,
                port=cfg_app.vmt.port,
                time_offset=cfg_app.vmt.time_offset,
            )
            runtime["vmt"] = vmt_sender
            pipe.vmt = vmt_sender
            if emitter is not None:
                emitter.vmt = vmt_sender
        else:
            old = runtime.get("vmt")
            if old is not None and hasattr(old, "close"):
                old.close()
            pipe.vmt = None
            runtime["vmt"] = None
            if emitter is not None:
                emitter.vmt = None
    if "openvr_native" in changed:
        if openvr_native:
            from mlbodytracking.output.openvr_native import OpenVRNativeSender
            ovn_sender = OpenVRNativeSender(
                ip=cfg_app.openvr_native.ip,
                port=cfg_app.openvr_native.port,
            )
            runtime["openvr_native"] = ovn_sender
            pipe.openvr_native = ovn_sender
            if emitter is not None:
                emitter.openvr_native = ovn_sender
        else:
            old = runtime.get("openvr_native")
            if old is not None and hasattr(old, "close"):
                old.close()
            pipe.openvr_native = None
            runtime["openvr_native"] = None
            if emitter is not None:
                emitter.openvr_native = None
    cfg_app.save()
    return {
        "osc": cfg_app.osc.enabled,
        "slimevr": cfg_app.slimevr.enabled,
        "vmt": cfg_app.vmt.enabled,
        "openvr_native": cfg_app.openvr_native.enabled,
        "saved": True,
    }


@router.get("/api/config/rig")
async def config_rig_get(request: Request):
    cfg_app = get_config(request.app.state)
    if cfg_app is None or getattr(cfg_app, "rig", None) is None:
        return JSONResponse({"error": "no rig config"}, status_code=503)
    return cfg_app.rig.to_dict()


@router.post("/api/config/rig/preset")
async def config_rig_preset(request: Request):
    body = await request.json()
    preset = (body or {}).get("preset", "vrchat")
    cfg_app = get_config(request.app.state)
    if cfg_app is None:
        return JSONResponse({"error": "no runtime config"}, status_code=503)
    if preset not in ("vrchat", "slimevr", "joints", "custom"):
        return JSONResponse({"error": f"unknown preset {preset!r}"}, status_code=400)
    cfg_app.rig.apply_preset(preset)
    solver = get_solver(request.app.state)
    if solver is not None and hasattr(solver, "apply_rig_config"):
        solver.apply_rig_config(cfg_app.rig)
    elif solver is not None and hasattr(solver, "rig_config"):
        solver.rig_config = cfg_app.rig
    cfg_app.save()
    return cfg_app.rig.to_dict()


@router.post("/api/config/rig/slot")
async def config_rig_slot(request: Request):
    from mlbodytracking.solve.rig import MountSlot
    body = await request.json()
    slot_name = (body or {}).get("slot")
    if not slot_name:
        return JSONResponse({"error": "slot name required"}, status_code=400)
    cfg_app = get_config(request.app.state)
    if cfg_app is None:
        return JSONResponse({"error": "no runtime config"}, status_code=503)
    existing = cfg_app.rig.slots.get(slot_name, MountSlot(bone="spine"))
    bone = str(body.get("bone", existing.bone))
    t = float(body.get("t", existing.t))
    radius_cm = float(body.get("radius_cm", existing.radius_cm))
    azimuth_deg = float(body.get("azimuth_deg", existing.azimuth_deg))
    twist_deg = float(body.get("twist_deg", existing.twist_deg))
    pitch_deg = float(body.get("pitch_deg", existing.pitch_deg))
    yaw_deg = float(body.get("yaw_deg", existing.yaw_deg))
    enabled = bool(body.get("enabled", getattr(existing, "enabled", True)))
    cfg_app.rig.slots[slot_name] = MountSlot(
        bone=bone, t=t, radius_cm=radius_cm, azimuth_deg=azimuth_deg,
        twist_deg=twist_deg, pitch_deg=pitch_deg, yaw_deg=yaw_deg, enabled=enabled
    )
    cfg_app.rig.preset = "custom"
    solver = get_solver(request.app.state)
    if solver is not None and hasattr(solver, "apply_rig_config"):
        solver.apply_rig_config(cfg_app.rig)
    elif solver is not None and hasattr(solver, "rig_config"):
        solver.rig_config = cfg_app.rig
    cfg_app.save()
    return cfg_app.rig.to_dict()


@router.post("/api/config/multicam-sync")
async def config_multicam_sync(request: Request):
    """Configure multi-camera frame pairing mode (sync | latest) and max skew ms."""
    cfg_app = get_config(request.app.state)
    try:
        body = await request.json()
    except Exception:
        body = None
    if cfg_app is None or not isinstance(body, dict):
        return JSONResponse({"error": "no runtime config / body"}, status_code=400)
    sv = cfg_app.solve
    if "mode" in body:
        mode = str(body["mode"]).strip().lower()
        if mode not in ("sync", "latest"):
            return JSONResponse({"error": f"unknown sync mode {mode!r} (sync | latest)"}, status_code=400)
        sv.multicam_sync_mode = mode
    if "max_skew_ms" in body and body["max_skew_ms"] is not None:
        try:
            sv.multicam_max_skew_ms = float(max(10.0, min(500.0, float(body["max_skew_ms"]))))
        except (TypeError, ValueError):
            return JSONResponse({"error": "invalid max_skew_ms"}, status_code=400)
    cfg_app.save()
    return {
        "saved": True,
        "multicam_sync_mode": sv.multicam_sync_mode,
        "multicam_max_skew_ms": sv.multicam_max_skew_ms,
    }


@router.post("/api/config/overlay")
async def config_overlay(request: Request, body: dict = None):
    cfg_app = get_config(request.app.state)
    if body is None:
        try:
            body = await request.json()
        except Exception:
            body = None
    if cfg_app is None or body is None:
        return JSONResponse({"error": "no runtime config / body"}, status_code=400)
    ov = cfg_app.overlay
    applied = {}
    for k in _OVERLAY_COLOR_KEYS:
        v = body.get(k)
        if isinstance(v, str) and re.fullmatch(r"#?[0-9a-fA-F]{6}", v):
            setattr(ov, k, ("#" + v.lstrip("#")) if not v.startswith("#") else v)
            applied[k] = getattr(ov, k)
    for k, (lo, hi) in _OVERLAY_INT_KEYS.items():
        if k in body:
            try:
                setattr(ov, k, int(min(hi, max(lo, int(body[k])))))
                applied[k] = getattr(ov, k)
            except (TypeError, ValueError):
                pass
    for k, (lo, hi) in _OVERLAY_FLOAT_KEYS.items():
        if k in body:
            try:
                v = float(body[k])
                if v == v:
                    setattr(ov, k, float(min(hi, max(lo, v))))
                    applied[k] = getattr(ov, k)
            except (TypeError, ValueError):
                pass
    for k, allowed in _OVERLAY_ENUM_KEYS.items():
        if body.get(k) in allowed:
            setattr(ov, k, body[k])
            applied[k] = getattr(ov, k)
    cfg_app.save()
    pw = getattr(request.app.state, "pose_worker", None)
    est = getattr(pw, "estimator", None) if pw else None
    if est is not None and hasattr(est, "apply_overlay"):
        est.apply_overlay(vars(ov))
    return {"applied": applied, "saved": True, "overlay": vars(cfg_app.overlay)}
