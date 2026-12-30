"""Calibration routes (scale, yaw, FOV, anchor, ArUco/ChArUco, lens & multicam)."""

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
    refresh_extrinsics_fov,
    swap_filters,
)

router = APIRouter()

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
        refresh_extrinsics_fov(getattr(request.app.state, "runtime", None), 0, solver.fov_deg)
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
    refresh_extrinsics_fov(runtime, slot, float(res["fov_deg"]))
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
    from mlbodytracking.solve.cam_calib import calibrate_multiview_aruco, calibrate_multiview_charuco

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

    target = str(body.get("target", "aruco")).lower()
    if target == "charuco":
        mv = calibrate_multiview_charuco(
            frames_by_slot=frames_by_slot,  # type: ignore[arg-type]
            fovs_by_slot=fovs_by_slot,
            dists_by_slot=dists_by_slot,
        )
    else:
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


@router.get("/api/calib/detect_live")
async def calib_detect_live(request: Request, mode: str = "aruco"):
    """Live marker/ChArUco corner detection on all active cameras (0..1 normalized coords)."""
    from mlbodytracking.solve.cam_calib import detect_markers_preview

    camera = get_camera(request.app.state)
    runtime = getattr(request.app.state, "runtime", None)
    multi_hub = runtime.get("multi_hub") if runtime else None

    frames_by_slot: dict[int, object] = {}
    if camera is not None:
        fr0, _ = camera.latest()
        if fr0 is not None:
            frames_by_slot[0] = fr0
    if multi_hub is not None and hasattr(multi_hub, "all_slots"):
        for s in sorted(multi_hub.all_slots()):
            if s == 0:
                continue
            src = multi_hub.get_slot(s)
            if src is not None:
                fr_s, _ = src.latest()
                if fr_s is not None:
                    frames_by_slot[s] = fr_s
    elif multi_hub is not None and multi_hub.secondary is not None:
        fr1, _ = multi_hub.secondary.latest()
        if fr1 is not None:
            frames_by_slot[1] = fr1

    def _run():
        out_slots: dict[str, dict] = {}
        ids_by_slot: dict[int, set[int]] = {}
        for s, fr in frames_by_slot.items():
            res = detect_markers_preview(fr, mode=mode)  # type: ignore[arg-type]
            out_slots[str(s)] = res
            ids_by_slot[s] = set(res.get("ids", []))
        shared_ids: list[int] = []
        if len(ids_by_slot) >= 2:
            common = set.intersection(*ids_by_slot.values())
            shared_ids = sorted(common)
        elif 0 in ids_by_slot:
            shared_ids = sorted(ids_by_slot[0])
        return {"mode": mode, "slots": out_slots, "shared_ids": shared_ids}

    return await asyncio.to_thread(_run)


@router.post("/api/calib/multicam_aruco_multi")
async def calib_multicam_aruco_multi(request: Request):
    """Sample N frames from every camera, take median ArUco corners, and solve extrinsics."""
    from mlbodytracking.solve.cam_calib import calibrate_multiview_aruco_median

    runtime = getattr(request.app.state, "runtime", None)
    cfg_app = get_config(request.app.state)
    solver = get_solver(request.app.state)
    camera = get_camera(request.app.state)
    multi_hub = runtime.get("multi_hub") if runtime else None
    if multi_hub is None or multi_hub.secondary is None:
        return JSONResponse({"error": "secondary camera is not active"}, status_code=409)

    try:
        body = (await request.json()) or {}
    except Exception:
        body = {}
    marker_size_cm = float(body.get("marker_size_cm", 16.0))
    n_frames = max(3, min(40, int(body.get("n_frames", 15))))
    marker_ids_raw = body.get("marker_ids")
    marker_ids = tuple(int(m) for m in marker_ids_raw) if isinstance(marker_ids_raw, list) and marker_ids_raw else (0, 1, 2, 3)

    slot_srcs: dict[int, object] = {}
    if camera is not None:
        slot_srcs[0] = camera
    if hasattr(multi_hub, "all_slots"):
        for s in sorted(multi_hub.all_slots()):
            if s != 0:
                src = multi_hub.get_slot(s)
                if src is not None:
                    slot_srcs[s] = src
    elif multi_hub.secondary is not None:
        slot_srcs[1] = multi_hub.secondary

    samples_by_slot: dict[int, list] = {s: [] for s in slot_srcs}
    last_ts: dict[int, float | None] = {s: None for s in slot_srcs}

    def _collect():
        deadline = time.monotonic() + max(1.0, n_frames * 0.08 + 0.8)
        while time.monotonic() < deadline:
            done_all = all(len(v) >= n_frames for v in samples_by_slot.values())
            if done_all:
                break
            for s, src in slot_srcs.items():
                if len(samples_by_slot[s]) >= n_frames:
                    continue
                fr, ts = src.latest()  # type: ignore[attr-defined]
                if fr is not None and ts != last_ts[s]:
                    last_ts[s] = ts
                    samples_by_slot[s].append(fr.copy())
            time.sleep(0.025)

    await asyncio.to_thread(_collect)

    if len(samples_by_slot.get(0, [])) < 1 or sum(1 for s, v in samples_by_slot.items() if s != 0 and v) == 0:
        return JSONResponse({"error": "could not capture frames from at least two cameras"}, status_code=409)

    fov0 = float(getattr(solver, "fov_deg", None) or (cfg_app.solve.fov_deg if cfg_app else 100.0))
    fovs_by_slot: dict[int, float] = {0: fov0}
    dists_by_slot: dict[int, list[float] | None] = {}
    dist_profs = getattr(getattr(cfg_app, "solve", None), "dist_profiles", None) or {}
    for s, lst in samples_by_slot.items():
        if not lst:
            continue
        hs_s, ws_s = lst[0].shape[:2]
        dists_by_slot[s] = dist_profs.get(f"slot{s}:{ws_s}x{hs_s}")
        if s >= 1:
            sc_cfg = (
                cfg_app.secondary_camera
                if (cfg_app is not None and s == 1)
                else (cfg_app.extra_cameras[s - 2] if (cfg_app is not None and 0 <= s - 2 < len(cfg_app.extra_cameras)) else None)
            )
            fovs_by_slot[s] = float(sc_cfg.fov_deg if sc_cfg is not None else 80.0)

    mv = await asyncio.to_thread(
        calibrate_multiview_aruco_median,
        samples_by_slot,
        fovs_by_slot,
        marker_size_cm / 100.0,
        marker_ids,
        dists_by_slot,
    )
    if "error" in mv:
        return JSONResponse({"error": mv["error"]}, status_code=409)

    calibrated_slots: dict[int, dict] = mv["calibrated"]
    c0 = calibrated_slots[0]
    ext_map: dict[int, tuple] = mv["extrinsics"]
    errors: dict[int, str] = mv["errors"]
    if not ext_map:
        first_err = next(iter(errors.values()), "marker not visible on secondary cameras")
        return JSONResponse({"error": f"secondary camera: {first_err}"}, status_code=409)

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

    if runtime is not None:
        runtime["triangulate_extrinsics_map"] = ext_map
        if 1 in ext_map:
            runtime["triangulate_extrinsics"] = ext_map[1]
    if cfg_app is not None:
        cfg_app.save()

    from mlbodytracking.solve.lens_session import log_calib
    log_calib(
        "ARUCO MULTI ref=%s markers=%s frames=%s baseline=%s conv=%s slots=%s errors=%s",
        mv["ref_marker_id"], mv["markers_used"], mv["frames_used"],
        mv["baseline_m"], mv["convergence_deg"], sorted(calibrated_slots.keys()), errors,
    )
    return {
        "method": "multicam_aruco_multi",
        "marker_id": mv["ref_marker_id"],
        "markers_used": mv["markers_used"],
        "frames_used": mv["frames_used"],
        "calibrated_slots": sorted(calibrated_slots.keys()),
        "errors": errors,
        "baseline_m": mv["baseline_m"],
        "convergence_deg": mv["convergence_deg"],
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
        frames_seen = 0
        diag: dict[str, int] = {"aruco_hits": 0, "max_corners": 0}
        t0 = time.monotonic()
        try:
            while not stop_ev.is_set() and (time.monotonic() - t0) < dur and len(obj_list) < 24:
                state_dict["elapsed_s"] = round(time.monotonic() - t0, 1)
                fr, ts = src.latest()
                if fr is None or ts == last_ts:
                    time.sleep(0.08)
                    continue
                last_ts = ts
                frames_seen += 1
                fh, fw = fr.shape[:2]
                sample = detect_lens_sample(
                    fr,
                    mode=mode,
                    square_mm=square_mm,
                    marker_mm=marker_mm,
                    marker_size_m=marker_cm / 100.0,
                    diag=diag,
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
            if "error" in res:
                res["error"] = (
                    f"{res['error']} "
                    f"[slot={slot} {fw}x{fh} frames={frames_seen} "
                    f"aruco={diag.get('aruco_hits', 0)} max_corners={diag.get('max_corners', 0)}]"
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
                refresh_extrinsics_fov(runtime, slot, fov_deg)
                cfg_app.save()
                res["profile_key"] = prof_key
                res["applied"] = True
            state_dict["result"] = res
        except Exception as exc:
            state_dict["result"] = {"error": f"lens calibration error: {exc}"}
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


def _get_slot_source(state, slot: int):
    if slot == 0:
        return get_camera(state)
    runtime = getattr(state, "runtime", None)
    multi_hub = runtime.get("multi_hub") if runtime else None
    if multi_hub is None:
        return None
    if hasattr(multi_hub, "get_slot"):
        return multi_hub.get_slot(slot)
    if slot == 1:
        return multi_hub.secondary
    return None


@router.post("/api/calib/lens_studio/start")
async def calib_lens_studio_start(request: Request):
    """Initialize a coverage-guided ChArUco lens calibration session."""
    from mlbodytracking.solve.lens_session import LensCalibrationSession

    try:
        body = (await request.json()) or {}
    except Exception:
        body = {}
    slot = max(0, int(body.get("slot", 0)))
    target = max(8, min(200, int(body.get("target_frames", 60))))
    runtime = getattr(request.app.state, "runtime", None)
    if runtime is None:
        return JSONResponse({"error": "no runtime"}, status_code=503)
    sess = LensCalibrationSession(slot=slot, target_frames=target)
    runtime["lens_studio_session"] = sess
    return sess._status(accepted=False, reason="ready — show ChArUco board")


@router.post("/api/calib/lens_studio/step")
async def calib_lens_studio_step(request: Request):
    """Evaluate the latest camera frame against sharpness & 3x3 diversity gates."""
    runtime = getattr(request.app.state, "runtime", None)
    sess = (runtime or {}).get("lens_studio_session")
    if sess is None:
        return JSONResponse({"error": "no active lens_studio session"}, status_code=409)
    src = _get_slot_source(request.app.state, sess.slot)
    if src is None:
        return JSONResponse({"error": f"camera slot {sess.slot} not available"}, status_code=409)
    frame, _ = src.latest()
    if frame is None:
        return sess._status(accepted=False, reason="waiting for camera frame")
    return await asyncio.to_thread(sess.add_frame, frame)


@router.post("/api/calib/lens_studio/solve")
async def calib_lens_studio_solve(request: Request):
    """Solve intrinsics as a preview with RMS diagnostics (does not save yet)."""
    runtime = getattr(request.app.state, "runtime", None)
    sess = (runtime or {}).get("lens_studio_session")
    if sess is None:
        return JSONResponse({"error": "no active lens_studio session"}, status_code=409)
    res = await asyncio.to_thread(sess.solve, 8)
    if "error" in res:
        return JSONResponse(res, status_code=409)
    return res


@router.post("/api/calib/lens_studio/apply")
async def calib_lens_studio_apply(request: Request):
    """Explicitly save the previewed lens calibration result to config.json."""
    runtime = getattr(request.app.state, "runtime", None)
    sess = (runtime or {}).get("lens_studio_session")
    if sess is None or sess.pending_result is None:
        return JSONResponse({"error": "no solved calibration result to apply"}, status_code=409)
    res = sess.pending_result
    slot = int(res["slot"])
    w, h = int(res["width"]), int(res["height"])
    fov = float(res["fov_deg"])
    dist = list(res["dist_coeffs"])
    prof_key = f"slot{slot}:{w}x{h}"

    cfg_app = get_config(request.app.state)
    solver = get_solver(request.app.state)
    if cfg_app is not None:
        if cfg_app.solve.fov_profiles is None:
            cfg_app.solve.fov_profiles = {}
        if cfg_app.solve.dist_profiles is None:
            cfg_app.solve.dist_profiles = {}
        cfg_app.solve.fov_profiles[prof_key] = fov
        cfg_app.solve.dist_profiles[prof_key] = dist
        if slot == 0:
            cfg_app.solve.fov_deg = fov
            if solver is not None:
                solver.fov_deg = fov
            pw = getattr(request.app.state, "pose_worker", None)
            est = getattr(pw, "estimator", None) if pw is not None else None
            if est is not None and hasattr(est, "fov_deg"):
                est.fov_deg = fov
        elif slot == 1:
            cfg_app.secondary_camera.fov_deg = fov
        elif 0 <= slot - 2 < len(cfg_app.extra_cameras):
            cfg_app.extra_cameras[slot - 2].fov_deg = fov
        cfg_app.save()
    refresh_extrinsics_fov(runtime, slot, fov)
    from mlbodytracking.solve.lens_session import log_calib
    log_calib("LENS APPLY profile=%s fov=%.1f dist=%s rms=%.3f", prof_key, fov, dist, res["rms_px"])
    return {"applied": True, "profile": prof_key, **res}


@router.post("/api/calib/lens_studio/reset")
async def calib_lens_studio_reset(request: Request):
    runtime = getattr(request.app.state, "runtime", None)
    if runtime is not None:
        runtime.pop("lens_studio_session", None)
    return {"reset": True}

