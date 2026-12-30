"""Camera configuration, geometry, options and multi-camera sync routes."""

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
        if "dshow" in body and bool(body["dshow"]) != bool(getattr(cfg_app.camera, "dshow", True)):
            cfg_app.camera.dshow = bool(body["dshow"])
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
                    refresh_extrinsics_fov(runtime, 0, restored)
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
        if "zoom" in body:
            zv = float(body["zoom"]) if body["zoom"] is not None else None
            cfg_app.camera.zoom = zv
            if hasattr(camera, "set_zoom"):
                camera.set_zoom(zv)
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
            refresh_extrinsics_fov(runtime, 0, fov)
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
              "rotate_deg", "autofocus", "focus", "zoom", "manual_exposure", "exposure",
              "gain", "fourcc", "fps", "fov_deg", "height_m", "pitch_deg", "roll_deg"):
        if k in body:
            if k in ("index", "enabled", "dshow"):
                switch_new = True
            elif k in ("width", "height", "fps", "fourcc"):
                reopen_same = True
            if k == "zoom":
                val = float(body[k]) if body[k] is not None else None
            else:
                val = float(body[k]) if k in ("fov_deg", "height_m", "pitch_deg", "roll_deg", "exposure", "gain", "fps") else body[k]
            setattr(sc, k, val)
    prof_key = f"slot{slot}:{int(sc.width)}x{int(sc.height)}"
    if "fov_deg" in body:
        cfg_app.solve.fov_profiles[prof_key] = float(sc.fov_deg)
        refresh_extrinsics_fov(runtime, slot, float(sc.fov_deg))
    elif ("width" in body or "height" in body) and prof_key in getattr(cfg_app.solve, "fov_profiles", {}):
        sc.fov_deg = float(cfg_app.solve.fov_profiles[prof_key])
        refresh_extrinsics_fov(runtime, slot, float(sc.fov_deg))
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
            if "zoom" in body and hasattr(src, "set_zoom"):
                src.set_zoom(getattr(sc, "zoom", None))
            if ("manual_exposure" in body or "exposure" in body or "gain" in body) and hasattr(src, "set_exposure"):
                src.set_exposure(
                    bool(getattr(sc, "manual_exposure", False)),
                    float(getattr(sc, "exposure", -5.0)),
                    float(getattr(sc, "gain", 64.0)),
                )
    return {"saved": True, "slot": slot}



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
    if "triangulate" in body and body["triangulate"] is not None:
        sv.multicam_triangulate = bool(body["triangulate"])
    cfg_app.save()
    return {
        "saved": True,
        "multicam_sync_mode": sv.multicam_sync_mode,
        "multicam_max_skew_ms": sv.multicam_max_skew_ms,
        "multicam_triangulate": bool(getattr(sv, "multicam_triangulate", True)),
    }

