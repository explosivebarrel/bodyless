"""Filter, mirror, output routing, rig and overlay configuration routes."""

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
    "iso_floor_dash_off": (0, 12),
    "privacy_mosaic_px": (6, 48),
    "privacy_posterize_levels": (2, 8),
    "privacy_contours_edge": (15, 120),
}
_OVERLAY_BOOL_KEYS = ("privacy_blur_body", "privacy_blur_head")
_OVERLAY_FLOAT_KEYS = {
    "cam_anchor_size_cm": (5.0, 40.0),
    "iso_anchor_size_cm": (5.0, 40.0)
}
_OVERLAY_ENUM_KEYS = {
    "cam_anchor_style": ("circle", "axes"),
    "iso_anchor_style": ("circle", "axes"),
    "privacy_mode": ("off", "hide", "skeleton", "contours", "posterize", "body_mosaic"),
}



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
    for k in _OVERLAY_BOOL_KEYS:
        if k in body and body[k] is not None:
            setattr(ov, k, bool(body[k]))
            applied[k] = getattr(ov, k)
    cfg_app.save()
    pw = getattr(request.app.state, "pose_worker", None)
    est = getattr(pw, "estimator", None) if pw else None
    if est is not None and hasattr(est, "apply_overlay"):
        est.apply_overlay(vars(ov))
    return {"applied": applied, "saved": True, "overlay": vars(cfg_app.overlay)}


@router.post("/api/pose/freeze")
async def pose_freeze(request: Request, body: dict = None):
    """Freeze or unfreeze tracker output on the current valid pose."""
    runtime = getattr(request.app.state, "runtime", None)
    if runtime is None:
        return JSONResponse({"error": "runtime not initialized"}, status_code=400)
    if body is None:
        try:
            body = await request.json()
        except Exception:
            body = {}
    pipe = runtime.get("pipeline")
    motion_engine = runtime.get("motion_engine")
    if "frozen" in body:
        target = bool(body["frozen"])
    else:
        target = not bool(runtime.get("pose_frozen", False))

    if pipe is not None and hasattr(pipe, "set_pose_frozen"):
        actual = pipe.set_pose_frozen(target)
        has_pose = bool(getattr(pipe, "_frozen_trackers", None) or getattr(pipe, "_last_valid_trackers", None))
    elif motion_engine is not None and hasattr(motion_engine, "set_frozen"):
        actual = motion_engine.set_frozen(target)
        runtime["pose_frozen"] = actual
        has_pose = bool(getattr(motion_engine, "_last_trackers", None))
    else:
        runtime["pose_frozen"] = False
        actual = False
        has_pose = False

    if target and not actual:
        return JSONResponse(
            {"pose_frozen": False, "has_pose": has_pose, "error": "Нет активной позы для заморозки"},
            status_code=409,
        )
    return {"pose_frozen": actual, "has_pose": has_pose}
