"""SteamVR, SlimeVR, OSC outputs and debug pattern / telemetry routes."""

import asyncio
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from mlbodytracking.server.state import (
    get_config,
    get_solver,
    no_solver_response,
)

router = APIRouter()


@router.post("/api/steamvr/calibrate")
async def steamvr_calibrate(request: Request):
    runtime = getattr(request.app.state, "runtime", None)
    svr = (runtime or {}).get("steamvr")
    if svr is None:
        return JSONResponse(
            {"error": "SteamVR driver not initialized (disabled in config?)"},
            status_code=400)
    solv = get_solver(request.app.state)
    if solv is None or solv.last_metric is None:
        return JSONResponse(
            {"error": "No person / metric skeleton detected to calibrate from"},
            status_code=400)
    cfg = get_config(request.app.state)
    res = svr.calibrate(solv.last_metric, config=cfg.steamvr if cfg else None)
    if "error" in res:
        return JSONResponse(res, status_code=503)
    if "success" in res and res["success"]:
        # Also align main solver (OSC / VRChat) scale & yaw to the HMD
        solv.scale_m = float(res["scale"])
        solv.yaw_offset_deg = float(res["yaw_deg"])
        if cfg is not None:
            cfg.solve.scale_m = solv.scale_m
            cfg.solve.yaw_offset_deg = solv.yaw_offset_deg
            cfg.save()
    return res


@router.post("/api/slimevr/reconnect")
async def slimevr_reconnect(request: Request):
    runtime = getattr(request.app.state, "runtime", None)
    f = (runtime or {}).get("slimevr")
    if f is None:
        return JSONResponse(
            {"error": "SlimeVR feeder not initialized (disabled in config?)"},
            status_code=400)
    f.reconnect()
    await asyncio.to_thread(f.connect, 2.0)
    return {"connected": f.connected}


@router.post("/api/steamvr/reconnect")
async def steamvr_reconnect(request: Request):
    runtime = getattr(request.app.state, "runtime", None)
    svr = (runtime or {}).get("steamvr")
    if svr is None:
        return JSONResponse(
            {"error": "SteamVR driver not initialized (disabled in config?)"},
            status_code=400)
    svr.reconnect()
    ok = await asyncio.to_thread(svr.ensure_connected)
    return {"connected": svr.connected, "available": ok}


@router.post("/api/debug/pattern")
async def debug_pattern(request: Request):
    runtime = getattr(request.app.state, "runtime", None)
    p = (runtime or {}).get("pattern")
    if p is None:
        return no_solver_response()
    return {"pattern_s": p.start()}


@router.get("/api/debug/telemetry")
async def debug_telemetry(request: Request):
    runtime = getattr(request.app.state, "runtime", None)
    tel = (runtime or {}).get("telemetry")
    return {
        "records": tel.recent(240) if tel is not None else [],
        "recording": tel.recording if tel is not None else False
    }


@router.post("/api/debug/record")
async def debug_record(request: Request, enable: bool = True):
    runtime = getattr(request.app.state, "runtime", None)
    tel = (runtime or {}).get("telemetry")
    if tel is None:
        return {"error": "no telemetry"}
    if enable:
        tel.enable_jsonl("debug/telemetry.jsonl")
    else:
        tel.disable()
    return {"recording": tel.recording}


@router.get("/api/openvr/driver")
async def openvr_driver_status():
    from mlbodytracking.output.openvr_native import is_openvr_driver_installed
    return {"installed": await asyncio.to_thread(is_openvr_driver_installed)}


@router.post("/api/openvr/driver/install")
async def openvr_driver_install():
    from mlbodytracking.output.openvr_native import install_openvr_driver
    res = await asyncio.to_thread(install_openvr_driver)
    if "error" in res:
        return JSONResponse(res, status_code=400)
    return res


@router.post("/api/openvr/driver/uninstall")
async def openvr_driver_uninstall():
    from mlbodytracking.output.openvr_native import uninstall_openvr_driver
    res = await asyncio.to_thread(uninstall_openvr_driver)
    if "error" in res:
        return JSONResponse(res, status_code=400)
    return res


@router.post("/api/openvr/align")
async def openvr_align(request: Request):
    from mlbodytracking.output.openvr_native import OpenVRNativeSender
    body = {}
    try:
        body = (await request.json()) or {}
    except Exception:
        body = {}
    action = int(body.get("action", 1))
    runtime = getattr(request.app.state, "runtime", None) or {}
    ovn = runtime.get("openvr_native")
    if ovn is None:
        cfg = get_config(request.app.state)
        ip = cfg.openvr_native.ip if (cfg and getattr(cfg, "openvr_native", None)) else "127.0.0.1"
        port = cfg.openvr_native.port if (cfg and getattr(cfg, "openvr_native", None)) else 39571
        ovn = OpenVRNativeSender(ip=ip, port=port)
    if action == 2:
        ovn.reset_align()
    else:
        ovn.align_to_hmd()
    return {"ok": True, "action": action}


@router.post("/api/config/vr-overlay")
async def config_vr_overlay(request: Request):
    """Enable, disable, or configure position/mode of the in-VR SteamVR Overlay plugin."""
    cfg = get_config(request.app.state)
    runtime = getattr(request.app.state, "runtime", None)
    try:
        body = (await request.json()) or {}
    except Exception:
        body = {}
    if cfg is None:
        return JSONResponse({"error": "no runtime config"}, status_code=400)

    vc = cfg.vr_overlay
    if "enabled" in body:
        vc.enabled = bool(body["enabled"])
    if "mode" in body:
        mode = str(body["mode"]).strip().lower()
        if mode not in ("dashboard", "left_hand", "right_hand", "hmd", "world"):
            return JSONResponse({"error": f"unknown vr_overlay mode {mode!r}"}, status_code=400)
        vc.mode = mode
    if "width_m" in body and body["width_m"] is not None:
        vc.width_m = float(max(0.15, min(3.0, float(body["width_m"]))))
    if "fps" in body and body["fps"] is not None:
        vc.fps = int(max(2, min(30, int(body["fps"]))))
    if "alpha" in body and body["alpha"] is not None:
        vc.alpha = float(max(0.1, min(1.0, float(body["alpha"]))))
    if "gaze_fade_deg" in body and body["gaze_fade_deg"] is not None:
        vc.gaze_fade_deg = float(max(0.0, min(180.0, float(body["gaze_fade_deg"]))))
    for k, lo, hi in (
        ("pos_x", -3.0, 3.0), ("pos_y", -2.0, 3.0), ("pos_z", -3.0, 3.0),
        ("rot_pitch", -180.0, 180.0), ("rot_yaw", -180.0, 180.0), ("rot_roll", -180.0, 180.0),
    ):
        if k in body and body[k] is not None:
            setattr(vc, k, float(max(lo, min(hi, float(body[k])))))
    cfg.save()

    if runtime is not None:
        vro = runtime.get("vr_overlay")
        if vc.enabled:
            if vro is None:
                from mlbodytracking.output.vr_overlay import VROverlayPlugin
                vro = VROverlayPlugin(
                    runtime=runtime,
                    mode=vc.mode,
                    width_m=vc.width_m,
                    fps=vc.fps,
                    alpha=vc.alpha,
                    gaze_fade_deg=vc.gaze_fade_deg,
                    pos_xyz=(vc.pos_x, vc.pos_y, vc.pos_z),
                    rot_pyr=(vc.rot_pitch, vc.rot_yaw, vc.rot_roll),
                )
                runtime["vr_overlay"] = vro
                vro.start()
            elif hasattr(vro, "apply_config"):
                vro.apply_config(
                    mode=vc.mode,
                    width_m=vc.width_m,
                    fps=vc.fps,
                    alpha=vc.alpha,
                    gaze_fade_deg=vc.gaze_fade_deg,
                    pos_xyz=(vc.pos_x, vc.pos_y, vc.pos_z),
                    rot_pyr=(vc.rot_pitch, vc.rot_yaw, vc.rot_roll),
                )
        elif vro is not None:
            vro.stop()
            runtime["vr_overlay"] = None
    vro_now = (runtime or {}).get("vr_overlay")
    return {
        "enabled": vc.enabled,
        "mode": vc.mode,
        "width_m": vc.width_m,
        "fps": vc.fps,
        "alpha": vc.alpha,
        "gaze_fade_deg": vc.gaze_fade_deg,
        "pos_x": vc.pos_x,
        "pos_y": vc.pos_y,
        "pos_z": vc.pos_z,
        "rot_pitch": vc.rot_pitch,
        "rot_yaw": vc.rot_yaw,
        "rot_roll": vc.rot_roll,
        "connected": bool(vro_now.connected) if vro_now is not None else False,
        "saved": True,
    }


@router.post("/api/config/virtual-cam")
async def config_virtual_cam(request: Request):
    """Enable or disable the virtual webcam output streaming the privacy-filtered preview."""
    cfg = get_config(request.app.state)
    runtime = getattr(request.app.state, "runtime", None)
    try:
        body = (await request.json()) or {}
    except Exception:
        body = {}
    if cfg is None:
        return JSONResponse({"error": "no runtime config"}, status_code=400)

    vcfg = cfg.virtual_cam
    if "enabled" in body:
        vcfg.enabled = bool(body["enabled"])
    elif "slot" not in body and "fps" not in body:
        vcfg.enabled = not bool(vcfg.enabled)
    if "slot" in body and body["slot"] is not None:
        vcfg.slot = max(0, int(body["slot"]))
    if "fps" in body and body["fps"] is not None:
        vcfg.fps = max(5, min(60, int(body["fps"])))
    cfg.save()

    if runtime is not None:
        vc = runtime.get("virtual_cam")
        if vcfg.enabled:
            if vc is None:
                from mlbodytracking.output.virtual_cam import VirtualCamOutput
                vc = VirtualCamOutput(fps=vcfg.fps, slot=vcfg.slot)
                runtime["virtual_cam"] = vc
            else:
                vc.slot = vcfg.slot
        elif vc is not None:
            vc.close()
            runtime["virtual_cam"] = None

    vc_now = (runtime or {}).get("virtual_cam")
    return {
        "enabled": vcfg.enabled,
        "slot": vcfg.slot,
        "fps": vcfg.fps,
        "device": getattr(vc_now, "device_name", None) if vc_now is not None else None,
        "error": getattr(vc_now, "last_error", None) if vc_now is not None else None,
        "saved": True,
    }
