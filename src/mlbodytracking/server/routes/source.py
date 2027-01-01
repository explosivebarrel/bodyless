"""Frame source endpoints: webcam, phone camera over scrcpy, ADB device controls."""

import asyncio
from dataclasses import asdict
from datetime import datetime
import math
import os

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from mlbodytracking.capture.scrcpy import AdbError, list_cameras
from mlbodytracking.server.adb import _parse_gravity_events, get_adb_device
from mlbodytracking.server.state import get_camera, get_config

router = APIRouter()

_SOURCE_KEYS = {
    "type", "transport", "wifi_addr", "device_serial", "mode",
    "camera_facing", "camera_id", "camera_zoom", "max_size", "max_fps",
    "orientation"
}


@router.get("/api/source/devices")
async def source_devices():
    """Enumerate available capture devices formatted as '#id name'."""
    from mlbodytracking.capture.enum_cams import list_capture_devices
    devs = await asyncio.to_thread(list_capture_devices)
    return {"devices": devs}


@router.get("/api/camera/modes")
async def camera_modes(request: Request, index: int = 0, name: str | None = None, dshow: bool | None = None):
    """List hardware-supported (width, height, fps) modes for a camera."""
    from mlbodytracking.capture.enum_cams import list_camera_modes
    if dshow is None:
        cfg = get_config(request.app.state)
        dshow = bool(getattr(getattr(cfg, "camera", None), "dshow", True))
        if cfg is not None and getattr(getattr(cfg, "secondary_camera", None), "index", None) == index:
            dshow = bool(getattr(cfg.secondary_camera, "dshow", dshow))
    modes = await asyncio.to_thread(list_camera_modes, index, name, bool(dshow))
    return {"modes": modes}


@router.get("/api/camera/probe/status")
async def camera_probe_status():
    """Return status/progress of the active background camera probe job."""
    from mlbodytracking.capture.probe import get_probe_status

    return get_probe_status()


@router.post("/api/camera/probe")
async def camera_probe_start(request: Request):
    """Actively probe (and cache) verified resolution/FPS/codec modes for a slot.

    Pass force=true (default) to re-probe even if a cached profile exists.
    """
    from mlbodytracking.capture.enum_cams import clear_mode_cache, list_capture_devices
    from mlbodytracking.capture.probe import start_probe_job

    body = await request.json() if request.headers.get("content-type", "").startswith("application/json") else {}
    slot = int((body or {}).get("slot", 0))
    force = bool((body or {}).get("force", True))

    cfg = get_config(request.app.state)
    runtime = getattr(request.app.state, "runtime", None) or {}
    camera_hub = get_camera(request.app.state)
    multi_hub = runtime.get("multi_hub")

    if slot == 0:
        cam_cfg = getattr(cfg, "camera", None)
        index = int(getattr(cam_cfg, "index", 0))
        dshow = bool(getattr(cam_cfg, "dshow", False))
        src_obj = camera_hub.source if hasattr(camera_hub, "source") else camera_hub
    elif slot == 1 and cfg is not None:
        cam_cfg = cfg.secondary_camera
        index = int(getattr(cam_cfg, "index", 0))
        dshow = bool(getattr(cam_cfg, "dshow", False))
        src_obj = multi_hub.get_slot(1) if multi_hub is not None else None
    else:
        cam_cfg = None
        if cfg is not None and 2 <= slot < 2 + len(getattr(cfg, "extra_cameras", [])):
            cam_cfg = cfg.extra_cameras[slot - 2]
        index = int((body or {}).get("index", getattr(cam_cfg, "index", 0)))
        dshow = bool((body or {}).get("dshow", getattr(cam_cfg, "dshow", False)))
        src_obj = multi_hub.get_slot(slot) if multi_hub is not None else None

    devs = await asyncio.to_thread(list_capture_devices)
    dev_name = next((d["name"] for d in devs if d["index"] == index), None)
    dup_num = sum(1 for d in devs if d["index"] < index and d["name"] == dev_name) if dev_name else 0

    def _release():
        if src_obj is not None and hasattr(src_obj, "close"):
            src_obj.close()

    def _reopen():
        if slot == 0 and cfg is not None:
            from mlbodytracking.capture.source import build_source
            camera_hub.switch(build_source(cfg))
        elif multi_hub is not None and cam_cfg is not None:
            from mlbodytracking.capture.multi import build_secondary_source
            if hasattr(multi_hub, "set_slot"):
                multi_hub.set_slot(slot, build_secondary_source(cam_cfg))

    return start_probe_job(
        slot=slot,
        index=index,
        name=dev_name,
        dup_num=dup_num,
        dshow=dshow,
        force=force,
        release_fn=_release if src_obj is not None else None,
        reopen_fn=_reopen,
        on_complete=clear_mode_cache,
    )


@router.post("/api/camera/probe/clear")
async def camera_probe_clear(request: Request):
    """Delete cached mode profile for a camera so the next query refreshes it."""
    from mlbodytracking.capture.enum_cams import clear_mode_cache, list_capture_devices
    from mlbodytracking.capture.probe import delete_cached_profile, device_fingerprint

    body = await request.json()
    index = int(body.get("index", 0))
    dshow = bool(body.get("dshow", False))
    devs = await asyncio.to_thread(list_capture_devices)
    dev_name = next((d["name"] for d in devs if d["index"] == index), None)
    dup_num = sum(1 for d in devs if d["index"] < index and d["name"] == dev_name) if dev_name else 0
    fp = device_fingerprint(dev_name, dup_num, dshow)
    removed = delete_cached_profile(fp)
    clear_mode_cache()
    return {"removed": removed, "key": fp}


@router.get("/api/source")
async def source_get(request: Request):
    camera = get_camera(request.app.state)
    cfg = get_config(request.app.state)
    return {
        "current": camera.kind,
        "info": camera.info(),
        "config": asdict(cfg.source) if cfg is not None else {}
    }


@router.post("/api/source/switch")
async def source_switch(request: Request):
    """Swap the frame source live; persists to the source config section."""
    from mlbodytracking.capture.source import build_source
    camera = get_camera(request.app.state)
    cfg = get_config(request.app.state)
    body = await request.json()
    if cfg is not None:
        for k, v in (body or {}).items():
            if k in _SOURCE_KEYS:
                setattr(cfg.source, k, v)
        if "camera_index" in (body or {}) and body["camera_index"] is not None:
            cfg.camera.index = int(body["camera_index"])
        cfg.save()
        camera.switch(build_source(cfg))
    return {
        "current": camera.kind,
        "info": camera.info(),
        "config": asdict(cfg.source) if cfg is not None else {}
    }


@router.get("/api/source/adb")
async def source_adb(request: Request):
    """adb status for the source picker: devices + toolchain presence."""
    cfg = get_config(request.app.state)
    if cfg is None:
        return JSONResponse({"error": "no config"}, status_code=503)
    adb = get_adb_device(cfg)
    jar = os.path.join(cfg.source.scrcpy_dir, "scrcpy-server")
    try:
        devs = await asyncio.to_thread(adb.devices)
    except Exception as e:
        return {
            "adb_path": adb.adb_path,
            "error": str(e)[:200],
            "devices": [],
            "server_jar": os.path.exists(jar)
        }
    return {
        "adb_path": adb.adb_path,
        "devices": [{"serial": s, "state": st} for s, st in devs],
        "server_jar": os.path.exists(jar)
    }


@router.post("/api/source/adb/connect")
async def source_adb_connect(request: Request):
    """Wireless adb pairing button: `adb connect <ip:port>`."""
    body = await request.json()
    addr = (body or {}).get("addr", "").strip()
    if not addr:
        return JSONResponse({"error": "addr required"}, status_code=400)
    cfg = get_config(request.app.state)
    if cfg is None:
        return JSONResponse({"error": "no config"}, status_code=503)
    adb = get_adb_device(cfg)
    try:
        out = await asyncio.to_thread(adb.connect, addr)
    except Exception as e:
        return JSONResponse({"error": str(e)[:200]}, status_code=502)
    return {"connected": addr, "output": out}


@router.post("/api/source/adb/disconnect")
async def source_adb_disconnect(request: Request):
    body = await request.json()
    addr = (body or {}).get("addr", "").strip()
    if not addr:
        return JSONResponse({"error": "addr required"}, status_code=400)
    cfg = get_config(request.app.state)
    if cfg is None:
        return JSONResponse({"error": "no config"}, status_code=503)
    adb = get_adb_device(cfg)
    try:
        out = await asyncio.to_thread(adb.disconnect, addr)
    except Exception as e:
        return JSONResponse({"error": str(e)[:200]}, status_code=502)
    return {"disconnected": addr, "output": out}


@router.get("/api/source/phone-tilt")
async def source_phone_tilt(request: Request):
    """Phone camera pitch from the gravity sensor (best-effort). The
    rear camera is the -Z screen axis, so pitch = asin(-gz/|g|) holds
    for any portrait/landscape rotation about the screen normal."""
    cfg = get_config(request.app.state)
    if cfg is None:
        return JSONResponse({"error": "no config"}, status_code=503)
    adb = get_adb_device(cfg)
    serial = cfg.source.device_serial
    if not serial:
        try:
            devs = await asyncio.to_thread(adb.devices)
            devs = [s for s, st in devs if st == "device"]
        except Exception as e:
            return JSONResponse({"error": str(e)[:200]}, status_code=502)
        if not devs:
            return JSONResponse({"error": "no adb device attached"}, status_code=409)
        serial = devs[0]
    try:
        text = await asyncio.to_thread(adb._run, "shell",
                                       "dumpsys sensorservice",
                                       timeout=20.0)
    except Exception as e:
        return JSONResponse({"error": str(e)[:200]}, status_code=502)
    events = _parse_gravity_events(text)
    if not events:
        return JSONResponse({"error": "gravity sensor not found in "
                                      "dumpsys output", "gravity": None},
                            status_code=409)
    wall, g = events[0]
    age = None
    try:
        dev_now = int((await asyncio.to_thread(
            adb._run, "shell", "date +%s", timeout=10.0)).strip())
        ev_epoch = datetime.strptime(
            f"{datetime.now().year}-{wall}", "%Y-%m-%d %H:%M:%S").timestamp()
        age = dev_now - ev_epoch
    except (ValueError, AdbError):
        pass
    if age is not None and age > 120:
        return JSONResponse(
            {"error": f"gravity data is STALE ({age // 60} min old, "
                      f"last event {wall}) — unlock the phone screen "
                      "and press again",
             "stale_s": age, "gravity": g},
            status_code=409)

    n = (g[0] ** 2 + g[1] ** 2 + g[2] ** 2) ** 0.5
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, g[2] / n))))

    up_img = {
        90: (0.0, 1.0),
        0: (1.0, 0.0),
        270: (0.0, -1.0),
        180: (-1.0, 0.0),
    }[int(cfg.source.orientation) % 360]
    in_plane = math.hypot(g[0], g[1])
    if in_plane < 0.15 * n:
        return {"serial": serial, "gravity": g,
                "pitch_deg_est": round(pitch, 1), "roll_deg_est": None,
                "note": "phone appears flat — roll unavailable"}
    cross = up_img[0] * g[1] - up_img[1] * g[0]
    dot = up_img[0] * g[0] + up_img[1] * g[1]
    roll = math.degrees(math.atan2(cross, dot))
    return {"serial": serial, "gravity": g,
            "pitch_deg_est": round(pitch, 1),
            "roll_deg_est": round(roll, 1)}


@router.get("/api/source/cameras")
async def source_cameras(request: Request):
    """Phone camera inventory for the source picker (scrcpy list)."""
    cfg = get_config(request.app.state)
    if cfg is None:
        return JSONResponse({"error": "no config"}, status_code=503)
    adb = get_adb_device(cfg)
    serial = cfg.source.device_serial
    if not serial:
        try:
            devs = await asyncio.to_thread(adb.devices)
            devs = [s for s, st in devs if st == "device"]
        except Exception as e:
            return JSONResponse({"error": str(e)[:200]}, status_code=502)
        if not devs:
            return JSONResponse({"error": "no adb device attached"}, status_code=409)
        if len(devs) > 1:
            return JSONResponse({"error": "multiple adb devices — "
                                 "set source.device_serial"}, status_code=409)
        serial = devs[0]
    exe = os.path.join(cfg.source.scrcpy_dir, "scrcpy.exe")
    try:
        res = await asyncio.to_thread(list_cameras, exe, serial)
    except Exception as e:
        return JSONResponse({"error": str(e)[:200]}, status_code=502)
    res["serial"] = serial
    return res


@router.get("/api/camera/resolution")
async def camera_resolution_get(request: Request):
    camera = get_camera(request.app.state)
    cfg = get_config(request.app.state)
    camera_cfg = request.app.state.camera_cfg
    actual = camera.actual_size()
    scrcpy = camera.kind == "scrcpy"
    return {
        "requested": ({"width": cfg.source.max_size,
                       "height": None} if (scrcpy and cfg is not None) else
                      {"width": camera_cfg.width,
                       "height": camera_cfg.height}),
        "actual": actual,
        "aspect": (round(actual[0] / actual[1], 3) if actual else None),
        "note": ("scrcpy: width = max_size, caps the larger video side"
                 if scrcpy else
                 "POST width/height to request a new capture size"),
    }


@router.post("/api/camera/resolution")
async def camera_resolution_set(request: Request, width: int = 0, height: int = 0):
    camera = get_camera(request.app.state)
    cfg_app = get_config(request.app.state)
    camera_cfg = request.app.state.camera_cfg
    if width > 0 and height > 0:
        camera.apply_resolution(width, height)
        if cfg_app is not None:
            if camera.kind == "scrcpy":
                cfg_app.source.max_size = max(width, height)
            else:
                camera_cfg.width = width
                camera_cfg.height = height
                cfg_app.camera.width = width
                cfg_app.camera.height = height
            cfg_app.save()
    actual = camera.actual_size()
    scrcpy = camera.kind == "scrcpy"
    return {
        "requested": ({"width": (cfg_app.source.max_size if cfg_app
                                 else camera.source.max_size),
                       "height": None} if scrcpy else
                      {"width": camera_cfg.width,
                       "height": camera_cfg.height}),
        "actual": actual,
        "aspect": (round(actual[0] / actual[1], 3) if actual else None),
        "note": ("scrcpy: live stream restart with the new max_size"
                 if scrcpy else
                 "live reopen; the driver may negotiate a different size"),
    }


def _get_replay_mgr(app_state):
    mgr = getattr(app_state, "replay_manager", None)
    if mgr is None:
        from mlbodytracking.capture.replay import ReplayManager
        mgr = ReplayManager()
        app_state.replay_manager = mgr
        rt = getattr(app_state, "runtime", None)
        if isinstance(rt, dict):
            rt["replay_manager"] = mgr
    return mgr


@router.get("/api/replay/status")
async def replay_status(request: Request):
    mgr = _get_replay_mgr(request.app.state)
    return {**mgr.status(), "clips": mgr.list_clips()}


@router.post("/api/replay/record/start")
async def replay_record_start(request: Request):
    mgr = _get_replay_mgr(request.app.state)
    camera = get_camera(request.app.state)
    rt = getattr(request.app.state, "runtime", None) or {}
    multi_hub = rt.get("multi_hub")
    try:
        body = await request.json()
    except Exception:
        body = {}
    dur = float((body or {}).get("duration_s", 15.0))
    name = (body or {}).get("name")
    return mgr.start_recording(camera, multi_hub=multi_hub, duration_s=dur, name=name)


@router.post("/api/replay/record/stop")
async def replay_record_stop(request: Request):
    mgr = _get_replay_mgr(request.app.state)
    return await asyncio.to_thread(mgr.stop_recording)


@router.post("/api/replay/start")
async def replay_start(request: Request):
    mgr = _get_replay_mgr(request.app.state)
    camera = get_camera(request.app.state)
    rt = getattr(request.app.state, "runtime", None) or {}
    multi_hub = rt.get("multi_hub")
    try:
        body = await request.json()
    except Exception:
        body = {}
    clip = str((body or {}).get("clip", "")).strip()
    if not clip:
        return JSONResponse({"error": "clip name required"}, status_code=400)
    res = await asyncio.to_thread(mgr.start_replay, clip, camera, multi_hub)
    if "error" in res:
        return JSONResponse(res, status_code=400)
    return res


@router.post("/api/replay/stop")
async def replay_stop(request: Request):
    mgr = _get_replay_mgr(request.app.state)
    camera = get_camera(request.app.state)
    cfg_app = get_config(request.app.state)
    rt = getattr(request.app.state, "runtime", None) or {}
    multi_hub = rt.get("multi_hub")
    return await asyncio.to_thread(mgr.stop_replay, cfg_app, camera, multi_hub)


@router.post("/api/replay/pause")
async def replay_pause(request: Request):
    mgr = _get_replay_mgr(request.app.state)
    try:
        body = await request.json()
    except Exception:
        body = {}
    paused = (body or {}).get("paused")
    res = mgr.set_paused(paused)
    if "error" in res:
        return JSONResponse(res, status_code=400)
    return res


@router.delete("/api/replay/{clip}")
async def replay_delete(request: Request, clip: str):
    mgr = _get_replay_mgr(request.app.state)
    res = mgr.delete_clip(clip)
    if "error" in res:
        return JSONResponse(res, status_code=400)
    return res
