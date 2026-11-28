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
