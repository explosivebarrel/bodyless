"""Anthropometry measurement and user height configuration routes."""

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

