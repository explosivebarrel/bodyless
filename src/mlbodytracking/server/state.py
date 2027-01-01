"""Application state access and helper utilities for server routes."""

import sys
import time
from pathlib import Path
from fastapi import Request
from fastapi.responses import JSONResponse

_MEIPASS = getattr(sys, "_MEIPASS", None)
WEB_DIST = (Path(_MEIPASS) / "web" / "dist") if _MEIPASS else (Path(__file__).resolve().parents[3] / "web" / "dist")


def get_solver(state):
    """Get active solver from runtime or fallback to state.solver."""
    runtime = getattr(state, "runtime", None)
    if runtime and runtime.get("solver") is not None:
        return runtime["solver"]
    return getattr(state, "solver", None)


def get_config(state):
    runtime = getattr(state, "runtime", None)
    if runtime and runtime.get("config") is not None:
        return runtime["config"]
    return None


def get_camera(state):
    runtime = getattr(state, "runtime", None)
    if runtime and runtime.get("camera") is not None:
        return runtime["camera"]
    return getattr(state, "camera", None)


def persist_solver_calibration(state) -> None:
    """Solver calibration must survive restarts: copy scale/yaw/floor
    offset into the config the instance was loaded from and save."""
    cfg = get_config(state)
    solver = get_solver(state)
    if cfg is not None and solver is not None:
        cfg.solve.scale_m = solver.scale_m
        cfg.solve.yaw_offset_deg = solver.yaw_offset_deg
        cfg.solve.hip_y_offset_m = solver.hip_y_offset
        cfg.save()


def no_solver_response() -> JSONResponse:
    return JSONResponse({"error": "solver not initialized (pose disabled?)"},
                        status_code=400)


def swap_solver(state, new_solver) -> None:
    """Point every solver reference at the new instance: app.state,
    the runtime entry and the live pipeline. AppContext runtimes use the
    atomic swap_solver; plain dict runtimes (tests) fall back to the
    two-step assignment."""
    state.solver = new_solver
    runtime = getattr(state, "runtime", None)
    if runtime is None:
        return
    ctx_swap = getattr(runtime, "swap_solver", None)
    if ctx_swap is not None:
        ctx_swap(new_solver)
        return
    runtime["solver"] = new_solver
    pipe = runtime.get("pipeline")
    if pipe is not None:
        pipe.solver = new_solver


def swap_filters(state, new_filters) -> None:
    """Swap the filter set in the runtime and the live pipeline (atomic
    when the runtime is an AppContext)."""
    runtime = getattr(state, "runtime", None)
    if runtime is None:
        return
    ctx_swap = getattr(runtime, "swap_filters", None)
    if ctx_swap is not None:
        ctx_swap(new_filters)
        return
    runtime["filters"] = new_filters
    pipe = runtime.get("pipeline")
    if pipe is not None:
        pipe.filters = new_filters


def refresh_extrinsics_fov(runtime, slot: int, fov_deg: float) -> None:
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
