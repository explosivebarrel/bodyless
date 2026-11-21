"""Application state access and helper utilities for server routes."""

import time
from pathlib import Path
from fastapi import Request
from fastapi.responses import JSONResponse

WEB_DIST = Path(__file__).resolve().parents[3] / "web" / "dist"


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
