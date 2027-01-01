"""FastAPI application factory and server assembly."""

from contextlib import asynccontextmanager
import logging
import threading
import time
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from mlbodytracking.server.adb import _parse_gravity, _parse_gravity_events
from mlbodytracking.server.routes.anthro import router as anthro_router
from mlbodytracking.server.routes.calib import router as calib_router
from mlbodytracking.server.routes.cameras import router as cameras_router
from mlbodytracking.server.routes.models import router as models_router
from mlbodytracking.server.routes.outputs import router as outputs_router
from mlbodytracking.server.routes.source import router as source_router
from mlbodytracking.server.routes.stream import router as stream_router
from mlbodytracking.server.routes.tracking import router as tracking_router
from mlbodytracking.server.state import WEB_DIST, no_solver_response

# Re-exports for test compatibility
__all__ = ["create_app", "_parse_gravity", "_parse_gravity_events", "_no_solver"]


def _no_solver() -> JSONResponse:
    return no_solver_response()


def create_app(camera, camera_cfg, pose_worker=None, solver=None,
               runtime=None) -> FastAPI:
    """FastAPI application factory with modular route registration."""
    shutdown_event = threading.Event()
    if runtime is not None:
        runtime["shutdown_event"] = shutdown_event

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        shutdown_event.set()

    app = FastAPI(title="BodyLess", version="0.4.0", lifespan=lifespan)
    audit_log = logging.getLogger("mlbodytracking.http")
    _SKIP_AUDIT_PATHS = {"/api/calib/lens_studio/step"}

    @app.middleware("http")
    async def _audit_mutations(request: Request, call_next):
        method = request.method
        path = request.url.path
        if method in ("POST", "PUT", "PATCH", "DELETE") and path not in _SKIP_AUDIT_PATHS:
            t0 = time.perf_counter()
            raw_body = b""
            try:
                raw_body = await request.body()
            except Exception:
                pass
            body_preview = raw_body.decode("utf-8", errors="replace").replace("\n", " ")[:400]
            query = f"?{request.url.query}" if request.url.query else ""
            try:
                response = await call_next(request)
            except Exception:
                audit_log.exception("%s %s%s body=%s -> UNHANDLED EXCEPTION", method, path, query, body_preview)
                raise
            ms = (time.perf_counter() - t0) * 1000.0
            status = response.status_code
            lvl = logging.ERROR if status >= 500 else (logging.WARNING if status >= 400 else logging.INFO)
            audit_log.log(lvl, "%s %s%s body=%s -> %d (%.1f ms)", method, path, query, body_preview or "{}", status, ms)
            return response
        return await call_next(request)

    # Store state dependencies on app.state
    app.state.shutdown_event = shutdown_event
    app.state.camera = camera
    app.state.camera_cfg = camera_cfg
    app.state.pose_worker = pose_worker
    app.state.solver = solver
    app.state.runtime = runtime
    app.state.started = time.time()

    # Frontend SPA mounting (clean History API paths, no #/ hash)
    _SPA_ROUTES = ("live", "cameras", "calibration", "engine", "rig", "vr", "debug", "about")
    if WEB_DIST.is_dir():
        app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

        def _serve_spa() -> HTMLResponse:
            # no-cache: index.html references a hashed bundle
            return HTMLResponse(
                (WEB_DIST / "index.html").read_text(encoding="utf-8"),
                headers={"Cache-Control": "no-cache"})

        @app.get("/", include_in_schema=False)
        async def index():
            return _serve_spa()

        for _route in _SPA_ROUTES:
            app.add_api_route(f"/{_route}", _serve_spa, methods=["GET"], include_in_schema=False)
    else:
        @app.get("/", include_in_schema=False)
        async def index():
            return JSONResponse({
                "error": "web/dist not built — run 'npm install && npm run build' in web/"
            }, status_code=503)

    # Register modular routers
    app.include_router(source_router)
    app.include_router(calib_router)
    app.include_router(cameras_router)
    app.include_router(anthro_router)
    app.include_router(tracking_router)
    app.include_router(models_router)
    app.include_router(outputs_router)
    app.include_router(stream_router)

    return app
