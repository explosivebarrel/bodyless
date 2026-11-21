"""Web UI backend: camera preview (MJPEG) + status API.

The frontend is a React/TS app built into web/dist (vite); this module serves
the built assets and the JSON/MJPEG API the frontend consumes. `npm run dev`
proxies /api to this server for frontend development (decision D8).
"""

import os
import re
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from mlbodytracking.capture.scrcpy import AdbError
import asyncio

WEB_DIST = Path(__file__).resolve().parents[3] / "web" / "dist"

def _no_solver():
    from fastapi.responses import JSONResponse
    return JSONResponse({"error": "solver not initialized (pose disabled?)"},
                        status_code=400)


_GRAV_RE = re.compile(r"(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)")
_WALL_RE = re.compile(r"wall=(\d{2}-\d{2} \d{2}:\d{2}:\d{2})")


def _parse_gravity_events(text: str) -> list:
    """[(wall_str, [gx, gy, gz]), ...] from `dumpsys sensorservice`, newest
    first. The accelerometer block is preferred: it stays ALIVE (scrcpy and
    the system keep connections), while the gravity block's events freeze
    for hours once its last client dies. Values are the same up-vector at
    rest (accelerometer = -gravity when still)."""
    blocks = []
    in_block = None
    for line in text.splitlines():
        low = line.lower()
        if "non-wakeup: last" in low:
            in_block = ("accelerometer" if "accelerometer" in low
                        else "gravity" if low.startswith("gravity")
                        else None)
            continue
        if in_block is None:
            continue
        g = _GRAV_RE.search(line)
        if not g:
            continue
        a, b, c = (float(g.group(1)), float(g.group(2)), float(g.group(3)))
        n = (a * a + b * b + c * c) ** 0.5
        if not 8.0 < n < 11.0:
            continue
        w = _WALL_RE.search(line)
        blocks.append((in_block, w.group(1) if w else None, [a, b, c]))
    # prefer the freshest accelerometer event over any gravity event
    accel = [b for b in blocks if b[0] == "accelerometer"]
    return [(w, v) for _, w, v in (accel or blocks)]


def _parse_gravity(text: str) -> list | None:
    ev = _parse_gravity_events(text)
    return ev[0][1] if ev else None


def create_app(camera, camera_cfg, pose_worker=None, solver=None,
               runtime=None) -> FastAPI:
    app = FastAPI(title="BodyLess", version="0.2.0")
    started = time.time()

    if WEB_DIST.is_dir():
        app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"),
                  name="assets")

        @app.get("/", include_in_schema=False)
        async def index():
            from fastapi.responses import HTMLResponse
            # no-cache: index.html references a hashed bundle — a cached
            # index keeps serving the previous JS after a rebuild (the
            # user's browser ran a stale bundle for a whole session)
            return HTMLResponse(
                (WEB_DIST / "index.html").read_text(encoding="utf-8"),
                headers={"Cache-Control": "no-cache"})
    else:
        @app.get("/", include_in_schema=False)
        async def index():
            return JSONResponse({"error": "web/dist not built — run "
                                          "'npm install && npm run build' in web/"},
                                status_code=503)

    def _persist_solver_calibration():
        """Solver calibration must survive restarts: copy scale/yaw/floor
        offset into the config the instance was loaded from and save."""
        cfg = (runtime or {}).get("config")
        if cfg is not None and solver is not None:
            cfg.solve.scale_m = solver.scale_m
            cfg.solve.yaw_offset_deg = solver.yaw_offset_deg
            cfg.solve.hip_y_offset_m = solver.hip_y_offset
            cfg.save()

    @app.post("/api/calib/scale")
    async def calib_scale():
        from mlbodytracking.solve.calib import calibrate_scale
        if solver is None:
            return _no_solver()
        res = calibrate_scale(solver)
        if "error" not in res:
            _persist_solver_calibration()
        return res

    @app.post("/api/calib/yaw")
    async def calib_yaw():
        from mlbodytracking.solve.calib import calibrate_yaw
        if solver is None:
            return _no_solver()
        res = calibrate_yaw(solver)
        if "error" not in res:
            _persist_solver_calibration()
        return res

    @app.post("/api/calib/reset")
    async def calib_reset():
        from mlbodytracking.solve.calib import reset_calibration
        if solver is None:
            return _no_solver()
        res = reset_calibration(solver)
        _persist_solver_calibration()
        return res

    @app.post("/api/steamvr/calibrate")
    async def steamvr_calibrate():
        svr = (runtime or {}).get("steamvr")
        if svr is None:
            return JSONResponse({"error": "SteamVR driver not initialized (disabled in config?)"},
                                status_code=400)
        solv = (runtime or {}).get("solver") or solver
        if solv is None or solv.last_metric is None:
            return JSONResponse({"error": "No person / metric skeleton detected to calibrate from"},
                                status_code=400)
        res = svr.calibrate(solv.last_metric, config=runtime["config"].steamvr)
        if "error" in res:
            return JSONResponse(res, status_code=503)
        if "success" in res and res["success"]:
            runtime["config"].save()
        return res

    @app.post("/api/slimevr/reconnect")
    async def slimevr_reconnect():
        """Force the feeder to re-handshake: SlimeVR Server started late or
        restarted and forgot us (its GUI shows no trackers)."""
        f = (runtime or {}).get("slimevr")
        if f is None:
            return JSONResponse(
                {"error": "SlimeVR feeder not initialized (disabled in config?)"},
                status_code=400)
        f.reconnect()
        await asyncio.to_thread(f.connect, 2.0)
        return {"connected": f.connected}

    @app.post("/api/steamvr/reconnect")
    async def steamvr_reconnect():
        """Force the legacy named-pipe driver to re-initialize trackers."""
        svr = (runtime or {}).get("steamvr")
        if svr is None:
            return JSONResponse(
                {"error": "SteamVR driver not initialized (disabled in config?)"},
                status_code=400)
        svr.reconnect()
        ok = await asyncio.to_thread(svr.ensure_connected)
        return {"connected": svr.connected, "available": ok}

    @app.post("/api/debug/pattern")
    async def debug_pattern():
        p = (runtime or {}).get("pattern")
        if p is None:
            return _no_solver()
        return {"pattern_s": p.start()}

    @app.get("/api/debug/telemetry")
    async def debug_telemetry():
        tel = (runtime or {}).get("telemetry")
        return {"records": tel.recent(240) if tel is not None else [],
                "recording": tel.recording if tel is not None else False}

    @app.post("/api/debug/record")
    async def debug_record(enable: bool = True):
        tel = (runtime or {}).get("telemetry")
        if tel is None:
            return {"error": "no telemetry"}
        if enable:
            tel.enable_jsonl("debug/telemetry.jsonl")
        else:
            tel.disable()
        return {"recording": tel.recording}

    @app.post("/api/anthro/measure")
    async def anthro_measure():
        if runtime.get("solver") is None:
            return _no_solver()
        runtime["anthro_collect"] = {"frames": [], "frames_needed": 45,
                                     "timeout_s": 6.0, "started": time.time(),
                                     "frames_n": 0}
        runtime["anthro_result"] = None
        return {"measuring": True, "frames_needed": 45,
                "hint": "stand in T-pose facing the camera, hold ~1.5 s"}

    @app.get("/api/anthro")
    async def anthro_get():
        ac = runtime["config"].anthro
        collect = runtime.get("anthro_collect")
        return {
            "user_height_m": ac.user_height_m,
            "segments_m": ac.segments_m,
            "source": ac.source,
            "measuring": collect is not None,
            "frames": (collect.get("frames_n", 0) if collect is not None else None),
            "result": runtime.get("anthro_result"),
        }

    @app.post("/api/anthro/manual")
    async def anthro_manual(request: Request):
        from mlbodytracking.solve.anthro import SEGMENT_NAMES
        body = await request.json()
        ac = runtime["config"].anthro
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
            return JSONResponse({"error": "no valid segments in body "
                                          f"(valid: {SEGMENT_NAMES})"},
                                status_code=400)
        if solver is not None and saved:
            solver.segments_m.update(saved)
            if saved.get("torso_len"):
                solver.torso_len_m = saved["torso_len"]
        runtime["config"].save()
        return {"saved": saved, "segments_m": ac.segments_m,
                "source": ac.source}

    @app.post("/api/anthro/reset")
    async def anthro_reset():
        from mlbodytracking.solve.anthro import priors, apply_to_solver
        if runtime.get("solver") is None or runtime.get("config") is None:
            return _no_solver()
        from mlbodytracking.config import AnthroConfig
        ac = runtime["config"].anthro
        ac.segments_m = priors(ac.user_height_m)
        ac.source = {k: "prior" for k in ac.segments_m}
        apply_to_solver(runtime["solver"], ac.segments_m)
        runtime["config"].save()
        return {"segments_m": ac.segments_m, "source": ac.source}

    @app.post("/api/config/camera-geometry")
    async def camera_geometry(request: Request):
        """Camera placement vs the person (the depth anchor): mode, camera
        height/pitch, hip height, assumed distance, dz gain. Applied live,
        persisted."""
        import math
        if runtime.get("solver") is None:
            return _no_solver()
        body = await request.json()
        cfg, s = runtime["config"].solve, runtime["solver"]
        clamps = {
            "camera_height_m": (0.2, 3.0),
            "camera_pitch_deg": (-90.0, 90.0),
            "camera_roll_deg": (-90.0, 90.0),
            "hip_depth_m": (0.5, 8.0),
            "dz_gain": (0.5, 4.0),
            "leg_dz_gain": (0.0, 2.0),
            "leg_dz_max_m": (0.05, 1.0),
            # kinematic strategy: NN-z weak-prior weight and the flip
            # threshold angle (both read live by solve_obs)
            "kin_z_prior": (0.0, 1.0),
            "kin_flip_deg": (5.0, 60.0),
        }
        applied = {}
        if "hip_height_m" in body:
            v = body["hip_height_m"]
            if v is None:
                cfg.hip_height_m = None      # clear override -> auto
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
        if body.get("depth_mode") in ("body_size", "ground", "fixed"):
            cfg.depth_mode = body["depth_mode"]
            s.depth_mode = body["depth_mode"]
            applied["depth_mode"] = cfg.depth_mode
        runtime["config"].save()
        return {"applied": applied, "saved": True}

    @app.post("/api/config/filter")
    async def config_filter(request: Request):
        """One Euro filter tuning: applied live (the filter set is
        re-created) and persisted."""
        body = await request.json()
        cfg = runtime["config"].filt
        applied = {}
        clamps = {"min_cutoff": (0.05, 5.0), "beta": (0.0, 2.5),
                  "rot_alpha": (0.05, 1.0), "predict_ms": (0.0, 100.0),
                  "foot_min_cutoff_scale": (0.1, 2.0),
                  "foot_beta_scale": (0.1, 2.0)}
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
        runtime["config"].save()
        from mlbodytracking.filter.one_euro import TrackerFilterSet
        filters_obj = (TrackerFilterSet(
            min_cutoff=cfg.min_cutoff, beta=cfg.beta,
            rot_base_alpha=cfg.rot_alpha,
            foot_min_cutoff_scale=cfg.foot_min_cutoff_scale,
            foot_beta_scale=cfg.foot_beta_scale) if cfg.enabled else None)
        runtime["filters"] = filters_obj
        if runtime.get("pipeline") is not None:
            runtime["pipeline"].filters = filters_obj
        return {"applied": applied, "saved": True}

    @app.post("/api/calib/fov")
    async def calib_fov(distance_m: float = 0.0):
        """FOV from the anchor point: user stands at a KNOWN distance,
        the torso pixel height pins the focal length (zoom-independent)."""
        import math
        if runtime.get("solver") is None:
            return _no_solver()
        if not 0.5 <= distance_m <= 10.0:
            return JSONResponse({"error": "distance_m 0.5..10 required"},
                                status_code=400)
        res = runtime["solver"].calibrate_fov(float(distance_m))
        if "error" in res:
            return JSONResponse(res, status_code=409)
        cfg = runtime["config"].solve
        cfg.fov_deg = runtime["solver"].fov_deg
        runtime["config"].save()
        # mesh detectors (multihmr/instanthmr) took fov at construction —
        # a live recalibration must reach them or the fix applies only
        # after a restart
        pw = pose_worker
        est = getattr(pw, "estimator", None) if pw is not None else None
        if est is not None and hasattr(est, "fov_deg"):
            est.fov_deg = cfg.fov_deg
        return res

    @app.post("/api/config/reload")
    async def reload_config():
        """Re-read config.json and apply solve/osc/filter sections live
        (camera and model settings still require a restart — stateless-ish
        contract documented in docs/06)."""
        if runtime is None or runtime.get("solver") is None:
            return _no_solver()
        from mlbodytracking.config import AppConfig
        from mlbodytracking.filter.one_euro import TrackerFilterSet
        cfg = AppConfig.load()
        # identity swap: every reader (frame_hook included) must see the new
        # object, otherwise endpoints keep mutating/saving the stale one and
        # silently revert manual config.json edits (audit issue 1.1)
        runtime["config"] = cfg
        if cfg.solve.strategy != getattr(runtime["solver"], "strategy",
                                         cfg.solve.strategy):
            from mlbodytracking.solve.strategies import build_solver
            runtime["solver"] = build_solver(cfg.solve, cfg.anthro,
                                             cfg.solve.strategy)
            if getattr(cfg, "rig", None) is not None and hasattr(runtime["solver"], "apply_rig_config"):
                runtime["solver"].apply_rig_config(cfg.rig)
            if runtime.get("pipeline") is not None:
                runtime["pipeline"].solver = runtime["solver"]
        else:
            runtime["solver"].apply_config(cfg.solve)
        applied = ["solve"]
        if runtime.get("sender") is not None:
            runtime["sender"].reconnect(cfg.osc.ip, cfg.osc.port)
            runtime["sender"].send_head = cfg.osc.send_head
            applied.append("osc")
        filters_obj = (TrackerFilterSet(
            min_cutoff=cfg.filt.min_cutoff, beta=cfg.filt.beta,
            rot_base_alpha=cfg.filt.rot_alpha,
            foot_min_cutoff_scale=cfg.filt.foot_min_cutoff_scale,
            foot_beta_scale=cfg.filt.foot_beta_scale) if cfg.filt.enabled else None)
        runtime["filters"] = filters_obj
        if runtime.get("pipeline") is not None:
            runtime["pipeline"].filters = filters_obj
        if cfg.filt.enabled:
            applied.append("filter")
        return {"reloaded": applied,
                "note": "camera/model changes need a server restart"}

    @app.get("/api/camera/resolution")
    async def camera_resolution_get():
        actual = camera.actual_size()
        scrcpy = camera.kind == "scrcpy"
        return {
            "requested": ({"width": runtime["config"].source.max_size,
                           "height": None} if scrcpy else
                          {"width": camera_cfg.width,
                           "height": camera_cfg.height}),
            "actual": actual,
            "aspect": (round(actual[0] / actual[1], 3) if actual else None),
            "note": ("scrcpy: width = max_size, caps the larger video side"
                     if scrcpy else
                     "POST width/height to request a new capture size"),
        }

    @app.post("/api/camera/resolution")
    async def camera_resolution_set(width: int = 0, height: int = 0):
        cfg_app = runtime.get("config") if runtime else None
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

    @app.post("/api/config/mirror")
    async def config_mirror(enable: bool = True):
        """Horizontal flip of the video input — applies live and persists."""
        camera.mirror_input = enable
        camera_cfg.mirror_input = enable
        cfg_app = runtime.get("config") if runtime else None
        if cfg_app is not None:
            cfg_app.camera.mirror_input = enable
            cfg_app.save()
        return {"mirror_input": enable, "saved": True}

    @app.post("/api/config/mirror_trackers")
    async def config_mirror_trackers(enable: bool = True):
        """Mirror the tracker OUTPUT (x -> -x, quats conjugated): for setups
        where the avatar moves opposite to the user in VRChat. Live + saved."""
        cfg_app = runtime.get("config") if runtime else None
        if cfg_app is None:
            return JSONResponse({"error": "no runtime config"},
                                status_code=503)
        cfg_app.solve.mirror_trackers = enable
        cfg_app.save()
        return {"mirror_trackers": enable, "saved": True}

    @app.post("/api/config/anchor_relative")
    async def config_anchor_relative(enable: bool = True):
        """Emit tracker positions relative to the floor anchor point. Live + saved."""
        cfg_app = runtime.get("config") if runtime else None
        if cfg_app is None:
            return JSONResponse({"error": "no runtime config"},
                                status_code=503)
        cfg_app.solve.anchor_relative = enable
        cfg_app.save()
        sv = (runtime or {}).get("solver") or solver
        if sv is not None:
            sv.anchor_relative = enable
        return {"anchor_relative": enable, "saved": True}

    @app.post("/api/config/outputs")
    async def config_outputs(osc: bool | None = None,
                             slimevr: bool | None = None):
        """Live enable/disable of the tracker output channels. OSC goes
        straight to VRChat (positions + rotations, lowest latency);
        SlimeVR feeds the server, which FKs its own skeleton and relays
        SteamVR trackers (rotation-only legs)."""
        cfg_app = runtime.get("config") if runtime else None
        pipe = runtime.get("pipeline")
        if cfg_app is None or pipe is None:
            return JSONResponse({"error": "pipeline not ready"},
                                status_code=503)
        changed = {}
        if osc is not None and osc != cfg_app.osc.enabled:
            cfg_app.osc.enabled = osc
            changed["osc"] = osc
        if slimevr is not None and slimevr != cfg_app.slimevr.enabled:
            cfg_app.slimevr.enabled = slimevr
            changed["slimevr"] = slimevr
        if not changed:
            return {"osc": cfg_app.osc.enabled,
                    "slimevr": cfg_app.slimevr.enabled, "saved": False}
        if "osc" in changed:
            if osc:
                from mlbodytracking.output.osc import OSCTrackerSender
                sender = OSCTrackerSender(cfg_app.osc.ip, cfg_app.osc.port,
                                          send_head=cfg_app.osc.send_head)
                runtime["sender"] = sender
                pipe.sender = sender
            else:
                pipe.sender = None
                runtime["sender"] = None
        if "slimevr" in changed:
            if slimevr:
                from mlbodytracking.output.slimevr import SlimeVRFeeder
                feeder = SlimeVRFeeder(host=cfg_app.slimevr.host,
                                       port=cfg_app.slimevr.port,
                                       mac=cfg_app.slimevr.mac)
                runtime["slimevr"] = feeder
                pipe.slimevr = feeder
            else:
                old = runtime.get("slimevr")
                if old is not None and hasattr(old, "close"):
                    old.close()
                pipe.slimevr = None
                runtime["slimevr"] = None
        cfg_app.save()
        return {"osc": cfg_app.osc.enabled,
                "slimevr": cfg_app.slimevr.enabled, "saved": True}

    @app.get("/api/config/rig")
    async def config_rig_get():
        cfg_app = runtime.get("config") if runtime else None
        if cfg_app is None or getattr(cfg_app, "rig", None) is None:
            return JSONResponse({"error": "no rig config"}, status_code=503)
        return cfg_app.rig.to_dict()

    @app.post("/api/config/rig/preset")
    async def config_rig_preset(request: Request):
        body = await request.json()
        preset = (body or {}).get("preset", "vrchat")
        cfg_app = runtime.get("config") if runtime else None
        if cfg_app is None:
            return JSONResponse({"error": "no runtime config"}, status_code=503)
        if preset not in ("vrchat", "slimevr", "joints", "custom"):
            return JSONResponse({"error": f"unknown preset {preset!r}"}, status_code=400)
        cfg_app.rig.apply_preset(preset)
        solver = runtime.get("solver")
        if solver is not None and hasattr(solver, "apply_rig_config"):
            solver.apply_rig_config(cfg_app.rig)
        elif solver is not None and hasattr(solver, "rig_config"):
            solver.rig_config = cfg_app.rig
        cfg_app.save()
        return cfg_app.rig.to_dict()

    @app.post("/api/config/rig/slot")
    async def config_rig_slot(request: Request):
        from mlbodytracking.solve.rig import MountSlot
        body = await request.json()
        slot_name = (body or {}).get("slot")
        if not slot_name:
            return JSONResponse({"error": "slot name required"}, status_code=400)
        cfg_app = runtime.get("config") if runtime else None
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
        cfg_app.rig.slots[slot_name] = MountSlot(
            bone=bone, t=t, radius_cm=radius_cm, azimuth_deg=azimuth_deg,
            twist_deg=twist_deg, pitch_deg=pitch_deg, yaw_deg=yaw_deg
        )
        cfg_app.rig.preset = "custom"
        solver = runtime.get("solver")
        if solver is not None and hasattr(solver, "apply_rig_config"):
            solver.apply_rig_config(cfg_app.rig)
        elif solver is not None and hasattr(solver, "rig_config"):
            solver.rig_config = cfg_app.rig
        cfg_app.save()
        return cfg_app.rig.to_dict()

    _OVERLAY_COLOR_KEYS = ("cam_skel_color", "cam_anchor_color",
                           "cam_floor_color", "iso_skel_color",
                           "iso_anchor_color", "iso_floor_color",
                           "iso_camera_color")
    _OVERLAY_INT_KEYS = {"cam_skel_width": (1, 8),
                         "cam_floor_width": (1, 6),
                         "cam_floor_dash_on": (0, 12),
                         "cam_floor_dash_off": (0, 12),
                         "iso_skel_width": (1, 8),
                         "iso_floor_width": (1, 6),
                         "iso_floor_dash_on": (0, 12),
                         "iso_floor_dash_off": (0, 12)}
    _OVERLAY_FLOAT_KEYS = {"cam_anchor_size_cm": (5.0, 40.0),
                           "iso_anchor_size_cm": (5.0, 40.0)}
    _OVERLAY_ENUM_KEYS = {"cam_anchor_style": ("circle", "axes"),
                          "iso_anchor_style": ("circle", "axes")}

    @app.post("/api/config/overlay")
    async def config_overlay(body: dict = None):
        """Overlay style, separate per view (colors / widths / dash / anchor
        style): used by the preview drawing and the iso view; persisted in
        config.overlay."""
        cfg_app = runtime.get("config") if runtime else None
        if cfg_app is None or body is None:
            return JSONResponse({"error": "no runtime config / body"},
                                status_code=400)
        ov = cfg_app.overlay
        applied = {}
        for k in _OVERLAY_COLOR_KEYS:
            v = body.get(k)
            if isinstance(v, str) and re.fullmatch(r"#?[0-9a-fA-F]{6}", v):
                setattr(ov, k, ("#" + v.lstrip("#")) if not v.startswith("#")
                        else v)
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
        cfg_app.save()
        # the pose detector draws the skeleton per frame — live update
        est = getattr(pose_worker, "estimator", None) if pose_worker else None
        if est is not None and hasattr(est, "apply_overlay"):
            est.apply_overlay(vars(ov))
        return {"applied": applied, "saved": True,
                "overlay": vars(cfg_app.overlay)}

    # -- frame source (webcam | phone over scrcpy) ---------------------------

    _SOURCE_KEYS = {"type", "transport", "wifi_addr", "device_serial", "mode",
                    "camera_facing", "camera_id", "camera_zoom", "max_size",
                    "max_fps", "orientation", "server_version", "scrcpy_dir"}

    def _adb_for(cfg):
        from mlbodytracking.capture.scrcpy import AdbTool
        return AdbTool(os.path.join(cfg.source.scrcpy_dir, "adb.exe"))

    @app.get("/api/source")
    async def source_get():
        cfg = runtime["config"]
        return {"current": camera.kind, "info": camera.info(),
                "config": asdict(cfg.source)}

    @app.post("/api/source/switch")
    async def source_switch(request: Request):
        """Swap the frame source live; persists to the source config section."""
        from mlbodytracking.capture.source import build_source
        cfg = runtime["config"]
        body = await request.json()
        for k, v in (body or {}).items():
            if k in _SOURCE_KEYS:
                setattr(cfg.source, k, v)
        cfg.save()
        camera.switch(build_source(cfg))
        return {"current": camera.kind, "info": camera.info(),
                "config": asdict(cfg.source)}

    @app.get("/api/source/adb")
    async def source_adb():
        """adb status for the source picker: devices + toolchain presence."""
        cfg = runtime["config"]
        adb = _adb_for(cfg)
        jar = os.path.join(cfg.source.scrcpy_dir, "scrcpy-server")
        try:
            devs = await asyncio.to_thread(adb.devices)
        except Exception as e:
            return {"adb_path": adb.adb_path, "error": str(e)[:200],
                    "devices": [], "server_jar": os.path.exists(jar)}
        return {"adb_path": adb.adb_path,
                "devices": [{"serial": s, "state": st} for s, st in devs],
                "server_jar": os.path.exists(jar)}

    @app.post("/api/source/adb/connect")
    async def source_adb_connect(request: Request):
        """Wireless adb pairing button: `adb connect <ip:port>`."""
        body = await request.json()
        addr = (body or {}).get("addr", "").strip()
        if not addr:
            return JSONResponse({"error": "addr required"}, status_code=400)
        adb = _adb_for(runtime["config"])
        try:
            out = await asyncio.to_thread(adb.connect, addr)
        except Exception as e:
            return JSONResponse({"error": str(e)[:200]}, status_code=502)
        return {"connected": addr, "output": out}

    @app.get("/api/source/phone-tilt")
    async def source_phone_tilt():
        """Phone camera pitch from the gravity sensor (best-effort). The
        rear camera is the -Z screen axis, so pitch = asin(-gz/|g|) holds
        for any portrait/landscape rotation about the screen normal."""
        cfg = runtime["config"]
        adb = _adb_for(cfg)
        serial = cfg.source.device_serial
        if not serial:
            try:
                devs = await asyncio.to_thread(adb.devices)
                devs = [s for s, st in devs if st == "device"]
            except Exception as e:
                return JSONResponse({"error": str(e)[:200]}, status_code=502)
            if not devs:
                return JSONResponse({"error": "no adb device attached"},
                                    status_code=409)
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
        # sensors sleep with the screen: the last event can be hours old and
        # would silently describe a phone pose that no longer exists
        from datetime import datetime
        wall, g = events[0]
        age = None
        try:
            dev_now = int((await asyncio.to_thread(
                adb._run, "shell", "date +%s", timeout=10.0)).strip())
            ev_epoch = datetime.strptime(
                f"{datetime.now().year}-{wall}", "%Y-%m-%d %H:%M:%S")                 .timestamp()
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
        import math
        n = (g[0] ** 2 + g[1] ** 2 + g[2] ** 2) ** 0.5
        # TYPE_GRAVITY points UP (accelerometer convention); the rear camera
        # is the -Z screen axis, so camera pitch (down positive) =
        # asin(gz/|g|). Invariant to landscape/portrait rotation about Z.
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, g[2] / n))))
        # roll: angle between the IMAGE up direction (depends on the scrcpy
        # orientation setting) and the in-plane gravity projection. Gravity
        # constrains exactly two axes — pitch + roll; yaw is unobservable
        # without a magnetometer (and VRChat calibration absorbs it anyway).
        # A nearly-flat phone (tilt < ~9°) gives no usable in-plane signal —
        # the roll estimate would be pure gimbal noise, so return None.
        # In-plane image UP vector mapped to the phone coordinate system:
        # orientation 90 = portrait (phone stands upright, +Y is UP)
        # orientation 0 = landscape (phone rotated sideways, +X is UP)
        # orientation 270 = portrait inverted (-Y is UP)
        # orientation 180 = landscape inverted (-X is UP)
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

    @app.get("/api/source/cameras")
    async def source_cameras():
        """Phone camera inventory for the source picker (scrcpy list)."""
        from mlbodytracking.capture.scrcpy import list_cameras
        cfg = runtime["config"]
        adb = _adb_for(cfg)
        serial = cfg.source.device_serial
        if not serial:
            try:
                devs = await asyncio.to_thread(adb.devices)
                devs = [s for s, st in devs if st == "device"]
            except Exception as e:
                return JSONResponse({"error": str(e)[:200]}, status_code=502)
            if not devs:
                return JSONResponse({"error": "no adb device attached"},
                                    status_code=409)
            if len(devs) > 1:
                return JSONResponse({"error": "multiple adb devices — "
                                     "set source.device_serial"},
                                    status_code=409)
            serial = devs[0]
        exe = os.path.join(cfg.source.scrcpy_dir, "scrcpy.exe")
        try:
            res = await asyncio.to_thread(list_cameras, exe, serial)
        except Exception as e:
            return JSONResponse({"error": str(e)[:200]}, status_code=502)
        res["serial"] = serial
        return res

    @app.post("/api/source/adb/disconnect")
    async def source_adb_disconnect(request: Request):
        body = await request.json()
        addr = (body or {}).get("addr", "").strip()
        if not addr:
            return JSONResponse({"error": "addr required"}, status_code=400)
        adb = _adb_for(runtime["config"])
        try:
            out = await asyncio.to_thread(adb.disconnect, addr)
        except Exception as e:
            return JSONResponse({"error": str(e)[:200]}, status_code=502)
        return {"disconnected": addr, "output": out}

    @app.post("/api/config/anthro")
    async def config_anthro(height: float | None = None):
        """Your real height: feeds the shoulder-width depth prior and the
        standing scale calibration. Applied live, persisted."""
        import math
        # no default value on purpose: a bare POST used to silently reset the
        # height to 1.75 and persist it, wiping the calibrated profile
        if height is None or math.isnan(height) or height <= 0:
            return JSONResponse({"error": "invalid height"}, status_code=400)
        h = float(np.clip(height, 1.2, 2.2))
        if runtime is not None and runtime.get("config") is not None:
            runtime["config"].solve.user_height_m = h
            runtime["config"].anthro.user_height_m = h
            runtime["config"].save()
        if solver is not None:
            solver.user_height_m = h
        return {"user_height_m": h, "saved": True}

    _model_meta_cache: dict = {}

    @app.get("/api/config/capabilities")
    async def config_capabilities():
        """The UI capability contract: detectors with their engine
        vocabularies/defaults/variants, strategies, model options. The
        frontend renders its selects and branches from this instead of
        hardcoding lists that drift from backend validation."""
        from mlbodytracking.capabilities import capabilities
        return capabilities()

    def _scan_models() -> list[dict]:
        """Inventory of models/*.onnx for the ModelPanel selector: file,
        size, quantization variants (fp32 base + optional *.fp16.onnx), and
        whether the graph has a baked-in decoder (keypoints+scores outputs
        instead of simcc). Results cached by (path, size, mtime)."""
        import glob as _glob
        import onnx
        out = []
        for path in sorted(_glob.glob("models/*.onnx")):
            base = os.path.basename(path)
            if "yolox" in base.lower() or base.endswith(".fp16.onnx"):
                continue  # detector, or a quantization variant (shown via
                # the base file's `precisions` list, not a separate model)
            try:
                st = os.stat(path)
                key = (path, st.st_size, st.st_mtime)
                meta = _model_meta_cache.get(key)
                if meta is None:
                    m = onnx.load(path)
                    onames = sorted(o.name for o in m.graph.output)
                    meta = {"baked": "keypoints" in onames
                            and "scores" in onames}
                    _model_meta_cache[key] = meta
                stem = base[:-len(".onnx")]
                fp16 = os.path.join("models", stem + ".fp16.onnx")
                precisions = ["fp32"] + (["fp16"] if os.path.exists(fp16)
                                         else [])
                out.append({"file": path.replace("\\", "/"),
                            "name": stem,
                            "size_mb": round(st.st_size / 1e6),
                            "baked": meta["baked"],
                            "precisions": precisions})
            except Exception as e:
                log.warning("model scan skipped %s: %s", path, e)
        return out

    @app.post("/api/config/detector")
    async def config_detector(request: Request):
        """Switch the frame detector live (rtmw3d | multihmr). multihmr
        outputs metric SMPL-X joints — auto-selects the mesh solver
        strategy (and rtmw3d re-selects keypoint_dz when the current
        strategy is incompatible)."""
        from mlbodytracking.pose.multihmr import MHMR_VARIANTS, MultiHMRDetector
        from mlbodytracking.solve.strategies import build_solver
        body = await request.json()
        detector = (body or {}).get("detector")
        engine = (body or {}).get("engine",
                                  runtime["config"].pose.detector_engine)
        variant = (body or {}).get("variant",
                                   runtime["config"].pose.mhmr_variant)
        if detector not in ("rtmw3d", "multihmr", "instanthmr"):
            return JSONResponse(
                {"error": "detector must be rtmw3d|multihmr|instanthmr"},
                status_code=400)
        from mlbodytracking.capabilities import DETECTOR_ENGINES
        engine_vocab = DETECTOR_ENGINES[detector]
        if engine not in engine_vocab:
            # normalize instead of rejecting: a UI switch to another detector
            # carries the PREVIOUS detector's engine (e.g. pytorch -> cuda),
            # which must not block the switch
            engine = engine_vocab[0]
        if variant not in MHMR_VARIANTS:
            return JSONResponse(
                {"error": f"variant must be one of {sorted(MHMR_VARIANTS)}"},
                status_code=400)
        cfg = runtime["config"]
        cfg.pose.detector = detector
        cfg.pose.detector_engine = engine
        cfg.pose.mhmr_variant = variant
        if pose_worker is None:
            cfg.save()
            return {"saved": True, "detector": detector,
                    "engine": engine, "variant": variant, "applied": False,
                    "note": "pose disabled — applies on restart"}
        try:
            if detector == "multihmr":
                est = await asyncio.to_thread(MultiHMRDetector, engine=engine,
                                              variant=variant,
                                              fov_deg=runtime["config"].solve.fov_deg)
            elif detector == "instanthmr":
                from mlbodytracking.pose.instanthmr import InstantHMRDetector

                def build_ihmr():
                    return InstantHMRDetector(
                        device=engine if engine in ("cuda", "tensorrt")
                        else "cuda",
                        fov_deg=runtime["config"].solve.fov_deg,
                        fit=cfg.pose.ihmr_fit)
                est = await asyncio.to_thread(build_ihmr)
            else:
                from mlbodytracking.pose.rtmw3d import RTMW3D, resolve_precision
                pose_path, used = resolve_precision(
                    cfg.pose.model_path, cfg.pose.model_precision)
                def build_det():
                    return RTMW3D(
                        model_path=pose_path,
                        det_model_path=cfg.pose.det_model_path or None,
                        det_frequency=cfg.pose.det_frequency,
                        device=cfg.pose.device, kpt_thr=cfg.pose.kpt_thr,
                        motion_gate_enabled=cfg.pose.motion_gate_enabled,
                        motion_gate_frac=cfg.pose.motion_gate_frac,
                        motion_gate_force=cfg.pose.motion_gate_force,
                        precision=used, engine=cfg.pose.engine,
                        trt_model_path=cfg.pose.model_path,
                        baked_decoder=cfg.pose.baked_decoder)
                est = await asyncio.to_thread(build_det)
        except Exception as e:
            return JSONResponse({"error": str(e)[:300]}, status_code=502)
        pose_worker.estimator = est
        # keep solver strategy compatible with the detector's output: mesh
        # detectors feed world_pts (need the mesh solver), rtmw3d feeds
        # keypoints (a mesh solver would return [] — re-select keypoint_dz)
        from mlbodytracking.capabilities import MESH_DETECTORS
        need = "mesh" if detector in MESH_DETECTORS else None
        cur = getattr(runtime["solver"], "strategy", "keypoint_dz")
        target = need if need is not None             else ("keypoint_dz" if cur == "mesh" else None)
        if target and cur != target:
            solver_new = await asyncio.to_thread(
                build_solver, cfg.solve, cfg.anthro, target)
            if getattr(cfg, "rig", None) is not None and hasattr(solver_new, "apply_rig_config"):
                solver_new.apply_rig_config(cfg.rig)
            cfg.solve.strategy = target
            runtime["solver"] = solver_new
            if runtime.get("pipeline") is not None:
                runtime["pipeline"].solver = solver_new
        cfg.save()
        return {"saved": True, "detector": detector, "engine": engine,
                "variant": variant, "applied": True,
                "solver_strategy": cfg.solve.strategy}

    @app.post("/api/config/strategy")
    async def config_strategy(request: Request):
        """Switch the solver strategy live (keypoint_dz | kinematic):
        rebuilds the solver from config and swaps it into the pipeline."""
        from mlbodytracking.solve.strategies import build_solver, known_strategies
        body = await request.json()
        strategy = (body or {}).get("strategy")
        if strategy not in known_strategies():
            return JSONResponse(
                {"error": f"unknown strategy {strategy!r} "
                          f"(known: {known_strategies()})"}, status_code=400)
        cfg = runtime["config"]
        cfg.solve.strategy = strategy
        if runtime.get("pipeline") is None:
            cfg.save()
            return {"saved": True, "strategy": strategy, "applied": False,
                    "note": "pose disabled — applies on restart"}
        try:
            solver_new = await asyncio.to_thread(
                build_solver, cfg.solve, cfg.anthro, strategy)
            if getattr(cfg, "rig", None) is not None and hasattr(solver_new, "apply_rig_config"):
                solver_new.apply_rig_config(cfg.rig)
        except Exception as e:
            return JSONResponse({"error": str(e)[:300]}, status_code=502)
        old = runtime["solver"]
        runtime["solver"] = solver_new
        runtime["pipeline"].solver = solver_new
        cfg.save()
        return {"saved": True, "strategy": strategy, "applied": True,
                "replaced": type(old).__name__,
                "solver": type(solver_new).__name__}

    @app.get("/api/config/models")
    async def config_models():
        return {"models": _scan_models(),
                "current": runtime["config"].pose.model_path}

    @app.post("/api/config/model")
    async def config_model(request: Request):
        """Switch model precision/variant live: rebuilds the RTMW3D session
        in place (pose thread + hook wiring untouched) and persists."""
        body = await request.json()
        cfg = runtime["config"]
        if (body or {}).get("model_path"):
            cfg.pose.model_path = str(body["model_path"])
            # baked-decoder flag follows the model file (scan metadata)
            for m in _scan_models():
                if m["file"] == cfg.pose.model_path.replace("\\", "/"):
                    cfg.pose.baked_decoder = m["baked"]
                    break
        precision = (body or {}).get("precision")
        if precision is not None:
            if precision not in ("fp32", "fp16"):
                return JSONResponse(
                    {"error": (f"precision {precision!r} is not supported by "
                               "ORT CUDA on this setup (fp32 | fp16; "
                               "fp8/fp4 need a TensorRT stack)")},
                    status_code=400)
            cfg.pose.model_precision = precision
        engine = (body or {}).get("engine")
        if engine is not None:
            if engine not in ("cuda", "tensorrt"):
                return JSONResponse(
                    {"error": f"unknown engine {engine!r} (cuda | tensorrt)"},
                    status_code=400)
            cfg.pose.engine = engine
        from mlbodytracking.pose.rtmw3d import RTMW3D, resolve_precision
        pose_path, used = resolve_precision(cfg.pose.model_path,
                                            cfg.pose.model_precision)
        det_path = cfg.pose.det_model_path or None
        # TRT builds its fp16 engine from the fp32 graph — casting fp16 -> fp16
        # would just add redundant Cast layers
        trt_path = cfg.pose.model_path \
            if os.path.exists(cfg.pose.model_path) else pose_path
        if pose_worker is None:
            cfg.save()
            return {"saved": True, "precision": used, "engine": cfg.pose.engine,
                    "pose_file": os.path.basename(pose_path), "applied": False,
                    "note": "pose disabled — applies on restart"}
        if cfg.pose.detector != "rtmw3d":
            # the pose-model file/precision/engine belong to the rtmw3d
            # detector — silently rebuilding it here would yank the active
            # mesh detector back to keypoints
            cfg.save()
            return {"saved": True, "precision": used,
                    "engine": cfg.pose.engine, "applied": False,
                    "note": (f"detector is {cfg.pose.detector} — the pose "
                             "model applies when you switch back to "
                             "rtmw3d")}

        def build():
            return RTMW3D(
                model_path=pose_path, det_model_path=det_path,
                det_frequency=cfg.pose.det_frequency, device=cfg.pose.device,
                kpt_thr=cfg.pose.kpt_thr,
                motion_gate_enabled=cfg.pose.motion_gate_enabled,
                motion_gate_frac=cfg.pose.motion_gate_frac,
                motion_gate_force=cfg.pose.motion_gate_force,
                precision=used, engine=cfg.pose.engine,
                trt_model_path=trt_path,
                baked_decoder=bool((body or {}).get("baked_decoder",
                                                    cfg.pose.baked_decoder)))

        try:
            est = await asyncio.to_thread(build)
        except Exception as e:
            return JSONResponse({"error": str(e)[:300]}, status_code=502)
        pose_worker.estimator = est
        cfg.save()
        return {"saved": True, "precision": used, "engine": est.engine,
                "pose_file": os.path.basename(pose_path),
                "det_file": os.path.basename(det_path or ""),
                "applied": True, "providers": est.providers}

    def _status_payload() -> dict:
        """Single status shape for REST and WebSocket — the frontend types both
        as one `Status`, so they must never diverge again. Everything the UI
        renders rides here; the only REST polls left are action responses."""
        size, ts = camera.meta()
        fw, fh = size if size else (None, None)
        tel = (runtime or {}).get("telemetry")
        cfg = (runtime or {}).get("config")
        ac = cfg.anthro if cfg is not None else None
        collect = (runtime or {}).get("anthro_collect")
        opencv = camera.kind == "opencv"
        return {
            "version": "0.2.0",
            "uptime_s": round(time.time() - started, 1),
            "camera": {
                "kind": camera.kind,
                "index": camera.index,
                "opened": camera.opened,
                "fps": round(camera.fps, 1),
                "width": fw if fw else (camera_cfg.width if opencv else None),
                "height": fh if fh else (camera_cfg.height if opencv else None),
                "requested": ({"width": camera_cfg.width,
                               "height": camera_cfg.height} if opencv else
                              {"width": runtime["config"].source.max_size,
                               "height": None}),
                "last_frame_age_s": round(time.time() - ts, 2) if ts else None,
                "mirror": camera.mirror_input,
            },
            "source": camera.info(),
            "pose": {
                "enabled": pose_worker is not None,
                **(pose_worker.stats() if pose_worker is not None else {}),
                "providers": (getattr(pose_worker.estimator, "providers", None)
                              if pose_worker is not None else None),
            },
            "model": ({
                "precision": est.precision,
                "engine": est.engine,
                "pose_file": os.path.basename(est.model_path),
                "det_file": os.path.basename(est.det_model_path or ""),
                "input_size": est.tracker.pose_model.model_input_size,
                "gate": est.gate_stats(),
                "requested_precision": cfg.pose.model_precision,
            } if (pose_worker is not None and cfg is not None
                  and (est := getattr(pose_worker, "estimator", None))
                  and getattr(est, "tracker", None) is not None) else {
                # non-RTMW3D detectors (multihmr/instanthmr): generic block
                "precision": cfg.pose.model_precision,
                "engine": cfg.pose.detector_engine,
                "pose_file": getattr(est, "ckpt_path",
                                     None) and os.path.basename(est.ckpt_path)
                or getattr(est, "model", cfg.pose.detector),
                "gate": est.gate_stats() if hasattr(est, "gate_stats") else None,
                "requested_precision": cfg.pose.model_precision,
            } if (pose_worker is not None and cfg is not None
                  and (est := getattr(pose_worker, "estimator", None))) else None),
            "solve": ((lambda sv: {
                       "scale_m": round(sv.scale_m, 3),
                       "yaw_offset_deg": round(sv.yaw_offset_deg, 1),
                       "user_height_m": sv.user_height_m,
                       "depth_mode": sv.depth_mode,
                       "fov_deg": sv.fov_deg,
                       "camera_height_m": sv.camera_height_m,
                       "camera_pitch_deg": sv.camera_pitch_deg,
                       "camera_roll_deg": sv.camera_roll_deg,
                       "hip_height_auto": sv.hip_height_m is None,
                       "hip_height_m": (round(sv.hip_height_eff, 3)
                                        if getattr(sv, "hip_height_eff", None)
                                        is not None else None),
                       "hip_depth_m": sv.hip_depth_m,
                       "dz_gain": getattr(sv, "dz_gain", 1.0),
                       "leg_dz_gain": getattr(sv, "leg_dz_gain", 1.0),
                       "leg_dz_max_m": getattr(sv, "leg_dz_max_m", 0.4),
                       "strategy": getattr(sv, "strategy", "keypoint_dz"),
                       "kin_z_prior": getattr(sv, "kin_z_prior", None),
                       "kin_flip_deg": getattr(sv, "kin_flip_deg", None),
                       "detector": cfg.pose.detector,
                       "detector_engine": cfg.pose.detector_engine,
                       "mhmr_variant": cfg.pose.mhmr_variant,
                       "mirror_trackers": cfg.solve.mirror_trackers,
                       "anchor_relative": getattr(sv, "anchor_relative", False),
                       "yaw_rotates_output": getattr(sv, "yaw_rotates_position", True)}
                      )((runtime or {}).get("solver") or solver)
                      if ((runtime or {}).get("solver") or solver) is not None
                      else None),
            "filter": ({
                "enabled": cfg.filt.enabled,
                "min_cutoff": cfg.filt.min_cutoff,
                "beta": cfg.filt.beta,
                "rot_alpha": cfg.filt.rot_alpha,
                "predict_ms": cfg.filt.predict_ms,
            } if cfg is not None else None),
            "outputs": {
                "osc": cfg.osc.enabled if cfg is not None else False,
                "slimevr": cfg.slimevr.enabled if cfg is not None else False,
            },
            "debug": {
                "pattern_active": ((runtime or {}).get("pattern") is not None
                                   and runtime["pattern"].active()),
                "recording": tel.recording if tel is not None else False,
            },
            "telemetry": ({"records": tel.recent(240),
                           "recording": tel.recording}
                          if tel is not None else
                          {"records": [], "recording": False}),
            "timing": (tel.percentiles() if tel is not None else None),
            "anthro": ({
                "user_height_m": ac.user_height_m,
                "segments_m": ac.segments_m,
                "source": ac.source,
                "measuring": collect is not None,
                "frames": (collect.get("frames_n", 0)
                           if collect is not None else None),
                "result": (runtime or {}).get("anthro_result"),
            } if ac is not None else None),
            "steamvr": ({
                "enabled": True,
                "connected": runtime["steamvr"].connected,
                "calibrated": runtime["steamvr"].calibrated,
                "scale": runtime["steamvr"].scale,
                "yaw_deg": runtime["steamvr"].yaw_deg,
            } if (runtime or {}).get("steamvr") is not None else {
                "enabled": False,
                "connected": False,
                "calibrated": False,
            }),
            "slimevr": ({
                "enabled": True,
                "connected": runtime["slimevr"].connected,
            } if (runtime or {}).get("slimevr") is not None else {
                "enabled": False,
                "connected": False,
            }),
            "overlay": (vars(cfg.overlay) if cfg is not None else None),
            "skeleton": ((lambda sv: getattr(sv, "last_skeleton", None).to_dict()
                          if sv is not None and getattr(sv, "last_skeleton", None) is not None
                          else None)((runtime or {}).get("solver") or solver)),
            "rig": (cfg.rig.to_dict() if (cfg is not None and getattr(cfg, "rig", None) is not None) else None),
        }

    @app.get("/api/status")
    async def status():
        return _status_payload()

    @app.get("/video.mjpeg")
    async def video_mjpeg(request: Request):
        """MJPEG preview. Query params (CameraPreview picks them per viewer):
        scale — 1 / 0.5 / 0.25 downscale of the annotated frame;
        fps — max encode rate (0 = every new frame). Frames are deduplicated:
        a stalled camera produces no re-encoded copies anymore. The client
        count gates skeleton drawing in the pose worker (draw-on-demand)."""
        scale = float(request.query_params.get("scale", "1"))
        fps = float(request.query_params.get("fps", "0"))
        min_interval = 1.0 / fps if fps > 0 else 0.0

        def gen():
            last_ts = None
            last_sent = 0.0
            runtime["preview_clients"] = runtime.get("preview_clients", 0) + 1
            try:
                while True:
                    ts = camera.meta()[1]
                    # stale or rate-limited: nothing to encode
                    fresh = ts is not None and ts != last_ts
                    if not fresh or (time.monotonic() - last_sent) < min_interval:
                        time.sleep(0.02)
                        continue
                    if pose_worker is not None:
                        frame = pose_worker.annotated()
                    else:
                        frame, _ = camera.latest()
                    if frame is None:
                        time.sleep(0.02)
                        continue
                    last_ts = ts
                    last_sent = time.monotonic()
                    if scale != 1.0:
                        h, w = frame.shape[:2]
                        frame = cv2.resize(frame, (max(1, int(w * scale)),
                                                   max(1, int(h * scale))))
                    ok, buf = cv2.imencode(".jpg", frame,
                                           [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if ok:
                        yield (b"--frame\r\n"
                               b"Content-Type: image/jpeg\r\n\r\n"
                               + buf.tobytes() + b"\r\n")
                    time.sleep(0.02)
            finally:
                runtime["preview_clients"] = runtime.get("preview_clients", 0) - 1
        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.websocket("/ws/status")
    async def websocket_status(websocket: WebSocket):
        await websocket.accept()
        last_seq = 0  # per connection: 0 -> the full ring, then increments
        try:
            while True:
                await asyncio.sleep(0.05)  # 20Hz update
                payload = _status_payload()
                tel = (runtime or {}).get("telemetry")
                if tel is not None:
                    payload["telemetry"] = {
                        "records": tel.since(last_seq),
                        "recording": tel.recording,
                    }
                    last_seq = tel.last_seq
                await websocket.send_json(payload)
        except WebSocketDisconnect:
            pass


    return app
