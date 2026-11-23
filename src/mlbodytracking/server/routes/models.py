"""Model, detector, and solver strategy configuration and hot-swap routes."""

import asyncio
import glob
import logging
import os
import sys
from typing import Any
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from mlbodytracking.server.state import (
    get_config,
    get_solver,
    no_solver_response,
    swap_filters,
    swap_solver,
)

log = logging.getLogger(__name__)

router = APIRouter()

_model_meta_cache: dict = {}


def _scan_models() -> list[dict]:
    """Inventory of models/*.onnx for the ModelPanel selector: file,
    size, quantization variants (fp32 base + optional *.fp16.onnx), and
    whether the graph has a baked-in decoder (keypoints+scores outputs
    instead of simcc). Results cached by (path, size, mtime)."""
    import onnx
    out = []
    for path in sorted(glob.glob("models/*.onnx")):
        base = os.path.basename(path)
        if "yolox" in base.lower() or base.endswith(".fp16.onnx"):
            continue
        try:
            st = os.stat(path)
            key = (path, st.st_size, st.st_mtime)
            meta = _model_meta_cache.get(key)
            if meta is None:
                m = onnx.load(path)
                onames = sorted(o.name for o in m.graph.output)
                meta = {"baked": "keypoints" in onames and "scores" in onames}
                _model_meta_cache[key] = meta
            stem = base[:-len(".onnx")]
            fp16 = os.path.join("models", stem + ".fp16.onnx")
            precisions = ["fp32"] + (["fp16"] if os.path.exists(fp16) else [])
            out.append({
                "file": path.replace("\\", "/"),
                "name": stem,
                "size_mb": round(st.st_size / 1e6),
                "baked": meta["baked"],
                "precisions": precisions
            })
        except Exception as e:
            log.warning("model scan skipped %s: %s", path, e)
    return out


@router.get("/api/config/capabilities")
async def config_capabilities():
    """The UI capability contract: detectors with their engine
    vocabularies/defaults/variants, strategies, model options."""
    from mlbodytracking.capabilities import capabilities
    return capabilities()


@router.get("/api/hardware/gpus")
async def get_hardware_gpus(request: Request):
    """Enumerate all available GPUs with architecture specs, core counts, and live telemetry."""
    from mlbodytracking.hardware import get_gpu_devices
    cfg = get_config(request.app.state)
    active_device = getattr(cfg.pose, "device", "cuda:0") if cfg else "cuda:0"
    devices = get_gpu_devices(include_live=True)
    return {
        "devices": devices,
        "active_device": active_device,
    }


def _release_memory(old_est: Any = None) -> None:
    """Explicitly release model references, run GC, and flush CUDA cache if Torch is active."""
    if old_est is not None:
        try:
            if hasattr(old_est, "close"):
                old_est.close()
        except Exception:
            pass
    import gc
    gc.collect()
    if "torch" in sys.modules:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
        except Exception:
            pass


@router.post("/api/config/device")
async def config_device(request: Request):
    """Hot-swap the active inference device (e.g. cuda:0 vs cuda:1)."""
    from mlbodytracking.hardware import get_gpu_devices

    cfg = get_config(request.app.state)
    if cfg is None:
        return JSONResponse({"error": "no config"}, status_code=503)

    body = {}
    try:
        body = await request.json()
    except Exception:
        pass
    device = (body or {}).get("device") or request.query_params.get("device")
    if not device:
        return JSONResponse({"error": "device parameter required (e.g. cuda:0, cuda:1)"}, status_code=400)

    device = device.strip().lower()
    if device == "cuda":
        device = "cuda:0"

    # Validation
    if device.startswith("cuda:"):
        try:
            dev_id = int(device.split(":")[-1])
            gpus = get_gpu_devices(include_live=False)
            max_devs = len(gpus)
            if max_devs > 0 and dev_id >= max_devs:
                return JSONResponse(
                    {"error": f"GPU {dev_id} not found ({max_devs} GPU(s) available)"},
                    status_code=400,
                )
        except ValueError:
            return JSONResponse({"error": "invalid device id format"}, status_code=400)
    elif device != "cpu":
        return JSONResponse({"error": "device must be cuda:X or cpu"}, status_code=400)

    cfg.pose.device = device
    cfg.save()

    pose_worker = getattr(request.app.state, "pose_worker", None)
    if pose_worker is None:
        return {
            "saved": True,
            "applied": False,
            "device": device,
            "note": "pose disabled — applies on restart",
        }

    # Hot-swap active estimator to the new device
    detector = cfg.pose.detector
    try:
        if detector == "multihmr":
            from mlbodytracking.pose.multihmr import MultiHMRDetector
            est = await asyncio.to_thread(
                MultiHMRDetector,
                engine=cfg.pose.detector_engine,
                variant=cfg.pose.mhmr_variant,
                fov_deg=cfg.solve.fov_deg,
                device=device,
                overlay=vars(cfg.overlay),
            )
        elif detector == "instanthmr":
            from mlbodytracking.pose.instanthmr import InstantHMRDetector

            def build_ihmr():
                return InstantHMRDetector(
                    device=device if device.startswith("cuda") else "cuda:0",
                    fov_deg=cfg.solve.fov_deg,
                    fit=cfg.pose.ihmr_fit,
                    det_model_path=cfg.pose.det_model_path,
                    det_frequency=cfg.pose.det_frequency,
                    det_precision=cfg.pose.det_precision,
                    det_cadence_mode=cfg.pose.det_cadence_mode,
                    det_interval_s=cfg.pose.det_interval_s,
                    det_score_thr=cfg.pose.det_score_thr,
                    overlay=vars(cfg.overlay),
                )
            est = await asyncio.to_thread(build_ihmr)
        else:
            from mlbodytracking.pose.rtmw3d import RTMW3D, resolve_precision
            pose_path, used = resolve_precision(cfg.pose.model_path, cfg.pose.model_precision)

            def build_rtmw3d():
                return RTMW3D(
                    model_path=pose_path,
                    det_model_path=cfg.pose.det_model_path or None,
                    det_frequency=cfg.pose.det_frequency,
                    device=device,
                    kpt_thr=cfg.pose.kpt_thr,
                    motion_gate_enabled=cfg.pose.motion_gate_enabled,
                    motion_gate_frac=cfg.pose.motion_gate_frac,
                    motion_gate_force=cfg.pose.motion_gate_force,
                    precision=used,
                    engine=cfg.pose.engine,
                    trt_model_path=cfg.pose.model_path,
                    baked_decoder=cfg.pose.baked_decoder,
                )
            est = await asyncio.to_thread(build_rtmw3d)

        old_est = pose_worker.estimator
        pose_worker.estimator = est
        _release_memory(old_est)
    except Exception as e:
        log.exception("Failed to hot-swap inference device to %s", device)
        return JSONResponse({"error": f"Failed to switch device to {device}: {e}"}, status_code=502)

    devs = get_gpu_devices(include_live=False)
    dev_name = next((d["name"] for d in devs if d["id"] == device), device)
    log.info("Inference device switched to %s (%s)", device, dev_name)

    return {
        "saved": True,
        "applied": True,
        "device": device,
        "device_name": dev_name,
    }


@router.post("/api/config/detector")
async def config_detector(request: Request):
    """Switch the frame detector live (rtmw3d | multihmr | instanthmr)."""
    from mlbodytracking.capabilities import DETECTOR_ENGINES, MESH_DETECTORS
    from mlbodytracking.pose.multihmr import MHMR_VARIANTS, MultiHMRDetector
    from mlbodytracking.solve.strategies import build_solver

    body = await request.json()
    cfg = get_config(request.app.state)
    pose_worker = getattr(request.app.state, "pose_worker", None)
    runtime = getattr(request.app.state, "runtime", None)

    if cfg is None:
        return JSONResponse({"error": "no config"}, status_code=503)

    detector = (body or {}).get("detector", cfg.pose.detector)
    engine = (body or {}).get("engine", cfg.pose.detector_engine)
    variant = (body or {}).get("variant", cfg.pose.mhmr_variant)
    det_precision = (body or {}).get("det_precision", cfg.pose.det_precision)
    det_cadence_mode = (body or {}).get("det_cadence_mode", cfg.pose.det_cadence_mode)
    det_interval_s = float((body or {}).get("det_interval_s", cfg.pose.det_interval_s))
    det_score_thr = float((body or {}).get("det_score_thr", cfg.pose.det_score_thr))

    if detector not in ("rtmw3d", "multihmr", "instanthmr"):
        return JSONResponse(
            {"error": "detector must be rtmw3d|multihmr|instanthmr"},
            status_code=400)

    if det_precision not in ("fp16", "fp32"):
        return JSONResponse({"error": "det_precision must be fp16 or fp32"}, status_code=400)
    if det_cadence_mode not in ("periodic", "loss_only"):
        return JSONResponse({"error": "det_cadence_mode must be periodic or loss_only"}, status_code=400)

    engine_vocab = DETECTOR_ENGINES[detector]
    if engine not in engine_vocab:
        engine = engine_vocab[0]

    if variant not in MHMR_VARIANTS:
        return JSONResponse(
            {"error": f"variant must be one of {sorted(MHMR_VARIANTS)}"},
            status_code=400)

    cfg.pose.detector = detector
    cfg.pose.detector_engine = engine
    cfg.pose.mhmr_variant = variant
    cfg.pose.det_precision = det_precision
    cfg.pose.det_cadence_mode = det_cadence_mode
    cfg.pose.det_interval_s = det_interval_s
    cfg.pose.det_score_thr = det_score_thr

    if pose_worker is None:
        cfg.save()
        return {
            "saved": True, "detector": detector,
            "engine": engine, "variant": variant, "applied": False,
            "det_precision": det_precision, "det_cadence_mode": det_cadence_mode,
            "det_interval_s": det_interval_s, "det_score_thr": det_score_thr,
            "note": "pose disabled — applies on restart"
        }

    # Hot-path: update YOLOX parameters in-place if InstantHMR is already active
    if (detector == "instanthmr" and getattr(pose_worker.estimator, "name", None) == "instanthmr"
            and engine == cfg.pose.detector_engine and hasattr(pose_worker.estimator, "update_detector_config")):
        pose_worker.estimator.update_detector_config(
            det_precision=det_precision,
            det_cadence_mode=det_cadence_mode,
            det_interval_s=det_interval_s,
            det_score_thr=det_score_thr)
        cfg.save()
        return {
            "saved": True, "detector": detector, "engine": engine,
            "variant": variant, "applied": True,
            "det_precision": det_precision, "det_cadence_mode": det_cadence_mode,
            "det_interval_s": det_interval_s, "det_score_thr": det_score_thr,
            "solver_strategy": cfg.solve.strategy
        }

    try:
        if detector == "multihmr":
            est = await asyncio.to_thread(MultiHMRDetector, engine=engine,
                                          variant=variant,
                                          fov_deg=cfg.solve.fov_deg,
                                          device=cfg.pose.device)
        elif detector == "instanthmr":
            from mlbodytracking.pose.instanthmr import InstantHMRDetector

            def build_ihmr():
                return InstantHMRDetector(
                    device=cfg.pose.device if cfg.pose.device.startswith("cuda") else "cuda:0",
                    fov_deg=cfg.solve.fov_deg,
                    fit=cfg.pose.ihmr_fit,
                    det_model_path=cfg.pose.det_model_path,
                    det_frequency=cfg.pose.det_frequency,
                    det_precision=cfg.pose.det_precision,
                    det_cadence_mode=cfg.pose.det_cadence_mode,
                    det_interval_s=cfg.pose.det_interval_s,
                    det_score_thr=cfg.pose.det_score_thr,
                    overlay=vars(cfg.overlay))
            est = await asyncio.to_thread(build_ihmr)
        else:
            from mlbodytracking.pose.rtmw3d import RTMW3D, resolve_precision
            pose_path, used = resolve_precision(cfg.pose.model_path,
                                                cfg.pose.model_precision)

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

    old_est = pose_worker.estimator
    pose_worker.estimator = est
    _release_memory(old_est)

    need = "mesh" if detector in MESH_DETECTORS else None
    active_solver = get_solver(request.app.state)
    cur = getattr(active_solver, "strategy", "keypoint_dz")
    target = need if need is not None else ("keypoint_dz" if cur == "mesh" else None)

    if target and cur != target:
        solver_new = await asyncio.to_thread(
            build_solver, cfg.solve, cfg.anthro, target,
            getattr(cfg, "rig", None))
        if getattr(cfg, "rig", None) is not None and hasattr(solver_new, "apply_rig_config"):
            solver_new.apply_rig_config(cfg.rig)
        cfg.solve.strategy = target
        swap_solver(request.app.state, solver_new)

    cfg.save()
    return {
        "saved": True, "detector": detector, "engine": engine,
        "variant": variant, "applied": True,
        "det_precision": det_precision, "det_cadence_mode": det_cadence_mode,
        "det_interval_s": det_interval_s, "det_score_thr": det_score_thr,
        "solver_strategy": cfg.solve.strategy
    }


@router.post("/api/config/strategy")
async def config_strategy(request: Request):
    """Switch the solver strategy live (keypoint_dz | kinematic | mesh)."""
    from mlbodytracking.solve.strategies import build_solver, known_strategies

    body = await request.json()
    cfg = get_config(request.app.state)
    runtime = getattr(request.app.state, "runtime", None)

    if cfg is None:
        return JSONResponse({"error": "no config"}, status_code=503)

    strategy = (body or {}).get("strategy")
    if strategy not in known_strategies():
        return JSONResponse(
            {"error": f"unknown strategy {strategy!r} (known: {known_strategies()})"},
            status_code=400)

    cfg.solve.strategy = strategy
    pipe = runtime.get("pipeline") if runtime else None
    if pipe is None:
        cfg.save()
        return {
            "saved": True, "strategy": strategy, "applied": False,
            "note": "pose disabled — applies on restart"
        }

    try:
        solver_new = await asyncio.to_thread(
            build_solver, cfg.solve, cfg.anthro, strategy,
            getattr(cfg, "rig", None))
        if getattr(cfg, "rig", None) is not None and hasattr(solver_new, "apply_rig_config"):
            solver_new.apply_rig_config(cfg.rig)
    except Exception as e:
        return JSONResponse({"error": str(e)[:300]}, status_code=502)

    old = get_solver(request.app.state)
    swap_solver(request.app.state, solver_new)
    cfg.save()
    return {
        "saved": True, "strategy": strategy, "applied": True,
        "replaced": type(old).__name__ if old else None,
        "solver": type(solver_new).__name__
    }


@router.get("/api/config/models")
async def config_models(request: Request):
    cfg = get_config(request.app.state)
    return {
        "models": _scan_models(),
        "current": cfg.pose.model_path if cfg else None
    }


@router.post("/api/config/model")
async def config_model(request: Request):
    """Switch model precision/variant live: rebuilds the RTMW3D session in place."""
    body = await request.json()
    cfg = get_config(request.app.state)
    pose_worker = getattr(request.app.state, "pose_worker", None)

    if cfg is None:
        return JSONResponse({"error": "no config"}, status_code=503)

    if (body or {}).get("model_path"):
        cfg.pose.model_path = str(body["model_path"])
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
    pose_path, used = resolve_precision(cfg.pose.model_path, cfg.pose.model_precision)
    det_path = cfg.pose.det_model_path or None
    trt_path = cfg.pose.model_path if os.path.exists(cfg.pose.model_path) else pose_path

    if pose_worker is None:
        cfg.save()
        return {
            "saved": True, "precision": used, "engine": cfg.pose.engine,
            "pose_file": os.path.basename(pose_path), "applied": False,
            "note": "pose disabled — applies on restart"
        }

    if cfg.pose.detector != "rtmw3d":
        cfg.save()
        return {
            "saved": True, "precision": used,
            "engine": cfg.pose.engine, "applied": False,
            "note": (f"detector is {cfg.pose.detector} — the pose "
                     "model applies when you switch back to rtmw3d")
        }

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
            baked_decoder=bool((body or {}).get("baked_decoder", cfg.pose.baked_decoder)))

    try:
        est = await asyncio.to_thread(build)
    except Exception as e:
        return JSONResponse({"error": str(e)[:300]}, status_code=502)

    old_est = pose_worker.estimator
    pose_worker.estimator = est
    _release_memory(old_est)
    cfg.save()
    return {
        "saved": True, "precision": used, "engine": est.engine,
        "pose_file": os.path.basename(pose_path),
        "det_file": os.path.basename(det_path or ""),
        "applied": True, "providers": est.providers
    }


@router.post("/api/config/reload")
async def reload_config(request: Request):
    """Re-read config.json and apply solve/osc/filter sections live."""
    solver = get_solver(request.app.state)
    runtime = getattr(request.app.state, "runtime", None)
    if solver is None:
        return no_solver_response()

    from mlbodytracking.config import AppConfig
    from mlbodytracking.filter.one_euro import TrackerFilterSet
    cfg = AppConfig.load()
    if runtime is not None:
        runtime["config"] = cfg

    active_solver = get_solver(request.app.state)
    if cfg.solve.strategy != getattr(active_solver, "strategy", cfg.solve.strategy):
        from mlbodytracking.solve.strategies import build_solver
        solver_new = build_solver(cfg.solve, cfg.anthro, cfg.solve.strategy,
                                  getattr(cfg, "rig", None))
        if getattr(cfg, "rig", None) is not None and hasattr(solver_new, "apply_rig_config"):
            solver_new.apply_rig_config(cfg.rig)
        swap_solver(request.app.state, solver_new)
    else:
        active_solver.apply_config(cfg.solve)

    applied = ["solve"]
    if runtime is not None and runtime.get("sender") is not None:
        runtime["sender"].reconnect(cfg.osc.ip, cfg.osc.port)
        runtime["sender"].send_head = cfg.osc.send_head
        applied.append("osc")

    filters_obj = (TrackerFilterSet(
        min_cutoff=cfg.filt.min_cutoff, beta=cfg.filt.beta,
        rot_base_alpha=cfg.filt.rot_alpha,
        foot_min_cutoff_scale=cfg.filt.foot_min_cutoff_scale,
        foot_beta_scale=cfg.filt.foot_beta_scale) if cfg.filt.enabled else None)
    swap_filters(request.app.state, filters_obj)
    if cfg.filt.enabled:
        applied.append("filter")

    return {
        "reloaded": applied,
        "note": "camera/model changes need a server restart"
    }
