"""Status payload assembly for REST and WebSocket."""

import os
import time

from mlbodytracking.hardware import get_cached_gpu_summary


def build_status_payload(camera, camera_cfg, pose_worker=None, solver=None,
                         runtime=None, started: float = 0.0) -> dict:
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
    active_solver = (runtime or {}).get("solver") or solver

    return {
        "version": "0.3.0",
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
        "secondary_camera": ((lambda sc, mh, rt: {
            "enabled": sc.enabled,
            "index": sc.index,
            "rotate_deg": sc.rotate_deg,
            "autofocus": sc.autofocus,
            "fov_deg": sc.fov_deg,
            "pitch_deg": sc.pitch_deg,
            "roll_deg": sc.roll_deg,
            "height_m": sc.height_m,
            "calibrated": (rt is not None and rt.get("triangulate_extrinsics") is not None),
            "opened": (mh.secondary.opened if (mh is not None and mh.secondary is not None) else False),
            "fps": (round(mh.secondary.fps, 1) if (mh is not None and mh.secondary is not None) else 0.0),
        })(cfg.secondary_camera, (runtime or {}).get("multi_hub"), runtime)
            if (cfg is not None and hasattr(cfg, "secondary_camera")) else None),
        "hardware": {
            "devices": get_cached_gpu_summary(),
            "active_device": getattr(cfg.pose, "device", "cuda:0") if cfg is not None else "cuda:0",
        },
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
                   "det_precision": getattr(cfg.pose, "det_precision", "fp16"),
                   "det_cadence_mode": getattr(cfg.pose, "det_cadence_mode", "periodic"),
                   "det_interval_s": getattr(cfg.pose, "det_interval_s", 2.0),
                   "det_score_thr": getattr(cfg.pose, "det_score_thr", 0.35),
                   "mirror_trackers": cfg.solve.mirror_trackers,
                   "anchor_relative": getattr(sv, "anchor_relative", False),
                   "yaw_rotates_output": getattr(sv, "yaw_rotates_position", True)}
                  )(active_solver) if active_solver is not None else None),
        "filter": ({
            "enabled": cfg.filt.enabled,
            "min_cutoff": cfg.filt.min_cutoff,
            "beta": cfg.filt.beta,
            "rot_alpha": cfg.filt.rot_alpha,
            "predict_ms": cfg.filt.predict_ms,
            "predict_method": getattr(cfg.filt, "predict_method", "linear_ema"),
            "interp_enabled": getattr(cfg.filt, "interp_enabled", True),
            "interp_method": getattr(cfg.filt, "interp_method", "hermite_slerp"),
            "interp_rate_hz": getattr(cfg.filt, "interp_rate_hz", 90),
            "damping_factor": getattr(cfg.filt, "damping_factor", 0.85),
            "emitter_actual_hz": (runtime.get("emitter").actual_hz if (runtime and runtime.get("emitter")) else 0.0),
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
                      else None)(active_solver)),
        "rig": (cfg.rig.to_dict() if (cfg is not None and getattr(cfg, "rig", None) is not None) else None),
    }
