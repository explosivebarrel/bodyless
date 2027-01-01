"""Status payload assembly for REST and WebSocket."""

import os
import time

from mlbodytracking.hardware import get_cached_gpu_summary


def _slot_pose_in_cam0(rt: dict | None, slot: int) -> dict | None:
    """Return camera slot position and axes in Cam 0 OpenCV frame when calibrated."""
    if rt is None or slot <= 0:
        return None
    ext_map = rt.get("triangulate_extrinsics_map")
    ext = ext_map.get(slot) if isinstance(ext_map, dict) else None
    if ext is None and slot == 1:
        ext = rt.get("triangulate_extrinsics")
    if not ext or len(ext) < 2:
        return None
    R_ito0, t_ito0 = ext[0], ext[1]
    pos = t_ito0.ravel()
    return {
        "pos": [round(float(v), 4) for v in pos],
        "right": [round(float(v), 4) for v in R_ito0[:, 0]],
        "up": [round(float(-v), 4) for v in R_ito0[:, 1]],
        "fwd": [round(float(v), 4) for v in R_ito0[:, 2]],
    }


def _secondary_pose_in_cam0(rt: dict | None) -> dict | None:
    return _slot_pose_in_cam0(rt, 1)


def build_status_payload(camera, camera_cfg, pose_worker=None, solver=None,
                         runtime=None, started: float = 0.0,
                         include_telemetry: bool = True) -> dict:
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
        "pose_frozen": bool((runtime or {}).get("pose_frozen", False)),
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
        "cameras": ((lambda mh, rt, c: (
            [{
                "slot": 0,
                "role": "primary",
                "enabled": True,
                "type": c.source.type if c is not None else "opencv",
                "index": camera.index if hasattr(camera, "index") else (c.camera.index if c else 0),
                "opened": camera.opened,
                "fps": round(camera.fps, 1),
                "target_fps": int(getattr(c.camera, "fps", 30) if c else 30),
                "size": list(camera.actual_size()) if camera.actual_size() else None,
                "rotate_deg": int(getattr(camera, "rotate_deg", getattr(c.camera, "rotate_deg", 0) if c else 0)),
                "autofocus": bool(getattr(c.camera, "autofocus", True) if c else True),
                "zoom": (camera.get_zoom() if hasattr(camera, "get_zoom") else (getattr(c.camera, "zoom", None) if c else None)),
                "manual_exposure": bool(getattr(c.camera, "manual_exposure", False) if c else False),
                "exposure": float(getattr(c.camera, "exposure", -5.0) if c else -5.0),
                "gain": float(getattr(c.camera, "gain", 64.0) if c else 64.0),
                "fourcc": getattr(c.camera, "fourcc", "MJPG") if c else "MJPG",
                "dshow": bool(getattr(c.camera, "dshow", True) if c else True),
                "mirror_input": camera.mirror_input,
                "fov_deg": float(active_solver.fov_deg) if active_solver else (c.solve.fov_deg if c else 100.0),
                "pitch_deg": float(active_solver.camera_pitch_deg) if active_solver else 0.0,
                "roll_deg": float(active_solver.camera_roll_deg) if active_solver else 0.0,
                "height_m": float(active_solver.camera_height_m) if active_solver else 1.2,
                "calibrated": True,
            }]
            + ([{
                "slot": 1,
                "role": "secondary",
                "enabled": c.secondary_camera.enabled,
                "type": c.secondary_camera.type,
                "index": c.secondary_camera.index,
                "opened": (mh.secondary.opened if (mh is not None and mh.secondary is not None) else False),
                "fps": (round(mh.secondary.fps, 1) if (mh is not None and mh.secondary is not None) else 0.0),
                "target_fps": int(getattr(c.secondary_camera, "fps", 30)),
                "size": (list(mh.secondary.actual_size()) if (mh is not None and mh.secondary is not None and mh.secondary.actual_size()) else None),
                "rotate_deg": c.secondary_camera.rotate_deg,
                "autofocus": c.secondary_camera.autofocus,
                "zoom": (mh.secondary.get_zoom() if (mh is not None and mh.secondary is not None and hasattr(mh.secondary, "get_zoom")) else getattr(c.secondary_camera, "zoom", None)),
                "manual_exposure": getattr(c.secondary_camera, "manual_exposure", False),
                "exposure": getattr(c.secondary_camera, "exposure", -5.0),
                "gain": getattr(c.secondary_camera, "gain", 64.0),
                "fourcc": getattr(c.secondary_camera, "fourcc", "MJPG"),
                "dshow": bool(getattr(c.secondary_camera, "dshow", True)),
                "mirror_input": c.secondary_camera.mirror_input,
                "fov_deg": c.secondary_camera.fov_deg,
                "pitch_deg": c.secondary_camera.pitch_deg,
                "roll_deg": c.secondary_camera.roll_deg,
                "height_m": c.secondary_camera.height_m,
                "calibrated": _slot_pose_in_cam0(rt, 1) is not None,
                "pose_in_cam0": _slot_pose_in_cam0(rt, 1),
            }] if (c is not None and c.secondary_camera.enabled) else [])
            + [
                {
                    "slot": idx + 2,
                    "role": "extra",
                    "enabled": ec.enabled,
                    "type": ec.type,
                    "index": ec.index,
                    "opened": ((s := mh.get_slot(idx + 2)) is not None and s.opened) if mh is not None else False,
                    "fps": (round(s.fps, 1) if (mh is not None and (s := mh.get_slot(idx + 2)) is not None) else 0.0),
                    "target_fps": int(getattr(ec, "fps", 30)),
                    "size": (list(s.actual_size()) if (mh is not None and (s := mh.get_slot(idx + 2)) is not None and s.actual_size()) else None),
                    "rotate_deg": ec.rotate_deg,
                    "autofocus": ec.autofocus,
                    "zoom": (s.get_zoom() if (mh is not None and (s := mh.get_slot(idx + 2)) is not None and hasattr(s, "get_zoom")) else getattr(ec, "zoom", None)),
                    "manual_exposure": getattr(ec, "manual_exposure", False),
                    "exposure": getattr(ec, "exposure", -5.0),
                    "gain": getattr(ec, "gain", 64.0),
                    "fourcc": getattr(ec, "fourcc", "MJPG"),
                    "dshow": bool(getattr(ec, "dshow", True)),
                    "mirror_input": ec.mirror_input,
                    "fov_deg": ec.fov_deg,
                    "pitch_deg": ec.pitch_deg,
                    "roll_deg": ec.roll_deg,
                    "height_m": ec.height_m,
                    "calibrated": (_slot_pose_in_cam0(rt, idx + 2) is not None) or (len(ec.rvec) == 3),
                    "pose_in_cam0": _slot_pose_in_cam0(rt, idx + 2),
                }
                for idx, ec in enumerate(getattr(c, "extra_cameras", []) if c is not None else [])
            ]
        ))((runtime or {}).get("multi_hub"), runtime, cfg)),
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
            "pose_in_cam0": _secondary_pose_in_cam0(rt),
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
            "pose_file": (
                f"instanthmr-{getattr(est, 'model', 'medium')}-fit{getattr(est, 'fit', 1)}"
                if getattr(est, "name", None) == "instanthmr"
                else (getattr(est, "ckpt_path", None) and os.path.basename(est.ckpt_path)
                      or getattr(est, "model", cfg.pose.detector))
            ),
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
                   "anchor_x_m": round(float(getattr(sv, "anchor_x_m", 0.0) or 0.0), 3),
                   "hip_y_offset_m": round(float(getattr(sv, "hip_y_offset", 0.0) or 0.0), 3),
                   "floor_clamp": bool(getattr(sv, "floor_clamp", False)),
                   "floor_min_y_m": round(float(getattr(sv, "floor_min_y_m", 0.02) or 0.02), 3),
                   "dz_gain": getattr(sv, "dz_gain", 1.0),
                   "leg_dz_gain": getattr(sv, "leg_dz_gain", 1.0),
                   "leg_dz_max_m": getattr(sv, "leg_dz_max_m", 0.4),
                   "strategy": getattr(sv, "strategy", "keypoint_dz"),
                   "kin_z_prior": getattr(sv, "kin_z_prior", None),
                   "kin_flip_deg": getattr(sv, "kin_flip_deg", None),
                   "detector": cfg.pose.detector,
                   "detector_engine": cfg.pose.detector_engine,
                   "mhmr_variant": cfg.pose.mhmr_variant,
                   "ihmr_model": getattr(cfg.pose, "ihmr_model", "medium"),
                   "ihmr_fit": getattr(cfg.pose, "ihmr_fit", 1),
                   "ihmr_pose_filter": getattr(cfg.pose, "ihmr_pose_filter", "off"),
                   "det_precision": getattr(cfg.pose, "det_precision", "fp16"),
                   "det_cadence_mode": getattr(cfg.pose, "det_cadence_mode", "periodic"),
                   "multicam_sync_mode": getattr(cfg.solve, "multicam_sync_mode", "sync"),
                   "multicam_max_skew_ms": float(getattr(cfg.solve, "multicam_max_skew_ms", 90.0)),
                   "multicam_triangulate": bool(getattr(cfg.solve, "multicam_triangulate", True)),
                   "det_interval_s": getattr(cfg.pose, "det_interval_s", 2.0),
                   "det_score_thr": getattr(cfg.pose, "det_score_thr", 0.35),
                   "det_frequency": int(getattr(cfg.pose, "det_frequency", 8)),
                   "mirror_trackers": cfg.solve.mirror_trackers,
                   "anchor_relative": getattr(sv, "anchor_relative", False),
                   "yaw_rotates_output": getattr(sv, "yaw_rotates_position", True),
                   "reproj_max_px": float(getattr(cfg.solve, "reproj_max_px", 28.0)),
                   "limb_max_step_m": float(getattr(sv, "limb_max_step_m", getattr(cfg.solve, "limb_max_step_m", 0.28))),
                   "bone_len_tol": float(getattr(sv, "bone_len_tol", getattr(cfg.solve, "bone_len_tol", 0.45))),
                   "knee_blend_m": float(getattr(sv, "knee_blend_m", getattr(cfg.solve, "knee_blend_m", 0.10)))}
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
            "vmt": cfg.vmt.enabled if (cfg is not None and getattr(cfg, "vmt", None) is not None) else False,
            "openvr_native": cfg.openvr_native.enabled if (cfg is not None and getattr(cfg, "openvr_native", None) is not None) else False,
        },
        "debug": {
            "pattern_active": ((runtime or {}).get("pattern") is not None
                               and runtime["pattern"].active()),
            "recording": tel.recording if tel is not None else False,
        },
        "telemetry": ({"records": tel.recent(240) if include_telemetry else [],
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
        "vmt": ({
            "enabled": True,
            "ip": runtime["vmt"].ip,
            "port": runtime["vmt"].port,
            "sent_frames": runtime["vmt"].sent_frames,
        } if (runtime or {}).get("vmt") is not None else {
            "enabled": False,
            "ip": cfg.vmt.ip if (cfg is not None and getattr(cfg, "vmt", None) is not None) else "127.0.0.1",
            "port": cfg.vmt.port if (cfg is not None and getattr(cfg, "vmt", None) is not None) else 39570,
            "sent_frames": 0,
        }),
        "openvr_native": ((lambda ovn, c: {
            "enabled": ovn is not None,
            "ip": ovn.ip if ovn is not None else (c.openvr_native.ip if c and getattr(c, "openvr_native", None) else "127.0.0.1"),
            "port": ovn.port if ovn is not None else (c.openvr_native.port if c and getattr(c, "openvr_native", None) else 39571),
            "sent_frames": ovn.sent_frames if ovn is not None else 0,
        })((runtime or {}).get("openvr_native"), cfg)),
        "vr_overlay": ((lambda vro, c: {
            "enabled": bool(c.vr_overlay.enabled) if (c and getattr(c, "vr_overlay", None)) else False,
            "mode": str(getattr(c.vr_overlay, "mode", "dashboard")) if (c and getattr(c, "vr_overlay", None)) else "dashboard",
            "width_m": float(getattr(c.vr_overlay, "width_m", 1.6)) if (c and getattr(c, "vr_overlay", None)) else 1.6,
            "fps": int(getattr(c.vr_overlay, "fps", 12)) if (c and getattr(c, "vr_overlay", None)) else 12,
            "alpha": float(getattr(c.vr_overlay, "alpha", 0.95)) if (c and getattr(c, "vr_overlay", None)) else 0.95,
            "gaze_fade_deg": float(getattr(c.vr_overlay, "gaze_fade_deg", 0.0)) if (c and getattr(c, "vr_overlay", None)) else 0.0,
            "pos_x": float(getattr(c.vr_overlay, "pos_x", 0.0)) if (c and getattr(c, "vr_overlay", None)) else 0.0,
            "pos_y": float(getattr(c.vr_overlay, "pos_y", 0.08)) if (c and getattr(c, "vr_overlay", None)) else 0.08,
            "pos_z": float(getattr(c.vr_overlay, "pos_z", -0.15)) if (c and getattr(c, "vr_overlay", None)) else -0.15,
            "rot_pitch": float(getattr(c.vr_overlay, "rot_pitch", -25.0)) if (c and getattr(c, "vr_overlay", None)) else -25.0,
            "rot_yaw": float(getattr(c.vr_overlay, "rot_yaw", 0.0)) if (c and getattr(c, "vr_overlay", None)) else 0.0,
            "rot_roll": float(getattr(c.vr_overlay, "rot_roll", 0.0)) if (c and getattr(c, "vr_overlay", None)) else 0.0,
            "connected": bool(vro.connected) if vro is not None else False,
            "visible": bool(vro.visible) if vro is not None else False,
            "error": getattr(vro, "last_error", None) if vro is not None else None,
        })((runtime or {}).get("vr_overlay"), cfg)),
        "virtual_cam": ((lambda vc, c: {
            "enabled": bool(c.virtual_cam.enabled) if (c and getattr(c, "virtual_cam", None)) else False,
            "active": bool(vc.active) if vc is not None else False,
            "device": getattr(vc, "device_name", None) if vc is not None else None,
            "slot": int(getattr(c.virtual_cam, "slot", 0)) if (c and getattr(c, "virtual_cam", None)) else 0,
            "sent_frames": int(getattr(vc, "sent_frames", 0)) if vc is not None else 0,
            "error": getattr(vc, "last_error", None) if vc is not None else None,
        })((runtime or {}).get("virtual_cam"), cfg)),
        "overlay": (vars(cfg.overlay) if cfg is not None else None),
        "skeleton": ((lambda sv: getattr(sv, "last_skeleton", None).to_dict()
                      if sv is not None and getattr(sv, "last_skeleton", None) is not None
                      else None)(active_solver)),
        "rig": (cfg.rig.to_dict() if (cfg is not None and getattr(cfg, "rig", None) is not None) else None),
        "replay": (runtime["replay_manager"].status()
                   if (runtime or {}).get("replay_manager") is not None else None),
    }
