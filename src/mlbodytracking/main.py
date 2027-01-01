import logging
import math
import os
import sys
import threading
import time

import cv2
import numpy as np
import uvicorn

from mlbodytracking.capture.source import SourceHub, build_source
from mlbodytracking.config import AppConfig
from mlbodytracking.context import AppContext
from mlbodytracking.server.app import create_app
from mlbodytracking.solve.anthro import measure_from_frames
from mlbodytracking.solve.geometry import draw_floor_geometry

log = logging.getLogger("mlbodytracking")



def main(stop_event: threading.Event | None = None, server_holder: dict | None = None) -> None:
    from mlbodytracking.logging_setup import setup_logging
    setup_logging()
    config = AppConfig.load()
    log.info("source: %s (camera index=%s %sx%s dshow=%s)",
             config.source.type, config.camera.index, config.camera.width,
             config.camera.height, config.camera.dshow)
    source = SourceHub(build_source(config))
    from mlbodytracking.capture.multi import MultiCameraHub, build_secondary_source
    extras = [build_secondary_source(ec) for ec in getattr(config, "extra_cameras", []) if ec.enabled]
    multi_hub = MultiCameraHub(source, build_secondary_source(config.secondary_camera), extras=extras)
    tri_ext_map: dict[int, tuple] = {}
    from mlbodytracking.solve.triangulate import relative_extrinsics
    for slot_idx, sc_cfg in (
        [(1, config.secondary_camera)]
        + [(i + 2, ec) for i, ec in enumerate(getattr(config, "extra_cameras", []))]
    ):
        if (sc_cfg.enabled and len(sc_cfg.cam0_rvec) == 3 and len(sc_cfg.cam0_tvec) == 3
                and len(sc_cfg.rvec) == 3 and len(sc_cfg.tvec) == 3):
            R_s0, t_s0, _, _ = relative_extrinsics(
                sc_cfg.cam0_rvec, sc_cfg.cam0_tvec, sc_cfg.rvec, sc_cfg.tvec
            )
            tri_ext_map[slot_idx] = (R_s0, t_s0, float(config.solve.fov_deg), float(sc_cfg.fov_deg))
    tri_ext = tri_ext_map.get(1)

    pose_worker = None
    solver = None
    # runtime holds live pipeline objects the web API can touch (hot reload);
    # the frame hook reads them through `runtime`, so /api/config/reload can
    # swap them without touching the running thread
    runtime = AppContext({
        "config": config, "solver": None, "sender": None,
        "steamvr": None, "slimevr": None, "filters": None,
        "camera": source, "multi_hub": multi_hub,
        "triangulate_extrinsics": tri_ext,
        "triangulate_extrinsics_map": tri_ext_map,
        "pattern": None, "telemetry": None,
        "anthro_collect": None, "anthro_result": None,
        "preview_clients": 0, "pipeline": None
    })
    if config.pose.enabled:
        if os.path.exists(config.pose.model_path):
            try:
                from mlbodytracking.pose.rtmw3d import RTMW3D, resolve_precision
                from mlbodytracking.pose.worker import PoseWorker
                if config.pose.detector == "multihmr":
                    from mlbodytracking.pose.multihmr import MultiHMRDetector
                    estimator = MultiHMRDetector(
                        engine=config.pose.detector_engine,
                        variant=config.pose.mhmr_variant,
                        fov_deg=config.solve.fov_deg,
                        device=config.pose.device,
                        overlay=vars(config.overlay))
                elif config.pose.detector == "instanthmr":
                    from mlbodytracking.pose.instanthmr import \
                        InstantHMRDetector
                    estimator = InstantHMRDetector(
                        model=config.pose.ihmr_model,
                        engine=config.pose.detector_engine,
                        device=config.pose.device
                        if config.pose.device.startswith("cuda")
                        else "cuda:0",
                        fov_deg=config.solve.fov_deg,
                        fit=config.pose.ihmr_fit,
                        det_model_path=config.pose.det_model_path,
                        det_frequency=max(150, int(config.pose.det_interval_s * 30)),
                        det_precision=config.pose.det_precision,
                        det_cadence_mode=config.pose.det_cadence_mode,
                        det_interval_s=config.pose.det_interval_s,
                        det_score_thr=config.pose.det_score_thr,
                        overlay=vars(config.overlay))
                else:
                    pose_path, _precision = resolve_precision(
                        config.pose.model_path, config.pose.model_precision)
                    estimator = RTMW3D(
                        model_path=pose_path,
                        det_model_path=config.pose.det_model_path,
                        det_frequency=config.pose.det_frequency,
                        device=config.pose.device,
                        kpt_thr=config.pose.kpt_thr,
                        motion_gate_enabled=config.pose.motion_gate_enabled,
                        motion_gate_frac=config.pose.motion_gate_frac,
                        motion_gate_force=config.pose.motion_gate_force,
                        precision=_precision,
                        engine=config.pose.engine,
                        trt_model_path=config.pose.model_path,
                        baked_decoder=config.pose.baked_decoder)

                # solve + filter + OSC/SteamVR ride on the pose thread
                frame_hook = None
                from mlbodytracking.debug import Telemetry, TestPattern
                from mlbodytracking.filter.one_euro import TrackerFilterSet
                from mlbodytracking.output.openvr_native import OpenVRNativeSender
                from mlbodytracking.output.osc import OSCTrackerSender
                from mlbodytracking.output.slimevr import SlimeVRFeeder
                from mlbodytracking.output.steamvr import SteamVRDriver
                from mlbodytracking.output.vmt import VMTTrackerSender
                from mlbodytracking.solve.pipeline import Pipeline
                from mlbodytracking.solve.predict import PosePredictor
                from mlbodytracking.solve.skeleton import TrackerPose
                from mlbodytracking.solve.strategies import build_solver

                # the strategy must match the BOOT detector: mesh detectors
                # feed world_pts (keypoint_dz would return [] — a restart
                # with a mesh detector used to come up tracking nothing)
                if config.pose.detector in ("multihmr", "instanthmr"):
                    strategy = "mesh"
                    config.solve.strategy = "mesh"
                else:
                    strategy = ("keypoint_dz"
                                if config.solve.strategy == "mesh"
                                else config.solve.strategy)
                    config.solve.strategy = strategy
                solver = build_solver(config.solve, config.anthro, strategy,
                                      getattr(config, "rig", None))

                sender = OSCTrackerSender(config.osc.ip, config.osc.port,
                                          send_head=config.osc.send_head) if config.osc.enabled else None
                steamvr = SteamVRDriver(pipe_name=config.steamvr.pipe_name,
                                        latency=config.steamvr.latency,
                                        scale=config.steamvr.scale,
                                        yaw_deg=config.steamvr.yaw_deg) if config.steamvr.enabled else None
                slimevr = SlimeVRFeeder(host=config.slimevr.host,
                                        port=config.slimevr.port,
                                        mac=config.slimevr.mac) \
                    if config.slimevr.enabled else None
                vmt = VMTTrackerSender(ip=config.vmt.ip,
                                       port=config.vmt.port,
                                       time_offset=config.vmt.time_offset) \
                    if config.vmt.enabled else None
                openvr_native = OpenVRNativeSender(ip=config.openvr_native.ip,
                                                   port=config.openvr_native.port) \
                    if config.openvr_native.enabled else None
                vr_overlay = None
                if getattr(config, "vr_overlay", None) and config.vr_overlay.enabled:
                    from mlbodytracking.output.vr_overlay import VROverlayPlugin
                    vr_overlay = VROverlayPlugin(
                        runtime=runtime,
                        mode=config.vr_overlay.mode,
                        width_m=config.vr_overlay.width_m,
                        fps=config.vr_overlay.fps,
                        alpha=config.vr_overlay.alpha,
                        gaze_fade_deg=config.vr_overlay.gaze_fade_deg,
                        pos_xyz=(config.vr_overlay.pos_x, config.vr_overlay.pos_y, config.vr_overlay.pos_z),
                        rot_pyr=(config.vr_overlay.rot_pitch, config.vr_overlay.rot_yaw, config.vr_overlay.rot_roll),
                    )
                    vr_overlay.start()
                virtual_cam = None
                if getattr(config, "virtual_cam", None) and config.virtual_cam.enabled:
                    from mlbodytracking.output.virtual_cam import VirtualCamOutput
                    virtual_cam = VirtualCamOutput(
                        fps=config.virtual_cam.fps,
                        slot=config.virtual_cam.slot,
                    )

                filters = TrackerFilterSet(min_cutoff=config.filt.min_cutoff,
                                           beta=config.filt.beta,
                                           rot_base_alpha=config.filt.rot_alpha,
                                           foot_min_cutoff_scale=config.filt.foot_min_cutoff_scale,
                                           foot_beta_scale=config.filt.foot_beta_scale) \
                    if config.filt.enabled else None
                predictor = PosePredictor()
                from mlbodytracking.solve.motion import MotionEngine, HighRateEmitter
                motion_engine = MotionEngine(
                    predict_method=config.filt.predict_method,
                    interp_method=config.filt.interp_method,
                    predict_ms=config.filt.predict_ms,
                    damping=config.filt.damping_factor,
                    interp_rate_hz=config.filt.interp_rate_hz if config.filt.interp_enabled else 0,
                )
                emitter = HighRateEmitter(motion_engine=motion_engine, sender=sender,
                                          steamvr=steamvr, slimevr=slimevr, vmt=vmt,
                                          openvr_native=openvr_native,
                                          runtime=runtime)
                if config.filt.interp_enabled and config.filt.interp_rate_hz > 0:
                    emitter.start()
                    log.info("motion: decoupled high-rate emitter active @ %d Hz (%s + %s)",
                             config.filt.interp_rate_hz, config.filt.predict_method,
                             config.filt.interp_method)

                pattern = TestPattern(duration_s=config.debug.pattern_seconds)
                telemetry = Telemetry(
                    jsonl_path="debug/telemetry.jsonl"
                    if config.debug.jsonl else None)
                runtime.update({"solver": solver, "sender": sender,
                                "steamvr": steamvr, "slimevr": slimevr, "vmt": vmt,
                                "openvr_native": openvr_native,
                                "vr_overlay": vr_overlay,
                                "virtual_cam": virtual_cam,
                                "filters": filters, "pattern": pattern,
                                "telemetry": telemetry,
                                "motion_engine": motion_engine, "emitter": emitter})
                if sender:
                    log.info("osc: sending 6 trackers to %s:%s (filter %s)",
                             config.osc.ip, config.osc.port,
                             "on" if filters else "off")
                if steamvr:
                    log.info("steamvr: driver pipe %s enabled", config.steamvr.pipe_name)
                if slimevr:
                    log.info("slimevr: feeder to %s:%s enabled (MAC %s)",
                             config.slimevr.host, config.slimevr.port,
                             config.slimevr.mac)
                if vmt:
                    log.info("vmt: sending SteamVR trackers to %s:%s",
                             config.vmt.ip, config.vmt.port)

                # debug pattern sends from its OWN thread: it must work
                # even when the camera chain is offline (that's the whole
                # point — verify the OSC chain without the camera)
                def _pattern_loop():
                    names = ("hip", "chest", "r_foot", "l_foot",
                             "r_knee", "l_knee")
                    while True:
                        if pattern.active():
                            ptrs = pattern.trackers(names)
                            tps = [TrackerPose(p["name"],
                                               np.array([p["x"], p["y"],
                                                         p["z"]]),
                                               np.array([0.0, 0.0, 0.0, 1.0]))
                                   for p in ptrs]
                            if runtime.get("sender"):
                                runtime["sender"].send(tps)
                            if runtime.get("vmt"):
                                runtime["vmt"].send(tps)
                            if runtime.get("openvr_native"):
                                runtime["openvr_native"].send(tps)
                        time.sleep(0.03)

                threading.Thread(target=_pattern_loop, name="pattern",
                                 daemon=True).start()

                pipeline = Pipeline(solver=solver, filters=filters,
                                    predictor=predictor, sender=sender,
                                    steamvr=steamvr, slimevr=slimevr, vmt=vmt,
                                    openvr_native=openvr_native,
                                    telemetry=telemetry, runtime=runtime)
                runtime["pipeline"] = pipeline

                def frame_hook(frame, annotated, stats, raw):
                    trackers = pipeline.process(raw, stats)
                    stats["trackers"] = [t.to_dict() for t in trackers]
                    if runtime.get("preview_clients", 0) > 0:
                        annotated = draw_floor_geometry(
                            annotated, solver, vars(config.overlay))
                    return annotated, stats

                pose_worker = PoseWorker(
                    source, estimator, frame_hook=frame_hook,
                    want_draw=lambda: runtime.get("preview_clients", 0) > 0 or runtime.get("virtual_cam") is not None,
                    multi_hub=multi_hub, runtime=runtime)
                log.info("pose: enabled, providers=%s",
                         getattr(estimator, "providers", None))
            except Exception:
                log.exception("pose init failed — continuing with raw preview")
        else:
            log.warning("pose model not found at %s — raw preview only "
                        "(see scripts/download_models.py)", config.pose.model_path)

    app = create_app(source, config.camera, pose_worker=pose_worker,
                     solver=solver, runtime=runtime)
    # restart-friendly: kill our own stale instance on the port, or fall
    # through to a neighbor port if a foreign app holds it (docs/00 D9)
    from mlbodytracking.port import ensure_port_available
    port, action = ensure_port_available(config.server.host,
                                         config.server.port,
                                         match="mlbodytracking")
    if port != config.server.port:
        config.server.port = port
    log.info("web UI: http://%s:%s/  (%s)", config.server.host,
             config.server.port, action)
    if server_holder is not None:
        server_holder["port"] = config.server.port
        server_holder["runtime"] = runtime
    try:
        uv_cfg = uvicorn.Config(
            app, host=config.server.host, port=config.server.port,
            log_level="warning", log_config=None, timeout_graceful_shutdown=2,
        )
        server = uvicorn.Server(uv_cfg)
        if server_holder is not None:
            server_holder["uvicorn"] = server
        if stop_event is not None:
            def _watch_stop() -> None:
                stop_event.wait()
                server.should_exit = True
            threading.Thread(target=_watch_stop, name="server-stop-watch", daemon=True).start()
        server.run()
    except KeyboardInterrupt:
        pass
    finally:
        log.info("shutting down...")
        if runtime.get("shutdown_event") is not None:
            runtime["shutdown_event"].set()
        if runtime.get("emitter") is not None:
            runtime["emitter"].stop()
        if pose_worker is not None:
            pose_worker.close()
        if runtime.get("slimevr") is not None and hasattr(runtime["slimevr"], "close"):
            runtime["slimevr"].close()
        if runtime.get("steamvr") is not None and hasattr(runtime["steamvr"], "close"):
            runtime["steamvr"].close()
        if runtime.get("vmt") is not None and hasattr(runtime["vmt"], "close"):
            runtime["vmt"].close()
        if runtime.get("openvr_native") is not None and hasattr(runtime["openvr_native"], "close"):
            runtime["openvr_native"].close()
        if runtime.get("vr_overlay") is not None and hasattr(runtime["vr_overlay"], "close"):
            runtime["vr_overlay"].close()
        if runtime.get("virtual_cam") is not None and hasattr(runtime["virtual_cam"], "close"):
            runtime["virtual_cam"].close()
        multi_hub.close()
        source.close()


if __name__ == "__main__":
    sys.exit(main())
