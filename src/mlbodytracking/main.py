import logging
import os
import sys
import threading
import time

import numpy as np
import uvicorn

from mlbodytracking.capture.source import SourceHub, build_source
from mlbodytracking.config import AppConfig
from mlbodytracking.server.app import create_app
from mlbodytracking.solve.anthro import measure_from_frames

log = logging.getLogger("mlbodytracking")


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    config = AppConfig.load()
    log.info("source: %s (camera index=%s %sx%s dshow=%s)",
             config.source.type, config.camera.index, config.camera.width,
             config.camera.height, config.camera.dshow)
    source = SourceHub(build_source(config))

    pose_worker = None
    solver = None
    # runtime holds live pipeline objects the web API can touch (hot reload);
    # the frame hook reads them through `runtime`, so /api/config/reload can
    # swap them without touching the running thread
    runtime = {"config": config, "solver": None, "sender": None,
               "steamvr": None, "slimevr": None, "filters": None,
               "camera": source, "pattern": None, "telemetry": None,
               "anthro_collect": None, "anthro_result": None,
               "preview_clients": 0}
    if config.pose.enabled:
        if os.path.exists(config.pose.model_path):
            try:
                from mlbodytracking.pose.rtmw3d import RTMW3D, PoseWorker, resolve_precision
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
                    trt_model_path=config.pose.model_path
                    if os.path.exists(config.pose.model_path) else None,
                    baked_decoder=config.pose.baked_decoder)

                # solve + filter + OSC/SteamVR ride on the pose thread
                frame_hook = None
                from mlbodytracking.debug import Telemetry, TestPattern
                from mlbodytracking.filter.one_euro import TrackerFilterSet
                from mlbodytracking.output.osc import OSCTrackerSender
                from mlbodytracking.output.slimevr import SlimeVRFeeder
                from mlbodytracking.output.steamvr import SteamVRDriver
                from mlbodytracking.solve.predict import PosePredictor
                from mlbodytracking.solve.skeleton import SkeletonSolver, TrackerPose

                solver = SkeletonSolver(
                    fov_deg=config.solve.fov_deg,
                    depth_mode=config.solve.depth_mode,
                    camera_height_m=config.solve.camera_height_m,
                    camera_pitch_deg=config.solve.camera_pitch_deg,
                    camera_roll_deg=config.solve.camera_roll_deg,
                    hip_depth_m=config.solve.hip_depth_m,
                    hip_height_m=config.solve.hip_height_m,
                    yaw_offset_deg=config.solve.yaw_offset_deg,
                    swap_feet=config.solve.swap_feet,
                    max_offset_m=config.solve.max_offset_m,
                    max_depth_delta_m=config.solve.max_depth_delta_m,
                    scale_m=config.solve.scale_m,
                    user_height_m=config.solve.user_height_m,
                    invert_z=config.solve.invert_z,
                    flip_x=config.solve.flip_x,
                    depth_slew_mps=config.solve.depth_slew_mps,
                    torso_len_m=config.anthro.segments_m.get("torso_len"),
                    hip_y_offset_m=config.solve.hip_y_offset_m,
                    segment_lens_m=config.anthro.segments_m,
                    dz_gain=config.solve.dz_gain,
                    leg_dz_gain=config.solve.leg_dz_gain,
                    leg_dz_max_m=config.solve.leg_dz_max_m)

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

                filters = TrackerFilterSet(min_cutoff=config.filt.min_cutoff,
                                           beta=config.filt.beta,
                                           rot_base_alpha=config.filt.rot_alpha,
                                           foot_min_cutoff_scale=config.filt.foot_min_cutoff_scale,
                                           foot_beta_scale=config.filt.foot_beta_scale) \
                    if config.filt.enabled else None
                predictor = PosePredictor()
                pattern = TestPattern(duration_s=config.debug.pattern_seconds)
                telemetry = Telemetry(
                    jsonl_path="debug/telemetry.jsonl"
                    if config.debug.jsonl else None)
                runtime.update({"solver": solver, "sender": sender,
                                "steamvr": steamvr, "slimevr": slimevr,
                                "filters": filters, "pattern": pattern,
                                "telemetry": telemetry})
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
                            if sender:
                                sender.send(tps)
                        time.sleep(0.03)

                threading.Thread(target=_pattern_loop, name="pattern",
                                 daemon=True).start()

                def frame_hook(frame, annotated, stats, raw):
                    if raw.get("keypoints") is None:
                        stats["gate"] = "no_person"
                        telemetry.record({"detected": False,
                                          "gate": "no_person"})
                        return annotated, stats

                    t_solve = time.perf_counter()
                    trackers = solver.solve(raw["keypoints"], raw["kpt2d"],
                                            raw["frame_w"], raw["frame_h"])
                    solve_ms = (time.perf_counter() - t_solve) * 1000
                    flt = runtime.get("filters")
                    now = time.time()
                    t_f = time.perf_counter()
                    if flt is not None:
                        trackers = flt.apply(trackers, now)
                    filt_ms = (time.perf_counter() - t_f) * 1000
                    # predictive compensation: shift poses forward by the
                    # measured pipeline latency (0 = passthrough)
                    predict_ms = config.filt.predict_ms
                    t_p = time.perf_counter()
                    trackers = predictor.apply(trackers, now, predict_ms)
                    pred_us = (time.perf_counter() - t_p) * 1e6
                    stats["predict_ms"] = predict_ms
                    # hard floor only: really garbage frames are not sent;
                    # gating on the 133-landmark mean froze the trackers, the
                    # body_score floor (14 body joints) is the proven variant
                    osc_ms = steamvr_ms = slimevr_ms = None
                    gate = "sent"
                    if (stats.get("body_score") or 0.0) < config.solve.min_mean_score:
                        gate = "low_score"
                    else:
                        if sender:
                            # VRChat OSC/legacy calibration has no ankle role:
                            # keep the classic 6-tracker set on this path
                            t_o = time.perf_counter()
                            sender.send([t for t in trackers
                                         if not t.name.endswith("_ankle")])
                            osc_ms = (time.perf_counter() - t_o) * 1000
                        if steamvr and solver.last_metric is not None:
                            t_sv = time.perf_counter()
                            steamvr.update_trackers(solver.last_metric,
                                                   config.steamvr.hmd_to_neck_offset)
                            steamvr_ms = (time.perf_counter() - t_sv) * 1000
                    if slimevr:
                        # connection liveness is independent of the gate:
                        # heartbeats keep the SteamVR trackers alive, but
                        # tracker data only flows for gated frames
                        t_sl = time.perf_counter()
                        slimevr.update(trackers if gate == "sent" else [],
                                       time.time())
                        slimevr_ms = (time.perf_counter() - t_sl) * 1000
                    stats["gate"] = gate
                    stats["trackers_sent"] = len(trackers) if gate == "sent" else 0
                    stats["steamvr_connected"] = steamvr.connected if steamvr else False
                    stats["trackers"] = [
                        {"name": t.name, "x": round(float(t.position[0]), 3),
                         "y": round(float(t.position[1]), 3),
                         "z": round(float(t.position[2]), 3),
                         "qx": round(float(t.quat_xyzw[0]), 3),
                         "qy": round(float(t.quat_xyzw[1]), 3),
                         "qz": round(float(t.quat_xyzw[2]), 3),
                         "qw": round(float(t.quat_xyzw[3]), 3)} for t in trackers]
                    stats["solve_ms"] = round(solve_ms, 1)
                    stats["filt_ms"] = round(filt_ms, 2)
                    if osc_ms is not None:
                        stats["osc_ms"] = round(osc_ms, 2)
                    if steamvr_ms is not None:
                        stats["steamvr_ms"] = round(steamvr_ms, 2)
                    if slimevr_ms is not None:
                        stats["slimevr_ms"] = round(slimevr_ms, 2)
                    # decode-to-send latency: the Wi-Fi/capture leg before the
                    # decode is not visible here (phone-side timestamps are not)
                    frame_ts = raw.get("frame_ts")
                    if frame_ts:
                        e2e = (time.time() - frame_ts) * 1000
                        stats["e2e_ms"] = round(max(e2e, 0.0), 1)
                    rec = {"body_score": stats.get("body_score"),
                           "infer_ms": stats.get("infer_ms"),
                           "solve_ms": stats.get("solve_ms"),
                           "filt_ms": stats.get("filt_ms"),
                           "osc_ms": stats.get("osc_ms"),
                           "steamvr_ms": stats.get("steamvr_ms"),
                           "slimevr_ms": stats.get("slimevr_ms"),
                           "e2e_ms": stats.get("e2e_ms"),
                           "predict_ms": predict_ms,
                           "gate": gate,
                           "trackers_sent": stats["trackers_sent"]}
                    if trackers:
                        rec.update({"hip_y": round(float(trackers[0].position[1]), 3),
                                    "hip_z": round(float(trackers[0].position[2]), 3),
                                    "r_foot_y": round(float(trackers[2].position[1]), 3)})
                    telemetry.record(rec)

                    # anthropometry: collect metric skeletons for T-pose
                    collect = runtime.get("anthro_collect")
                    if collect is not None:
                        if (stats.get("body_score") or 0) >= 0.4 \
                                and solver.last_metric is not None:
                            collect["frames"].append(solver.last_metric.copy())
                        collect["frames_n"] = len(collect["frames"])
                        if (len(collect["frames"]) >= collect["frames_needed"]
                                or time.time() - collect["started"] > collect["timeout_s"]):
                            runtime["anthro_collect"] = None
                            height = runtime["config"].anthro.user_height_m
                            res = measure_from_frames(collect["frames"],
                                                      height)
                            if "error" not in res:
                                segs = res["segments"]
                                solver.torso_len_m = segs["torso_len"]
                                solver.segments_m = dict(segs)
                                ac = runtime["config"].anthro
                                ac.segments_m = segs
                                ac.source = {k: "tpose" for k in segs}
                                runtime["config"].save()
                                res["saved"] = True
                            runtime["anthro_result"] = res
                    return annotated, stats

                pose_worker = PoseWorker(
                    source, estimator, frame_hook=frame_hook,
                    want_draw=lambda: runtime.get("preview_clients", 0) > 0)
                log.info("pose: enabled, providers=%s", estimator.providers)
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
    try:
        uvicorn.run(app, host=config.server.host, port=config.server.port,
                    log_level="warning")
    finally:
        if pose_worker is not None:
            pose_worker.close()
        source.close()


if __name__ == "__main__":
    sys.exit(main())
