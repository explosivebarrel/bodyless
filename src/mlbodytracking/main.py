import logging
import math
import os
import sys

# On Windows, preload PyTorch before ONNX Runtime/TensorRT to prevent CuDNN DLL symbol conflicts
try:
    import torch  # noqa: F401
except Exception:
    pass

import threading
import time

import cv2
import numpy as np
import uvicorn

from mlbodytracking.overlay import (DEFAULT_OVERLAY, apply_overlay,
                                    dashed_line, hex_bgr)

from mlbodytracking.capture.source import SourceHub, build_source
from mlbodytracking.config import AppConfig
from mlbodytracking.server.app import create_app
from mlbodytracking.solve.anthro import measure_from_frames

log = logging.getLogger("mlbodytracking")


def draw_floor_geometry(img, solver, overlay: dict | None = None):
    """Preview overlay: the configured anchor (circle or axes) + the dashed
    floor line from the camera's ground projection to it. World points are
    projected through the pinhole K with the inverse of BOTH ray rotations
    (pitch and roll — SkeletonSolver._ray_dir): the floor mark tilts with
    the real camera tilt. Visualization only: a missing/implausible camera
    setup just draws nothing."""
    ov = apply_overlay(None, overlay)
    h_cam = getattr(solver, "camera_height_m", None)
    anchor = getattr(solver, "hip_depth_m", None)
    if (img is None or not h_cam or not anchor or anchor <= 0.2):
        return img
    fh, fw = img.shape[:2]
    fov = getattr(solver, "fov_deg", None) or 100.0
    fx = (max(fw, fh) / 2.0) / math.tan(math.radians(fov) / 2.0)
    cx, cy = fw / 2.0, fh / 2.0
    p = math.radians(getattr(solver, "camera_pitch_deg", 0.0) or 0.0)
    sp, cp = math.sin(p), math.cos(p)
    r = math.radians(getattr(solver, "camera_roll_deg", 0.0) or 0.0)
    sr, cr = math.sin(r), math.cos(r)

    def world_pt(x, y_up, z_fwd):
        """Camera-relative world point (x right, y up, z horizontal-forward)
        -> pixel. Inverse pitch, then inverse roll (undo _ray_dir)."""
        z = -y_up * sp + z_fwd * cp          # pre-roll ray z (unpitched last)
        if z < 0.05:
            return None
        c2y = y_up * cp + z_fwd * sp         # pre-roll ray y (Y-up)
        c1x = x * cr + c2y * sr
        c1y = -x * sr + c2y * cr
        return (int(round(cx + fx * c1x / z)),
                int(round(cy - fx * c1y / z)))

    def floor_pt(d, x=0.0):
        return world_pt(x, -h_cam, d)

    va = floor_pt(anchor)
    if va is None or not 0 <= va[1] < fh:
        return img
    a_color = hex_bgr(ov["cam_anchor_color"], (0, 165, 255))
    f_color = hex_bgr(ov["cam_floor_color"])
    f_w = max(1, int(ov["cam_floor_width"]))
    size_m = float(ov["cam_anchor_size_cm"]) / 100.0
    if ov["cam_anchor_style"] == "axes":
        # floor axes at the anchor: forward (long, arrowed), right, up
        vf = floor_pt(anchor + size_m * 2)
        vr = floor_pt(anchor, x=size_m)
        up = world_pt(0, -h_cam + size_m, anchor)
        w = f_w + 1
        if vf:
            cv2.arrowedLine(img, va, vf, a_color, w, cv2.LINE_AA, tipLength=0.12)
        if vr:
            cv2.line(img, va, vr, a_color, w, cv2.LINE_AA)
        if up and 0 <= up[1] < fh:
            cv2.line(img, va, up, a_color, w, cv2.LINE_AA)
    else:
        # circle ON the floor plane: sample the world circle and project —
        # perspective + roll tilt come out of the projection for free
        n = 28
        pts = [floor_pt(anchor + size_m * math.sin(t),
                        x=size_m * math.cos(t))
               for t in (2 * math.pi * i / n for i in range(n))]
        if all(pts):
            cv2.polylines(img, [np.array(pts, dtype=np.int32)], True,
                          a_color, f_w + 1, cv2.LINE_AA)
    pr = floor_pt(anchor, x=size_m)          # circle right edge -> label off
    rad = max(8, int(math.hypot(pr[0] - va[0], pr[1] - va[1]))) if pr else 12
    cv2.putText(img, "anchor", (va[0] + rad + 4, va[1] + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, a_color, 1, cv2.LINE_AA)
    # dashed floor line: camera ground point -> anchor; the near end is
    # usually below the frame — clip to the bottom edge
    v0 = floor_pt(0.15)
    y0 = fh - 1 if v0 is None else min(v0[1], fh - 1)
    dashed_line(img, (cx, y0), va, f_color, f_w,
                int(ov["cam_floor_dash_on"]), int(ov["cam_floor_dash_off"]))
    return img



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
               "preview_clients": 0, "pipeline": None}
    if config.pose.enabled:
        if os.path.exists(config.pose.model_path):
            try:
                from mlbodytracking.pose.rtmw3d import RTMW3D, PoseWorker, resolve_precision
                if config.pose.detector == "multihmr":
                    from mlbodytracking.pose.multihmr import MultiHMRDetector
                    estimator = MultiHMRDetector(
                        engine=config.pose.detector_engine,
                        variant=config.pose.mhmr_variant,
                        fov_deg=config.solve.fov_deg,
                        overlay=vars(config.overlay))
                elif config.pose.detector == "instanthmr":
                    from mlbodytracking.pose.instanthmr import \
                        InstantHMRDetector
                    estimator = InstantHMRDetector(
                        device=config.pose.detector_engine
                        if config.pose.detector_engine in ("cuda", "tensorrt")
                        else "cuda",
                        fov_deg=config.solve.fov_deg,
                        fit=config.pose.ihmr_fit,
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
                from mlbodytracking.output.osc import OSCTrackerSender
                from mlbodytracking.output.slimevr import SlimeVRFeeder
                from mlbodytracking.output.steamvr import SteamVRDriver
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

                pipeline = Pipeline(solver=solver, filters=filters,
                                    predictor=predictor, sender=sender,
                                    steamvr=steamvr, slimevr=slimevr,
                                    telemetry=telemetry, runtime=runtime)
                runtime["pipeline"] = pipeline

                def frame_hook(frame, annotated, stats, raw):
                    trackers = pipeline.process(raw, stats)
                    stats["trackers"] = [
                        {"name": t.name, "x": round(float(t.position[0]), 3),
                         "y": round(float(t.position[1]), 3),
                         "z": round(float(t.position[2]), 3),
                         "qx": round(float(t.quat_xyzw[0]), 3),
                         "qy": round(float(t.quat_xyzw[1]), 3),
                         "qz": round(float(t.quat_xyzw[2]), 3),
                         "qw": round(float(t.quat_xyzw[3]), 3)} for t in trackers]
                    if runtime.get("preview_clients", 0) > 0:
                        annotated = draw_floor_geometry(
                            annotated, solver, vars(config.overlay))
                    return annotated, stats

                pose_worker = PoseWorker(
                    source, estimator, frame_hook=frame_hook,
                    want_draw=lambda: runtime.get("preview_clients", 0) > 0)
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
    try:
        uvicorn.run(app, host=config.server.host, port=config.server.port,
                    log_level="warning")
    finally:
        if pose_worker is not None:
            pose_worker.close()
        source.close()


if __name__ == "__main__":
    sys.exit(main())
