import logging
import os
import sys
import time

import uvicorn

from mlbodytracking.capture.camera import Camera
from mlbodytracking.config import AppConfig
from mlbodytracking.server.app import create_app

log = logging.getLogger("mlbodytracking")


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    config = AppConfig.load()
    log.info("camera config: index=%s %sx%s dshow=%s",
             config.camera.index, config.camera.width, config.camera.height,
             config.camera.dshow)
    camera = Camera(index=config.camera.index,
                    width=config.camera.width,
                    height=config.camera.height,
                    dshow=config.camera.dshow)

    pose_worker = None
    solver = None
    # runtime holds live pipeline objects the web API can touch (hot reload);
    # the frame hook reads them through `runtime`, so /api/config/reload can
    # swap them without touching the running thread
    runtime = {"config": config, "solver": None, "sender": None,
               "filters": None, "camera": camera}
    if config.pose.enabled:
        if os.path.exists(config.pose.model_path):
            try:
                from mlbodytracking.pose.rtmw3d import RTMW3D, PoseWorker
                estimator = RTMW3D(model_path=config.pose.model_path,
                                   det_frequency=config.pose.det_frequency,
                                   device=config.pose.device,
                                   kpt_thr=config.pose.kpt_thr)

                # solve + filter + OSC ride on the pose thread (docs/06 pipeline)
                frame_hook = None
                if config.osc.enabled:
                    from mlbodytracking.filter.one_euro import TrackerFilterSet
                    from mlbodytracking.output.osc import OSCTrackerSender
                    from mlbodytracking.solve.skeleton import SkeletonSolver
                    solver = SkeletonSolver(
                        fov_deg=config.solve.fov_deg,
                        depth_mode=config.solve.depth_mode,
                        camera_height_m=config.solve.camera_height_m,
                        camera_pitch_deg=config.solve.camera_pitch_deg,
                        hip_depth_m=config.solve.hip_depth_m,
                        hip_height_m=config.solve.hip_height_m,
                        yaw_offset_deg=config.solve.yaw_offset_deg,
                        swap_feet=config.solve.swap_feet,
                        max_offset_m=config.solve.max_offset_m,
                        max_depth_delta_m=config.solve.max_depth_delta_m,
                        scale_m=config.solve.scale_m,
                        user_height_m=config.solve.user_height_m,
                        invert_z=config.solve.invert_z)
                    sender = OSCTrackerSender(config.osc.ip, config.osc.port,
                                              send_head=config.osc.send_head)
                    filters = TrackerFilterSet(min_cutoff=config.filt.min_cutoff,
                                               beta=config.filt.beta,
                                               rot_base_alpha=config.filt.rot_alpha) \
                        if config.filt.enabled else None
                    runtime.update({"solver": solver, "sender": sender,
                                    "filters": filters})
                    log.info("osc: sending %s trackers to %s:%s (filter %s)",
                             6, config.osc.ip, config.osc.port,
                             "on" if filters else "off")

                    def frame_hook(frame, annotated, stats, raw):
                        if raw.get("keypoints") is None:
                            return annotated, stats
                        if (stats.get("mean_score") or 0) < config.solve.min_mean_score:
                            stats["trackers_sent"] = 0
                            return annotated, stats  # poor visibility: don't send
                        trackers = solver.solve(raw["keypoints"], raw["kpt2d"],
                                                raw["frame_w"], raw["frame_h"])
                        flt = runtime.get("filters")
                        if flt is not None:
                            trackers = flt.apply(trackers, time.time())
                        runtime["sender"].send(trackers)
                        stats["trackers_sent"] = len(trackers)
                        stats["trackers"] = [
                            {"name": t.name, "x": round(float(t.position[0]), 3),
                             "y": round(float(t.position[1]), 3),
                             "z": round(float(t.position[2]), 3)} for t in trackers]
                        return annotated, stats

                pose_worker = PoseWorker(camera, estimator, frame_hook=frame_hook)
                log.info("pose: enabled, providers=%s", estimator.providers)
            except Exception:
                log.exception("pose init failed — continuing with raw preview")
        else:
            log.warning("pose model not found at %s — raw preview only "
                        "(see scripts/download_models.py)", config.pose.model_path)

    app = create_app(camera, config.camera, pose_worker=pose_worker,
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
        camera.close()


if __name__ == "__main__":
    sys.exit(main())
