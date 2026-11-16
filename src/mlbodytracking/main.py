import logging
import os
import sys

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
    if config.pose.enabled:
        if os.path.exists(config.pose.model_path):
            try:
                from mlbodytracking.pose.rtmw3d import RTMW3D, PoseWorker
                estimator = RTMW3D(model_path=config.pose.model_path,
                                   det_frequency=config.pose.det_frequency,
                                   device=config.pose.device,
                                   kpt_thr=config.pose.kpt_thr)
                pose_worker = PoseWorker(camera, estimator)
                log.info("pose: enabled, providers=%s", estimator.providers)
            except Exception:
                log.exception("pose init failed — continuing with raw preview")
        else:
            log.warning("pose model not found at %s — raw preview only "
                        "(see scripts/download_models.py)", config.pose.model_path)

    app = create_app(camera, config.camera, pose_worker=pose_worker)
    log.info("web UI: http://%s:%s/  (camera reconnects automatically if not ready)",
             config.server.host, config.server.port)
    try:
        uvicorn.run(app, host=config.server.host, port=config.server.port,
                    log_level="warning")
    finally:
        if pose_worker is not None:
            pose_worker.close()
        camera.close()


if __name__ == "__main__":
    sys.exit(main())
