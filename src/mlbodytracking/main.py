import logging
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
    app = create_app(camera, config.camera)
    log.info("web UI: http://%s:%s/  (camera reconnects automatically if not ready)",
             config.server.host, config.server.port)
    try:
        uvicorn.run(app, host=config.server.host, port=config.server.port,
                    log_level="warning")
    finally:
        camera.close()


if __name__ == "__main__":
    sys.exit(main())
