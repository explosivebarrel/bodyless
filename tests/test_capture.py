import os
import time

import pytest

from mlbodytracking.capture.camera import Camera


def test_camera_produces_frames():
    index = int(os.environ.get("MLBT_CAMERA_INDEX", "4"))
    cam = Camera(index=index)
    try:
        deadline = time.time() + 6
        frame = None
        while time.time() < deadline:
            frame, ts = cam.latest()
            if frame is not None:
                break
            time.sleep(0.1)
        if frame is None:
            pytest.skip(f"no frames from camera {index} "
                        "(virtual camera not running? hardware camera absent?)")
        assert frame.ndim == 3
        assert cam.opened
        assert cam.fps > 0
    finally:
        cam.close()
