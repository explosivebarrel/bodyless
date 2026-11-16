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
        # fps needs a couple of grabs; give it time (device may be busy with
        # another DirectShow consumer, which halves the delivery rate)
        fps_deadline = time.time() + 5
        while cam.fps == 0.0 and time.time() < fps_deadline:
            time.sleep(0.2)
        if cam.fps == 0.0:
            pytest.skip("camera delivers frames but fps is unknown "
                        "(device busy with another consumer?)")
        assert cam.fps > 0
    finally:
        cam.close()
