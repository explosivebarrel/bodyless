"""UI smoke server: the REAL FastAPI app + built frontend on port 8199,
with a mock camera and pose disabled — for browser click-through testing
without touching the live server (8100/8103) or any GPU model.

Usage: python scripts/ui_smoke_server.py   # Ctrl+C to stop
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import uvicorn

from mlbodytracking.config import AppConfig
from mlbodytracking.output.osc import OSCTrackerSender
from mlbodytracking.server.app import create_app
from mlbodytracking.solve.strategies import build_solver
from tests.test_server import MockCamera


def main():
    import tempfile
    tmp = tempfile.mkdtemp(prefix="mlbt_ui_smoke_")
    cfg = AppConfig.load(str(Path(tmp) / "config.json"))
    cfg.pose.enabled = False
    cfg.server.port = 8199

    from mlbodytracking.capture.source import SourceHub
    camera = SourceHub(MockCamera())
    solver = build_solver(cfg.solve, cfg.anthro, "keypoint_dz")
    solver.apply_config(cfg.solve)
    runtime = {
        "config": cfg, "solver": solver, "sender": OSCTrackerSender(
            "127.0.0.1", 9100) if cfg.osc.enabled else None,
        "filters": None, "camera": camera, "pattern": None,
        "telemetry": None, "anthro_collect": None, "anthro_result": None,
        "pipeline": None, "steamvr": None, "slimevr": None,
        "preview_clients": 0,
    }
    app = create_app(camera, cfg.camera, pose_worker=None, solver=solver,
                     runtime=runtime)

    # synthetic telemetry so the UI mini-charts have data to render
    import random
    import threading

    from mlbodytracking.debug import Telemetry
    tel = Telemetry()
    runtime["telemetry"] = tel

    def feed():
        import time as _t
        while True:
            tel.record({"body_score": 0.6 + random.random() * 0.3,
                        "trackers_sent": 8,
                        "hip_z": 2.4 + random.random() * 0.4,
                        "infer_ms": 20 + random.random() * 10,
                        "e2e_ms": 60 + random.random() * 30,
                        "gate": "sent"})
            _t.sleep(0.2)

    threading.Thread(target=feed, daemon=True, name="ui-smoke-feed").start()
    uvicorn.run(app, host="127.0.0.1", port=8199, log_level="warning")


if __name__ == "__main__":
    main()
