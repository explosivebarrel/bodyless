"""Typed configuration with json persistence (docs/06: no magic constants)."""

import json
import logging
from dataclasses import asdict, dataclass, field

log = logging.getLogger(__name__)

CONFIG_FILE = "config.json"


@dataclass
class CameraConfig:
    # 4 = OBS Virtual Camera on this machine (index shifts after reboot;
    # detect with scripts/find_camera.py)
    index: int = 4
    width: int = 1280
    height: int = 720
    # force CAP_DSHOW on Windows: MSMF gets no frames from OBS Virtual Camera
    dshow: bool = True


@dataclass
class PoseConfig:
    enabled: bool = True
    # RTMW3D-x, 133 whole-body 3D keypoints (docs/03). Downloaded, not committed.
    model_path: str = "models/rtmw3d-x_384x288.onnx"
    device: str = "cuda"          # onnxruntime execution device; CUDA EP via ort_setup
    det_frequency: int = 4        # run person detector every N frames
    kpt_thr: float = 0.5          # draw threshold for preview skeleton


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8100


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    pose: PoseConfig = field(default_factory=PoseConfig)
    server: ServerConfig = field(default_factory=ServerConfig)

    @classmethod
    def load(cls, path: str = CONFIG_FILE) -> "AppConfig":
        cfg = cls()
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            cfg.camera = CameraConfig(**{**asdict(cfg.camera), **data.get("camera", {})})
            cfg.pose = PoseConfig(**{**asdict(cfg.pose), **data.get("pose", {})})
            cfg.server = ServerConfig(**{**asdict(cfg.server), **data.get("server", {})})
        except FileNotFoundError:
            log.info("no config file, writing defaults to %s", path)
            cfg.save(path)
        return cfg

    def save(self, path: str = CONFIG_FILE) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)
