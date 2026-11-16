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
class SolveConfig:
    """Camera-space -> tracker space parameters (docs/07).

    fov_deg: horizontal FOV of the camera chain (phone ultrawide via scrcpy ≈ 113°).
    hip_depth_m: assumed hip distance from the camera — z is only root-relative,
        so this anchors the perspective unprojection.
    hip_height_m / yaw_offset_deg: where the skeleton root sits in VRChat world;
    swap_feet: flip if left/right feet come out mirrored (verify in preview).
    """
    fov_deg: float = 113.0
    camera_height_m: float = 1.2    # camera above the floor (ground anchoring)
    camera_pitch_deg: float = 0.0   # positive = looking down
    hip_height_m: float = 1.0       # hips above the floor, standing
    hip_depth_m: float = 2.5        # fallback when ground anchor degenerates
    yaw_offset_deg: float = 0.0
    swap_feet: bool = False
    max_offset_m: float = 1.5       # clamp runaway tracker offsets (extrapolated 2D)
    max_depth_delta_m: float = 1.0  # clamp z outliers vs hip
    min_mean_score: float = 0.35    # below this, don't send trackers (gate)
    scale_m: float = 1.0            # calibration multiplier on offsets
    user_height_m: float = 1.75     # for standing scale calibration
    ground_anchor: bool = True      # depth from hip pixel row + floor plane
    invert_z: bool = False          # flip if skeleton moves opposite to you


@dataclass
class FilterConfig:
    enabled: bool = True
    min_cutoff: float = 1.0   # One Euro: lower = smoother at rest
    beta: float = 0.02        # One Euro: speed coefficient (higher = less lag)
    rot_alpha: float = 0.35   # rotation slerp base alpha


@dataclass
class OSCConfig:
    enabled: bool = True
    ip: str = "127.0.0.1"         # Quest LAN IP for standalone VRChat
    port: int = 9000
    send_head: bool = True        # head alignment channel (docs/05)


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8100


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    pose: PoseConfig = field(default_factory=PoseConfig)
    solve: SolveConfig = field(default_factory=SolveConfig)
    osc: OSCConfig = field(default_factory=OSCConfig)
    filt: FilterConfig = field(default_factory=FilterConfig)
    server: ServerConfig = field(default_factory=ServerConfig)

    @classmethod
    def load(cls, path: str = CONFIG_FILE) -> "AppConfig":
        cfg = cls()
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            cfg.camera = CameraConfig(**{**asdict(cfg.camera), **data.get("camera", {})})
            cfg.pose = PoseConfig(**{**asdict(cfg.pose), **data.get("pose", {})})
            cfg.solve = SolveConfig(**{**asdict(cfg.solve), **data.get("solve", {})})
            cfg.osc = OSCConfig(**{**asdict(cfg.osc), **data.get("osc", {})})
            cfg.filt = FilterConfig(**{**asdict(cfg.filt), **data.get("filt", {})})
            cfg.server = ServerConfig(**{**asdict(cfg.server), **data.get("server", {})})
        except FileNotFoundError:
            log.info("no config file, writing defaults to %s", path)
            cfg.save(path)
        return cfg

    def save(self, path: str = CONFIG_FILE) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)
