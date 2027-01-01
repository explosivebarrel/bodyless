"""Typed configuration with json persistence (docs/06: no magic constants)."""

import json
import logging
import os
import shutil
import tempfile
import threading
from dataclasses import asdict, dataclass, field

from mlbodytracking.solve.rig import RigConfig

log = logging.getLogger(__name__)

CONFIG_FILE = "config.json"

# save() is called from both the pose thread and web endpoints: a shared
# lock plus a unique tmp name prevents interleaved half-written files
_SAVE_LOCK = threading.Lock()


@dataclass
class CameraConfig:
    # 4 = OBS Virtual Camera on this machine (index shifts after reboot;
    # detect with scripts/find_camera.py)
    index: int = 4
    width: int = 1280
    height: int = 720
    # force CAP_DSHOW on Windows: MSMF gets no frames from OBS Virtual Camera
    dshow: bool = True
    mirror_input: bool = False     # horizontal flip, fixes mirrored video feeds
    rotate_deg: int = 0            # 0 | 90 | 180 | 270 (for vertical portrait mounting)
    autofocus: bool = True         # False locks focus via CAP_PROP_AUTOFOCUS=0
    focus: float | None = None     # manual focus value when autofocus=False
    zoom: float | None = None      # optional hardware UVC zoom (CAP_PROP_ZOOM)
    manual_exposure: bool = False  # True disables UVC auto-exposure low-light FPS drop
    exposure: float = -5.0         # log2(sec) in DSHOW (-5 = 1/32s -> 30fps, -6 = 1/64s)
    gain: float = 64.0             # camera gain boost when manual_exposure=True
    fourcc: str = "MJPG"           # MJPG keeps USB 2.0 bandwidth low for dual cameras
    fps: int = 30


@dataclass
class SecondaryCameraConfig:
    """Optional second camera for dual-camera 3D triangulation."""
    enabled: bool = False
    type: str = "opencv"           # opencv | scrcpy
    index: int = 1
    width: int = 1280
    height: int = 720
    dshow: bool = True
    mirror_input: bool = False
    rotate_deg: int = 0
    autofocus: bool = False
    focus: float | None = None
    zoom: float | None = None
    manual_exposure: bool = False
    exposure: float = -5.0
    gain: float = 64.0
    fourcc: str = "MJPG"
    fps: int = 30
    fov_deg: float = 80.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    height_m: float = 2.5
    # Camera-to-floor-marker extrinsics (from ArUco multi-cam calibration)
    cam0_rvec: list[float] = field(default_factory=list)
    cam0_tvec: list[float] = field(default_factory=list)
    rvec: list[float] = field(default_factory=list)
    tvec: list[float] = field(default_factory=list)


@dataclass
class SourceConfig:
    """Frame source selection (capture/source.py).

    type "opencv": USB/DirectShow webcam via Camera (also covers a phone in
    Android's USB-webcam mode). "scrcpy": phone camera streamed by the bundled
    scrcpy-server over adb (USB or Wi-Fi), decoded in-process with PyAV —
    replaces the scrcpy window -> OBS virtual camera chain entirely.
    """
    type: str = "opencv"           # opencv | scrcpy
    scrcpy_dir: str = r"X:\Games\VRCHAT_TOOLS\BodyTracking\scrcpy-win64-v5.0.1"
    transport: str = "usb"         # usb | wifi (wireless adb)
    wifi_addr: str = ""            # "192.168.x.x:port", remembered last used
    device_serial: str = ""        # pick a device when several are attached
    mode: str = "camera"           # camera | display (screen-mirror fallback)
    camera_facing: str = "back"
    camera_id: str = ""            # explicit camera id wins over camera_facing
    camera_zoom: float = 1.0       # scrcpy camera zoom (0.6 widens the view)
    max_size: int = 1280           # scrcpy caps the larger video side
    max_fps: int = 30
    orientation: int = 0           # scrcpy rotation, degrees (0/90/180/270)
    server_version: str = ""       # auto-detected from `scrcpy --version`


@dataclass
class PoseConfig:
    enabled: bool = True
    # RTMW3D-x, 133 whole-body 3D keypoints (docs/03). Downloaded, not committed.
    model_path: str = "models/rtmw3d-x_384x288.onnx"
    det_model_path: str = "models/yolox_m_640x640.onnx"
    # fp16 = tensor-core variant next to the fp32 file (models/*.fp16.onnx,
    # built by scripts/convert_model.py); falls back to fp32 when missing
    model_precision: str = "fp32"  # fp32 | fp16 (fp8: not supported by ORT CUDA here)
    # inference engine for the POSE model: cuda = ORT CUDA EP; tensorrt =
    # TensorRT EP with fp16 + engine cache (first build takes minutes and
    # needs lots of free RAM; engines are cached in models/trt_cache). The
    # detector stays on CUDA — YOLOX's exported TopK(8400) exceeds TRT's K cap.
    engine: str = "cuda"          # cuda | tensorrt
    # model has a baked-in decoder (keypoints+scores outputs, no simcc) —
    # e.g. RabbitDaisuke's RTMW3D-l export; requires pose/baked_rtmpose3d.py
    baked_decoder: bool = False
    # frame detector: rtmw3d (keypoints) | multihmr (SMPL-X mesh, metric 3D;
    # needs the multi-hmr checkout + torch, see pose/multihmr.py) |
    # instanthmr (MHR mesh regressor, ONNX ~17 ms, needs the InstantHMR
    # checkout + models on HF, see pose/instanthmr.py)
    detector: str = "rtmw3d"
    # multihmr inference engine: pytorch (reference ~230 ms) | onnx (fused
    # fp16 graphs from scripts/export_multihmr.py, models/multihmr/) |
    # tensorrt (TRT EP on the plain export, engine cache, slow first build)
    detector_engine: str = "pytorch"
    # multiHMR checkpoint variant: 896_L (default, ~116 ms TRT) | 672_B
    # (~52 ms TRT, footage accuracy parity) | 672_S (fastest, least
    # accurate). Each variant needs its graphs exported once
    # (MHMR_CKPT/MHMR_GRAPHS env on scripts/export_multihmr.py).
    mhmr_variant: str = "896_L"
    # instanthmr kinematic-fit mode: 1 = default (~24 ms e2e, best seated
    # stability, noisy depth while walking), 2 = two crops per person
    # (~40 ms, walking noise halves). Model size fixed to medium.
    ihmr_fit: int = 1
    ihmr_model: str = "medium"
    # Optional InstantHMR pre-mesh pose filter: off | one-euro | alpha-beta
    # Runs on MHR joint angles before forward kinematics (separate from pipeline OneEuro).
    ihmr_pose_filter: str = "off"
    device: str = "cuda:0"        # onnxruntime execution device (cuda:0, cuda:1, etc.)
    det_frequency: int = 15       # run person detector every N frames (RTMW3D; auto-resets on loss)
    det_precision: str = "fp16"       # fp16 | fp32 (for yolox detector)
    det_cadence_mode: str = "periodic" # periodic | loss_only
    det_interval_s: float = 2.0       # check cadence in seconds when periodic
    det_score_thr: float = 0.35       # minimum person confidence score for detector
    kpt_thr: float = 0.5          # draw threshold for preview skeleton
    # motion gate: skip inference entirely when the (downscaled) frame barely
    # changed — trackers reuse the last pose; force a refresh every N frames
    motion_gate_enabled: bool = True
    motion_gate_frac: float = 0.001  # skip when <0.1% of probe px changed >10
    motion_gate_force: int = 30      # frames between forced inferences


@dataclass
class SolveConfig:
    """Camera-space -> tracker space parameters (docs/07).

    fov_deg: horizontal FOV of the camera chain (phone ultrawide via scrcpy ≈ 113°).
    hip_depth_m: assumed hip distance from the camera — z is only root-relative,
        so this anchors the perspective unprojection.
    hip_height_m / yaw_offset_deg: where the skeleton root sits in VRChat world;
    swap_feet: flip if left/right feet come out mirrored (verify in preview).
    """
    strategy: str = "keypoint_dz"   # keypoint_dz | kinematic (solve/strategies.py)
    # kinematic strategy: weight of the NN z as a bend-side prior (0 = pure
    # geometry) and the prior angle needed to flip a knee's bend side
    kin_z_prior: float = 0.2
    kin_flip_deg: float = 25.0
    fov_deg: float = 113.0
    depth_mode: str = "body_size"   # body_size | ground | fixed (see docs/07)
    camera_height_m: float = 1.2    # ground mode: camera above the floor
    camera_pitch_deg: float = 0.0   # ground mode: positive = looking down
    camera_roll_deg: float = 0.0    # camera rotation about the view axis
    hip_height_m: float | None = None  # hips above the floor; None = derived
    # from the measured leg segment + ankle height (0.039*H), overridable
    hip_depth_m: float = 2.5        # fixed mode / fallback depth (anchor Z)
    anchor_x_m: float = 0.0         # horizontal lateral anchor X (for multi-cam center)
    floor_clamp: bool = False       # clamp all trackers to y >= floor_min_y_m
    floor_min_y_m: float = 0.02     # min height above floor when floor_clamp=True
    fov_profiles: dict[str, float] = field(default_factory=dict)  # "slot{N}:{W}x{H}" -> fov_deg
    dist_profiles: dict[str, list[float]] = field(default_factory=dict)  # "slot{N}:{W}x{H}" -> [k1,k2,p1,p2,k3]
    yaw_offset_deg: float = 0.0
    swap_feet: bool = False
    max_offset_m: float = 1.5       # clamp runaway tracker offsets (extrapolated 2D)
    max_depth_delta_m: float = 1.0  # clamp z outliers vs hip
    min_mean_score: float = 0.15    # hard floor on body_score: below this, hold trackers
    reproj_max_px: float = 28.0     # multiview triangulation max reprojection error (px)
    limb_max_step_m: float = 0.28   # max single-frame limb joint step on occlusion (0 = off)
    bone_len_tol: float = 0.45      # allowed +- bone length deviation from nominal height ratio
    knee_blend_m: float = 0.10      # bend distance over which knee_fwd blends with body_fwd
    scale_m: float = 1.0            # calibration multiplier on offsets
    hip_y_offset_m: float = 0.0     # standing floor calibration offset (calib/scale)
    user_height_m: float = 1.75     # shoulder prior + standing scale calibration
    invert_z: bool = False          # flip if skeleton moves opposite to you
    flip_x: bool = False            # mirror left/right (self-view orientation)
    # mirror the tracker OUTPUT (x -> -x, quats conjugated): helps when the
    # camera faces the same way as you (non-mirrored video) and the avatar
    # moves opposite to you in VRChat
    mirror_trackers: bool = False
    anchor_relative: bool = False   # emit tracker positions relative to the floor anchor point
    depth_slew_mps: float = 1.2     # max hip-depth change rate (anti-throw)
    dz_gain: float = 1.0            # RTMW3D root-relative z multiplier (2-4x low)
    # lower-body z (knees..heels) is systematically biased in RTMW3D (ankles
    # read 13-20 cm off the hip plane standing still — diagnose_leg_z.py):
    # separate gain + hard cap keep the legs under the body
    leg_dz_gain: float = 1.0
    leg_dz_max_m: float = 0.4
    # ZUPT-style foot ground constraint (freeze planted feet): sitting on a
    # chair is a valid planted pose, but wobbly seated mesh ankles made the
    # freeze/release flapping worse than the noise it removes
    ground_constraint: bool = True
    multicam_sync_mode: str = "sync"     # sync | latest
    multicam_max_skew_ms: float = 90.0   # max timestamp skew when multicam_sync_mode == "sync"
    multicam_triangulate: bool = True    # False = 1-cam low-latency inference (keeps cam1 calibration)


@dataclass
class FilterConfig:
    enabled: bool = True
    min_cutoff: float = 1.0   # One Euro: lower = smoother at rest
    beta: float = 0.4         # One Euro: speed coefficient (higher = less lag, snappy response)
    rot_alpha: float = 0.75   # rotation slerp base alpha (higher = snappier orientation)
    # predictive compensation: extrapolate trackers forward by this many ms
    # to cancel pipeline & transport latency (0 = off)
    predict_ms: float = 35.0
    predict_method: str = "linear_ema"     # none | linear_ema | damped_taylor | kalman
    interp_enabled: bool = True            # whether high-rate interpolation is active
    interp_method: str = "hermite_slerp"   # hermite_slerp | dead_reckoning | lerp
    interp_rate_hz: int = 90               # target emitter rate: 0 (camera native) | 60 | 72 | 90 | 120 | 144
    damping_factor: float = 0.85           # velocity/accel decay on extrapolation horizon (0..1)
    # feet/ankles get harder smoothing (they must sit still):
    # multipliers on min_cutoff/beta for *_foot and *_ankle trackers
    foot_min_cutoff_scale: float = 1.0
    foot_beta_scale: float = 1.0


@dataclass
class OSCConfig:
    enabled: bool = True
    ip: str = "127.0.0.1"         # Quest LAN IP for standalone VRChat
    port: int = 9000
    # head channel OFF by default: with an HMD connected, a hard-matched head
    # position fights the real head tracking (docs/05 — it is optional)
    send_head: bool = False


@dataclass
class AnthroConfig:
    """Body anthropometry profile (docs/06): segment lengths in meters,
    per-segment measurement source ("tpose" | "manual" | "prior")."""
    user_height_m: float = 1.75
    segments_m: dict = field(default_factory=dict)
    source: dict = field(default_factory=dict)


@dataclass
class DebugConfig:
    jsonl: bool = False           # append records to debug/telemetry.jsonl from startup
    pattern_seconds: float = 10.0


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8100


@dataclass
class SteamVRConfig:
    enabled: bool = True
    pipe_name: str = r"\\.\pipe\ApriltagPipeIn"
    latency: float = 0.04
    hmd_to_neck_offset: list = field(default_factory=lambda: [0.0, -0.10, -0.08])
    scale: float = 1.0
    yaw_deg: float = 0.0


@dataclass
class SlimeVRConfig:
    """Feeder to SlimeVR Server (UDP 6969) -> SteamVR driver -> VRChat.
    A zero MAC makes the server treat us as an anonymous legacy device and
    skips the GUI trust gate (verified live); a real MAC would need one-time
    approval in the SlimeVR GUI."""
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 6969
    mac: str = "00:00:00:00:00:00"


@dataclass
class VMTConfig:
    """Virtual Motion Tracker (gpsnmeajp/VirtualMotionTracker) OSC output for SteamVR games."""
    enabled: bool = False
    ip: str = "127.0.0.1"
    port: int = 39570
    time_offset: float = 0.0


@dataclass
class OpenVRNativeConfig:
    """Native BodyLess C++ OpenVR driver UDP output (127.0.0.1:39571)."""
    enabled: bool = False
    ip: str = "127.0.0.1"
    port: int = 39571


@dataclass
class VROverlayConfig:
    """In-VR SteamVR Overlay plugin (pyopenvr + Pillow + D3D11)."""
    enabled: bool = False
    mode: str = "dashboard"  # dashboard | left_hand | right_hand | hmd | world
    width_m: float = 1.6
    fps: int = 12
    alpha: float = 0.95      # 0.1..1.0 overlay opacity
    gaze_fade_deg: float = 0.0  # 0 = always visible; >0 = fade out when view angle exceeds threshold (like fpsVR)
    pos_x: float = 0.0
    pos_y: float = 0.08
    pos_z: float = -0.15
    rot_pitch: float = -25.0
    rot_yaw: float = 0.0
    rot_roll: float = 0.0


@dataclass
class VirtualCamConfig:
    """Virtual webcam output (pyvirtualcam -> OBS Virtual Camera) streaming the privacy-filtered preview."""
    enabled: bool = False
    fps: int = 30
    slot: int = 0


@dataclass
class OverlayConfig:
    """Preview/isoview overlay style — SEPARATE per view (the user tunes
    each independently). Colors are RGB hex — the server converts to BGR
    for cv2, the frontend uses them as-is. Persisted so the setup survives
    reloads (accessibility: tuned for the user's color vision)."""
    # camera preview overlay
    cam_skel_color: str = "#00c800"
    cam_skel_width: int = 2
    cam_anchor_style: str = "circle"   # circle | axes
    cam_anchor_color: str = "#ffa500"
    cam_anchor_size_cm: float = 15.0
    cam_floor_color: str = "#aaaaaa"
    cam_floor_width: int = 1
    cam_floor_dash_on: int = 4         # 0/0 = solid line
    cam_floor_dash_off: int = 4
    privacy_mode: str = "off"          # off | hide | skeleton | contours | posterize | body_mosaic
    privacy_blur_body: bool = True     # body_mosaic: pixelate torso & limbs
    privacy_blur_head: bool = True     # body_mosaic: pixelate head & face
    privacy_mosaic_px: int = 16        # pixelation block size (6..48 px)
    privacy_posterize_levels: int = 4  # posterize color quantization levels (2..8)
    privacy_contours_edge: int = 45    # contours Canny low threshold (15..120)
    # isometric view overlay
    iso_skel_color: str = "#99aadd"
    iso_skel_width: int = 3
    iso_anchor_style: str = "circle"
    iso_anchor_color: str = "#ffa500"
    iso_anchor_size_cm: float = 15.0
    iso_floor_color: str = "#aaaaaa"
    iso_floor_width: int = 1
    iso_floor_dash_on: int = 4
    iso_floor_dash_off: int = 4
    iso_camera_color: str = "#4488ff"


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    secondary_camera: SecondaryCameraConfig = field(default_factory=SecondaryCameraConfig)
    extra_cameras: list[SecondaryCameraConfig] = field(default_factory=list)
    source: SourceConfig = field(default_factory=SourceConfig)
    pose: PoseConfig = field(default_factory=PoseConfig)
    solve: SolveConfig = field(default_factory=SolveConfig)
    osc: OSCConfig = field(default_factory=OSCConfig)
    steamvr: SteamVRConfig = field(default_factory=SteamVRConfig)
    slimevr: SlimeVRConfig = field(default_factory=SlimeVRConfig)
    vmt: VMTConfig = field(default_factory=VMTConfig)
    openvr_native: OpenVRNativeConfig = field(default_factory=OpenVRNativeConfig)
    vr_overlay: VROverlayConfig = field(default_factory=VROverlayConfig)
    virtual_cam: VirtualCamConfig = field(default_factory=VirtualCamConfig)
    filt: FilterConfig = field(default_factory=FilterConfig)
    anthro: AnthroConfig = field(default_factory=AnthroConfig)
    debug: DebugConfig = field(default_factory=DebugConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    rig: RigConfig = field(default_factory=RigConfig.default)

    # `_path` (non-field instance attribute, set in __post_init__): the file
    # this instance was loaded from. Endpoint saves MUST go there — a
    # CWD-relative default made pytest runs overwrite the real config.json
    # with test data (regression: the calibrated anthropometry was wiped
    # this way twice).

    def __post_init__(self) -> None:
        self._path = CONFIG_FILE

    @classmethod
    def load(cls, path: str = CONFIG_FILE) -> "AppConfig":
        cfg = cls()
        cfg._path = path
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)

            def merge(section: str, obj):
                """Overlay saved keys onto defaults, ignoring stale keys from
                older config versions (unknown keys used to crash startup)."""
                from dataclasses import fields as dc_fields
                known = {f.name for f in dc_fields(obj)}
                saved = {k: v for k, v in data.get(section, {}).items()
                         if k in known}
                return type(obj)(**{**asdict(obj), **saved})

            cfg.camera = merge("camera", cfg.camera)
            cfg.secondary_camera = merge("secondary_camera", cfg.secondary_camera)
            if isinstance(data.get("extra_cameras"), list):
                from dataclasses import fields as dc_fields
                known_sc = {f.name for f in dc_fields(SecondaryCameraConfig)}
                cfg.extra_cameras = [
                    SecondaryCameraConfig(**{k: v for k, v in item.items() if k in known_sc})
                    for item in data["extra_cameras"] if isinstance(item, dict)
                ]
            cfg.source = merge("source", cfg.source)
            cfg.pose = merge("pose", cfg.pose)
            cfg.solve = merge("solve", cfg.solve)
            cfg.osc = merge("osc", cfg.osc)
            cfg.steamvr = merge("steamvr", cfg.steamvr)
            cfg.slimevr = merge("slimevr", cfg.slimevr)
            cfg.vmt = merge("vmt", cfg.vmt)
            cfg.openvr_native = merge("openvr_native", cfg.openvr_native)
            cfg.vr_overlay = merge("vr_overlay", cfg.vr_overlay)
            cfg.virtual_cam = merge("virtual_cam", cfg.virtual_cam)
            cfg.filt = merge("filt", cfg.filt)
            cfg.anthro = merge("anthro", cfg.anthro)
            cfg.debug = merge("debug", cfg.debug)
            cfg.server = merge("server", cfg.server)
            cfg.overlay = merge("overlay", cfg.overlay)
            if "rig" in data and isinstance(data["rig"], dict):
                cfg.rig = RigConfig.from_dict(data["rig"])
            else:
                cfg.rig = RigConfig.default()
            # migrate: height used to live only in solve
            if "user_height_m" not in data.get("anthro", {}):
                cfg.anthro.user_height_m = cfg.solve.user_height_m
        except FileNotFoundError:
            log.info("no config file, writing defaults to %s", path)
            cfg.save(path)
        except (json.JSONDecodeError, OSError) as e:
            # a half-written/corrupt config must not brick startup: fall back
            # to the .bak that save() keeps, else defaults
            bak = path + ".bak"
            if os.path.exists(bak):
                log.error("config %s unreadable (%s) — loading %s", path, e,
                          bak)
                return cls.load(bak)
            log.error("config %s unreadable (%s) — using defaults", path, e)
            cfg.save(path)
        return cfg

    def save(self, path: str | None = None) -> None:
        """Atomic write: dump to tmp, keep the previous file as .bak, replace.
        save() is called from both the pose thread and web endpoints; a plain
        in-place write could leave a half-written file on a collision. With no
        explicit path, saves go back to the file the instance was loaded from."""
        path = path or self._path
        with _SAVE_LOCK:
            fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".",
                                       suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(asdict(self), f, indent=2)
                if os.path.exists(path):
                    shutil.copy2(path, path + ".bak")
                os.replace(tmp, path)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
