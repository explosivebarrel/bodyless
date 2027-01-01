export interface RigSlot {
  bone: string;
  t: number;
  radius_cm: number;
  azimuth_deg: number;
  twist_deg: number;
  pitch_deg: number;
  yaw_deg: number;
  enabled?: boolean;
}

export interface RigConfigState {
  preset: string; // "vrchat" | "slimevr" | "joints" | "custom"
  slots: Record<string, RigSlot>;
}

export interface SkeletonBone {
  name: string;
  start: [number, number, number];
  end: [number, number, number];
  axis_x?: [number, number, number];
  axis_y?: [number, number, number];
  axis_z?: [number, number, number];
  length: number;
}

export interface SkeletonState {
  joints: Record<string, [number, number, number]>;
  bones: SkeletonBone[];
}

export interface Tracker {
  name: string;
  x: number;
  y: number;
  z: number;
  qx?: number;
  qy?: number;
  qz?: number;
  qw?: number;
}

export interface CameraStatus {
  kind: string;
  index: number | null;
  opened: boolean;
  fps: number;
  width: number | null;
  height: number | null;
  requested: { width: number; height: number };
  last_frame_age_s: number | null;
  mirror: boolean;
}

export interface SourceInfo {
  kind: string;
  state: string;
  mode?: string;
  transport?: string;
  serial?: string;
  max_size?: number;
  max_fps?: number;
  orientation?: number;
  camera_id?: string;
  camera_facing?: string;
  camera_zoom?: number;
  frame_ms?: { p50: number; p90: number; max: number; n: number } | null;
  phone_temp?: number | null;
  error?: string | null;
  opened?: boolean;
  fps?: number;
  index?: number | null;
  fps_clamped?: boolean;
}

export interface PhoneCamera {
  id: string;
  facing: string;
  max_resolution: string;
  fps: number[];
  zoom_range: number[];
  sizes: string[];
}

export interface SourceConfigState {
  type: string;
  scrcpy_dir: string;
  transport: string;
  wifi_addr: string;
  device_serial: string;
  mode: string;
  camera_facing: string;
  camera_id: string;
  camera_zoom: number;
  max_size: number;
  max_fps: number;
  orientation: number;
  server_version: string;
}

export interface AdbDevice {
  serial: string;
  state: string;
}

export interface AdbState {
  adb_path?: string;
  error?: string;
  devices: AdbDevice[];
  server_jar?: boolean;
}

export interface PoseStatus {
  enabled: boolean;
  detected?: boolean;
  infer_ms?: number;
  solve_ms?: number;
  e2e_ms?: number;
  trackers_sent?: number;
  body_score?: number | null;
  mean_score?: number | null;
  gate?: string;
  persons?: number;
  mode?: string;
  trackers?: Tracker[];
  providers?: Record<string, string | null>;
  fused_views?: number;
  fusion_rejected_views?: number;
  fused_joints?: number;
  fusion_outliers?: number;
  tri_blended?: number;
  root_delta_m?: number | null;
  triangulated?: number;
  reproj_px?: number | null;
  cam_skew_ms?: number | null;
}

export interface ModelGate {
  skipped_frames: number;
  frames: number;
  last_changed_frac: number;
  frac: number;
  enabled: boolean;
}

export interface ModelInfo {
  file: string;
  name: string;
  size_mb: number;
  baked: boolean;
  precisions: string[];
}

export interface ModelState {
  precision: string;
  engine: string;
  pose_file: string;
  det_file?: string;
  // mesh detectors (multihmr/instanthmr) don't report the rtmw3d graph shape
  input_size?: number[];
  gate: ModelGate;
  requested_precision: string;
}

export interface TimingBlock {
  p1: number;
  p50: number;
  p90: number;
  p99: number;
  n: number;
}

export interface SolveStatus {
  scale_m: number;
  yaw_offset_deg: number;
  mirror_trackers?: boolean;
  anchor_relative?: boolean;
  yaw_rotates_output?: boolean;
  user_height_m: number;
  depth_mode: string;
  fov_deg?: number;
  camera_height_m?: number;
  camera_pitch_deg?: number;
  camera_roll_deg?: number;
  hip_height_m?: number;
  hip_height_auto?: boolean;
  hip_depth_m?: number;
  anchor_x_m?: number;
  hip_y_offset_m?: number;
  floor_clamp?: boolean;
  floor_min_y_m?: number;
  dz_gain?: number;
  leg_dz_gain?: number;
  leg_dz_max_m?: number;
  strategy?: string;
  kin_z_prior?: number | null;
  kin_flip_deg?: number | null;
  detector?: string;
  detector_engine?: string;
  mhmr_variant?: string;
  ihmr_model?: string;
  ihmr_fit?: number;
  ihmr_pose_filter?: "off" | "one-euro" | "alpha-beta";
  reproj_max_px?: number;
  limb_max_step_m?: number;
  multicam_sync_mode?: "sync" | "latest";
  multicam_max_skew_ms?: number;
  multicam_triangulate?: boolean;
  bone_len_tol?: number;
  knee_blend_m?: number;
  det_precision?: string;
  det_cadence_mode?: string;
  det_interval_s?: number;
  det_score_thr?: number;
  det_frequency?: number;
}

export interface FilterStatus {
  enabled: boolean;
  min_cutoff: number;
  beta: number;
  rot_alpha: number;
  predict_ms?: number;
  predict_method?: string;
  interp_enabled?: boolean;
  interp_method?: string;
  interp_rate_hz?: number;
  damping_factor?: number;
  emitter_actual_hz?: number;
}

export interface DebugStatus {
  pattern_active: boolean;
  recording: boolean;
}

export interface SteamVRStatus {
  enabled: boolean;
  connected: boolean;
  calibrated: boolean;
  scale?: number;
  yaw_deg?: number;
}

export interface SlimeVRStatus {
  enabled: boolean;
  connected: boolean;
}

/** Overlay style (config.overlay): SEPARATE settings per view. */
export interface OverlayStyle {
  cam_skel_color: string;
  cam_skel_width: number;
  cam_anchor_style: "circle" | "axes";
  cam_anchor_color: string;
  cam_anchor_size_cm: number;
  cam_floor_color: string;
  cam_floor_width: number;
  cam_floor_dash_on: number;
  cam_floor_dash_off: number;
  privacy_mode?: "off" | "hide" | "skeleton" | "contours" | "posterize" | "body_mosaic";
  privacy_blur_body?: boolean;
  privacy_blur_head?: boolean;
  privacy_mosaic_px?: number;
  privacy_posterize_levels?: number;
  privacy_contours_edge?: number;
  iso_skel_color: string;
  iso_skel_width: number;
  iso_anchor_style: "circle" | "axes";
  iso_anchor_color: string;
  iso_anchor_size_cm: number;
  iso_floor_color: string;
  iso_floor_width: number;
  iso_floor_dash_on: number;
  iso_floor_dash_off: number;
  iso_camera_color: string;
}

export interface SecondaryCameraStatus {
  enabled: boolean;
  index: number;
  rotate_deg: number;
  autofocus: boolean;
  fov_deg: number;
  pitch_deg: number;
  roll_deg: number;
  height_m: number;
  calibrated: boolean;
  pose_in_cam0?: {
    pos: [number, number, number];
    right: [number, number, number];
    up: [number, number, number];
    fwd: [number, number, number];
  } | null;
  opened: boolean;
  fps: number;
}

export interface CameraSlotStatus {
  slot: number;
  role: "primary" | "secondary" | "extra";
  enabled: boolean;
  type: string;
  index: number;
  opened: boolean;
  fps: number;
  target_fps?: number;
  size: [number, number] | null;
  rotate_deg: number;
  autofocus: boolean;
  zoom?: number | null;
  manual_exposure?: boolean;
  exposure?: number;
  gain?: number;
  fourcc?: string;
  dshow?: boolean;
  mirror_input: boolean;
  fov_deg: number;
  pitch_deg: number;
  roll_deg: number;
  height_m: number;
  calibrated: boolean;
  pose_in_cam0?: SecondaryCameraStatus["pose_in_cam0"];
}

export interface CaptureDevice {
  index: number;
  name: string;
  label: string;
}

export interface CameraMode {
  width: number;
  height: number;
  fps: number;
  formats: string[];
  fourccs?: string[];
  label: string;
}

export interface Status {
  version: string;
  uptime_s: number;
  pose_frozen?: boolean;
  camera: CameraStatus;
  cameras?: CameraSlotStatus[];
  secondary_camera?: SecondaryCameraStatus | null;
  source?: SourceInfo;
  hardware?: HardwareStatus;
  pose: PoseStatus;
  solve: SolveStatus | null;
  osc?: unknown;
  steamvr?: SteamVRStatus;
  slimevr?: SlimeVRStatus;
  filter?: FilterStatus;
  outputs?: { osc: boolean; slimevr: boolean; vmt?: boolean; openvr_native?: boolean };
  vmt?: { enabled: boolean; ip: string; port: number; sent_frames: number };
  openvr_native?: { enabled: boolean; ip: string; port: number; sent_frames: number };
  vr_overlay?: {
    enabled: boolean;
    mode?: "dashboard" | "left_hand" | "right_hand" | "hmd" | "world";
    width_m?: number;
    fps?: number;
    alpha?: number;
    gaze_fade_deg?: number;
    pos_x?: number;
    pos_y?: number;
    pos_z?: number;
    rot_pitch?: number;
    rot_yaw?: number;
    rot_roll?: number;
    connected: boolean;
    visible: boolean;
    error: string | null;
  };
  virtual_cam?: {
    enabled: boolean;
    active: boolean;
    device: string | null;
    slot: number;
    sent_frames: number;
    error: string | null;
  };
  debug: DebugStatus;
  telemetry: TelemetryState;
  timing?: Record<string, TimingBlock> | null;
  model?: ModelState | null;
  anthro: AnthroState | null;
  overlay?: OverlayStyle | null;
  skeleton?: SkeletonState | null;
  rig?: RigConfigState | null;
  replay?: ReplayStatus | null;
}

export interface ReplayClip {
  name: string;
  created_at: string;
  fps: number;
  slots: number[];
  frames: number;
  duration_s: number;
}

export interface ReplayStatus {
  recording: boolean;
  record_clip: string | null;
  record_elapsed_s: number;
  record_frames: number;
  replaying: boolean;
  active_clip: string | null;
  paused: boolean;
  frame_idx: number;
  total_frames: number;
  slots: number[];
}

export interface ResolutionState {
  requested: { width: number; height: number };
  actual: [number | null, number | null] | null;
  aspect: number | null;
}

export interface AnthroState {
  user_height_m: number;
  segments_m: Record<string, number>;
  source: Record<string, string>;
  measuring: boolean;
  frames: number | null;
  result: unknown;
}

/** Backend capability contract (GET /api/config/capabilities): what
 * exists and which engines/options are valid per detector. The UI renders
 * its selects/branches from this instead of hardcoded lists. */
export interface DetectorCapability {
  engines: string[];
  default_engine: string;
  strategy: string;
  has_pose_model_block: boolean;
  variants?: string[];
  fit_options?: number[];
  det_precisions?: string[];
  det_cadence_modes?: string[];
  det_intervals_s?: number[];
}

export interface GpuDevice {
  index: number;
  id: string; // "cuda:0", "cuda:1"
  name: string;
  arch: string; // "Blackwell", "Pascal", etc.
  compute_capability: string; // "12.0", "6.1"
  sm_count: number;
  cuda_cores: number;
  tensor_cores: number;
  tensor_cores_desc: string;
  vram_total_mb: number;
  vram_used_mb?: number | null;
  vram_free_mb?: number | null;
  temp_c?: number | null;
  gpu_util_pct?: number | null;
  mem_util_pct?: number | null;
  power_w?: number | null;
  is_pascal_or_older: boolean;
  recommended_precision: string;
  role_hint: string;
}

export interface HardwareStatus {
  devices: GpuDevice[];
  active_device: string;
}

export interface MotionCapabilities {
  predict_methods: string[];
  interp_methods: string[];
  rates_hz: number[];
}

export interface Capabilities {
  detectors: Record<string, DetectorCapability>;
  solver_strategies: string[];
  pose_precisions: string[];
  pose_engines: string[];
  depth_modes: string[];
  devices?: GpuDevice[];
  motion?: MotionCapabilities;
}

export interface TelemetryRecord {
  t: number;
  seq?: number;
  ts?: number;
  body_score?: number;
  queue_ms?: number;
  det_ms?: number;
  pose_ms?: number;
  infer_ms?: number;
  solve_ms?: number;
  filt_ms?: number;
  pred_ms?: number;
  interp_ms?: number;
  emitter_hz?: number;
  draw_ms?: number;
  osc_ms?: number;
  slimevr_ms?: number;
  steamvr_ms?: number;
  vmt_ms?: number;
  openvr_native_ms?: number;
  predict_ms?: number;
  e2e_ms?: number;
  gate?: string;
  trackers_sent?: number;
  hip_y?: number;
  hip_z?: number;
  r_foot_y?: number;
  mode?: string;
  detected?: boolean;
  cam_skew_ms?: number;
}

export interface TelemetryState {
  records: TelemetryRecord[];
  recording: boolean;
}

/** Error carrying the server's human-readable message when it has one. */
export class ApiError extends Error {}

async function toError(r: Response, url: string): Promise<ApiError> {
  try {
    const j = await r.json();
    if (j && typeof j.error === "string") return new ApiError(j.error);
  } catch { /* body was not json */ }
  return new ApiError(`${url}: ${r.status}`);
}

async function get<T>(url: string): Promise<T> {
  let r: Response;
  try {
    r = await fetch(url);
  } catch {
    throw new ApiError("Server unreachable");
  }
  if (!r.ok) throw await toError(r, url);
  return r.json();
}

async function post<T>(url: string): Promise<T> {
  let r: Response;
  try {
    r = await fetch(url, { method: "POST" });
  } catch {
    throw new ApiError("Server unreachable");
  }
  if (!r.ok) throw await toError(r, url);
  return r.json();
}

async function postJson<T>(url: string, body: unknown): Promise<T> {
  let r: Response;
  try {
    r = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new ApiError("Server unreachable");
  }
  if (!r.ok) throw await toError(r, url);
  return r.json();
}

// live endpoints used outside the JSON api (WebSocket / MJPEG img src)
export const WS_STATUS_URL = "/ws/status";
export const MJPEG_URL = "/video.mjpeg";

export const api = {
  setResolution: (width: number, height: number) =>
    post<ResolutionState>(`/api/camera/resolution?width=${width}&height=${height}`),
  setMirror: (enable: boolean) =>
    post<{ mirror_input: boolean }>(`/api/config/mirror?enable=${enable}`),
  setMirrorTrackers: (enable: boolean) =>
    post<{ mirror_trackers: boolean }>(
      `/api/config/mirror_trackers?enable=${enable}`),
  setAnchorRelative: (enable: boolean) =>
    post<{ anchor_relative: boolean }>(
      `/api/config/anchor_relative?enable=${enable}`),
  setOutputs: (osc?: boolean, slimevr?: boolean, vmt?: boolean, openvr_native?: boolean) => {
    const q = new URLSearchParams();
    if (osc !== undefined) q.set("osc", String(osc));
    if (slimevr !== undefined) q.set("slimevr", String(slimevr));
    if (vmt !== undefined) q.set("vmt", String(vmt));
    if (openvr_native !== undefined) q.set("openvr_native", String(openvr_native));
    return post<{ osc: boolean; slimevr: boolean; vmt: boolean; openvr_native: boolean }>(
      `/api/config/outputs?${q.toString()}`);
  },
  openvrDriverStatus: () => get<{ installed: boolean }>("/api/openvr/driver"),
  openvrDriverInstall: () => post<{ installed?: boolean; driver_path?: string; error?: string }>("/api/openvr/driver/install"),
  openvrDriverUninstall: () => post<{ installed?: boolean; driver_path?: string; error?: string }>("/api/openvr/driver/uninstall"),
  openvrAlign: (action?: number) => postJson<{ ok: boolean; action: number }>("/api/openvr/align", { action: action ?? 1 }),
  freezePose: (frozen?: boolean) =>
    postJson<{ pose_frozen: boolean; has_pose: boolean }>("/api/pose/freeze", frozen === undefined ? {} : { frozen }),
  configVrOverlay: (body?: {
    enabled?: boolean;
    mode?: "dashboard" | "left_hand" | "right_hand" | "hmd" | "world";
    width_m?: number;
    fps?: number;
    alpha?: number;
    gaze_fade_deg?: number;
    pos_x?: number;
    pos_y?: number;
    pos_z?: number;
    rot_pitch?: number;
    rot_yaw?: number;
    rot_roll?: number;
  } | boolean) =>
    postJson<{ enabled: boolean; mode?: string; connected: boolean; saved: boolean }>(
      "/api/config/vr-overlay",
      body === undefined ? {} : typeof body === "boolean" ? { enabled: body } : body,
    ),
  configVirtualCam: (body?: { enabled?: boolean; slot?: number; fps?: number } | boolean) =>
    postJson<{ enabled: boolean; slot: number; fps: number; device: string | null; error: string | null; saved: boolean }>(
      "/api/config/virtual-cam",
      body === undefined ? {} : typeof body === "boolean" ? { enabled: body } : body,
    ),
  setOverlay: (patch: Partial<OverlayStyle>) =>
    postJson<{ applied: Record<string, unknown>; overlay: OverlayStyle }>(
      "/api/config/overlay", patch),
  setHeight: (height: number) =>
    post<{ user_height_m: number }>(`/api/config/anthro?height=${height}`),
  calibScale: () => post<{ error?: string; scale?: number }>("/api/calib/scale"),
  calibYaw: () => post<{ error?: string; yaw_deg?: number }>("/api/calib/yaw"),
  calibManual: (body: { scale_m?: number; yaw_offset_deg?: number }) =>
    postJson<{ scale_m: number; yaw_offset_deg: number }>("/api/calib/manual", body),
  calibReset: () => post<{ error?: string }>("/api/calib/reset"),
  calibCameraAuto: (body?: { mode?: "auto" | "aruco" | "verticals"; marker_size_cm?: number; apply?: boolean; slot?: number }) =>
    postJson<{
      method?: string;
      pitch_deg?: number;
      roll_deg?: number;
      camera_height_m?: number;
      marker_dist_m?: number;
      error?: string;
    }>("/api/calib/camera_auto", body ?? {}),
  calibMulticamHumanStart: (duration_s = 5.0) =>
    postJson<{ started: boolean; duration_s: number }>("/api/calib/multicam-human-start", { duration_s }),
  calibMulticamHumanFinish: () =>
    postJson<{ refined: Record<string, { before_px: number; after_px: number; pairs_used: number }>; applied: boolean }>(
      "/api/calib/multicam-human-finish", {}),
  calibLensStart: (body: { slot: number; mode: "charuco" | "aruco"; duration_s?: number; marker_size_cm?: number }) =>
    postJson<{ started: boolean; slot: number; mode: string; duration_s: number }>("/api/calib/lens/start", body),
  calibLensStatus: () =>
    get<{
      active: boolean;
      done: boolean;
      slot?: number;
      mode?: string;
      collected: number;
      target: number;
      elapsed_s?: number;
      duration_s?: number;
      result?: {
        fov_deg?: number;
        rms_px?: number;
        frames_used?: number;
        profile_key?: string;
        error?: string;
      } | null;
    }>("/api/calib/lens/status"),
  calibLensStop: () => postJson<{ stopping: boolean }>("/api/calib/lens/stop", {}),
  calibMulticamAruco: (body?: { marker_size_cm?: number; marker_id?: number; marker_ids?: number[]; target?: "aruco" | "charuco" }) =>
    postJson<{
      method?: string;
      markers_used?: number[];
      calibrated_slots?: number[];
      errors?: Record<string, string>;
      baseline_m?: number;
      convergence_deg?: number;
      skew_ms?: number;
      error?: string;
    }>("/api/calib/multicam_aruco", body ?? {}),
  configCameraOptions: (body: { rotate_deg?: number; autofocus?: boolean }) =>
    postJson<{ saved: boolean; rotate_deg?: number; autofocus?: boolean }>("/api/config/camera-options", body),
  configSecondaryCamera: (body: Record<string, unknown>) =>
    postJson<{ saved: boolean; enabled: boolean; index: number; rotate_deg: number }>("/api/config/secondary-camera", body),
  filterApply: (patch: Record<string, unknown>) =>
    postJson<{ applied: Record<string, unknown> }>("/api/config/filter", patch),
  detectorApply: (
    detector: string,
    engine?: string,
    variant?: string,
    extra?: {
      det_precision?: string;
      det_cadence_mode?: string;
      det_interval_s?: number;
      det_score_thr?: number;
      det_frequency?: number;
      ihmr_fit?: number;
      ihmr_pose_filter?: "off" | "one-euro" | "alpha-beta";
    }
  ) =>
    postJson<{
      detector: string;
      engine?: string;
      variant?: string;
      det_precision?: string;
      det_cadence_mode?: string;
      det_interval_s?: number;
      det_score_thr?: number;
      applied: boolean;
      solver_strategy: string;
    }>("/api/config/detector", { detector, engine, variant, ...extra }),
  strategyApply: (strategy: string) =>
    postJson<{ strategy: string; applied: boolean }>("/api/config/strategy",
                                                   { strategy }),
  capabilities: () =>
    get<Capabilities>("/api/config/capabilities"),
  hardwareGpus: () =>
    get<HardwareStatus>("/api/hardware/gpus"),
  deviceApply: (device: string) =>
    postJson<{ saved: boolean; applied: boolean; device: string; device_name: string }>(
      "/api/config/device", { device }),
  modelsList: () =>
    get<{ models: ModelInfo[]; current: string }>("/api/config/models"),
  modelApply: (patch: { precision?: string; engine?: string; model_path?: string }) =>
    postJson<{ precision: string; engine: string; pose_file: string;
               applied: boolean; note?: string }>(
      "/api/config/model", patch),
  cameraGeometry: (patch: Record<string, unknown>) =>
    postJson<{ applied: Record<string, unknown> }>("/api/config/camera-geometry", patch),
  calibFov: (distance: number, slot = 0) =>
    post<{ fov_deg?: number; spread_deg?: number; error?: string }>(
      `/api/calib/fov?distance_m=${distance}&slot=${slot}`),
  calibAnchorAuto: () =>
    post<{ anchor_x_m: number; hip_depth_m: number }>("/api/calib/anchor_auto"),
  phoneTilt: () =>
    get<{ serial: string; gravity: [number, number, number]; pitch_deg_est: number; roll_deg_est: number | null; note?: string }>("/api/source/phone-tilt"),
  steamvrCalibrate: () =>
    post<{ success?: boolean; error?: string; scale?: number; yaw_deg?: number; hmd_height_m?: number }>(
      "/api/steamvr/calibrate"
    ),
  slimevrReconnect: () =>
    post<{ connected: boolean }>("/api/slimevr/reconnect"),
  steamvrReconnect: () =>
    post<{ connected: boolean; available?: boolean }>("/api/steamvr/reconnect"),
  reloadConfig: () => post<Record<string, unknown>>("/api/config/reload"),
  anthroMeasure: () => post<{ measuring: boolean; frames_needed: number }>("/api/anthro/measure"),
  sourceDevices: () => get<{ devices: CaptureDevice[] }>("/api/source/devices"),
  cameraModes: (index: number, name?: string, dshow?: boolean) =>
    get<{ modes: CameraMode[] }>(
      `/api/camera/modes?index=${index}${name ? `&name=${encodeURIComponent(name)}` : ""}${
        dshow != null ? `&dshow=${dshow ? "true" : "false"}` : ""
      }`
    ),
  sourceSwitch: (patch: Partial<SourceConfigState> & { camera_index?: number }) =>
    postJson<{ current: string; info: SourceInfo }>("/api/source/switch", patch),
  configCameras: (body: Record<string, unknown>) =>
    postJson<{ saved: boolean; action?: string; slot?: number }>("/api/config/cameras", body),
  configMulticamSync: (body: { mode?: "sync" | "latest"; max_skew_ms?: number; triangulate?: boolean }) =>
    postJson<{ saved: boolean; multicam_sync_mode: string; multicam_max_skew_ms: number; multicam_triangulate?: boolean }>(
      "/api/config/multicam-sync", body),
  replayStatus: () =>
    get<ReplayStatus & { clips: ReplayClip[] }>("/api/replay/status"),
  replayRecordStart: (duration_s = 15, name?: string) =>
    postJson<{ started?: boolean; clip?: string; error?: string }>("/api/replay/record/start", { duration_s, name }),
  replayRecordStop: () =>
    postJson<{ stopped: boolean; clip?: string }>("/api/replay/record/stop", {}),
  replayStart: (clip: string) =>
    postJson<{ replaying: boolean; clip: string; frames: number; fps: number }>("/api/replay/start", { clip }),
  replayStop: () =>
    postJson<{ replaying: boolean }>("/api/replay/stop", {}),
  replayPause: (paused?: boolean) =>
    postJson<{ paused: boolean }>("/api/replay/pause", paused === undefined ? {} : { paused }),
  replayDelete: (clip: string) =>
    fetch(`/api/replay/${encodeURIComponent(clip)}`, { method: "DELETE" }).then((r) => r.json()),
  sourceCameras: () =>
    get<{ cameras: PhoneCamera[]; serial?: string; error?: string }>("/api/source/cameras"),
  adbDevices: () => get<AdbState>("/api/source/adb"),
  adbConnect: (addr: string) =>
    postJson<{ connected: string; output?: string; error?: string }>("/api/source/adb/connect", { addr }),
  adbDisconnect: (addr: string) =>
    postJson<{ disconnected: string }>("/api/source/adb/disconnect", { addr }),
  anthroManual: (segments: Record<string, number>) =>
    postJson<{ saved: Record<string, number> }>("/api/anthro/manual", segments),
  anthroReset: () => post<Record<string, unknown>>("/api/anthro/reset"),
  debugPattern: () => post<{ pattern_s: number }>("/api/debug/pattern"),
  debugRecord: (enable: boolean) =>
    post<{ recording: boolean }>(`/api/debug/record?enable=${enable}`),
  getRigConfig: () => get<RigConfigState>("/api/config/rig"),
  setRigPreset: (preset: string) => postJson<RigConfigState>("/api/config/rig/preset", { preset }),
  setRigSlot: (slotData: { slot: string } & Partial<RigSlot>) =>
    postJson<RigConfigState>("/api/config/rig/slot", slotData),
  calibDetectLive: (mode: "aruco" | "charuco" = "aruco") =>
    get<{
      mode: string;
      shared_ids: number[];
      slots: Record<
        string,
        {
          ids: number[];
          markers: { id: number; corners: [number, number][] }[];
          corners: [number, number][];
          count: number;
          ready: boolean;
        }
      >;
    }>(`/api/calib/detect_live?mode=${mode}`),
  calibMulticamArucoMulti: (body: { marker_size_cm?: number; n_frames?: number; marker_ids?: number[] }) =>
    postJson<{
      method: string;
      marker_id: number;
      markers_used: number[];
      frames_used: Record<string, number>;
      calibrated_slots: number[];
      errors: Record<string, string>;
      baseline_m: number | null;
      convergence_deg: number | null;
      applied: boolean;
      error?: string;
    }>("/api/calib/multicam_aruco_multi", body),
  lensStudioStart: (slot: number, target_frames = 20) =>
    postJson<Record<string, unknown>>("/api/calib/lens_studio/start", { slot, target_frames }),
  lensStudioStep: () =>
    postJson<{
      slot: number;
      accepted: boolean;
      reason: string;
      count: number;
      target: number;
      grid_3x3: number[];
      covered_cells: number;
      coverage_pct: number;
      scales: { near: number; mid: number; far: number };
      sharpness: number | null;
      locked_spec: string | null;
      error?: string;
    }>("/api/calib/lens_studio/step", {}),
  lensStudioSolve: () =>
    postJson<{
      slot: number;
      width: number;
      height: number;
      fov_deg: number;
      dist_coeffs: number[];
      rms_px: number;
      quality: "excellent" | "good" | "poor";
      frames_used: number;
      outliers_dropped: number;
      coverage_pct: number;
      locked_spec: string | null;
      error?: string;
    }>("/api/calib/lens_studio/solve", {}),
  lensStudioApply: () =>
    postJson<{ applied: boolean; profile: string; fov_deg: number; rms_px: number; error?: string }>(
      "/api/calib/lens_studio/apply",
      {},
    ),
  lensStudioReset: () => postJson<{ reset: boolean }>("/api/calib/lens_studio/reset", {}),
};
