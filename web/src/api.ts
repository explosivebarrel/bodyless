export interface Tracker {
  name: string;
  x: number;
  y: number;
  z: number;
}

export interface CameraStatus {
  index: number;
  opened: boolean;
  fps: number;
  width: number;
  height: number;
  last_frame_age_s: number | null;
  mirror: boolean;
}

export interface PoseStatus {
  enabled: boolean;
  detected?: boolean;
  infer_ms?: number;
  trackers_sent?: number;
  body_score?: number | null;
  mean_score?: number | null;
  gate?: string;
  persons?: number;
  mode?: string;
  trackers?: Tracker[];
  providers?: Record<string, string | null>;
}

export interface SolveStatus {
  scale_m: number;
  yaw_offset_deg: number;
  user_height_m: number;
  depth_mode: string;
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

export interface Status {
  version: string;
  uptime_s: number;
  camera: CameraStatus;
  pose: PoseStatus;
  solve: SolveStatus | null;
  osc?: unknown;
  steamvr?: SteamVRStatus;
  debug: DebugStatus;
}

export interface ResolutionState {
  requested: { width: number; height: number };
  actual: [number, number] | null;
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

export interface TelemetryRecord {
  t: number;
  body_score?: number;
  infer_ms?: number;
  gate?: string;
  trackers_sent?: number;
  hip_y?: number;
  hip_z?: number;
  r_foot_y?: number;
  mode?: string;
  detected?: boolean;
}

export interface TelemetryState {
  records: TelemetryRecord[];
  recording: boolean;
}

async function get<T>(url: string): Promise<T> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}

async function post<T>(url: string): Promise<T> {
  const r = await fetch(url, { method: "POST" });
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}

export const api = {
  status: () => get<Status>("/api/status"),
  resolution: () => get<ResolutionState>("/api/camera/resolution"),
  setResolution: (width: number, height: number) =>
    post<ResolutionState>(`/api/camera/resolution?width=${width}&height=${height}`),
  setMirror: (enable: boolean) =>
    post<{ mirror_input: boolean }>(`/api/config/mirror?enable=${enable}`),
  setHeight: (height: number) =>
    post<{ user_height_m: number }>(`/api/config/anthro?height=${height}`),
  calibScale: () => post<Record<string, unknown>>("/api/calib/scale"),
  calibYaw: () => post<Record<string, unknown>>("/api/calib/yaw"),
  calibReset: () => post<Record<string, unknown>>("/api/calib/reset"),
  steamvrCalibrate: () =>
    post<{ success?: boolean; error?: string; scale?: number; yaw_deg?: number; hmd_height_m?: number }>(
      "/api/steamvr/calibrate"
    ),
  reloadConfig: () => post<Record<string, unknown>>("/api/config/reload"),
  anthro: () => get<AnthroState>("/api/anthro"),
  anthroMeasure: () => post<{ measuring: boolean; frames_needed: number }>("/api/anthro/measure"),
  anthroManual: (segments: Record<string, number>) =>
    fetch("/api/anthro/manual", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(segments),
    }).then((r) => r.json()),
  anthroReset: () => post<Record<string, unknown>>("/api/anthro/reset"),
  debugPattern: () => post<{ pattern_s: number }>("/api/debug/pattern"),
  debugTelemetry: () => get<TelemetryState>("/api/debug/telemetry"),
  debugRecord: (enable: boolean) =>
    post<{ recording: boolean }>(`/api/debug/record?enable=${enable}`),
};
