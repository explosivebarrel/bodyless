import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { CameraPanel } from "./components/CameraPanel";
import { IsoView } from "./components/IsoView";
import { CalibrationPanel } from "./components/CalibrationPanel";
import { AnthroPanel } from "./components/AnthroPanel";
import { RigPanel } from "./components/RigPanel";
import { DebugPanel, TelemetryPanel } from "./components/DebugPanel";
import { TrackersPanel } from "./components/TrackersPanel";
import { FilteringPanel } from "./components/FilteringPanel";
import { ModelPanel } from "./components/ModelPanel";
import { VrMenuPanel } from "./components/VrMenuPanel";
import { OverlayModal } from "./components/OverlayModal";
import { Toasts } from "./components/Toasts";
import { Panel } from "./components/Panel";
import { api } from "./api";
import { toast } from "./toast";
import { useStatusSocket } from "./hooks";
import { WS_STATUS_URL } from "./api";
import type {
  Status, TelemetryRecord, TelemetryState, ResolutionState,
} from "./api";

const TEL_BUFFER_MAX = 7400;

const MemoCalibration = memo(CalibrationPanel);
const MemoRig = memo(RigPanel);
const MemoFiltering = memo(FilteringPanel);
const MemoModel = memo(ModelPanel);
const MemoAnthro = memo(AnthroPanel);

export default function App() {
  // `up` must come from the socket state, not `status !== null`: data keeps
  // the last payload after a disconnect, which froze the "server online" chip
  const { data: status, up } = useStatusSocket<Status>();

  // telemetry arrives incrementally over the same socket (only unseen seqs);
  // the client keeps the rolling buffer the charts render
  const [telRecords, setTelRecords] = useState<TelemetryRecord[]>([]);
  const [showOverlayCfg, setShowOverlayCfg] = useState(false);
  const [activeTab, setActiveTab] = useState<"engine" | "calib" | "vr" | "debug" | "all">(() => {
    try {
      const saved = localStorage.getItem("md3_active_tab");
      if (saved === "engine" || saved === "calib" || saved === "vr" || saved === "debug" || saved === "all") return saved;
    } catch {}
    return "engine";
  });
  const selectTab = useCallback((t: "engine" | "calib" | "vr" | "debug" | "all") => {
    setActiveTab(t);
    try { localStorage.setItem("md3_active_tab", t); } catch {}
  }, []);
  const lastSeq = useRef(0);
  // charts don't need 20 Hz: increments coalesce in a pending buffer and
  // flush at 5 Hz — every flush re-renders all sparklines over the ring
  const pendingTel = useRef<TelemetryRecord[]>([]);
  const flushTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  // a server restart restarts seq at 1 — on a fresh connection, drop the
  // buffer and the seq watermark or every new record is filtered out and
  // the charts freeze until a page reload
  const wasUp = useRef(false);
  useEffect(() => {
    if (up && !wasUp.current) {
      lastSeq.current = 0;
      pendingTel.current = [];
      if (flushTimer.current != null) {
        clearTimeout(flushTimer.current);
        flushTimer.current = null;
      }
      setTelRecords([]);
    }
    wasUp.current = up;
  }, [up]);
  useEffect(() => {
    const inc = status?.telemetry;
    if (!inc || inc.records.length === 0) return;
    const fresh = inc.records.filter((r) => (r.seq ?? 0) > lastSeq.current);
    lastSeq.current = Math.max(
      lastSeq.current, ...inc.records.map((r) => r.seq ?? 0),
    );
    if (fresh.length > 0) {
      pendingTel.current.push(...fresh);
      if (flushTimer.current == null) {
        flushTimer.current = setTimeout(() => {
          flushTimer.current = null;
          const batch = pendingTel.current;
          pendingTel.current = [];
          if (batch.length > 0) {
            setTelRecords((prev) => [...prev, ...batch]
              .slice(-TEL_BUFFER_MAX));
          }
        }, 200);
      }
    }
  }, [status]);

  const pose = status?.pose;
  const solve = status?.solve;

  // ---- memo-isolation slices: settings panels get primitives/stable refs,
  // so 20 Hz status frames never re-render the input-heavy components ----

  const anthroSegments = useMemo(
    () => JSON.parse(JSON.stringify(status?.anthro?.segments_m ?? {})),
    [JSON.stringify(status?.anthro?.segments_m ?? {})],
  );
  const anthroSource = useMemo(
    () => JSON.parse(JSON.stringify(status?.anthro?.source ?? {})),
    [JSON.stringify(status?.anthro?.source ?? {})],
  );
  const anthroMeasuring = status?.anthro?.measuring ?? false;
  const anthroFrames = status?.anthro?.frames ?? null;
  const anthroDone = !!status?.anthro?.result;
  const onManual = useCallback(
    (segs: Record<string, number>) => api.anthroManual(segs), []);
  const onReset = useCallback(() => api.anthroReset(), []);

  const resolution: ResolutionState | null = useMemo(() => status
    ? {
        requested: status.camera.requested,
        actual: [status.camera.width, status.camera.height],
        aspect: status.camera.width && status.camera.height
          ? Math.round((status.camera.width / status.camera.height) * 1000) / 1000
          : null,
      }
    : null, [status?.camera.width, status?.camera.height,
            status?.camera.requested]);

  const telRecording = status?.telemetry.recording ?? false;
  // stable identity between record batches: memoized panels compare refs
  const telemetry: TelemetryState = useMemo(
    () => ({ records: telRecords, recording: telRecording }),
    [telRecords, telRecording],
  );
  const trackers = pose?.trackers ?? [];

  return (
    <div className="app">
      <header>
        <span className="brand">BodyLess</span>
        <span className={up ? "dot ok" : "dot bad"} />
        <span className="conn">{up ? "server online" : "server offline"}</span>
        <span className="grow" />
        <span className="chip">
          {pose?.detected ? "person" : "no person"} ·{" "}
          {pose?.body_score != null ? `body_score ${pose.body_score}` : "—"}
        </span>
        <span className="chip">{pose?.infer_ms ?? "—"} ms infer</span>
        <span className="chip">
          {status?.debug.pattern_active ? "TEST PATTERN" : "idle"}
        </span>
        {status?.slimevr?.enabled && (
          <>
            <span
              className="chip"
              style={{
                borderColor: status?.slimevr?.connected ? "var(--ok)" : "#777",
                color: status?.slimevr?.connected ? "#a5d6a7" : "#aaa",
              }}
            >
              {status.slimevr.connected ? "SlimeVR: Connected"
                                        : "SlimeVR: Offline"}
            </span>
            <button className="chip" title="re-handshake with SlimeVR Server"
                    onClick={() => api.slimevrReconnect().catch((e) => toast(String(e), "error"))}>
              ↻
            </button>
          </>
        )}
        {status?.steamvr?.enabled && (
          <>
            <span
              className="chip"
              style={{
                borderColor: status?.steamvr?.connected ? "var(--ok)" : "#777",
                color: status?.steamvr?.connected ? "#a5d6a7" : "#aaa",
              }}
            >
              {status.steamvr.connected ? "SteamVR: Connected" : "SteamVR: Offline"}
            </span>
            <button className="chip" title="re-initialize the SteamVR driver trackers"
                    onClick={() => api.steamvrReconnect().catch((e) => toast(String(e), "error"))}>
              ↻
            </button>
          </>
        )}
      </header>

      <nav className="md3-nav" aria-label="Workspace sections">
        <button
          className={`md3-tab ${activeTab === "engine" ? "active" : ""}`}
          onClick={() => selectTab("engine")}
        >
          ⚡ Engine &amp; Telemetry
        </button>
        <button
          className={`md3-tab ${activeTab === "calib" ? "active" : ""}`}
          onClick={() => selectTab("calib")}
        >
          📐 Calibration &amp; Rig
        </button>
        <button
          className={`md3-tab ${activeTab === "vr" ? "active" : ""}`}
          onClick={() => selectTab("vr")}
        >
          🥽 VR Menu
        </button>
        <button
          className={`md3-tab ${activeTab === "debug" ? "active" : ""}`}
          onClick={() => selectTab("debug")}
        >
          🎬 Trackers &amp; Replay
        </button>
        <button
          className={`md3-tab ${activeTab === "all" ? "active" : ""}`}
          onClick={() => selectTab("all")}
          title="Показать все панели на одном экране"
        >
          ⊞ All Panels
        </button>
      </nav>

      <main>
        <div className="duo">
          <CameraPanel
            status={status}
            resolution={resolution}
            onMirror={(v) => api.setMirror(v).catch((e) => toast(String(e), "error"))}
            onMirrorTrackers={(v) => api.setMirrorTrackers(v).catch((e) => toast(String(e), "error"))}
            onAnchorRelative={(v) => api.setAnchorRelative(v).catch((e) => toast(String(e), "error"))}
            onOutputs={(osc, slimevr, vmt, openvr_native) =>
              api.setOutputs(osc, slimevr, vmt, openvr_native).catch((e) => toast(String(e), "error"))
            }
            onResolution={(w, h) => api.setResolution(w, h).catch((e) => toast(String(e), "error"))}
            onGear={() => setShowOverlayCfg(true)}
          />
          <Panel title="Skeleton (isometric)">
            <IsoView
              trackers={trackers}
              skeleton={status?.skeleton ?? null}
              anchorM={solve?.hip_depth_m}
              anchorX={solve?.anchor_x_m}
              camHeight={solve?.camera_height_m}
              hipHeight={solve?.hip_height_m}
              camPitch={solve?.camera_pitch_deg}
              camRoll={solve?.camera_roll_deg}
              yawDeg={solve?.yaw_offset_deg}
              yawRotates={solve?.yaw_rotates_output}
              anchorRelative={solve?.anchor_relative}
              mirrorTrackers={solve?.mirror_trackers}
              overlay={status?.overlay ?? null}
              fovDeg={solve?.fov_deg ?? null}
              aspect={status?.camera.width && status?.camera.height
                ? status.camera.width / status.camera.height : null}
              secondaryCamera={status?.secondary_camera ?? null}
              cameras={status?.cameras ?? null}
              onGear={() => setShowOverlayCfg(true)}
            />
          </Panel>
        </div>

        {(activeTab === "calib" || activeTab === "all") && (
          <>
            <MemoCalibration
              height={solve?.user_height_m}
              steamvrEnabled={status?.steamvr?.enabled}
              steamvrConnected={status?.steamvr?.connected}
              steamvrCalibrated={status?.steamvr?.calibrated}
              scaleM={solve?.scale_m}
              yawDeg={solve?.yaw_offset_deg}
              depthMode={solve?.depth_mode}
              fovDeg={solve?.fov_deg}
              camHeight={solve?.camera_height_m}
              pitchDeg={solve?.camera_pitch_deg}
              rollDeg={solve?.camera_roll_deg}
              hipHeight={solve?.hip_height_m}
              hipHeightAuto={solve?.hip_height_auto}
              anchorM={solve?.hip_depth_m}
              anchorX={solve?.anchor_x_m}
              hipYOffsetM={solve?.hip_y_offset_m}
              floorClamp={solve?.floor_clamp}
              dzGain={solve?.dz_gain}
              legDzGain={solve?.leg_dz_gain}
              legDzMax={solve?.leg_dz_max_m}
              kinZPrior={solve?.kin_z_prior}
              kinFlipDeg={solve?.kin_flip_deg}
              reprojMaxPx={solve?.reproj_max_px}
              limbMaxStepM={solve?.limb_max_step_m}
              boneLenTol={solve?.bone_len_tol}
              kneeBlendM={solve?.knee_blend_m}
              cameras={status?.cameras}
            />
            <MemoAnthro
              segments={anthroSegments}
              source={anthroSource}
              measuring={anthroMeasuring}
              frames={anthroFrames}
              measuringDone={anthroDone}
              onManual={onManual}
              onReset={onReset}
            />
            <MemoRig rig={status?.rig ?? null} defaultOpen={activeTab === "calib"} />
          </>
        )}

        {(activeTab === "engine" || activeTab === "all") && (
          <>
            <MemoModel model={status?.model ?? null} timing={status?.timing ?? null}
                       solve={status?.solve ?? null} pose={status?.pose ?? null}
                       hardware={status?.hardware ?? null} />
            <TelemetryPanel telemetry={telemetry} timing={status?.timing ?? null} cameras={status?.cameras ?? null} />
            <MemoFiltering
              filter={status?.filter}
            />
          </>
        )}

        {(activeTab === "vr" || activeTab === "all") && (
          <VrMenuPanel vrOverlay={status?.vr_overlay} defaultOpen={true} />
        )}

        {(activeTab === "debug" || activeTab === "all") && (
          <>
            <TrackersPanel
              trackers={trackers}
              scaleM={solve?.scale_m}
              yawDeg={solve?.yaw_offset_deg}
              depthMode={solve?.depth_mode}
            />
            <DebugPanel
              telemetry={telemetry}
              patternActive={status?.debug.pattern_active ?? false}
              replay={status?.replay ?? null}
              defaultOpen={activeTab === "debug"}
            />
          </>
        )}
      </main>
      <Toasts />
      {showOverlayCfg && status?.overlay && (
        <OverlayModal
          overlay={status.overlay}
          onClose={() => setShowOverlayCfg(false)}
          onApplied={() => { /* stay open: keep tuning, toast confirms */ }}
        />
      )}
    </div>
  );
}
