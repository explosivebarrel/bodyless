import { useEffect, useRef, useState } from "react";
import { CameraPanel } from "./components/CameraPanel";
import { IsoView } from "./components/IsoView";
import { CalibrationPanel } from "./components/CalibrationPanel";
import { AnthroPanel } from "./components/AnthroPanel";
import { DebugPanel, TelemetryPanel } from "./components/DebugPanel";
import { Panel } from "./components/Panel";
import { api } from "./api";
import { useStatusSocket } from "./hooks";
import type {
  Status, TelemetryRecord, TelemetryState, AnthroState, ResolutionState,
} from "./api";

const TEL_BUFFER_MAX = 900;

export default function App() {
  // `up` must come from the socket state, not `status !== null`: data keeps
  // the last payload after a disconnect, which froze the "server online" chip
  const { data: status, up } = useStatusSocket<Status>("/ws/status");

  // telemetry arrives incrementally over the same socket (only unseen seqs);
  // the client keeps the rolling buffer the charts render
  const [telRecords, setTelRecords] = useState<TelemetryRecord[]>([]);
  const lastSeq = useRef(0);
  useEffect(() => {
    const inc = status?.telemetry;
    if (!inc || inc.records.length === 0) return;
    const fresh = inc.records.filter((r) => (r.seq ?? 0) > lastSeq.current);
    lastSeq.current = Math.max(
      lastSeq.current, ...inc.records.map((r) => r.seq ?? 0),
    );
    if (fresh.length > 0) {
      setTelRecords((prev) => [...prev, ...fresh].slice(-TEL_BUFFER_MAX));
    }
  }, [status]);

  const pose = status?.pose;
  const solve = status?.solve;

  const resolution: ResolutionState | null = status
    ? {
        requested: status.camera.requested,
        actual: [status.camera.width, status.camera.height],
        aspect: status.camera.width && status.camera.height
          ? Math.round((status.camera.width / status.camera.height) * 1000) / 1000
          : null,
      }
    : null;
  const telemetry: TelemetryState = {
    records: telRecords,
    recording: status?.telemetry.recording ?? false,
  };
  const anthro: AnthroState | null = status?.anthro ?? null;

  return (
    <div className="app">
      <header>
        <span className="brand">MLBodyTracking</span>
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
        <span
          className="chip"
          style={{
            borderColor: status?.slimevr?.connected ? "#4caf50" : "#777",
            color: status?.slimevr?.connected ? "#a5d6a7" : "#aaa",
          }}
        >
          {status?.slimevr?.enabled
            ? (status.slimevr.connected ? "SlimeVR: Connected"
                                        : "SlimeVR: Offline")
            : ""}
        </span>
        {status?.slimevr?.enabled && (
          <button className="chip" title="re-handshake with SlimeVR Server"
                  onClick={() => api.slimevrReconnect().catch(() => undefined)}>
            ↻
          </button>
        )}
        {status?.steamvr?.enabled && (
          <>
            <span
              className="chip"
              style={{
                borderColor: status?.steamvr?.connected ? "#4caf50" : "#777",
                color: status?.steamvr?.connected ? "#a5d6a7" : "#aaa",
              }}
            >
              {status?.steamvr?.connected ? "SteamVR: Connected" : "SteamVR: Offline"}
            </span>
            <button className="chip" title="re-initialize the SteamVR driver trackers"
                    onClick={() => api.steamvrReconnect().catch(() => undefined)}>
              ↻
            </button>
          </>
        )}
      </header>

      <main>
        <div className="col wide">
          <CameraPanel
            status={status}
            resolution={resolution}
            onMirror={(v) => api.setMirror(v).catch(() => undefined)}
            onResolution={(w, h) => api.setResolution(w, h).catch(() => undefined)}
          />
          <CalibrationPanel height={solve?.user_height_m} steamvr={status?.steamvr}
                            solve={solve} />
        </div>

        <div className="col">
          <Panel title="Skeleton (isometric)">
            <IsoView trackers={pose?.trackers ?? []} />
            <div className="hint">
              view orbits around the camera↔person midpoint; yellow = tracker
              forward, green = tracker up; walk toward the camera icon to
              test depth
            </div>
          </Panel>
          <TelemetryPanel telemetry={telemetry} />
          <DebugPanel telemetry={telemetry} patternActive={status?.debug.pattern_active ?? false} />
          <AnthroPanel
            anthro={anthro}
            onManual={(segs) => api.anthroManual(segs).catch(() => undefined)}
            onReset={() => api.anthroReset().catch(() => undefined)}
          />
          <div className="panel">
            <div className="panel-title">Trackers</div>
            <table className="segments">
              <tbody>
                {(pose?.trackers ?? []).map((t) => (
                  <tr key={t.name}>
                    <td>{t.name}</td>
                    <td>{t.x.toFixed(3)}</td>
                    <td>{t.y.toFixed(3)}</td>
                    <td>{t.z.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="hint">
              {solve
                ? `scale ${solve.scale_m} · yaw ${solve.yaw_offset_deg}° · depth ${solve.depth_mode}`
                : ""}
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}
