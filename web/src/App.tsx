import { CameraPanel } from "./components/CameraPanel";
import { IsoView } from "./components/IsoView";
import { CalibrationPanel } from "./components/CalibrationPanel";
import { AnthroPanel } from "./components/AnthroPanel";
import { DebugPanel, TelemetryPanel } from "./components/DebugPanel";
import { Panel } from "./components/Panel";
import { api } from "./api";
import { useJsonPoll } from "./hooks";
import type { Status, TelemetryState, AnthroState, ResolutionState } from "./api";

export default function App() {
  const { data: status, up } = useJsonPoll<Status>("/api/status", 500);
  const { data: resolution } = useJsonPoll<ResolutionState>(
    "/api/camera/resolution", 2000
  );
  const { data: telemetry } = useJsonPoll<TelemetryState>(
    "/api/debug/telemetry", 1000
  );
  const { data: anthro } = useJsonPoll<AnthroState>("/api/anthro", 1500);

  const pose = status?.pose;
  const solve = status?.solve;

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
      </header>

      <main>
        <div className="col wide">
          <CameraPanel
            status={status}
            resolution={resolution}
            onMirror={(v) => api.setMirror(v).catch(() => undefined)}
            onResolution={(w, h) => api.setResolution(w, h).catch(() => undefined)}
          />
          <CalibrationPanel height={solve?.user_height_m} />
        </div>

        <div className="col">
          <Panel title="Skeleton (isometric)">
            <IsoView trackers={pose?.trackers ?? []} />
            <div className="hint">
              mirrored self-view: your left = canvas left; walk toward the
              camera icon to test depth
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
