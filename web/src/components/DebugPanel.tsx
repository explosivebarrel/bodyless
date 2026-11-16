import { api } from "../api";
import type { Status, TelemetryState } from "../api";
import { Panel } from "./Panel";
import { TelemetryCharts } from "./TelemetryCharts";

export function DebugPanel({
  telemetry,
  patternActive,
}: {
  telemetry: TelemetryState | null;
  patternActive: boolean;
}) {
  const n = telemetry?.records.length ?? 0;
  const last = n > 0 ? telemetry!.records[n - 1] : null;

  return (
    <Panel title="Debug">
      <div className="row">
        <button
          onClick={() => api.debugPattern().then(() => undefined).catch(() => undefined)}
        >
          OSC test pattern (10 s)
        </button>
        <button onClick={() => api.debugRecord(!(telemetry?.recording ?? false))}>
          Record: {telemetry?.recording ? "on" : "off"}
        </button>
      </div>
      <div className="hint">
        Test pattern moves the trackers synthetically — if VRChat shows the
        motion, the OSC chain works and any remaining issue is in the solve
        stage. Record writes debug/telemetry.jsonl for offline analysis.
      </div>
      <div className="kv">
        <span>records</span>
        <span>{n}</span>
        <span>last gate</span>
        <span>{last?.gate ?? "—"}</span>
        <span>last body_score</span>
        <span>{last?.body_score ?? "—"}</span>
      </div>
      {patternActive && <div className="ok">TEST PATTERN ACTIVE</div>}
    </Panel>
  );
}

export function TelemetryPanel({
  telemetry,
}: {
  telemetry: TelemetryState | null;
}) {
  const records = telemetry?.records ?? [];
  return (
    <Panel title="Telemetry">
      <TelemetryCharts records={records} />
    </Panel>
  );
}

// re-export api so panels that mutate can do so without extra imports
export { api };
export type { Status };
