import { api } from "../api";
import type { TelemetryState, TimingBlock } from "../api";
import { toast } from "../toast";
import { Fragment } from "react";
import { Panel } from "./Panel";
import { TelemetryCharts } from "./TelemetryCharts";

export function DebugPanel({
  telemetry,
  patternActive,
  collapsible = true, defaultOpen = false,
}: {
  telemetry: TelemetryState | null;
  patternActive: boolean;
  collapsible?: boolean;
  defaultOpen?: boolean;
}) {
  const n = telemetry?.records.length ?? 0;
  const last = n > 0 ? telemetry!.records[n - 1] : null;

  return (
    <Panel title="Debug" collapsible={collapsible} defaultOpen={defaultOpen}>
      <div className="row">
        <button
          onClick={() => api.debugPattern()
            .then(() => toast("test pattern started (10 s)", "ok"))
            .catch((e) => toast(String(e), "error"))}
        >
          OSC test pattern (10 s)
        </button>
        <button
          onClick={() => api.debugRecord(!(telemetry?.recording ?? false))
            .then((r) => toast(
              (r as { error?: string })?.error
                ? String((r as { error?: string }).error)
                : telemetry?.recording ? "recording stopped"
                                       : "recording started",
              (r as { error?: string })?.error ? "error" : "ok"))
            .catch((e) => toast(String(e), "error"))}
        >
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
  telemetry, timing, collapsible = true, defaultOpen = true,
}: {
  telemetry: TelemetryState | null;
  timing?: Record<string, TimingBlock> | null;
  collapsible?: boolean;
  defaultOpen?: boolean;
}) {
  const records = telemetry?.records ?? [];
  const rows: [string, TimingBlock | undefined][] = [
    ["infer (model)", timing?.infer_ms],
    ["solve", timing?.solve_ms],
    ["filter", timing?.filt_ms],
    ["osc send", timing?.osc_ms],
    ["slimevr send", timing?.slimevr_ms],
    ["steamvr send", timing?.steamvr_ms],
    ["e2e (decode→send)", timing?.e2e_ms],
  ];
  return (
    <Panel title="Telemetry" collapsible={collapsible} defaultOpen={defaultOpen}>
      <TelemetryCharts records={records} />
      <div className="sep" />
      <div className="section-title">stage timings p1/p50/p90/p99 ms</div>
      <div className="kv">
        {rows.map(([label, t]) => (
          <Fragment key={label}>
            <span>{label}</span>
            <span>
              {t ? `${t.p1} / ${t.p50} / ${t.p90} / ${t.p99} (n=${t.n})` : "—"}
            </span>
          </Fragment>
        ))}
      </div>
    </Panel>
  );
}
