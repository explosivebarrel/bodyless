import { api } from "../api";
import type { CameraSlotStatus, TelemetryState, TimingBlock } from "../api";
import { toast } from "../toast";
import { Fragment, memo } from "react";
import { Panel } from "./Panel";
import { TelemetryCharts } from "./TelemetryCharts";

/** memo: props are stable between 5 Hz telemetry batches (the App builds
 * the telemetry object with useMemo) — status frames skip this panel. */
export const DebugPanel = memo(function DebugPanel({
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
});

/** memo: status frames arrive at 20 Hz and the server rebuilds the timing
 * object every frame — without the comparator the charts re-render at 20 Hz
 * over the whole ring buffer (the UI jank source). Records are stable
 * between 5 Hz coalesced batches, timing only matters when values change. */
export const TelemetryPanel = memo(function TelemetryPanel({
  telemetry, timing, cameras, collapsible = true, defaultOpen = true,
}: {
  telemetry: TelemetryState | null;
  timing?: Record<string, TimingBlock> | null;
  cameras?: CameraSlotStatus[] | null;
  collapsible?: boolean;
  defaultOpen?: boolean;
}) {
  const records = telemetry?.records ?? [];
  const rows: [string, TimingBlock | undefined][] = [
    ["queue (capture handoff)", timing?.queue_ms],
    ["det (2D person box)", timing?.det_ms],
    ["pose (regressor NN)", timing?.pose_ms],
    ["infer (model total)", timing?.infer_ms],
    ["solve (skeleton & rig)", timing?.solve_ms],
    ["filter (OneEuro)", timing?.filt_ms],
    ["pred (motion predict)", timing?.pred_ms],
    ["interp (high-rate sample)", timing?.interp_ms],
    ["draw overlay", timing?.draw_ms],
    ["osc send", timing?.osc_ms],
    ["slimevr send", timing?.slimevr_ms],
    ["steamvr send", timing?.steamvr_ms],
    ["e2e (decode→send)", timing?.e2e_ms],
  ];
  return (
    <Panel title="Telemetry" collapsible={collapsible} defaultOpen={defaultOpen}>
      <TelemetryCharts records={records} cameras={cameras} />
      <div className="sep" />
      <div className="section-title">stage timings (p1 / p50 / p90 / p99 ms)</div>
      <div className="timings-table">
        <div className="timings-header">
          <span>STAGE</span>
          <span>P1</span>
          <span className="col-p50">P50 (MED)</span>
          <span>P90</span>
          <span>P99</span>
          <span className="samples">SAMPLES</span>
        </div>
        {rows.map(([label, t]) => (
          <div key={label} className="timings-row">
            <span className="stage-name">{label}</span>
            <span className="stage-num">{t ? t.p1.toFixed(1) : "—"}</span>
            <span className={`stage-num p50 ${t && t.p50 > 33 ? "warn" : ""}`}>
              {t ? t.p50.toFixed(1) : "—"}
            </span>
            <span className="stage-num">{t ? t.p90.toFixed(1) : "—"}</span>
            <span className={`stage-num p99 ${t && t.p99 > 66 ? "bad" : ""}`}>
              {t ? t.p99.toFixed(1) : "—"}
            </span>
            <span className="stage-num samples">{t ? t.n : "—"}</span>
          </div>
        ))}
      </div>
    </Panel>
  );
}, (a, b) =>
  a.telemetry === b.telemetry
  && JSON.stringify(a.timing) === JSON.stringify(b.timing)
  && (a.cameras ?? []).map((c) => `${c.slot}:${c.enabled}:${c.opened}:${c.fps}:${c.target_fps ?? ""}`).join("|")
     === (b.cameras ?? []).map((c) => `${c.slot}:${c.enabled}:${c.opened}:${c.fps}:${c.target_fps ?? ""}`).join("|")
  && a.collapsible === b.collapsible
  && a.defaultOpen === b.defaultOpen);
