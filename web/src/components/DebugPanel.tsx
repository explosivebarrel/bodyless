import { api } from "../api";
import type { CameraSlotStatus, PoseStatus, ReplayClip, ReplayStatus, TelemetryState, TimingBlock } from "../api";
import { toast } from "../toast";
import { Fragment, memo, useEffect, useState } from "react";
import { Panel } from "./Panel";
import { TelemetryCharts } from "./TelemetryCharts";

/** memo: props are stable between 5 Hz telemetry batches (the App builds
 * the telemetry object with useMemo) — status frames skip this panel. */
export const DebugPanel = memo(function DebugPanel({
  telemetry,
  patternActive,
  replay,
  collapsible = true, defaultOpen = false,
}: {
  telemetry: TelemetryState | null;
  patternActive: boolean;
  replay?: ReplayStatus | null;
  collapsible?: boolean;
  defaultOpen?: boolean;
}) {
  const n = telemetry?.records.length ?? 0;
  const last = n > 0 ? telemetry!.records[n - 1] : null;
  const [clips, setClips] = useState<ReplayClip[]>([]);
  const [selectedClip, setSelectedClip] = useState<string>("");
  const [busy, setBusy] = useState(false);

  const refreshClips = () => {
    api.replayStatus()
      .then((r) => {
        setClips(r.clips ?? []);
        if (r.clips?.length && !r.clips.some((c) => c.name === selectedClip)) {
          setSelectedClip(r.clips[0].name);
        }
      })
      .catch(() => undefined);
  };

  useEffect(() => {
    refreshClips();
  }, [replay?.recording, replay?.replaying]);

  return (
    <Panel title="Debug & Replay" collapsible={collapsible} defaultOpen={defaultOpen}>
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
          Telemetry Log: {telemetry?.recording ? "on" : "off"}
        </button>
      </div>
      <div className="sep" />
      <div className="section-title">Video Record &amp; Replay (Multi-Cam)</div>
      <div className="row" style={{ gap: 6, flexWrap: "wrap", alignItems: "center" }}>
        {!replay?.recording ? (
          <button
            className="chip"
            disabled={busy || Boolean(replay?.replaying)}
            onClick={() => {
              setBusy(true);
              api.replayRecordStart(15)
                .then((r) => {
                  if (r.error) toast(r.error, "error");
                  else toast(`Recording 15s clip: ${r.clip}`, "ok");
                })
                .catch((e) => toast(String(e), "error"))
                .finally(() => setBusy(false));
            }}
            title="Записать 15 секунд синхронного видео со всех активных камер в debug/replays/"
          >
            ⏺ Record 15s Clip
          </button>
        ) : (
          <button
            className="chip on"
            disabled={busy}
            onClick={() => {
              setBusy(true);
              api.replayRecordStop()
                .then(() => {
                  toast("Recording saved", "ok");
                  refreshClips();
                })
                .catch((e) => toast(String(e), "error"))
                .finally(() => setBusy(false));
            }}
          >
            ⏹ Stop ({replay.record_elapsed_s.toFixed(1)}s · {replay.record_frames}f)
          </button>
        )}

        {clips.length > 0 && (
          <>
            <select
              value={selectedClip}
              onChange={(e) => setSelectedClip(e.target.value)}
              disabled={busy || Boolean(replay?.replaying)}
            >
              {clips.map((c) => (
                <option key={c.name} value={c.name}>
                  {c.name} ({c.duration_s}s · {c.slots.length} cam · {c.fps} fps)
                </option>
              ))}
            </select>
            {!replay?.replaying ? (
              <>
                <button
                  className="chip"
                  disabled={busy || Boolean(replay?.recording) || !selectedClip}
                  onClick={() => {
                    setBusy(true);
                    api.replayStart(selectedClip)
                      .then((r) => toast(`Replaying ${r.clip} (${r.frames} frames)`, "ok"))
                      .catch((e) => toast(String(e), "error"))
                      .finally(() => setBusy(false));
                  }}
                >
                  ▶ Replay
                </button>
                <button
                  className="chip"
                  disabled={busy || !selectedClip}
                  onClick={() => {
                    api.replayDelete(selectedClip)
                      .then(() => {
                        toast(`Deleted ${selectedClip}`, "ok");
                        refreshClips();
                      })
                      .catch((e) => toast(String(e), "error"));
                  }}
                  title="Удалить выбранный клип"
                >
                  🗑
                </button>
              </>
            ) : (
              <>
                <button
                  className="chip"
                  onClick={() => api.replayPause().catch((e) => toast(String(e), "error"))}
                >
                  {replay.paused ? "▶ Resume" : "⏸ Pause"}
                </button>
                <button
                  className="chip on"
                  disabled={busy}
                  onClick={() => {
                    setBusy(true);
                    api.replayStop()
                      .then(() => toast("Returned to live cameras", "ok"))
                      .catch((e) => toast(String(e), "error"))
                      .finally(() => setBusy(false));
                  }}
                >
                  ⏹ Back to Live ({replay.frame_idx}/{replay.total_frames})
                </button>
              </>
            )}
          </>
        )}
      </div>
      {replay?.replaying && (
        <div className="warn" style={{ marginTop: 6 }}>
          REPLAY MODE ACTIVE: {replay.active_clip} — живые камеры временно заменены записью.
        </div>
      )}
      <div className="hint" style={{ marginTop: 6 }}>
        Запишите 10–15 сек движений, нажмите Replay и меняйте модели, фильтры или солвер без повторного вставания перед камерами.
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
  telemetry, timing, cameras, pose, collapsible = true, defaultOpen = true,
}: {
  telemetry: TelemetryState | null;
  timing?: Record<string, TimingBlock> | null;
  cameras?: CameraSlotStatus[] | null;
  pose?: PoseStatus | null;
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
    ["vmt send", timing?.vmt_ms],
    ["openvr native", timing?.openvr_native_ms],
    ["e2e (decode→send)", timing?.e2e_ms],
  ];
  return (
    <Panel title="Telemetry" collapsible={collapsible} defaultOpen={defaultOpen}>
      <TelemetryCharts records={records} cameras={cameras} />
      {pose && (pose.fused_views != null || pose.triangulated != null) && (
        <>
          <div className="sep" />
          <div className="section-title">3d pose fusion &amp; multicam</div>
          <div className="calib-metrics" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(115px, 1fr))", marginBottom: 8 }}>
            <div className="calib-metric">
              <span>Fused views</span>
              <strong style={{ color: (pose.fused_views ?? 0) >= 2 ? "#4ade80" : "#facc15" }}>
                {pose.fused_views ?? "—"}{(pose.fusion_rejected_views ?? 0) > 0 ? ` (-${pose.fusion_rejected_views})` : ""}
              </strong>
            </div>
            <div className="calib-metric">
              <span>Fused joints</span>
              <strong>{pose.fused_joints ?? "—"}</strong>
            </div>
            <div className="calib-metric">
              <span>Outliers dropped</span>
              <strong style={{ color: (pose.fusion_outliers ?? 0) > 0 ? "#fb923c" : undefined }}>
                {pose.fusion_outliers ?? 0}
              </strong>
            </div>
            <div className="calib-metric">
              <span>Root Δ (cam1↔0)</span>
              <strong style={{ color: pose.root_delta_m != null ? (pose.root_delta_m <= 0.25 ? "#4ade80" : pose.root_delta_m <= 0.55 ? "#facc15" : "#fb923c") : undefined }}>
                {pose.root_delta_m != null ? `${pose.root_delta_m.toFixed(2)} m` : "—"}
              </strong>
            </div>
            <div className="calib-metric">
              <span>2D triang / blend</span>
              <strong>{pose.triangulated ?? "—"} / {pose.tri_blended ?? 0}</strong>
            </div>
            <div className="calib-metric">
              <span>Reproj / skew</span>
              <strong>
                {pose.reproj_px != null ? `${pose.reproj_px} px` : "—"}
                {pose.cam_skew_ms != null ? ` · ${Math.round(pose.cam_skew_ms)} ms` : ""}
              </strong>
            </div>
          </div>
        </>
      )}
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
  && a.pose?.fused_views === b.pose?.fused_views
  && a.pose?.fusion_rejected_views === b.pose?.fusion_rejected_views
  && a.pose?.fused_joints === b.pose?.fused_joints
  && a.pose?.fusion_outliers === b.pose?.fusion_outliers
  && a.pose?.root_delta_m === b.pose?.root_delta_m
  && a.pose?.triangulated === b.pose?.triangulated
  && a.pose?.tri_blended === b.pose?.tri_blended
  && a.pose?.reproj_px === b.pose?.reproj_px
  && a.pose?.cam_skew_ms === b.pose?.cam_skew_ms
  && a.collapsible === b.collapsible
  && a.defaultOpen === b.defaultOpen);
