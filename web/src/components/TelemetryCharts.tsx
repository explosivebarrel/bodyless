import { useEffect, useRef, useState, useMemo } from "react";
import type { CameraSlotStatus, PoseStatus, TelemetryRecord } from "../api";

interface TelemetryChartsProps {
  records: TelemetryRecord[];
  cameras?: CameraSlotStatus[] | null;
  pose?: PoseStatus | null;
}

type ChartMode = "latency" | "motion";

export function TelemetryCharts({ records, cameras, pose }: TelemetryChartsProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [windowSec, setWindowSec] = useState<number>(60);
  const [mode, setMode] = useState<ChartMode>("latency");
  const [hoverData, setHoverData] = useState<{
    x: number;
    y: number;
    record: TelemetryRecord;
    timeAgo: number;
  } | null>(null);

  // Latest record for HUD badges
  const latest = records.length > 0 ? records[records.length - 1] : null;

  // Approximate capture/render FPS from recent record timestamps
  const fps = useMemo(() => {
    if (records.length < 5) return null;
    const windowRecords = records.slice(-30);
    const dt = windowRecords[windowRecords.length - 1].t - windowRecords[0].t;
    if (dt <= 0.1) return null;
    return Math.round((windowRecords.length - 1) / dt * 10) / 10;
  }, [records]);

  // Canvas drawing effect
  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    let animId: number;

    const render = () => {
      const rect = container.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const w = Math.floor(rect.width);
      const h = 180; // comfortable height for the main profiler

      if (w <= 0 || h <= 0) return;

      if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
        canvas.width = Math.floor(w * dpr);
        canvas.height = Math.floor(h * dpr);
      }

      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, w, h);

      // Background
      ctx.fillStyle = "#11161d";
      ctx.fillRect(0, 0, w, h);

      if (records.length === 0) {
        ctx.fillStyle = "#64748b";
        ctx.font = "12px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("Waiting for telemetry stream...", w / 2, h / 2);
        ctx.restore();
        return;
      }

      const padLeft = 46;
      const padRight = 14;
      const padTop = 14;
      const padBottom = 24;
      const plotW = w - padLeft - padRight;
      const plotH = h - padTop - padBottom;

      const now = records[records.length - 1].t;
      const minT = now - windowSec;

      // Filter visible records in the current window
      const visRecords = records.filter((r) => r.t >= minT && r.t <= now);

      if (mode === "latency") {
        // Calculate max Y for auto-scale
        let maxVal = 40;
        for (const r of visRecords) {
          const e2e = r.e2e_ms ?? 0;
          const infer = r.infer_ms ?? 0;
          if (e2e > maxVal) maxVal = e2e;
          if (infer > maxVal) maxVal = infer;
        }
        maxVal = Math.min(300, Math.ceil((maxVal * 1.15) / 20) * 20);

        // Helper coordinate transforms
        const getX = (t: number) => padLeft + Math.max(0, Math.min(1, (t - minT) / windowSec)) * plotW;
        const getY = (v: number) => padTop + plotH - Math.max(0, Math.min(1, v / maxVal)) * plotH;

        // Grid lines & Y-axis labels
        ctx.lineWidth = 1;
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.font = "10px monospace";

        const ySteps = maxVal > 150 ? 50 : maxVal > 80 ? 25 : 20;
        for (let v = 0; v <= maxVal; v += ySteps) {
          const y = getY(v);
          ctx.strokeStyle = v === 0 ? "#2d3748" : "#1c2430";
          ctx.beginPath();
          ctx.moveTo(padLeft, Math.round(y) + 0.5);
          ctx.lineTo(padLeft + plotW, Math.round(y) + 0.5);
          ctx.stroke();

          ctx.fillStyle = "#64748b";
          ctx.fillText(`${v}ms`, padLeft - 6, y);
        }

        // Target budget reference lines (33.3ms for 30fps, 66.6ms for 15fps)
        if (maxVal >= 33) {
          const y33 = getY(33.3);
          ctx.save();
          ctx.setLineDash([4, 4]);
          ctx.strokeStyle = "rgba(74, 222, 128, 0.45)"; // green target
          ctx.beginPath();
          ctx.moveTo(padLeft, y33);
          ctx.lineTo(padLeft + plotW, y33);
          ctx.stroke();
          ctx.fillStyle = "rgba(74, 222, 128, 0.7)";
          ctx.textAlign = "left";
          ctx.fillText("30 FPS target (33ms)", padLeft + 6, y33 - 6);
          ctx.restore();
        }

        if (maxVal >= 66) {
          const y66 = getY(66.6);
          ctx.save();
          ctx.setLineDash([4, 4]);
          ctx.strokeStyle = "rgba(251, 146, 60, 0.4)"; // amber target
          ctx.beginPath();
          ctx.moveTo(padLeft, y66);
          ctx.lineTo(padLeft + plotW, y66);
          ctx.stroke();
          ctx.fillStyle = "rgba(251, 146, 60, 0.65)";
          ctx.textAlign = "left";
          ctx.fillText("15 FPS budget (66ms)", padLeft + 6, y66 - 6);
          ctx.restore();
        }

        // Draw layers:
        if (visRecords.length > 1) {
          // 1. E2E Area & Line
          const grad = ctx.createLinearGradient(0, padTop, 0, padTop + plotH);
          grad.addColorStop(0, "rgba(248, 113, 113, 0.28)");
          grad.addColorStop(1, "rgba(248, 113, 113, 0.01)");

          ctx.beginPath();
          ctx.moveTo(getX(visRecords[0].t), getY(0));
          visRecords.forEach((r) => {
            ctx.lineTo(getX(r.t), getY(r.e2e_ms ?? 0));
          });
          ctx.lineTo(getX(visRecords[visRecords.length - 1].t), getY(0));
          ctx.closePath();
          ctx.fillStyle = grad;
          ctx.fill();

          ctx.beginPath();
          visRecords.forEach((r, i) => {
            const x = getX(r.t);
            const y = getY(r.e2e_ms ?? 0);
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          });
          ctx.strokeStyle = "#f87171"; // Coral red
          ctx.lineWidth = 1.8;
          ctx.stroke();

          // 2. Infer (Model NN) Line
          ctx.beginPath();
          visRecords.forEach((r, i) => {
            const x = getX(r.t);
            const y = getY(r.infer_ms ?? 0);
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          });
          ctx.strokeStyle = "#c084fc"; // Lavender
          ctx.lineWidth = 1.8;
          ctx.stroke();

          // 3. Queue (Capture / Wi-Fi) Line
          ctx.beginPath();
          visRecords.forEach((r, i) => {
            const x = getX(r.t);
            const y = getY(r.queue_ms ?? 0);
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          });
          ctx.strokeStyle = "#38bdf8"; // Sky blue
          ctx.lineWidth = 1.4;
          ctx.stroke();

          // 4. Solve & Rig Line
          ctx.beginPath();
          visRecords.forEach((r, i) => {
            const x = getX(r.t);
            const y = getY(r.solve_ms ?? 0);
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          });
          ctx.strokeStyle = "#34d399"; // Emerald
          ctx.lineWidth = 1.4;
          ctx.stroke();
        }

        // X-axis time marks
        ctx.fillStyle = "#64748b";
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.font = "10px sans-serif";

        const timeSteps = windowSec >= 120 ? 30 : 15;
        for (let sec = 0; sec <= windowSec; sec += timeSteps) {
          const t = now - (windowSec - sec);
          const x = getX(t);
          const label = sec === windowSec ? "now" : `-${windowSec - sec}s`;
          ctx.fillText(label, x, padTop + plotH + 6);
        }

        // Draw crosshair hover dot & guide if user is hovering
        if (hoverData && hoverData.record) {
          const hx = getX(hoverData.record.t);
          if (hx >= padLeft && hx <= padLeft + plotW) {
            ctx.save();
            ctx.strokeStyle = "rgba(255, 255, 255, 0.4)";
            ctx.setLineDash([3, 3]);
            ctx.beginPath();
            ctx.moveTo(hx, padTop);
            ctx.lineTo(hx, padTop + plotH);
            ctx.stroke();

            // Point dots on curves
            const dots = [
              { val: hoverData.record.e2e_ms, color: "#f87171" },
              { val: hoverData.record.infer_ms, color: "#c084fc" },
              { val: hoverData.record.queue_ms, color: "#38bdf8" },
              { val: hoverData.record.solve_ms, color: "#34d399" },
            ];
            dots.forEach((d) => {
              if (d.val != null) {
                const dy = getY(d.val);
                ctx.beginPath();
                ctx.arc(hx, dy, 3.5, 0, Math.PI * 2);
                ctx.fillStyle = d.color;
                ctx.fill();
                ctx.strokeStyle = "#fff";
                ctx.lineWidth = 1.2;
                ctx.stroke();
              }
            });
            ctx.restore();
          }
        }
      } else {
        // Motion & Depth view
        let minZ = 0.5, maxZ = 3.5;
        for (const r of visRecords) {
          if (r.hip_z != null) {
            if (r.hip_z < minZ) minZ = Math.max(0, r.hip_z - 0.2);
            if (r.hip_z > maxZ) maxZ = r.hip_z + 0.2;
          }
        }

        const getX = (t: number) => padLeft + Math.max(0, Math.min(1, (t - minT) / windowSec)) * plotW;
        const getYZ = (z: number) => padTop + plotH - Math.max(0, Math.min(1, (z - minZ) / (maxZ - minZ))) * plotH;

        // Grid lines
        ctx.lineWidth = 1;
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.font = "10px monospace";
        ctx.strokeStyle = "#1c2430";

        for (let step = 0; step <= 4; step++) {
          const z = minZ + (step / 4) * (maxZ - minZ);
          const y = getYZ(z);
          ctx.beginPath();
          ctx.moveTo(padLeft, y);
          ctx.lineTo(padLeft + plotW, y);
          ctx.stroke();
          ctx.fillStyle = "#64748b";
          ctx.fillText(`${z.toFixed(1)}m`, padLeft - 6, y);
        }

        // Draw hip_z line
        if (visRecords.length > 1) {
          ctx.beginPath();
          let started = false;
          visRecords.forEach((r) => {
            if (r.hip_z != null) {
              const x = getX(r.t);
              const y = getYZ(r.hip_z);
              if (!started) {
                ctx.moveTo(x, y);
                started = true;
              } else {
                ctx.lineTo(x, y);
              }
            }
          });
          ctx.strokeStyle = "#38bdf8";
          ctx.lineWidth = 2.0;
          ctx.stroke();
        }

        // X-axis time marks
        ctx.fillStyle = "#64748b";
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.font = "10px sans-serif";
        const timeSteps = windowSec >= 120 ? 30 : 15;
        for (let sec = 0; sec <= windowSec; sec += timeSteps) {
          const t = now - (windowSec - sec);
          const x = getX(t);
          const label = sec === windowSec ? "now" : `-${windowSec - sec}s`;
          ctx.fillText(label, x, padTop + plotH + 6);
        }
      }

      ctx.restore();
    };

    animId = requestAnimationFrame(render);
    return () => cancelAnimationFrame(animId);
  }, [records, windowSec, mode, hoverData]);

  // Mouse move handler for interactive tooltip
  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas || records.length === 0) return;

    const rect = canvas.getBoundingClientRect();
    const mouseX = e.clientX - rect.left;
    const mouseY = e.clientY - rect.top;

    const padLeft = 46;
    const padRight = 14;
    const plotW = rect.width - padLeft - padRight;
    if (mouseX < padLeft || mouseX > padLeft + plotW) {
      setHoverData(null);
      return;
    }

    const now = records[records.length - 1].t;
    const minT = now - windowSec;
    const targetT = minT + ((mouseX - padLeft) / plotW) * windowSec;

    // Find closest record in time
    let closest: TelemetryRecord | null = null;
    let minDiff = Infinity;
    for (const r of records) {
      const diff = Math.abs(r.t - targetT);
      if (diff < minDiff) {
        minDiff = diff;
        closest = r;
      }
    }

    if (closest && minDiff < (windowSec / plotW) * 8) {
      setHoverData({
        x: mouseX,
        y: mouseY,
        record: closest,
        timeAgo: Math.max(0, now - closest.t),
      });
    } else {
      setHoverData(null);
    }
  };

  const handleMouseLeave = () => setHoverData(null);

  return (
    <div className="telemetry-profiler">
      {/* 1. HUD KPI Badges */}
      <div className="telemetry-hud">
        <div className="hud-badge">
          <span className="hud-label">E2E Latency</span>
          <span className={`hud-val ${latest?.e2e_ms ? (latest.e2e_ms < 45 ? "ok" : latest.e2e_ms < 85 ? "warn" : "bad") : ""}`}>
            {latest?.e2e_ms ? `${latest.e2e_ms.toFixed(1)} ms` : "—"}
          </span>
        </div>

        <div className="hud-badge">
          <span className="hud-label">Infer (NN)</span>
          <span className="hud-val purple">
            {latest?.infer_ms ? `${latest.infer_ms.toFixed(1)} ms` : "—"}
          </span>
        </div>

        <div className="hud-badge">
          <span className="hud-label">Queue</span>
          <span className="hud-val blue">
            {latest?.queue_ms ? `${latest.queue_ms.toFixed(1)} ms` : "—"}
          </span>
        </div>

        <div className="hud-badge">
          <span className="hud-label">Body Score</span>
          <span className={`hud-val ${latest?.body_score && latest.body_score >= 0.7 ? "ok" : "warn"}`}>
            {latest?.body_score != null ? `${(latest.body_score * 100).toFixed(0)}%` : "—"}
          </span>
        </div>

        <div className="hud-badge">
          <span className="hud-label">Trackers</span>
          <span className="hud-val orange">
            {latest?.trackers_sent != null ? `${latest.trackers_sent} / 8` : "—"}
          </span>
        </div>

        {cameras && cameras.length > 0 && (
          <div
            className="hud-badge"
            title="Сырой FPS захвата от драйвера каждой камеры (не зависит от motion gate и скорости нейросети)"
          >
            <span className="hud-label">Camera FPS</span>
            <span
              className={`hud-val ${
                cameras.some((c) => c.enabled && c.opened && c.fps > 0 && c.fps < (c.target_fps ?? 20) * 0.75)
                  ? "warn"
                  : "green"
              }`}
            >
              {cameras
                .filter((c) => c.enabled)
                .map((c) => (c.opened ? c.fps.toFixed(1) : "off"))
                .join(" / ")}
            </span>
          </div>
        )}

        {fps != null && (
          <div className="hud-badge" title="Фактическая частота обработки кадров в PoseWorker (при движении ограничена скоростью нейросети)">
            <span className="hud-label">Solve FPS</span>
            <span className="hud-val green">{fps.toFixed(1)}</span>
          </div>
        )}

        {latest?.emitter_hz != null && latest.emitter_hz > 0 && (
          <div className="hud-badge">
            <span className="hud-label">Output Rate</span>
            <span className="hud-val green">
              {latest.emitter_hz.toFixed(1)} Hz
              {fps && fps > 0 ? ` (${(latest.emitter_hz / fps).toFixed(1)}x)` : ""}
            </span>
          </div>
        )}

        {latest?.hip_z != null && (
          <div className="hud-badge">
            <span className="hud-label">Hip Depth</span>
            <span className="hud-val blue">{latest.hip_z.toFixed(2)} m</span>
          </div>
        )}

        {latest?.cam_skew_ms != null && (
          <div className="hud-badge" title="Разница во времени захвата кадров между камерами (меньше — точнее триангуляция в движении)">
            <span className="hud-label">Cam Skew</span>
            <span className={`hud-val ${latest.cam_skew_ms <= 45 ? "green" : latest.cam_skew_ms <= 90 ? "warn" : "bad"}`}>
              {latest.cam_skew_ms.toFixed(1)} ms
            </span>
          </div>
        )}
      </div>

      {/* 2. Toolbar & Legend */}
      <div className="profiler-toolbar">
        <div className="profiler-legend">
          {mode === "latency" ? (
            <>
              <span className="legend-item"><i style={{ background: "#f87171" }} /> E2E</span>
              <span className="legend-item"><i style={{ background: "#c084fc" }} /> Infer</span>
              <span className="legend-item"><i style={{ background: "#38bdf8" }} /> Queue</span>
              <span className="legend-item"><i style={{ background: "#34d399" }} /> Solve</span>
            </>
          ) : (
            <>
              <span className="legend-item"><i style={{ background: "#38bdf8" }} /> Hip Depth Z (m)</span>
              {pose?.fused_views != null && (
                <span className="legend-item" style={{ marginLeft: 8, color: pose.fused_views >= 2 ? "#4ade80" : "#facc15" }}>
                  fuse {pose.fused_views}v{(pose.fusion_rejected_views ?? 0) > 0 ? `(-${pose.fusion_rejected_views})` : ""} · {pose.fused_joints ?? 0}j · out:{pose.fusion_outliers ?? 0}
                  {pose.root_delta_m != null ? ` · Δ${pose.root_delta_m.toFixed(2)}m` : ""}
                  {pose.triangulated != null ? ` · 2D:${pose.triangulated}/${pose.tri_blended ?? 0}` : ""}
                  {pose.reproj_px != null ? ` · ${pose.reproj_px}px` : ""}
                </span>
              )}
            </>
          )}
        </div>

        <div className="profiler-controls">
          <div className="btn-group">
            <button
              className={`chip-btn ${mode === "latency" ? "active" : ""}`}
              onClick={() => setMode("latency")}
            >
              Latency Profiler
            </button>
            <button
              className={`chip-btn ${mode === "motion" ? "active" : ""}`}
              onClick={() => setMode("motion")}
            >
              Depth & Motion
            </button>
          </div>

          <div className="btn-group">
            {[30, 60, 120, 240].map((s) => (
              <button
                key={s}
                className={`chip-btn ${windowSec === s ? "active" : ""}`}
                onClick={() => setWindowSec(s)}
              >
                {s >= 60 ? `${s / 60}m` : `${s}s`}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* 3. Main Canvas */}
      <div className="chart-canvas-wrapper" ref={containerRef}>
        <canvas
          ref={canvasRef}
          onMouseMove={handleMouseMove}
          onMouseLeave={handleMouseLeave}
          style={{ width: "100%", height: 180, display: "block" }}
        />

        {/* Hover Tooltip */}
        {hoverData && (
          <div
            className="profiler-tooltip"
            style={{
              left: Math.min(hoverData.x + 12, (containerRef.current?.clientWidth || 300) - 170),
              top: Math.max(10, hoverData.y - 70),
            }}
          >
            <div className="tooltip-time">-{hoverData.timeAgo.toFixed(1)}s ago</div>
            {mode === "latency" ? (
              <div className="tooltip-kv">
                <span style={{ color: "#f87171" }}>E2E:</span>
                <b>{hoverData.record.e2e_ms?.toFixed(1) ?? "—"} ms</b>
                <span style={{ color: "#c084fc" }}>Infer:</span>
                <b>{hoverData.record.infer_ms?.toFixed(1) ?? "—"} ms</b>
                {hoverData.record.det_ms != null && (
                  <>
                    <span style={{ color: "#94a3b8", paddingLeft: 6 }}>└ det:</span>
                    <small>{hoverData.record.det_ms.toFixed(1)} ms</small>
                  </>
                )}
                {hoverData.record.pose_ms != null && (
                  <>
                    <span style={{ color: "#94a3b8", paddingLeft: 6 }}>└ pose:</span>
                    <small>{hoverData.record.pose_ms.toFixed(1)} ms</small>
                  </>
                )}
                <span style={{ color: "#38bdf8" }}>Queue:</span>
                <b>{hoverData.record.queue_ms?.toFixed(1) ?? "—"} ms</b>
                <span style={{ color: "#34d399" }}>Solve:</span>
                <b>{hoverData.record.solve_ms?.toFixed(1) ?? "—"} ms</b>
                {hoverData.record.pred_ms != null && (
                  <>
                    <span style={{ color: "#a7f3d0", paddingLeft: 6 }}>└ pred:</span>
                    <small>{hoverData.record.pred_ms.toFixed(2)} ms</small>
                  </>
                )}
                {hoverData.record.interp_ms != null && (
                  <>
                    <span style={{ color: "#a7f3d0", paddingLeft: 6 }}>└ interp:</span>
                    <small>{hoverData.record.interp_ms.toFixed(2)} ms</small>
                  </>
                )}
                <span style={{ color: "#94a3b8" }}>Score:</span>
                <b>{hoverData.record.body_score != null ? `${(hoverData.record.body_score * 100).toFixed(0)}%` : "—"}</b>
              </div>
            ) : (
              <div className="tooltip-kv">
                <span style={{ color: "#38bdf8" }}>Hip Depth:</span>
                <b>{hoverData.record.hip_z?.toFixed(3) ?? "—"} m</b>
                <span style={{ color: "#34d399" }}>Hip Height:</span>
                <b>{hoverData.record.hip_y?.toFixed(3) ?? "—"} m</b>
                <span style={{ color: "#f87171" }}>Body Score:</span>
                <b>{hoverData.record.body_score != null ? `${(hoverData.record.body_score * 100).toFixed(0)}%` : "—"}</b>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
