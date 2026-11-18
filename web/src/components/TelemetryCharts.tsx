import type { TelemetryRecord } from "../api";

/** Mini sparkline cards, one per metric — the single huge chart was
 * unreadable (three unrelated scales overlaid, half a screen tall). Each
 * card: title + last value + its own scale; time-based x when the record
 * carries ts (index-based fallback for old buffered records). Cards with
 * no data stay hidden. */

interface Metric {
  key: string;
  label: string;
  lo: number;
  hi: number;
  color: string;
  unit?: string;
  digits?: number;
}

const METRICS: Metric[] = [
  { key: "body_score", label: "body score", lo: 0, hi: 1, color: "#3c8",
    digits: 2 },
  { key: "trackers_sent", label: "trackers sent", lo: 0, hi: 8,
    color: "#f80" },
  { key: "hip_z", label: "hip depth", lo: -1, hi: 3, color: "#48f",
    unit: " m", digits: 2 },
  { key: "infer_ms", label: "infer", lo: 0, hi: 120, color: "#c8f",
    unit: " ms", digits: 1 },
  { key: "e2e_ms", label: "e2e", lo: 0, hi: 150, color: "#f66",
    unit: " ms", digits: 1 },
];

const W = 240, H = 56;
// fixed window: right edge = newest record, left = WINDOW_S ago — the
// chart holds still and data slides left; normalizing to the buffered
// range made everything rescale on every flush ("плывут")
const WINDOW_S = 240;

function MiniChart({ m, records }: { m: Metric; records: TelemetryRecord[] }) {
  const pts: { x: number; v: number }[] = [];
  // decimate: the chart is 240px wide — >180 points are invisible anyway,
  // and every extra point is a path-string segment rebuilt per render
  const step = Math.max(1, Math.ceil(records.length / 180));
  // Telemetry.record stamps wall-clock t on every record
  const t1 = records[records.length - 1]?.t;
  const timed = t1 != null;
  records.forEach((r, i) => {
    if (i % step !== 0 && i !== records.length - 1) return;
    const v = (r as unknown as Record<string, number | undefined>)[m.key];
    if (v == null) return;
    if (timed) {
      const age = Number(t1) - r.t;
      if (age > WINDOW_S) return; // older than the window — clip
      pts.push({ x: W - (age / WINDOW_S) * W, v });
    } else {
      pts.push({ x: (i / Math.max(records.length - 1, 1)) * W, v });
    }
  });
  if (pts.length === 0) return null; // metric not flowing — no empty card
  const last = pts[pts.length - 1].v;
  const path = pts
    .map((p, i) => {
      const y = H - 6 - ((p.v - m.lo) / (m.hi - m.lo)) * (H - 12);
      const yy = Math.max(2, Math.min(H - 2, y));
      return (i === 0 ? "M" : "L") + p.x.toFixed(1) + " " + yy.toFixed(1);
    })
    .join(" ");
  return (
    <div className="mini-chart">
      <div className="mini-head">
        <span className="hint">{m.label}</span>
        <span style={{ color: m.color }}>
          {last.toFixed(m.digits ?? 1)}{m.unit ?? ""}
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" height={H}
           preserveAspectRatio="none"
           style={{ background: "#14181d", borderRadius: 5,
                    display: "block" }}>
        <line x1={0} y1={H / 2} x2={W} y2={H / 2} stroke="#1e252c" />
        <path d={path} stroke={m.color} fill="none" strokeWidth="1.5" />
      </svg>
    </div>
  );
}

export function TelemetryCharts({ records }: { records: TelemetryRecord[] }) {
  return (
    <>
      <div className="charts-grid">
        {METRICS.map((m) => (
          <MiniChart key={m.key} m={m} records={records} />
        ))}
      </div>
      <div className="hint" style={{ marginTop: 4 }}>
        last ~4 min · one card per metric
      </div>
    </>
  );
}
