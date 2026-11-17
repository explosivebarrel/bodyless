import type { TelemetryRecord } from "../api";

/** SVG curves: body_score (0..1), trackers_sent (0..6), hip_z (-1..3). */
export function TelemetryCharts({ records }: { records: TelemetryRecord[] }) {
  const W = 420, H = 150;
  const curves: { key: string; lo: number; hi: number; color: string; label: string }[] = [
    { key: "body_score", lo: 0, hi: 1, color: "#3c8", label: "body_score" },
    { key: "trackers_sent", lo: 0, hi: 6, color: "#f80", label: "sent" },
    { key: "hip_z", lo: -1, hi: 3, color: "#48f", label: "hip_z" },
  ];

  const n = records.length;
  const path = (key: string, lo: number, hi: number): string => {
    let d = "";
    let started = false;
    records.forEach((r, i) => {
      const v = (r as unknown as Record<string, number | undefined>)[key];
      if (v == null) return;
      const x = (i / Math.max(n - 1, 1)) * W;
      const y = H - 8 - ((v - lo) / (hi - lo)) * (H - 16);
      d += (started ? "L" : "M") + x.toFixed(1) + " " + y.toFixed(1) + " ";
      started = true;
    });
    return d;
  };

  return (
    <div>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        width="100%"
        style={{ background: "#181818", borderRadius: 6, display: "block" }}
      >
        <line x1={0} y1={H / 2} x2={W} y2={H / 2} stroke="#222" />
        {curves.map((c) => (
          <path key={c.key} d={path(c.key, c.lo, c.hi)} stroke={c.color} fill="none" />
        ))}
      </svg>
      <div className="legend">
        {curves.map((c) => (
          <span key={c.key} style={{ color: c.color }}>
            ■ {c.label}
          </span>
        ))}
        <span className="hint">last ~4 min</span>
      </div>
    </div>
  );
}
