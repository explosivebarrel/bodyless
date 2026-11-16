import { useEffect, useRef } from "react";
import type { Tracker } from "../api";

const COLORS: Record<string, string> = {
  hip: "#ff4444",
  chest: "#ffaa00",
  r_foot: "#44ff44",
  l_foot: "#44ffaa",
  r_knee: "#44aaff",
  l_knee: "#aa88ff",
};

/** Isometric view: floor grid, real camera position, skeleton with edges. */
export function IsoView({ trackers }: { trackers: Tracker[] }) {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    const dpr = window.devicePixelRatio || 1;
    const W = 360, H = 330;
    if (cv.width !== W * dpr || cv.height !== H * dpr) {
      cv.width = W * dpr;
      cv.height = H * dpr;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    const scale = 55;
    const cx = W / 2;
    const floorY = H - 45;
    const A = Math.PI / 4;
    const ca = Math.cos(A), sa = Math.sin(A);
    const proj = (x: number, y: number, z: number): [number, number] => {
      const ex = x * ca + z * sa;
      const ez = z * ca - x * sa;
      return [cx + ex * scale, floorY - y * scale * 0.85 + ez * scale * 0.35];
    };

    // floor grid 0.5 m
    ctx.strokeStyle = "#2c2c2c";
    ctx.lineWidth = 1;
    for (let g = -2; g <= 2; g += 0.5) {
      let a = proj(g, 0, -2), b = proj(g, 0, 2);
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
      a = proj(-2, 0, g); b = proj(2, 0, g);
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    }

    // camera at its real world position (0, 1.2, 0)
    const cp = proj(0, 1.2, 0);
    ctx.fillStyle = "#4488ff";
    ctx.fillRect(cp[0] - 12, cp[1] - 5, 24, 10);
    ctx.fillText("camera", cp[0] - 18, cp[1] - 9);

    const byName: Record<string, Tracker> = {};
    for (const t of trackers) byName[t.name] = t;

    // skeleton edges
    ctx.lineWidth = 3;
    ctx.strokeStyle = "#9ad";
    const edges: [string, string][] = [
      ["hip", "chest"],
      ["hip", "r_knee"], ["r_knee", "r_foot"],
      ["hip", "l_knee"], ["l_knee", "l_foot"],
    ];
    for (const [a, b] of edges) {
      if (!byName[a] || !byName[b]) continue;
      const pa = proj(byName[a].x, byName[a].y, byName[a].z);
      const pb = proj(byName[b].x, byName[b].y, byName[b].z);
      ctx.beginPath(); ctx.moveTo(pa[0], pa[1]); ctx.lineTo(pb[0], pb[1]); ctx.stroke();
    }
    ctx.lineWidth = 1;

    const colors: Record<string, string> = {
      hip: "#ff4444", chest: "#ffaa00", r_foot: "#44ff44",
      l_foot: "#44ffaa", r_knee: "#44aaff", l_knee: "#aa88ff",
    };
    for (const t of trackers) {
      const [x, y] = proj(t.x, t.y, t.z);
      ctx.fillStyle = colors[t.name] || "#fff";
      ctx.beginPath(); ctx.arc(x, y, 6, 0, 7); ctx.fill();
      ctx.fillStyle = "#ddd";
      ctx.fillText(t.name, x + 8, y + 3);
    }
  }, [trackers]);

  return (
    <canvas
      ref={ref}
      style={{ width: 360, height: 330, background: "#181818", borderRadius: 6 }}
    />
  );
}
