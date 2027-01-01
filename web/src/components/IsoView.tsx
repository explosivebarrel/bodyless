import { useEffect, useRef, useState } from "react";
import { Icon } from "./Icon";
import type { CameraSlotStatus, OverlayStyle, SecondaryCameraStatus, SkeletonState, Tracker } from "../api";

const SLOT_COLORS = ["#22d3ee", "#f59e0b", "#e879f9", "#38bdf8", "#facc15"];

const COLORS: Record<string, string> = {
  hip: "#f97316", chest: "#facc15", r_foot: "#2dd4bf", l_foot: "#38bdf8",
  r_knee: "#60a5fa", l_knee: "#a78bfa", r_ankle: "#67e8f9", l_ankle: "#f472b6",
  r_elbow: "#fbbf24", l_elbow: "#e879f9",
};

const AXES_LEN = 0.18; // meters

const clamp = (v: number, lo: number, hi: number) =>
  Math.min(hi, Math.max(lo, v));

function quatToMat(qx: number, qy: number, qz: number, qw: number) {
  const x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
  const xx = qx * x2, xy = qx * y2, xz = qx * z2;
  const yy = qy * y2, yz = qy * z2, zz = qz * z2;
  const wx = qw * x2, wy = qw * y2, wz = qw * z2;
  return [
    [1 - (yy + zz), xy - wz, xz + wy],
    [xy + wz, 1 - (xx + zz), yz - wx],
    [xz - wy, yz + wx, 1 - (xx + yy)],
  ];
}

/** Isometric view: orbit camera (drag), zoom (wheel), two pivot modes —
 * "anchor": fixed midpoint between the camera and the configured expected
 * person position (stable frame); "skeleton": follows the live hip (the
 * view moves with the body — for close-up inspection). Optional tracker
 * axes (yellow = tracker forward, green = tracker up).
 *
 * Scene frame (camera-centric, matches the solver's world output):
 * camera ground projection at the origin, camera eye at the configured
 * height with the configured tilt, anchor on the floor at the configured
 * distance. All geometry comes from the solve block — nulls fall back to
 * defaults instead of poisoning the math with NaN. */
export function IsoView({
  trackers, skeleton, anchorM, anchorX, camHeight, hipHeight, camPitch, camRoll, yawDeg,
  yawRotates, anchorRelative, mirrorTrackers, overlay, fovDeg, aspect, secondaryCamera, cameras, onGear,
}: {
  trackers: Tracker[];
  skeleton?: SkeletonState | null;
  anchorM?: number | null;
  anchorX?: number | null;
  camHeight?: number | null;
  hipHeight?: number | null;
  camPitch?: number | null;
  camRoll?: number | null;
  yawDeg?: number | null;
  yawRotates?: boolean | null;
  anchorRelative?: boolean | null;
  mirrorTrackers?: boolean | null;
  overlay?: OverlayStyle | null;
  fovDeg?: number | null;
  aspect?: number | null;
  secondaryCamera?: SecondaryCameraStatus | null;
  cameras?: CameraSlotStatus[] | null;
  onGear?: () => void;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  // full panel width: the canvas is measured and redrawn on resize —
  // a fixed 360px canvas in a ~600px panel wasted half the block
  const [size, setSize] = useState({ w: 360, h: 330 });
  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const w = Math.floor(entries[0].contentRect.width);
      if (w > 50) {
        setSize({ w, h: Math.round(Math.min(480, Math.max(300, w * 0.72))) });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const [yaw, setYaw] = useState(Math.PI * 0.78);
  const [pitch, setPitch] = useState(0.45);
  const [zoom, setZoom] = useState(1);
  const [axes, setAxes] = useState(true);
  const [pivotMode, setPivotMode] = useState<"anchor" | "skeleton">("anchor");
  const drag = useRef<{ x: number; y: number } | null>(null);
  // scene geometry: null-safe (mesh strategy serves config values, but a
  // fresh boot may still report null for a frame or two)
  const CAM = { x: 0, y: camHeight ?? 1.2, z: 0 };
  const ANCHOR_M = anchorM && anchorM > 0.2 ? anchorM : 2.5;
  const ANCHOR_X = anchorX ?? 0;
  const PITCH = ((camPitch ?? 0) * Math.PI) / 180;
  const ROLL = ((camRoll ?? 0) * Math.PI) / 180;
  // the yaw calibration rotates the OUTPUT positions/orientations (VRChat
  // facing); this view shows the camera frame, so undo it for display
  const YAW = ((yawDeg ?? 0) * Math.PI) / 180;

  // non-passive wheel handler: the page must not scroll while zooming
  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      setZoom((z) => clamp(z * (e.deltaY > 0 ? 0.88 : 1.14), 0.25, 10));
    };
    cv.addEventListener("wheel", onWheel, { passive: false });
    return () => cv.removeEventListener("wheel", onWheel);
  }, []);

  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    const dpr = window.devicePixelRatio || 1;
    const W = size.w, H = size.h;
    if (cv.width !== W * dpr || cv.height !== H * dpr) {
      cv.width = W * dpr;
      cv.height = H * dpr;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    // display trackers in the camera frame: undo anchor_relative -> mirror_trackers -> yaw_offset
    // in reverse order of SkeletonSolver.solve() so trackers stay aligned with skeleton.bones.
    const c = Math.cos(YAW), s = Math.sin(YAW);
    const hy = Math.sin(-YAW / 2), hw = Math.cos(-YAW / 2);
    const unyawQ = (t: Tracker): number[] | null => {
      if (t.qx == null || t.qw == null) return null;
      let qx = t.qx, qy = t.qy ?? 0, qz = t.qz ?? 0, qw = t.qw;
      if (mirrorTrackers) {
        // M = diag(-1, 1, 1) conjugation: M * R(q) * M negates qy and qz
        qy = -qy;
        qz = -qz;
      }
      if (yawRotates === false) return [qx, qy, qz, qw];
      return [
        hw * qx + hy * qz,
        hw * qy + qw * hy,
        hw * qz - hy * qx,
        qw * hw - hy * qy,
      ];
    };

    const disp = trackers.map((t) => {
      let tx = anchorRelative ? t.x + ANCHOR_X : t.x;
      let tz = anchorRelative ? t.z + ANCHOR_M : t.z;
      if (mirrorTrackers) {
        tx = -tx;
      }
      if (yawRotates === false) {
        return { ...t, x: tx, z: tz, _q: unyawQ(t) };
      }
      const xRel = tx - ANCHOR_X;
      const zRel = tz - ANCHOR_M;
      const unX = c * xRel - s * zRel + ANCHOR_X;
      const unZ = s * xRel + c * zRel + ANCHOR_M;
      return {
        ...t,
        x: unX,
        z: unZ,
        _q: unyawQ(t),
      };
    });

    // Pivot & framing:
    // "skeleton": focus squarely on the person's torso (moves with the body)
    // "anchor": focus on the whole setup midpoint (stable frame)
    let pivot = { x: (CAM.x + 0) / 2, y: (CAM.y + 0) / 2, z: ANCHOR_M / 2 };
    let cy0 = H * 0.55;
    // 3D bounding radius in meters (fixed in 3D world space -> independent of yaw/pitch orbit)
    let baseRadius = Math.max(
      Math.hypot(CAM.x - pivot.x, CAM.y - pivot.y, CAM.z - pivot.z),
      Math.hypot(0 - pivot.x, 0 - pivot.y, ANCHOR_M - pivot.z),
      1.0,
    ) * 1.25;

    if (pivotMode === "skeleton") {
      const hip = disp.find((t) => t.name === "hip");
      const chest = disp.find((t) => t.name === "chest");
      if (hip && chest) {
        pivot = {
          x: (hip.x + chest.x) / 2,
          y: (hip.y + chest.y) / 2,
          z: (hip.z + chest.z) / 2,
        };
      } else if (hip) {
        pivot = {
          x: hip.x,
          y: Math.max(hip.y, 0.4) + 0.2,
          z: hip.z,
        };
      } else {
        pivot = { x: 0, y: Math.max(hipHeight ?? 1.0, 0.4), z: ANCHOR_M };
      }
      cy0 = H * 0.50;
      baseRadius = 1.05; // fits standard ~1.8m human height nicely in viewport
    }

    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const view = (x: number, y: number, z: number): [number, number] => {
      const dx = x - pivot.x, dy = y - pivot.y, dz = z - pivot.z;
      // Right-handed non-mirrored orbit basis:
      // at yaw=0, +X is screen right, +Y is screen up, +Z goes into screen.
      // At pitch > 0 (looking down from above), farther points (+z1) project higher (+vy).
      const x1 = dx * cy - dz * sy;
      const z1 = dx * sy + dz * cy;
      return [x1, dy * cp + z1 * sp];
    };

    // Stable orthographic scale: 3D radius independent of viewing angles
    const baseScale = (Math.min(W, H) * 0.44) / baseRadius;
    const scale = baseScale * zoom;
    const cx = W / 2;
    const proj = (x: number, y: number, z: number): [number, number] => {
      const [vx, vy] = view(x, y, z);
      return [cx + vx * scale, cy0 - vy * scale];
    };

    // floor grid, 0.5 m, centered on the anchor and aligned with anchor yaw
    ctx.strokeStyle = "#2c2c2c";
    ctx.lineWidth = 1;
    const gx0 = ANCHOR_X;
    const gz0 = ANCHOR_M;
    const gridPt = (lx: number, lz: number) =>
      proj(gx0 + c * lx - s * lz, 0, gz0 + s * lx + c * lz);
    for (let g = -2.5; g <= 2.5; g += 0.5) {
      let a = gridPt(g, -2.5);
      let b = gridPt(g, 2.5);
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
      a = gridPt(-2.5, g);
      b = gridPt(2.5, g);
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    }

    // World XYZ orientation gizmo at a corner of the floor grid (+X right, +Y up, +Z cam-forward)
    {
      const [ox, oy, oz] = [gx0 + c * (-2.5) - s * (-2.5), 0, gz0 + s * (-2.5) + c * (-2.5)];
      const g0 = proj(ox, oy, oz);
      const axisLen = 0.45;
      const gizmoAxes: [number, number, number, string, string][] = [
        [axisLen, 0, 0, "#f472b6", "X"],
        [0, axisLen, 0, "#22d3ee", "Y"],
        [0, 0, axisLen, "#facc15", "Z"],
      ];
      ctx.lineWidth = 2;
      for (const [ax, ay, az, col, lbl] of gizmoAxes) {
        const gp = proj(ox + ax, oy + ay, oz + az);
        ctx.strokeStyle = col;
        ctx.beginPath();
        ctx.moveTo(g0[0], g0[1]);
        ctx.lineTo(gp[0], gp[1]);
        ctx.stroke();
        ctx.fillStyle = col;
        ctx.fillText(lbl, gp[0] + 3, gp[1] + 3);
      }
      ctx.lineWidth = 1;
    }

    // camera box + tilted view direction + FOV frustum (like a Unity
    // editor camera gizmo: rectangle at the anchor plane + 4 rays)
    const camColor = overlay?.iso_camera_color || "#4488ff";
    const anchorColor = overlay?.iso_anchor_color || "#ffa500";
    const floorColor = overlay?.iso_floor_color || "#888";
    const dashOn = overlay?.iso_floor_dash_on ?? 4;
    const dashOff = overlay?.iso_floor_dash_off ?? 4;
    const skelColor = overlay?.iso_skel_color || "#9ad";
    const skelW = overlay?.iso_skel_width || 3;
    const anchorStyle = overlay?.iso_anchor_style || "circle";
    const floorW = overlay?.iso_floor_width || 1;
    const cp2 = proj(CAM.x, CAM.y, CAM.z);

    // camera body: an oriented parallelepiped (phone shape), basis tilted
    // by the camera pitch and roll — not a billboard rectangle
    const isPortrait = aspect != null && aspect < 1.0;
    const bw = isPortrait ? 0.035 : 0.07;
    const bh = isPortrait ? 0.07 : 0.025;
    const bd = 0.035;   // half-extents, m
    const cr = Math.cos(ROLL), sr = Math.sin(ROLL);
    const cpC = Math.cos(PITCH), spC = Math.sin(PITCH);
    const right = [cr, sr * cpC, sr * spC];
    const up = [-sr, cr * cpC, cr * spC];
    const fwd = [0, -spC, cpC];
    const corner3d = (sx: number, sy: number, sz: number) => [
      CAM.x + sx * bw * right[0] + sy * bh * up[0] + sz * bd * fwd[0],
      CAM.y + sx * bw * right[1] + sy * bh * up[1] + sz * bd * fwd[1],
      CAM.z + sx * bw * right[2] + sy * bh * up[2] + sz * bd * fwd[2],
    ];
    const c3d: [number, number][] = [];
    for (const [sx, sy, sz] of [[-1, -1, -1], [1, -1, -1], [1, 1, -1],
                                [-1, 1, -1], [-1, -1, 1], [1, -1, 1],
                                [1, 1, 1], [-1, 1, 1]]) {
      const [x, y, z] = corner3d(sx, sy, sz);
      c3d.push(proj(x, y, z));
    }
    const boxEdges: [number, number][] = [
      [0, 1], [1, 2], [2, 3], [3, 0],          // back face
      [4, 5], [5, 6], [6, 7], [7, 4],          // front face
      [0, 4], [1, 5], [2, 6], [3, 7],          // depth edges
    ];

    // floor geometry: dashed camera-ground->anchor line, anchor mark,
    // solid vertical drop from the camera to its ground projection
    ctx.lineWidth = floorW;
    ctx.strokeStyle = floorColor;
    const fa = proj(ANCHOR_X, 0, ANCHOR_M);
    const fg = proj(0, 0, 0);
    ctx.setLineDash(dashOn > 0 ? [dashOn, dashOff || 1] : []);
    ctx.beginPath(); ctx.moveTo(fg[0], fg[1]); ctx.lineTo(fa[0], fa[1]); ctx.stroke();
    ctx.setLineDash([]);
    if (anchorStyle === "axes") {
      // Local anchor gizmo: equal-length positive axes (right, up, fwd),
      // rotated by -YAW so they show calibrated person orientation.
      const len = ((overlay?.iso_anchor_size_cm ?? 15) / 100) * 1.8;
      const anchorAxes: [number, number, number, string, string][] = [
        [c * len, 0, s * len, "#f472b6", "right"],
        [0, len, 0, "#22d3ee", "up"],
        [-s * len, 0, c * len, "#facc15", "fwd"],
      ];
      ctx.lineWidth = floorW + 1;
      for (const [ax, ay, az, col, lbl] of anchorAxes) {
        const pt = proj(ANCHOR_X + ax, ay, ANCHOR_M + az);
        ctx.strokeStyle = col;
        ctx.beginPath(); ctx.moveTo(fa[0], fa[1]); ctx.lineTo(pt[0], pt[1]); ctx.stroke();
        ctx.fillStyle = col;
        ctx.fillText(lbl, pt[0] + 3, pt[1] + 3);
      }
    } else {
      // circle ON the floor plane: project the world circle (a true
      // perspective ellipse, not a screen-space billboard)
      const rad = (overlay?.iso_anchor_size_cm ?? 15) / 100;
      const n = 28;
      ctx.strokeStyle = anchorColor;
      ctx.lineWidth = floorW + 1;
      ctx.beginPath();
      for (let i = 0; i <= n; i++) {
        const t = (2 * Math.PI * i) / n;
        const [x, y] = proj(ANCHOR_X + rad * Math.cos(t), 0, ANCHOR_M + rad * Math.sin(t));
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
    ctx.fillStyle = anchorColor;
    ctx.fillText("anchor", fa[0] + 14, fa[1] + 3);
    ctx.strokeStyle = "#777";
    ctx.beginPath(); ctx.moveTo(fg[0], fg[1]); ctx.lineTo(cp2[0], cp2[1]); ctx.stroke();

    // FOV frustum at the anchor plane
    if (fovDeg && fovDeg > 10 && fovDeg < 170) {
      const d = ANCHOR_M;
      const asp = aspect && aspect > 0 ? aspect : 16 / 9;
      let tanH: number, tanV: number;
      if (asp < 1.0) {
        // Portrait: fovDeg is along the long vertical side
        tanV = Math.tan((fovDeg * Math.PI) / 360);
        tanH = tanV * asp;
      } else {
        // Landscape: fovDeg is along the long horizontal side
        tanH = Math.tan((fovDeg * Math.PI) / 360);
        tanV = tanH / asp;
      }
      const corner = (sx: number, sy: number) => {
        const xl = sx * d * tanH;
        const yl = sy * d * tanV;
        const zl = d;
        return proj(
          CAM.x + xl * right[0] + yl * up[0] + zl * fwd[0],
          CAM.y + xl * right[1] + yl * up[1] + zl * fwd[1],
          CAM.z + xl * right[2] + yl * up[2] + zl * fwd[2],
        );
      };
      const c1 = corner(-1, -1), c2 = corner(1, -1);
      const c3 = corner(1, 1), c4 = corner(-1, 1);
      ctx.strokeStyle = camColor;
      ctx.globalAlpha = 0.45;
      ctx.lineWidth = 1;
      for (const cc of [c1, c2, c3, c4]) {
        ctx.beginPath(); ctx.moveTo(cp2[0], cp2[1]); ctx.lineTo(cc[0], cc[1]); ctx.stroke();
      }
      ctx.beginPath();
      ctx.moveTo(c1[0], c1[1]); ctx.lineTo(c2[0], c2[1]);
      ctx.lineTo(c3[0], c3[1]); ctx.lineTo(c4[0], c4[1]); ctx.closePath();
      ctx.stroke();
      ctx.globalAlpha = 1;
    }

    // camera body: oriented wireframe box (fills the frustum origin)
    ctx.strokeStyle = camColor;
    ctx.lineWidth = 2;
    for (const [a, b] of boxEdges) {
      ctx.beginPath(); ctx.moveTo(c3d[a][0], c3d[a][1]);
      ctx.lineTo(c3d[b][0], c3d[b][1]); ctx.stroke();
    }
    ctx.fillStyle = "#77aaff";
    ctx.fillText("Cam 0", cp2[0] - 16, cp2[1] - 10);
    const cd = proj(CAM.x + fwd[0] * 0.6, CAM.y + fwd[1] * 0.6,
                    CAM.z + fwd[2] * 0.6);
    ctx.beginPath(); ctx.moveTo(cp2[0], cp2[1]); ctx.lineTo(cd[0], cd[1]); ctx.stroke();

    // Extra cameras (Cam 1..N-1) when Multi-Cam ArUco extrinsics are calibrated
    const extraCams = cameras
      ? cameras.filter((c) => c.slot >= 1 && c.enabled).map((c) => ({
          slot: c.slot,
          fov_deg: c.fov_deg,
          asp: c.size && c.size[0] > 0 && c.size[1] > 0 ? c.size[0] / c.size[1] : 16 / 9,
          pose_in_cam0: c.pose_in_cam0 ?? (c.slot === 1 ? secondaryCamera?.pose_in_cam0 : null),
        }))
      : secondaryCamera?.enabled
        ? [{ slot: 1, fov_deg: secondaryCamera.fov_deg, asp: 16 / 9, pose_in_cam0: secondaryCamera.pose_in_cam0 }]
        : [];

    const toWorldVec = (v: [number, number, number]): [number, number, number] => [
      v[0] * right[0] - v[1] * up[0] + v[2] * fwd[0],
      v[0] * right[1] - v[1] * up[1] + v[2] * fwd[1],
      v[0] * right[2] - v[1] * up[2] + v[2] * fwd[2],
    ];
    const uncalibSlots: number[] = [];

    for (const ec of extraCams) {
      const p1 = ec.pose_in_cam0;
      if (!p1) {
        uncalibSlots.push(ec.slot);
        continue;
      }
      const col = SLOT_COLORS[(ec.slot - 1) % SLOT_COLORS.length];
      const off1 = toWorldVec(p1.pos);
      const CAMi = { x: CAM.x + off1[0], y: CAM.y + off1[1], z: CAM.z + off1[2] };
      const r1 = toWorldVec(p1.right);
      const u1 = toWorldVec(p1.up);
      const f1 = toWorldVec(p1.fwd);
      const cp1 = proj(CAMi.x, CAMi.y, CAMi.z);
      const fg1 = proj(CAMi.x, 0, CAMi.z);

      ctx.strokeStyle = col;
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(fg1[0], fg1[1]); ctx.lineTo(cp1[0], cp1[1]); ctx.stroke();

      ctx.strokeStyle = floorColor;
      ctx.lineWidth = floorW;
      ctx.setLineDash(dashOn > 0 ? [dashOn, dashOff || 1] : []);
      ctx.beginPath(); ctx.moveTo(fg1[0], fg1[1]); ctx.lineTo(fa[0], fa[1]); ctx.stroke();
      ctx.setLineDash([]);
      ctx.strokeStyle = col;

      if (ec.fov_deg > 10 && ec.fov_deg < 170) {
        const d1 = ANCHOR_M;
        const tanH1 = Math.tan((ec.fov_deg * Math.PI) / 360);
        const tanV1 = tanH1 / ec.asp;
        const corner1 = (sx: number, sy: number) => {
          const xl = sx * d1 * tanH1;
          const yl = sy * d1 * tanV1;
          return proj(
            CAMi.x + xl * r1[0] + yl * u1[0] + d1 * f1[0],
            CAMi.y + xl * r1[1] + yl * u1[1] + d1 * f1[1],
            CAMi.z + xl * r1[2] + yl * u1[2] + d1 * f1[2],
          );
        };
        const k1 = corner1(-1, -1), k2 = corner1(1, -1), k3 = corner1(1, 1), k4 = corner1(-1, 1);
        ctx.globalAlpha = 0.35;
        for (const cc of [k1, k2, k3, k4]) {
          ctx.beginPath(); ctx.moveTo(cp1[0], cp1[1]); ctx.lineTo(cc[0], cc[1]); ctx.stroke();
        }
        ctx.beginPath();
        ctx.moveTo(k1[0], k1[1]); ctx.lineTo(k2[0], k2[1]);
        ctx.lineTo(k3[0], k3[1]); ctx.lineTo(k4[0], k4[1]); ctx.closePath();
        ctx.stroke();
        ctx.globalAlpha = 1;
      }

      const c1Box: [number, number][] = [];
      for (const [sx, sy, sz] of [[-1, -1, -1], [1, -1, -1], [1, 1, -1],
                                  [-1, 1, -1], [-1, -1, 1], [1, -1, 1],
                                  [1, 1, 1], [-1, 1, 1]]) {
        c1Box.push(proj(
          CAMi.x + sx * 0.07 * r1[0] + sy * 0.025 * u1[0] + sz * 0.035 * f1[0],
          CAMi.y + sx * 0.07 * r1[1] + sy * 0.025 * u1[1] + sz * 0.035 * f1[1],
          CAMi.z + sx * 0.07 * r1[2] + sy * 0.025 * u1[2] + sz * 0.035 * f1[2],
        ));
      }
      ctx.strokeStyle = col;
      ctx.lineWidth = 2;
      for (const [a, b] of boxEdges) {
        ctx.beginPath(); ctx.moveTo(c1Box[a][0], c1Box[a][1]);
        ctx.lineTo(c1Box[b][0], c1Box[b][1]); ctx.stroke();
      }
      const cd1 = proj(CAMi.x + f1[0] * 0.6, CAMi.y + f1[1] * 0.6, CAMi.z + f1[2] * 0.6);
      ctx.beginPath(); ctx.moveTo(cp1[0], cp1[1]); ctx.lineTo(cd1[0], cd1[1]); ctx.stroke();
      ctx.fillStyle = col;
      ctx.fillText(`Cam ${ec.slot}`, cp1[0] - 16, cp1[1] - 10);
    }
    if (uncalibSlots.length > 0) {
      ctx.fillStyle = "#facc15";
      ctx.fillText(
        `${uncalibSlots.map((s) => `Cam ${s}`).join(", ")}: run Multi-Cam ArUco calib to show in 3D`,
        10,
        size.h - 10,
      );
    }

    const byName: Record<string, Tracker> = {};
    for (const t of disp) byName[t.name] = t;

    // Anatomical 3D Skeleton bones
    if (skeleton?.bones && skeleton.bones.length > 0) {
      ctx.lineWidth = Math.max(2, skelW);
      ctx.strokeStyle = skelColor;
      for (const bone of skeleton.bones) {
        const pa = proj(bone.start[0], bone.start[1], bone.start[2]);
        const pb = proj(bone.end[0], bone.end[1], bone.end[2]);
        ctx.beginPath();
        ctx.moveTo(pa[0], pa[1]);
        ctx.lineTo(pb[0], pb[1]);
        ctx.stroke();

        ctx.fillStyle = "#6699ff";
        ctx.beginPath(); ctx.arc(pa[0], pa[1], 2.5, 0, 7); ctx.fill();
        ctx.beginPath(); ctx.arc(pb[0], pb[1], 2.5, 0, 7); ctx.fill();
      }
    } else {
      // Fallback tracker skeleton edges
      ctx.lineWidth = skelW;
      ctx.strokeStyle = skelColor;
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
    }

    // tracker axes: forward = rotation +Z (col 2), up = rotation +Y (col 1)
    if (axes) {
      ctx.lineWidth = 2;
      for (const t of disp) {
        const q = t._q;
        if (!q) continue;
        const m = quatToMat(q[0], q[1], q[2], q[3]);
        for (const [col, color] of [[2, "#facc15"], [1, "#22d3ee"]] as const) {
          const tip = proj(t.x + m[0][col] * AXES_LEN,
                           t.y + m[1][col] * AXES_LEN,
                           t.z + m[2][col] * AXES_LEN);
          const base = proj(t.x, t.y, t.z);
          ctx.strokeStyle = color;
          ctx.beginPath(); ctx.moveTo(base[0], base[1]);
          ctx.lineTo(tip[0], tip[1]); ctx.stroke();
        }
      }
    }
    ctx.lineWidth = 1;

    for (const t of disp) {
      const isAnkle = t.name.endsWith("_ankle");
      const [x, y] = proj(t.x, t.y, t.z);
      ctx.fillStyle = COLORS[t.name] || "#fff";
      ctx.beginPath(); ctx.arc(x, y, isAnkle ? 3.5 : 6, 0, 7); ctx.fill();
      ctx.fillStyle = "#ddd";
      ctx.fillText(t.name, x + 8, y + 3);
    }
  }, [trackers, skeleton, yaw, pitch, zoom, axes, pivotMode, ANCHOR_M, ANCHOR_X, camHeight,
      hipHeight, PITCH, ROLL, YAW, yawRotates, anchorRelative, mirrorTrackers, overlay, fovDeg, aspect, secondaryCamera, cameras, size]);

  return (
    <div ref={wrapRef}>
      <canvas
        ref={ref}
        width={size.w}
        height={size.h}
        style={{ width: "100%", height: size.h, background: "#181818",
                 borderRadius: 6, cursor: "grab", touchAction: "none",
                 display: "block" }}
        onPointerDown={(e) => {
          drag.current = { x: e.clientX, y: e.clientY };
          e.currentTarget.setPointerCapture(e.pointerId);
        }}
        onPointerMove={(e) => {
          if (!drag.current) return;
          const dx = e.clientX - drag.current.x;
          const dy = e.clientY - drag.current.y;
          drag.current = { x: e.clientX, y: e.clientY };
          setYaw((a) => a + dx * 0.01);
          setPitch((p) => clamp(p + dy * 0.01, -1.35, 1.35));
        }}
        onPointerUp={() => { drag.current = null; }}
        onDoubleClick={() => {
          setYaw(Math.PI * 0.78);
          setPitch(0.45);
          setZoom(1);
        }}
      />
      <div className="hint" style={{ marginTop: 6 }}>
        drag: orbit · wheel: zoom · dbl-click: reset
      </div>
      <div className="hint">
        yellow = tracker forward, cyan = tracker up; the anchor pivot
        follows Camera geometry, the skeleton pivot follows your hip
      </div>
      <div className="iso-controls">
        <button
          type="button"
          className="chip"
          style={{ cursor: "pointer", fontSize: "0.8rem", padding: "2px 8px" }}
          onClick={() => { setYaw(Math.PI * 0.78); setPitch(0.45); setZoom(1); }}
          title="Сбросить в ракурс изометрии (вид на камеры)"
        >
          45° iso
        </button>
        <button
          type="button"
          className="chip"
          style={{ cursor: "pointer", fontSize: "0.8rem", padding: "2px 8px" }}
          onClick={() => { setYaw(0); setPitch(0); setZoom(1); }}
          title="Вид из-за камеры по оптической оси (0°)"
        >
          0° camera
        </button>
        <button
          type="button"
          className="chip"
          style={{ cursor: "pointer", fontSize: "0.8rem", padding: "2px 8px" }}
          onClick={() => setZoom(1)}
          title="Вписать текущий фокус в экран (100% zoom)"
        >
          fit view
        </button>
        <label className="check">
          <input type="checkbox" checked={axes}
                 onChange={(e) => setAxes(e.target.checked)} />
          tracker axes
        </label>
        <label className="iso-field">
          <span className="hint">view pivot</span>
          <select value={pivotMode}
                  onChange={(e) => {
                    setPivotMode(e.target.value as "anchor" | "skeleton");
                    setZoom(1);
                  }}>
            <option value="anchor">anchor (setup)</option>
            <option value="skeleton">skeleton (follow)</option>
          </select>
        </label>
        {onGear && (
          <button className="chip" title="overlay style" onClick={onGear}>
            <Icon name="settings" size={14} />
          </button>
        )}
      </div>
    </div>
  );
}
