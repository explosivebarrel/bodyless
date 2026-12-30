import { memo } from "react";
import { api, type Status } from "../api";
import { toast } from "../toast";

export type StudioRoute =
  | "live"
  | "cameras"
  | "calibration"
  | "engine"
  | "rig"
  | "vr"
  | "debug";

export const STUDIO_ROUTES: {
  id: StudioRoute;
  label: string;
  icon: string;
  hint: string;
}[] = [
  { id: "live", label: "Live", icon: "⚡", hint: "Isometric skeleton & live status" },
  { id: "cameras", label: "Cameras", icon: "📷", hint: "Slots, MSMF/DSHOW, modes, privacy" },
  { id: "calibration", label: "Calibration", icon: "🎯", hint: "Lens, ArUco multi-cam & refine" },
  { id: "engine", label: "Engine & AI", icon: "🧠", hint: "Model, TensorRT, filtering, telemetry" },
  { id: "rig", label: "Rig & Body", icon: "🦴", hint: "Proportions & tracker mounts" },
  { id: "vr", label: "VR Menu", icon: "🥽", hint: "SteamVR overlay plugin & presets" },
  { id: "debug", label: "Debug", icon: "🎬", hint: "Trackers, test pattern & replay" },
];

export const StudioSidebar = memo(function StudioSidebar({
  route,
  onNavigate,
  collapsed,
  onToggleCollapse,
  up,
  status,
}: {
  route: StudioRoute;
  onNavigate: (r: StudioRoute) => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
  up: boolean;
  status: Status | null;
}) {
  const pose = status?.pose;
  const privacyMode = (status?.overlay?.privacy_mode ?? "off").toLowerCase();
  const privacyOff = privacyMode === "off";
  const frozen = !!(pose as { frozen?: boolean } | undefined)?.frozen;

  return (
    <aside className={`studio-left ${collapsed ? "collapsed" : ""}`}>
      <div className="studio-brand-row">
        {!collapsed && (
          <>
            <span className="brand">BodyLess</span>
            <span className={up ? "dot ok" : "dot bad"} title={up ? "server online" : "server offline"} />
          </>
        )}
        {collapsed && (
          <span className={up ? "dot ok" : "dot bad"} title={up ? "BodyLess — online" : "BodyLess — offline"} />
        )}
        <span className="grow" />
        <button
          className="studio-icon-btn"
          onClick={onToggleCollapse}
          title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
        >
          {collapsed ? "»" : "«"}
        </button>
      </div>

      <nav className="studio-nav" aria-label="Primary navigation">
        {STUDIO_ROUTES.map((item) => (
          <button
            key={item.id}
            className={`studio-nav-item ${route === item.id ? "active" : ""}`}
            onClick={() => onNavigate(item.id)}
            title={item.hint}
          >
            <span className="studio-nav-icon">{item.icon}</span>
            {!collapsed && <span className="studio-nav-label">{item.label}</span>}
          </button>
        ))}
      </nav>

      <div className="studio-quick">
        {!collapsed && <div className="studio-quick-title">Quick Controls</div>}

        <button
          className={`studio-quick-btn ${frozen ? "active" : ""}`}
          onClick={() => {
            api.freezePose(!frozen)
              .then(() => toast(frozen ? "Pose unfrozen" : "Pose frozen", "ok"))
              .catch((e) => toast(String(e), "error"));
          }}
          title="Freeze / unfreeze current pose"
        >
          <span>❄</span>
          {!collapsed && <span>{frozen ? "Unfreeze" : "Freeze Pose"}</span>}
        </button>

        <button
          className="studio-quick-btn"
          onClick={() => {
            api.openvrAlign(1)
              .then(() => toast("Aligned to HMD", "ok"))
              .catch((e) => toast(String(e), "error"));
          }}
          title="Align skeleton origin & yaw to live HMD"
        >
          <span>◎</span>
          {!collapsed && <span>Align HMD</span>}
        </button>

        <button
          className={`studio-quick-btn ${privacyOff ? "danger" : "safe"}`}
          onClick={() => onNavigate("cameras")}
          title={`Privacy mode: ${privacyMode} (click to open Cameras)`}
        >
          <span>{privacyOff ? "⚠" : "🛡"}</span>
          {!collapsed && <span>Privacy: {privacyOff ? "OFF" : privacyMode}</span>}
        </button>

        {!collapsed && (
          <div className="studio-status-pills">
            <span className={`studio-pill ${pose?.detected ? "ok" : ""}`}>
              {pose?.detected ? `person · ${pose?.infer_ms ?? "—"} ms` : "no person"}
            </span>
            {pose?.fused_views != null && (
              <span
                className={`studio-pill ${pose.fused_views >= 2 ? "ok" : "warn"}`}
                title={`3D fusion: ${pose.fused_views} views, ${pose.fused_joints ?? 0} joints, ${pose.fusion_outliers ?? 0} outliers dropped, root Δ ${pose.root_delta_m ?? "—"} m`}
              >
                Fuse {pose.fused_views}v · {pose.fused_joints ?? 0}j
              </span>
            )}
            {status?.steamvr?.enabled && (
              <span className={`studio-pill ${status.steamvr.connected ? "ok" : "warn"}`}>
                SteamVR {status.steamvr.connected ? "●" : "○"}
              </span>
            )}
            {status?.slimevr?.enabled && (
              <span className={`studio-pill ${status.slimevr.connected ? "ok" : "warn"}`}>
                SlimeVR {status.slimevr.connected ? "●" : "○"}
              </span>
            )}
          </div>
        )}
      </div>
    </aside>
  );
});
