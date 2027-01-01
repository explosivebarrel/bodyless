import { memo } from "react";
import { api, type Status } from "../api";
import { toast } from "../toast";
import { useI18n } from "../i18n";
import { Icon } from "./Icon";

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
  labelKey: `nav.${StudioRoute}`;
  icon: string;
  hintKey: `nav.${StudioRoute}.hint`;
}[] = [
  { id: "live", labelKey: "nav.live", icon: "bolt", hintKey: "nav.live.hint" },
  { id: "cameras", labelKey: "nav.cameras", icon: "videocam", hintKey: "nav.cameras.hint" },
  { id: "calibration", labelKey: "nav.calibration", icon: "center_focus_strong", hintKey: "nav.calibration.hint" },
  { id: "engine", labelKey: "nav.engine", icon: "memory", hintKey: "nav.engine.hint" },
  { id: "rig", labelKey: "nav.rig", icon: "accessibility_new", hintKey: "nav.rig.hint" },
  { id: "vr", labelKey: "nav.vr", icon: "vrpano", hintKey: "nav.vr.hint" },
  { id: "debug", labelKey: "nav.debug", icon: "bug_report", hintKey: "nav.debug.hint" },
];

export const StudioSidebar = memo(function StudioSidebar({
  route,
  onNavigate,
  collapsed,
  onToggleCollapse,
  onOpenChangelog,
  up,
  status,
}: {
  route: StudioRoute;
  onNavigate: (r: StudioRoute) => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
  onOpenChangelog: () => void;
  up: boolean;
  status: Status | null;
}) {
  const { lang, setLang, t } = useI18n();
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
            <button
              type="button"
              className="version-badge"
              style={{ cursor: "pointer" }}
              onClick={onOpenChangelog}
              title={t("changelog.open")}
            >
              {t("appVersion")}
            </button>
            <span
              className={up ? "dot ok" : "dot bad"}
              title={up ? t("quick.serverOnline") : t("quick.serverOffline")}
            />
          </>
        )}
        {collapsed && (
          <span
            className={up ? "dot ok" : "dot bad"}
            title={up ? `BodyLess ${t("appVersion")} — ${t("quick.serverOnline")}` : `BodyLess ${t("appVersion")} — ${t("quick.serverOffline")}`}
          />
        )}
        <span className="grow" />
        <button
          className="studio-icon-btn"
          onClick={onToggleCollapse}
          title={collapsed ? t("quick.expand") : t("quick.collapse")}
        >
          <Icon name={collapsed ? "chevron_right" : "chevron_left"} size={18} />
        </button>
      </div>

      <nav className="studio-nav" aria-label="Primary navigation">
        {STUDIO_ROUTES.map((item) => (
          <button
            key={item.id}
            className={`studio-nav-item ${route === item.id ? "active" : ""}`}
            onClick={() => onNavigate(item.id)}
            title={t(item.hintKey)}
          >
            <span className="studio-nav-icon">
              <Icon name={item.icon} size={18} />
            </span>
            {!collapsed && <span className="studio-nav-label">{t(item.labelKey)}</span>}
          </button>
        ))}
      </nav>

      <div className="studio-quick">
        {!collapsed && (
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
            <div className="studio-quick-title" style={{ margin: 0 }}>{t("quick.title")}</div>
            <div className="lang-switch" role="group" aria-label="Language">
              <button
                className={lang === "en" ? "active" : ""}
                onClick={() => setLang("en")}
                type="button"
              >
                EN
              </button>
              <button
                className={lang === "ru" ? "active" : ""}
                onClick={() => setLang("ru")}
                type="button"
              >
                RU
              </button>
            </div>
          </div>
        )}

        <button
          className={`studio-quick-btn ${frozen ? "active" : ""}`}
          onClick={() => {
            api.freezePose(!frozen)
              .then(() => toast(frozen ? t("quick.unfrozen.toast") : t("quick.frozen.toast"), "ok"))
              .catch((e) => toast(String(e), "error"));
          }}
          title={t("quick.freeze.hint")}
        >
          <Icon name={frozen ? "play_arrow" : "ac_unit"} size={16} />
          {!collapsed && <span>{frozen ? t("quick.unfreeze") : t("quick.freeze")}</span>}
        </button>

        <button
          className="studio-quick-btn"
          onClick={() => {
            api.openvrAlign(1)
              .then(() => toast(t("quick.aligned.toast"), "ok"))
              .catch((e) => toast(String(e), "error"));
          }}
          title={t("quick.align.hint")}
        >
          <Icon name="my_location" size={16} />
          {!collapsed && <span>{t("quick.align")}</span>}
        </button>

        <button
          className={`studio-quick-btn ${privacyOff ? "danger" : "safe"}`}
          onClick={() => onNavigate("cameras")}
          title={`${t("quick.privacy")}: ${privacyMode}`}
        >
          <Icon name={privacyOff ? "warning" : "shield"} size={16} />
          {!collapsed && (
            <span>
              {t("quick.privacy")}: {privacyOff ? t("quick.privacy.off") : privacyMode}
            </span>
          )}
        </button>

        {!collapsed && (
          <div className="studio-status-pills">
            <span className={`studio-pill ${pose?.detected ? "ok" : ""}`}>
              {pose?.detected ? `${t("status.person")} · ${pose?.infer_ms ?? "—"} ms` : t("status.noPerson")}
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
