import { memo, useEffect, useRef, useState } from "react";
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
  | "debug"
  | "about";

export const STUDIO_ROUTES: {
  id: StudioRoute;
  labelKey: `nav.${StudioRoute}`;
  icon: string;
  hintKey: `nav.${StudioRoute}.hint`;
  footer?: boolean;
}[] = [
  { id: "live", labelKey: "nav.live", icon: "bolt", hintKey: "nav.live.hint" },
  { id: "cameras", labelKey: "nav.cameras", icon: "videocam", hintKey: "nav.cameras.hint" },
  { id: "calibration", labelKey: "nav.calibration", icon: "center_focus_strong", hintKey: "nav.calibration.hint" },
  { id: "engine", labelKey: "nav.engine", icon: "memory", hintKey: "nav.engine.hint" },
  { id: "rig", labelKey: "nav.rig", icon: "accessibility_new", hintKey: "nav.rig.hint" },
  { id: "vr", labelKey: "nav.vr", icon: "vrpano", hintKey: "nav.vr.hint" },
  { id: "debug", labelKey: "nav.debug", icon: "bug_report", hintKey: "nav.debug.hint" },
  { id: "about", labelKey: "nav.about", icon: "info", hintKey: "nav.about.hint", footer: true },
];

const PRIVACY_OPTIONS: {
  id: string;
  icon: string;
  labelKey:
    | "privacy.mode.hide"
    | "privacy.mode.skeleton"
    | "privacy.mode.contours"
    | "privacy.mode.posterize"
    | "privacy.mode.body_mosaic"
    | "privacy.mode.off";
  danger?: boolean;
}[] = [
  { id: "hide", icon: "visibility_off", labelKey: "privacy.mode.hide" },
  { id: "skeleton", icon: "accessibility_new", labelKey: "privacy.mode.skeleton" },
  { id: "contours", icon: "gesture", labelKey: "privacy.mode.contours" },
  { id: "posterize", icon: "palette", labelKey: "privacy.mode.posterize" },
  { id: "body_mosaic", icon: "shield", labelKey: "privacy.mode.body_mosaic" },
  { id: "off", icon: "warning", labelKey: "privacy.mode.off", danger: true },
];

export const StudioSidebar = memo(function StudioSidebar({
  route,
  onNavigate,
  collapsed,
  onToggleCollapse,
  onOpenChangelog,
  width,
  up,
  status,
}: {
  route: StudioRoute;
  onNavigate: (r: StudioRoute) => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
  onOpenChangelog: () => void;
  width?: number;
  up: boolean;
  status: Status | null;
}) {
  const { lang, setLang, t } = useI18n();
  const [privacyOpen, setPrivacyOpen] = useState(false);
  const privacyRef = useRef<HTMLDivElement | null>(null);

  const pose = status?.pose;
  const privacyMode = (status?.overlay?.privacy_mode ?? "off").toLowerCase();
  const privacyOff = privacyMode === "off";
  const frozen = !!status?.pose_frozen;

  useEffect(() => {
    if (!privacyOpen) return;
    const onDown = (e: MouseEvent) => {
      if (privacyRef.current && !privacyRef.current.contains(e.target as Node)) {
        setPrivacyOpen(false);
      }
    };
    window.addEventListener("mousedown", onDown);
    return () => window.removeEventListener("mousedown", onDown);
  }, [privacyOpen]);

  const setPrivacy = (mode: string) => {
    if (mode === "off" && privacyMode !== "off") {
      if (!window.confirm(t("privacy.confirmOff"))) return;
    }
    setPrivacyOpen(false);
    api.setOverlay({ privacy_mode: mode as "off" | "hide" | "skeleton" | "contours" | "posterize" | "body_mosaic" })
      .then(() => toast(t("privacy.updated"), "ok"))
      .catch((e) => toast(String(e), "error"));
  };

  return (
    <aside
      className={`studio-left ${collapsed ? "collapsed" : ""}`}
      style={!collapsed && width ? { width } : undefined}
    >
      <div className="studio-brand-row">
        {!collapsed && (
          <div style={{ display: "inline-flex", alignItems: "baseline", gap: 6 }}>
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
              style={{ alignSelf: "center" }}
              title={up ? t("quick.serverOnline") : t("quick.serverOffline")}
            />
          </div>
        )}
        {!collapsed && <span className="grow" />}
        <button
          className="studio-icon-btn"
          onClick={onToggleCollapse}
          title={collapsed ? t("quick.expand") : t("quick.collapse")}
        >
          <Icon name={collapsed ? "chevron_right" : "chevron_left"} size={18} />
        </button>
        {collapsed && (
          <span
            className={up ? "dot ok" : "dot bad"}
            title={up ? `BodyLess ${t("appVersion")} — ${t("quick.serverOnline")}` : `BodyLess ${t("appVersion")} — ${t("quick.serverOffline")}`}
          />
        )}
      </div>

      <nav className="studio-nav" aria-label="Primary navigation">
        {STUDIO_ROUTES.filter((i) => !i.footer).map((item) => {
          const active = route === item.id;
          return (
            <button
              key={item.id}
              className={`studio-nav-item ${active ? "active" : ""}`}
              onClick={() => onNavigate(item.id)}
              title={t(item.hintKey)}
              aria-current={active ? "page" : undefined}
            >
              <span className="studio-nav-icon">
                <Icon name={item.icon} size={20} filled={active} />
              </span>
              {!collapsed && <span className="studio-nav-label">{t(item.labelKey)}</span>}
            </button>
          );
        })}

        <div className="studio-nav-divider" />

        {STUDIO_ROUTES.filter((i) => i.footer).map((item) => {
          const active = route === item.id;
          return (
            <button
              key={item.id}
              className={`studio-nav-item ${active ? "active" : ""}`}
              onClick={() => onNavigate(item.id)}
              title={t(item.hintKey)}
              aria-current={active ? "page" : undefined}
            >
              <span className="studio-nav-icon">
                <Icon name={item.icon} size={20} filled={active} />
              </span>
              {!collapsed && <span className="studio-nav-label">{t(item.labelKey)}</span>}
            </button>
          );
        })}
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

        <div className="studio-privacy-wrap" ref={privacyRef}>
          <button
            className={`studio-quick-btn ${privacyOff ? "danger" : "safe"}`}
            onClick={() => setPrivacyOpen((v) => !v)}
            title={`${t("quick.privacy")}: ${privacyMode}`}
            aria-expanded={privacyOpen}
          >
            <Icon name={privacyOff ? "warning" : "shield"} size={16} />
            {!collapsed && (
              <>
                <span style={{ flex: 1, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                  {t("quick.privacy")}: {privacyOff ? t("quick.privacy.off") : privacyMode}
                </span>
                <Icon name={privacyOpen ? "expand_less" : "expand_more"} size={15} />
              </>
            )}
          </button>

          {privacyOpen && (
            <div className={`studio-privacy-menu ${collapsed ? "floating" : ""}`}>
              {PRIVACY_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  className={`studio-privacy-opt ${privacyMode === opt.id ? "active" : ""} ${opt.danger ? "danger" : ""}`}
                  onClick={() => setPrivacy(opt.id)}
                >
                  <Icon name={opt.icon} size={15} />
                  <span>{t(opt.labelKey)}</span>
                </button>
              ))}
            </div>
          )}
        </div>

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
