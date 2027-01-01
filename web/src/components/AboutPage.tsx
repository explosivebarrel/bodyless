import { useEffect, useState } from "react";
import { CHANGELOG_RELEASES, type ChangelogSection } from "../changelog";
import { useI18n } from "../i18n";
import { Icon } from "./Icon";
import { Panel } from "./Panel";

const SECTION_META: Record<
  ChangelogSection["kind"],
  { icon: string; color: string; labelKey: "changelog.added" | "changelog.perf" | "changelog.fixed" }
> = {
  added: { icon: "add_circle", color: "#38bdf8", labelKey: "changelog.added" },
  perf: { icon: "speed", color: "#4ade80", labelKey: "changelog.perf" },
  fixed: { icon: "build", color: "#facc15", labelKey: "changelog.fixed" },
};

export function AboutPage({
  initialTab = "about",
}: {
  initialTab?: "about" | "changelog";
}) {
  const { lang, t } = useI18n();
  const [tab, setTab] = useState<"about" | "changelog">(initialTab);

  useEffect(() => {
    setTab(initialTab);
  }, [initialTab]);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <Panel title={t("about.title")}>
        <div className="studio-stepper" style={{ marginBottom: 14 }}>
          <button
            className={`studio-step-btn ${tab === "about" ? "active" : ""}`}
            onClick={() => setTab("about")}
          >
            {t("about.tab.info")}
          </button>
          <button
            className={`studio-step-btn ${tab === "changelog" ? "active" : ""}`}
            onClick={() => setTab("changelog")}
          >
            {t("about.tab.changelog")}
          </button>
        </div>

        {tab === "about" ? (
          <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
              <span style={{ fontSize: 22, fontWeight: 700, letterSpacing: 0.2 }}>BodyLess</span>
              <span className="version-badge" style={{ color: "var(--accent)", borderColor: "var(--accent)" }}>
                {t("appVersion")}
              </span>
              <span className="version-badge">PolyForm NC 1.0.0</span>
            </div>

            <p style={{ margin: 0, fontSize: 13.5, lineHeight: 1.6, color: "var(--text)", maxWidth: 780 }}>
              {t("about.desc")}
            </p>

            <div className="calib-metrics" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))" }}>
              <div className="calib-metric">
                <span>{t("about.card.tracking")}</span>
                <strong style={{ fontSize: 13 }}>{t("about.card.trackingVal")}</strong>
              </div>
              <div className="calib-metric">
                <span>{t("about.card.outputs")}</span>
                <strong style={{ fontSize: 13 }}>{t("about.card.outputsVal")}</strong>
              </div>
              <div className="calib-metric">
                <span>{t("about.card.versioning")}</span>
                <strong style={{ fontSize: 13 }}>VH.M.L</strong>
              </div>
              <div className="calib-metric">
                <span>{t("about.card.license")}</span>
                <strong style={{ fontSize: 13 }}>PolyForm NC 1.0.0</strong>
              </div>
            </div>

            <div className="hint" style={{ maxWidth: 780 }}>
              {t("changelog.scheme")}
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 6, fontSize: 12.5, color: "var(--muted)" }}>
              <div>• {t("about.feature.1")}</div>
              <div>• {t("about.feature.2")}</div>
              <div>• {t("about.feature.3")}</div>
              <div>• {t("about.feature.4")}</div>
            </div>
          </div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <div className="hint">{t("changelog.scheme")}</div>

            {CHANGELOG_RELEASES.map((rel, idx) => (
              <div
                key={rel.version}
                style={{
                  background: "var(--surface-low)",
                  border: idx === 0 ? "1px solid var(--accent)" : "1px solid var(--border)",
                  borderRadius: 12,
                  padding: "12px 14px",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8, flexWrap: "wrap" }}>
                  <span
                    className="version-badge"
                    style={idx === 0 ? { color: "var(--accent)", borderColor: "var(--accent)" } : undefined}
                  >
                    {rel.version}
                  </span>
                  <strong style={{ fontSize: 13 }}>{rel.title[lang]}</strong>
                </div>

                <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                  {rel.sections.map((sec) => {
                    const meta = SECTION_META[sec.kind];
                    return (
                      <div key={sec.kind}>
                        <div
                          style={{
                            display: "inline-flex",
                            alignItems: "center",
                            gap: 5,
                            fontSize: 11,
                            fontWeight: 600,
                            textTransform: "uppercase",
                            letterSpacing: 0.5,
                            color: meta.color,
                            marginBottom: 4,
                          }}
                        >
                          <Icon name={meta.icon} size={13} />
                          {t(meta.labelKey)}
                        </div>
                        <ul style={{ margin: 0, paddingLeft: 18, fontSize: 12.5, lineHeight: 1.5, color: "var(--text)" }}>
                          {sec.items[lang].map((item, i) => (
                            <li key={i} style={{ marginBottom: 2 }}>{item}</li>
                          ))}
                        </ul>
                      </div>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
        )}
      </Panel>
    </div>
  );
}
