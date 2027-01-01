import { CHANGELOG_RELEASES, type ChangelogSection } from "../changelog";
import { useI18n } from "../i18n";
import { Icon } from "./Icon";
import { Modal } from "./Modal";

const SECTION_META: Record<
  ChangelogSection["kind"],
  { icon: string; color: string; labelKey: "changelog.added" | "changelog.perf" | "changelog.fixed" }
> = {
  added: { icon: "add_circle", color: "#38bdf8", labelKey: "changelog.added" },
  perf: { icon: "speed", color: "#4ade80", labelKey: "changelog.perf" },
  fixed: { icon: "build", color: "#facc15", labelKey: "changelog.fixed" },
};

export function ChangelogModal({ onClose }: { onClose: () => void }) {
  const { lang, t } = useI18n();

  return (
    <Modal title={t("changelog.title")} onClose={onClose}>
      <div className="hint" style={{ marginBottom: 12 }}>
        {t("changelog.scheme")}
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: 14, maxHeight: "65vh", overflowY: "auto", paddingRight: 4 }}>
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
    </Modal>
  );
}
