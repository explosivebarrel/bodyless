import { useEffect, useState } from "react";
import { useI18n } from "../i18n";
import { toast } from "../toast";
import { Icon } from "./Icon";
import { Modal } from "./Modal";

interface RuntimeComponent {
  id: string;
  kind: "runtime" | "model";
  label: string;
  installed: boolean;
  approx_mb: number;
  detail: string;
}

interface RuntimeStatus {
  components: RuntimeComponent[];
  missing_runtime: RuntimeComponent[];
  missing_models: RuntimeComponent[];
  approx_download_mb: number;
  ready: boolean;
}

const SESSION_DISMISS_KEY = "bodyless_runtime_modal_dismissed";

export function RuntimeSetupModal() {
  const { lang, t } = useI18n();
  const [report, setReport] = useState<RuntimeStatus | null>(null);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    try {
      if (sessionStorage.getItem(SESSION_DISMISS_KEY) === "1") return;
    } catch {}
    let alive = true;
    fetch("/api/runtime/status")
      .then((r) => (r.ok ? r.json() : null))
      .then((data: RuntimeStatus | null) => {
        if (!alive || !data || data.ready) return;
        setReport(data);
        setOpen(true);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, []);

  if (!open || !report) return null;

  const missing = [...report.missing_runtime, ...report.missing_models];
  const installCmd =
    "pip install onnxruntime-gpu && pip install rtmlib --no-deps && pip install tqdm";
  const downloadModelsCmd = "python scripts/download_models.py";

  const dismiss = () => {
    try {
      sessionStorage.setItem(SESSION_DISMISS_KEY, "1");
    } catch {}
    setOpen(false);
  };

  const copyCmd = (cmd: string) => {
    navigator.clipboard?.writeText(cmd)
      .then(() => toast(lang === "ru" ? "Команда скопирована" : "Command copied", "ok"))
      .catch(() => {});
  };

  return (
    <Modal title={t("runtime.modalTitle")} onClose={dismiss}>
      <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <p style={{ margin: 0, fontSize: 13, lineHeight: 1.5, color: "var(--md-sys-color-on-surface)" }}>
          {t("runtime.modalDesc")}
        </p>

        <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
          {missing.map((item) => (
            <div
              key={item.id}
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 10,
                background: "var(--md-sys-color-surface-container-high)",
                borderRadius: "var(--md-sys-shape-md)",
                padding: "8px 12px",
                fontSize: 12.5,
              }}
            >
              <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
                <Icon
                  name={item.kind === "runtime" ? "memory" : "deployed_code"}
                  size={16}
                  style={{ color: "var(--warn)" }}
                />
                <span>
                  <strong>{item.label}</strong>
                  {item.detail ? <span className="hint" style={{ marginLeft: 6 }}>{item.detail}</span> : null}
                </span>
              </span>
              <span className="version-badge">~{item.approx_mb} MB</span>
            </div>
          ))}
        </div>

        <div className="hint">
          {t("runtime.totalSize")}: <strong>~{report.approx_download_mb} MB</strong>
        </div>

        {report.missing_runtime.length > 0 && (
          <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            <span className="hint">{t("runtime.installRuntimeCmd")}</span>
            <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
              <code
                style={{
                  flex: 1,
                  fontSize: 11.5,
                  padding: "6px 8px",
                  borderRadius: 8,
                  background: "var(--md-sys-color-surface-container-lowest)",
                  overflowX: "auto",
                  whiteSpace: "nowrap",
                }}
              >
                {installCmd}
              </code>
              <button className="chip" onClick={() => copyCmd(installCmd)}>
                <Icon name="content_copy" size={14} />
              </button>
            </div>
          </div>
        )}

        {report.missing_models.length > 0 && (
          <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            <span className="hint">{t("runtime.downloadModelsCmd")}</span>
            <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
              <code
                style={{
                  flex: 1,
                  fontSize: 11.5,
                  padding: "6px 8px",
                  borderRadius: 8,
                  background: "var(--md-sys-color-surface-container-lowest)",
                  overflowX: "auto",
                  whiteSpace: "nowrap",
                }}
              >
                {downloadModelsCmd}
              </code>
              <button className="chip" onClick={() => copyCmd(downloadModelsCmd)}>
                <Icon name="content_copy" size={14} />
              </button>
            </div>
          </div>
        )}

        <div style={{ display: "flex", justifyContent: "flex-end", gap: 8, marginTop: 4 }}>
          <button className="chip" onClick={dismiss}>
            {t("runtime.continuePreview")}
          </button>
        </div>
      </div>
    </Modal>
  );
}
