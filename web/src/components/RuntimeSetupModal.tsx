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

interface InstallStatus {
  running: boolean;
  done: boolean;
  phase: string;
  progress_pct: number;
  message: string;
  error: string | null;
  log: string[];
}

const SESSION_DISMISS_KEY = "bodyless_runtime_modal_dismissed";

export function RuntimeSetupModal() {
  const { lang, t } = useI18n();
  const [report, setReport] = useState<RuntimeStatus | null>(null);
  const [open, setOpen] = useState(false);
  const [confirmed, setConfirmed] = useState(false);
  const [install, setInstall] = useState<InstallStatus | null>(null);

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

  useEffect(() => {
    if (!install?.running) return;
    let alive = true;
    const id = window.setInterval(() => {
      fetch("/api/runtime/install/status")
        .then((r) => (r.ok ? r.json() : null))
        .then((st: InstallStatus | null) => {
          if (!alive || !st) return;
          setInstall(st);
          if (st.done) {
            toast(t("runtime.doneMsg"), "ok");
          } else if (st.error) {
            toast(st.error, "error");
          }
        })
        .catch(() => {});
    }, 700);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, [install?.running, t]);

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

  const startInstall = () => {
    fetch("/api/runtime/install", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ confirmed: true, install_runtime: report.missing_runtime.length > 0 }),
    })
      .then((r) => r.json())
      .then((st: InstallStatus & { error?: string }) => {
        if (st.error && !st.phase) {
          toast(st.error, "error");
          return;
        }
        setInstall(st);
      })
      .catch((e) => toast(String(e), "error"));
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

        {install && (
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }}>
              <span style={{ color: install.error ? "var(--md-sys-color-error)" : install.done ? "#4ade80" : "var(--md-sys-color-on-surface)" }}>
                {install.message}
              </span>
              <strong>{Math.round(install.progress_pct)}%</strong>
            </div>
            <div
              style={{
                width: "100%",
                height: 6,
                borderRadius: 999,
                background: "var(--md-sys-color-surface-container-highest)",
                overflow: "hidden",
              }}
            >
              <div
                style={{
                  width: `${install.progress_pct}%`,
                  height: "100%",
                  borderRadius: 999,
                  background: install.error
                    ? "var(--md-sys-color-error)"
                    : install.done
                      ? "#4ade80"
                      : "var(--md-sys-color-primary)",
                  transition: "width 220ms ease",
                }}
              />
            </div>
            {install.log.length > 0 && (
              <pre
                style={{
                  margin: 0,
                  padding: 8,
                  maxHeight: 110,
                  overflowY: "auto",
                  fontSize: 11,
                  lineHeight: 1.4,
                  borderRadius: 8,
                  background: "var(--md-sys-color-surface-container-lowest)",
                  color: "var(--muted)",
                }}
              >
                {install.log.join("\n")}
              </pre>
            )}
          </div>
        )}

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

        {!install?.done && report.missing_runtime.length > 0 && (
          <label className="check" style={{ fontSize: 12.5 }}>
            <input
              type="checkbox"
              checked={confirmed}
              disabled={install?.running}
              onChange={(e) => setConfirmed(e.target.checked)}
            />
            {t("runtime.confirmLabel")}
          </label>
        )}

        <div style={{ display: "flex", justifyContent: "flex-end", gap: 8, marginTop: 4 }}>
          <button className="chip" onClick={dismiss}>
            {t("runtime.continuePreview")}
          </button>
          {report.missing_runtime.length > 0 && !install?.done && (
            <button
              className="chip"
              disabled={!confirmed || install?.running}
              onClick={startInstall}
              style={{
                background: confirmed ? "var(--md-sys-color-primary-container)" : undefined,
                color: confirmed ? "var(--md-sys-color-on-primary-container)" : undefined,
              }}
            >
              <Icon name={install?.running ? "progress_activity" : "download"} size={15} />
              {install?.running ? t("runtime.installing") : t("runtime.installBtn")}
            </button>
          )}
        </div>
      </div>
    </Modal>
  );
}
