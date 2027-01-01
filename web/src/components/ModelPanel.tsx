import { memo, useEffect, useRef, useState } from "react";
import { useI18n } from "../i18n";
import { Icon } from "./Icon";
import {
  api, type Capabilities, type ModelState, type ModelInfo, type SolveStatus,
  type TimingBlock, type HardwareStatus, type GpuDevice,
} from "../api";
import { toast } from "../toast";
import { Panel } from "./Panel";

// labels for ids served by the backend capability contract; the lists
// themselves come from /api/config/capabilities so they cannot drift
const DETECTOR_LABELS: Record<string, string> = {
  rtmw3d: "rtmw3d (keypoints)",
  multihmr: "Multi-HMR (SMPL-X mesh)",
  instanthmr: "InstantHMR (MHR mesh, fast)",
  nlf: "NLF (TorchScript, experimental)",
};
const MHMR_VARIANT_LABELS: Record<string, string> = {
  "896_L": "896 L (116 ms TRT)",
  "672_B": "672 B (52 ms TRT)",
  "672_S": "672 S (47 ms TRT)",
};
const ENGINE_LABELS: Record<string, string> = {
  pytorch: "PyTorch (reference)",
  onnx: "ONNX fused FP16",
  tensorrt: "TensorRT (slow first build)",
  cuda: "CUDA (default)",
};
const STRATEGY_LABELS: Record<string, string> = {
  keypoint_dz: "keypoint dz (NN depth)",
  kinematic: "kinematic IK (2D + lengths)",
  mesh: "mesh (metric joints)",
};
// fallback when the capabilities endpoint is unreachable
const FALLBACK_CAPS: Capabilities = {
  detectors: {
    rtmw3d: { engines: ["cuda", "tensorrt", "pytorch", "onnx"],
              default_engine: "cuda", strategy: "keypoint_dz",
              has_pose_model_block: true },
    multihmr: { engines: ["pytorch", "onnx", "tensorrt"],
                default_engine: "pytorch", strategy: "mesh",
                has_pose_model_block: false,
                variants: ["672_B", "672_S", "896_L"] },
    instanthmr: { engines: ["cuda", "tensorrt"], default_engine: "cuda",
                  strategy: "mesh", has_pose_model_block: false,
                  fit_options: [1, 2],
                  det_precisions: ["fp16", "fp32"],
                  det_cadence_modes: ["periodic", "loss_only"],
                  det_intervals_s: [0.5, 1.0, 2.0, 3.0, 5.0] },
  },
  solver_strategies: ["keypoint_dz", "kinematic", "mesh"],
  pose_precisions: ["fp32", "fp16"],
  pose_engines: ["cuda", "tensorrt"],
  depth_modes: ["body_size", "ground", "fixed"],
};

const fmtTiming = (t?: TimingBlock | null, fallbackMs?: number | null) => {
  if (t && t.n > 0) return `${t.p1} / ${t.p99} ms (n=${t.n})`;
  if (fallbackMs != null) return `${fallbackMs} ms (live)`;
  return "—";
};

const getTempColor = (temp?: number | null) => {
  if (temp == null) return "var(--muted)";
  if (temp < 60) return "#4ade80";
  if (temp < 75) return "#facc15";
  return "#f87171";
};

/** Detector / model / solver selectors, all hot-swappable. Every apply
 * sets a busy flag until the server answers: a detector/model rebuild can
 * take seconds (TRT engine builds), and a second concurrent apply would
 * race the first one on the server. */
export const ModelPanel = memo(function ModelPanel({
  model, timing, solve, pose, hardware,
}: {
  model?: ModelState | null;
  timing?: Record<string, TimingBlock> | null;
  solve?: SolveStatus | null;
  pose?: { infer_ms?: number; providers?: Record<string, string | null> } | null;
  hardware?: HardwareStatus | null;
}) {
  const { t } = useI18n();
  const [models, setModels] = useState<ModelInfo[] | null>(null);
  const [current, setCurrent] = useState<string>("");
  const [busy, setBusy] = useState(false);
  const [selectedGpuId, setSelectedGpuId] = useState<string | null>(null);
  const [caps, setCaps] = useState<Capabilities>(FALLBACK_CAPS);
  const busyRef = useRef(false);
  const busyRefLabel = useRef("");

  useEffect(() => {
    api.capabilities().then(setCaps).catch(() => undefined);
    api.modelsList()
      .then((r) => {
        setModels(r.models);
        setCurrent(r.current);
      })
      .catch(() => setModels([]));
  }, []);

  const currentBase = current.replace(/\.fp16\.onnx$/, ".onnx");
  const selected = models?.find((m) => m.file === currentBase);

  const run = (label: string, fn: () => Promise<unknown>,
               after?: (r: unknown) => Promise<unknown> | unknown) => {
    if (busyRef.current) {
      toast(`wait — ${busyRefLabel.current} still applying`, "error");
      return;
    }
    busyRefLabel.current = label;
    busyRef.current = true;
    setBusy(true);
    fn()
      .then((r) => (after ? after(r) : r))
      // the endpoints report applied=false when pose is disabled or a mesh
      // detector holds the model slot — the toast must not lie about it
      .then((r) => {
        const applied = (r as { applied?: boolean })?.applied ?? true;
        toast(`${label}: ${applied ? "applied" : "saved (needs restart / detector switch)"}`,
              applied ? "ok" : "error");
      })
      .catch((e) => toast(`${label}: ${e}`, "error"))
      .finally(() => {
        busyRef.current = false;
        setBusy(false);
      });
  };

  const applyModel = (patch: {
    precision?: string; engine?: string; model_path?: string;
  }) => {
    run("model", async () => {
      const r = await api.modelApply(patch) as { pose_file: string;
        precision: string; engine: string; applied: boolean };
      if (!r.applied) {
        toast(`model saved — ${r.pose_file} applies on restart`, "ok");
      }
      const list = await api.modelsList();
      setModels(list.models);
      setCurrent(list.current);
    });
  };

  const applyDetector = (label: string, body: Record<string, unknown>) => {
    const { detector: det, engine, variant, ...extra } = body;
    run(label, () =>
      api.detectorApply(
        det as string,
        engine as string | undefined,
        variant as string | undefined,
        extra as {
          det_precision?: string;
          det_cadence_mode?: string;
          det_interval_s?: number;
          det_score_thr?: number;
        }
      )
    );
  };

  const gate = model?.gate;
  const skipRate = gate && gate.frames > 0
    ? Math.round((gate.skipped_frames / gate.frames) * 100)
    : 0;

  const precisions = selected?.precisions ?? caps.pose_precisions;
  const detector = solve?.detector ?? "rtmw3d";

  const gpus: GpuDevice[] = hardware?.devices ?? caps.devices ?? [];
  const activeDevice = hardware?.active_device ?? "cuda:0";
  const currentGpuId = (selectedGpuId && gpus.some((g) => g.id === selectedGpuId))
    ? selectedGpuId
    : (activeDevice || gpus[0]?.id || "cuda:0");
  const currentGpu = gpus.find((g) => g.id === currentGpuId) || gpus[0];

  const switchDevice = (devId: string) => {
    run(`switch device ${devId}`, async () => {
      const res = await api.deviceApply(devId);
      toast(`Tracking hot-swapped to ${res.device_name || devId}`, "ok");
    });
  };

  return (
    <Panel title="Detector & model" collapsible defaultOpen={false}>
      {busy && <div className="ok">applying — the server is rebuilding…</div>}

      <div className="section-title">Inference Acceleration (GPU)</div>
      {gpus.length === 0 ? (
        <div className="hint">
          GPU с поддержкой CUDA не обнаружен. Инференс выполняется на CPU.
        </div>
      ) : (
        <>
          {gpus.length > 1 ? (
            <div className="gpu-tabs-row">
              {gpus.map((gpu) => {
                const isActive = gpu.id === activeDevice;
                const isSelected = gpu.id === currentGpuId;
                return (
                  <button
                    key={gpu.id}
                    type="button"
                    className={`gpu-tab-btn ${isSelected ? "selected" : ""} ${isActive ? "active" : ""}`}
                    onClick={() => setSelectedGpuId(gpu.id)}
                  >
                    <div className="gpu-tab-header">
                      <span className="gpu-tab-name">{gpu.name}</span>
                      {isActive && <span className="gpu-active-badge">ACTIVE</span>}
                    </div>
                    <div className="gpu-tab-meta">
                      <span>{gpu.id}</span>
                      <span>·</span>
                      <span>{gpu.arch}</span>
                      <span>·</span>
                      <span>{Math.round(gpu.vram_total_mb / 1024)} GB</span>
                    </div>
                  </button>
                );
              })}
            </div>
          ) : (
            <div className="hint" style={{ marginBottom: "8px" }}>
              Обнаружен 1 GPU. При установке второй видеокарты (например, GTX 1060 для инференса) здесь появится мгновенный выбор устройства на лету.
            </div>
          )}

          {currentGpu && (() => {
            const usedMb = currentGpu.vram_used_mb ?? 0;
            const totalMb = currentGpu.vram_total_mb || 1;
            const vramPct = Math.min(100, Math.max(0, Math.round((usedMb / totalMb) * 100)));
            const vramBarColor = vramPct > 90 ? "#f87171" : vramPct > 75 ? "#facc15" : "#38bdf8";

            return (
              <div className="gpu-card">
                <div className="gpu-card-header">
                  <div className="gpu-card-title-group">
                    <span className="gpu-title">{currentGpu.name}</span>
                    <span className="gpu-id-tag">{currentGpu.id}</span>
                    <span className="gpu-arch-tag">{currentGpu.arch} (SM {currentGpu.compute_capability})</span>
                  </div>
                  <div className="gpu-card-actions">
                    {currentGpu.id === activeDevice ? (
                      <span className="gpu-active-pill"><Icon name="check_circle" size={13} /> Active Tracking Device</span>
                    ) : (
                      <button
                        type="button"
                        disabled={busy}
                        className="gpu-switch-btn"
                        onClick={() => switchDevice(currentGpu.id)}
                      >
                        {busy ? "Switching…" : `Switch Tracking to ${currentGpu.id}`}
                      </button>
                    )}
                  </div>
                </div>

                <div className="gpu-metrics-grid">
                  <div className="gpu-metric-tile">
                    <div className="gpu-metric-label">CUDA Cores</div>
                    <div className="gpu-metric-value">{currentGpu.cuda_cores.toLocaleString()}</div>
                    <div className="gpu-metric-sub">
                      {currentGpu.sm_count} SMs ({Math.round(currentGpu.cuda_cores / (currentGpu.sm_count || 1))} / SM)
                    </div>
                  </div>

                  <div className="gpu-metric-tile">
                    <div className="gpu-metric-label">Tensor Cores</div>
                    <div className={`gpu-metric-value ${currentGpu.tensor_cores > 0 ? "has-tc" : "no-tc"}`}>
                      {currentGpu.tensor_cores > 0 ? `${currentGpu.tensor_cores} Cores` : t("gpu.tensorNone")}
                    </div>
                    <div className="gpu-metric-sub">
                      {currentGpu.tensor_cores > 0 ? (
                        <span className="tc-accelerated">{currentGpu.tensor_cores_desc}</span>
                      ) : (
                        <span className="tc-warning">{t("gpu.pascalWarn")}</span>
                      )}
                    </div>
                  </div>

                  <div className="gpu-metric-tile">
                    <div className="gpu-metric-label">
                      <span>VRAM</span>
                      <span className="gpu-metric-sub-val">
                        {currentGpu.vram_used_mb != null
                          ? `${(currentGpu.vram_used_mb / 1024).toFixed(1)} / ${(currentGpu.vram_total_mb / 1024).toFixed(1)} GB (${vramPct}%)`
                          : `${(currentGpu.vram_total_mb / 1024).toFixed(1)} GB`}
                      </span>
                    </div>
                    <div className="gpu-vram-track">
                      <div
                        className="gpu-vram-fill"
                        style={{ width: `${vramPct}%`, backgroundColor: vramBarColor }}
                      />
                    </div>
                    <div className="gpu-metric-sub">
                      {currentGpu.vram_free_mb != null
                        ? `${currentGpu.vram_free_mb.toLocaleString()} MB ${t("gpu.vramFree")}`
                        : "—"}
                    </div>
                  </div>

                  <div className="gpu-metric-tile">
                    <div className="gpu-metric-label">Live Telemetry (NVML)</div>
                    <div className="gpu-telemetry-row">
                      <span title="GPU Temperature" style={{ color: getTempColor(currentGpu.temp_c) }}>
                        <Icon name="device_thermostat" size={14} /> {currentGpu.temp_c != null ? `${currentGpu.temp_c}°C` : "—"}
                      </span>
                      <span title="GPU Core Utilization">
                        <Icon name="bolt" size={14} /> {currentGpu.gpu_util_pct != null ? `${currentGpu.gpu_util_pct}%` : "—"}
                      </span>
                      <span title="Power Draw">
                        <Icon name="power" size={14} /> {currentGpu.power_w != null ? `${currentGpu.power_w} W` : "—"}
                      </span>
                    </div>
                    <div className="gpu-metric-sub">
                      {currentGpu.mem_util_pct != null
                        ? `${t("gpu.memBus")}: ${currentGpu.mem_util_pct}%`
                        : "NVML live polling (0 ms overhead)"}
                    </div>
                  </div>
                </div>

                <div className={`gpu-advice-card ${currentGpu.is_pascal_or_older ? "pascal" : "modern"}`}>
                  <div className="gpu-advice-header">
                    {currentGpu.is_pascal_or_older ? <><Icon name="warning" size={14} /> {t("gpu.advicePascalTitle")}</> : <><Icon name="bolt" size={14} /> {t("gpu.adviceModernTitle")}</>}
                  </div>
                  <div className="gpu-advice-text">
                    {currentGpu.is_pascal_or_older ? (
                      <>
                        {t("gpu.advicePascalBody1")}<br/>
                        {t("gpu.advicePascalBody2")}
                      </>
                    ) : (
                      <>
                        <strong>{currentGpu.name} ({currentGpu.arch}):</strong> {currentGpu.cuda_cores.toLocaleString()} CUDA cores · {currentGpu.tensor_cores} Tensor Cores. {t("gpu.adviceModernBody")}
                      </>
                    )}
                  </div>
                </div>
              </div>
            );
          })()}
        </>
      )}

      <div className="sep" />
      <div className="row" style={{ gap: 6, flexWrap: "wrap", alignItems: "center", marginBottom: 6 }}>
        <span className="hint">Presets</span>
        <button
          className={`chip ${detector === "rtmw3d" && (solve?.detector_engine ?? "cuda") === "tensorrt" ? "on" : ""}`}
          disabled={busy}
          onClick={() =>
            run("preset: Fast (RTMW3D TRT)", async () => {
              await api.detectorApply("rtmw3d", "tensorrt");
              return api.strategyApply("keypoint_dz");
            })
          }
          title="Минимальная задержка (~10–15 мс): RTMW3D + TensorRT + keypoint_dz"
        >
          <Icon name="bolt" size={14} /> Fast (RTMW3D TRT)
        </button>
        <button
          className={`chip ${detector === "instanthmr" && (solve?.detector_engine ?? "cuda") === "tensorrt" && (solve?.ihmr_model ?? "medium") === "tiny" ? "on" : ""}`}
          disabled={busy}
          onClick={() =>
            run("preset: Balanced (InstantHMR Tiny TRT)", async () => {
              await api.detectorApply("instanthmr", "tensorrt", undefined, {
                ihmr_model: "tiny",
                ihmr_fit: 0,
              } as Record<string, unknown>);
              return api.strategyApply("mesh");
            })
          }
          title="Баланс скорости и 3D-сетки: InstantHMR Tiny + TensorRT (fit=0) + mesh"
        >
          <Icon name="balance" size={14} /> Balanced (IHMR Tiny)
        </button>
        <button
          className={`chip ${detector === "instanthmr" && (solve?.detector_engine ?? "cuda") === "tensorrt" && (solve?.ihmr_model ?? "medium") === "medium" ? "on" : ""}`}
          disabled={busy}
          onClick={() =>
            run("preset: Quality (InstantHMR Medium TRT)", async () => {
              await api.detectorApply("instanthmr", "tensorrt", undefined, {
                ihmr_model: "medium",
                ihmr_fit: 0,
              } as Record<string, unknown>);
              return api.strategyApply("mesh");
            })
          }
          title="Максимальная стабильность позы: InstantHMR Medium + TensorRT (fit=0) + mesh"
        >
          <Icon name="center_focus_strong" size={14} /> Quality (IHMR Med)
        </button>
      </div>
      <div className="section-title">Detector (frame → 3D)</div>
      <div className="md3-grid">
        <div className="md3-field">
          <span className="md3-label">type</span>
          <select
            disabled={busy}
            value={detector}
            onChange={(e) => applyDetector(`detector ${e.target.value}`,
                                          { detector: e.target.value })}
          >
            {Object.entries(caps.detectors).map(([id, c]) => (
              <option key={id} value={id}>
                {DETECTOR_LABELS[id] ?? id}
              </option>
            ))}
          </select>
        </div>
        {detector === "multihmr" && (
          <>
            <div className="md3-field">
              <span className="md3-label">engine</span>
              <select
                disabled={busy}
                value={solve?.detector_engine ?? "pytorch"}
                onChange={(e) => applyDetector(`mhmr engine ${e.target.value}`,
                                              { detector: "multihmr",
                                                engine: e.target.value })}
              >
                {(caps.detectors.multihmr?.engines ?? []).map((id) => (
                  <option key={id} value={id}>
                    {ENGINE_LABELS[id] ?? id}
                  </option>
                ))}
              </select>
            </div>
            <div className="md3-field">
              <span className="md3-label">model</span>
              <select
                disabled={busy}
                value={solve?.mhmr_variant ?? "896_L"}
                onChange={(e) => applyDetector(`mhmr model ${e.target.value}`,
                                              { detector: "multihmr",
                                                variant: e.target.value })}
              >
                {(caps.detectors.multihmr?.variants ?? []).map((id) => (
                  <option key={id} value={id}>
                    {MHMR_VARIANT_LABELS[id] ?? id}
                  </option>
                ))}
              </select>
            </div>
          </>
        )}
        {detector === "instanthmr" && (
          <>
            <div className="md3-field">
              <span className="md3-label">engine</span>
              <select
                disabled={busy}
                value={["cuda", "tensorrt"].includes(solve?.detector_engine
                                                     ?? "") ? solve!.detector_engine! : "cuda"}
                onChange={(e) => applyDetector(`ihmr engine ${e.target.value}`,
                                              { detector: "instanthmr",
                                                engine: e.target.value })}
              >
                {(caps.detectors.instanthmr?.engines ?? ["cuda"]).map((id) => (
                  <option key={id} value={id}>
                    {ENGINE_LABELS[id] ?? id}
                  </option>
                ))}
              </select>
            </div>
            <div className="md3-field">
              <span className="md3-label">model</span>
              <select
                disabled={busy}
                value={solve?.ihmr_model ?? "medium"}
                onChange={(e) => applyDetector(`ihmr model ${e.target.value}`,
                                              { detector: "instanthmr",
                                                variant: e.target.value })}
              >
                {(caps.detectors.instanthmr?.variants ?? ["nano", "tiny", "small", "medium"]).map((id) => (
                  <option key={id} value={id}>
                    {id}
                  </option>
                ))}
              </select>
            </div>
            <div className="md3-field">
              <span className="md3-label">fit</span>
              <select
                disabled={busy}
                value={String(solve?.ihmr_fit ?? 1)}
                onChange={(e) => applyDetector(`ihmr fit ${e.target.value}`,
                                              { detector: "instanthmr",
                                                ihmr_fit: Number(e.target.value) })}
                title="0 = чистый регрессор (быстрее, на CUDA/TRT работает батчинг N камер); 1 = с 1-кроп кинематическим фитом"
              >
                <option value="0">0 (fast, batch)</option>
                <option value="1">1 (refined)</option>
                <option value="2">2 (2-crop)</option>
              </select>
            </div>
            <div className="md3-field">
              <span className="md3-label">pose filter</span>
              <select
                disabled={busy}
                value={solve?.ihmr_pose_filter ?? "off"}
                onChange={(e) => applyDetector(`ihmr pose filter ${e.target.value}`,
                                              { detector: "instanthmr",
                                                ihmr_pose_filter: e.target.value })}
                title="Внутренний фильтр углов MHR ДО построения скелета/меша (отдельно от пайплайн-фильтра OneEuro)"
              >
                <option value="off">off (none)</option>
                <option value="one-euro">one-euro (MHR)</option>
                <option value="alpha-beta">alpha-beta (MHR)</option>
              </select>
            </div>
          </>
        )}
      </div>
      <div className="hint">
        rtmw3d — 133-keypoint detector + depth heuristics. Multi-HMR — SMPL-X
        mesh (needs models/multihmr*/ graphs from scripts/export_multihmr.py;
        TRT builds once per graph, minutes + free RAM). InstantHMR — MHR mesh
        regressor, ~24 ms e2e, checkout ../InstantHMR. A mesh detector
        auto-selects the mesh solver.
      </div>

      {detector === "instanthmr" && (
        <>
          <div className="sep" />
          <div className="section-title">InstantHMR 2D Detector (YOLOX)</div>
          <div className="md3-grid">
            <div className="md3-field">
              <span className="md3-label">precision</span>
              <select
                disabled={busy}
                value={solve?.det_precision ?? "fp16"}
                onChange={(e) =>
                  applyDetector(`det precision ${e.target.value}`, {
                    detector: "instanthmr",
                    det_precision: e.target.value,
                  })
                }
              >
                {(caps.detectors.instanthmr?.det_precisions ?? ["fp16", "fp32"]).map((p) => (
                  <option key={p} value={p}>{p.toUpperCase()}</option>
                ))}
              </select>
            </div>
            <div className="md3-field">
              <span className="md3-label">cadence</span>
              <select
                disabled={busy}
                value={solve?.det_cadence_mode ?? "periodic"}
                onChange={(e) =>
                  applyDetector(`det cadence ${e.target.value}`, {
                    detector: "instanthmr",
                    det_cadence_mode: e.target.value,
                  })
                }
              >
                <option value="periodic">Periodic (interval check)</option>
                <option value="loss_only">Loss only (on loss/threshold)</option>
              </select>
            </div>
            {(solve?.det_cadence_mode ?? "periodic") === "periodic" && (
              <div className="md3-field">
                <span className="md3-label">interval</span>
                <select
                  disabled={busy}
                  value={solve?.det_interval_s ?? 2.0}
                  onChange={(e) =>
                    applyDetector(`det interval ${e.target.value}s`, {
                      detector: "instanthmr",
                      det_interval_s: parseFloat(e.target.value),
                    })
                  }
                >
                  {(caps.detectors.instanthmr?.det_intervals_s ?? [0.5, 1.0, 2.0, 3.0, 5.0]).map((s) => (
                    <option key={s} value={s}>{s}s</option>
                  ))}
                </select>
              </div>
            )}
            <div className="md3-field">
              <span className="md3-label">min score</span>
              <select
                disabled={busy}
                value={solve?.det_score_thr ?? 0.35}
                onChange={(e) =>
                  applyDetector(`det threshold ${e.target.value}`, {
                    detector: "instanthmr",
                    det_score_thr: parseFloat(e.target.value),
                  })
                }
              >
                <option value={0.25}>0.25</option>
                <option value={0.35}>0.35 (default)</option>
                <option value={0.50}>0.50</option>
              </select>
            </div>
          </div>
          <div className="hint">
            YOLOX FP16 reduces GPU memory bandwidth. Periodic mode re-verifies person presence every N seconds; loss-only runs detector only when tracking is lost or score drops below threshold.
          </div>
        </>
      )}

      {(caps.detectors[detector]?.has_pose_model_block ??
        detector === "rtmw3d") && (
      <>
      <div className="sep" />
      <div className="section-title">rtmw3d pose model</div>
      <div className="md3-grid">
        <div className="md3-field">
          <span className="md3-label">model</span>
          <select
            disabled={busy}
            value={selected?.file ?? ""}
            onChange={(e) => applyModel({ model_path: e.target.value })}
          >
            {(models ?? []).map((m) => (
              <option key={m.file} value={m.file}>
                {m.name} · {m.size_mb} MB{m.baked ? " · baked" : ""}
              </option>
            ))}
            {models !== null && selected === undefined && (
              <option value="">{model?.pose_file ?? "unknown"}</option>
            )}
          </select>
        </div>
        <div className="md3-field">
          <span className="md3-label">precision</span>
          <select
            disabled={busy}
            value={model?.requested_precision ?? "fp32"}
            onChange={(e) => applyModel({ precision: e.target.value })}
          >
            {precisions.map((p) => (
              <option key={p} value={p}>{p}</option>
            ))}
          </select>
        </div>
        <div className="md3-field">
          <span className="md3-label">det every</span>
          <select
            disabled={busy}
            value={solve?.det_frequency ?? 8}
            onChange={(e) =>
              applyDetector(`rtmw3d det every ${e.target.value}f`, {
                detector: "rtmw3d",
                det_frequency: Number(e.target.value),
              })
            }
            title="Как часто RTMW3D перезапускает 2D-детектор YOLOX (больше = реже пики задержки)"
          >
            {[8, 30, 60, 120].map((n) => (
              <option key={n} value={n}>{n}f</option>
            ))}
          </select>
        </div>
        <div className="md3-field">
          <span className="md3-label">engine</span>
          <select
            disabled={busy}
            value={model?.engine ?? "cuda"}
            onChange={(e) => applyModel({ engine: e.target.value })}
          >
            {caps.pose_engines.map((id) => (
              <option key={id} value={id}>
                {ENGINE_LABELS[id] ?? id}
              </option>
            ))}
          </select>
        </div>
      </div>
      <div className="hint">
        precision picks the fp32 graph or its *.fp16.onnx tensor-core variant
        (scripts/convert_model.py builds them). Applies to the rtmw3d
        detector only; while a mesh detector is active the choice is saved
        for the next rtmw3d switch.
      </div>
      </>
      )}

      <div className="sep" />
      <div className="section-title">Solver strategy</div>
      <div className="md3-grid">
        <div className="md3-field">
          <span className="md3-label">strategy</span>
          <select
            disabled={busy}
            value={solve?.strategy ?? "keypoint_dz"}
            onChange={(e) =>
              run(`strategy ${e.target.value}`,
                  () => api.strategyApply(e.target.value))
            }
          >
            {caps.solver_strategies.map((id) => {
              const isMeshDet = detector === "multihmr" || detector === "instanthmr" || detector === "nlf";
              const compat = isMeshDet ? id === "mesh" : id !== "mesh";
              return (
                <option key={id} value={id} disabled={!compat}>
                  {STRATEGY_LABELS[id] ?? id}{!compat ? " (incompatible)" : ""}
                </option>
              );
            })}
          </select>
        </div>
      </div>
      <div className="hint">
        keypoint_dz pairs with rtmw3d; mesh pairs with the mesh detectors
      </div>

      <div className="sep" />
      {(() => {
        const activeEp = pose?.providers?.pose_model ?? null;
        const reqEng = detector === "rtmw3d" ? (model?.engine ?? "cuda") : (solve?.detector_engine ?? "cuda");
        const mismatch = Boolean(
          activeEp && !activeEp.startsWith("loading") && (
            (reqEng === "tensorrt" && !activeEp.includes("Tensorrt")) ||
            (reqEng === "cuda" && activeEp === "CPUExecutionProvider")
          )
        );
        return (
          <div className="hint">
            {model
              ? `loaded: ${model.pose_file}`
                + (model.input_size && model.input_size.length >= 2
                  ? ` · input ${model.input_size[1]}×${model.input_size[0]}`
                  : "")
                + (activeEp ? ` · provider: ${activeEp}` : "")
                + " · switching reloads the session live"
              : "pose disabled"}
            {mismatch && (
              <span className="bad" style={{ marginLeft: 8 }}>
                <Icon name="warning" size={13} /> requested {reqEng}, active: {activeEp}
              </span>
            )}
          </div>
        );
      })()}
      <div className="kv">
        <span>infer p1/p99</span>
        <span>{fmtTiming(timing?.infer_ms, pose?.infer_ms)}</span>
        <span>e2e p1/p99</span>
        <span>{fmtTiming(timing?.e2e_ms)}</span>
        <span>motion gate</span>
        <span>
          {detector === "rtmw3d" && gate
            ? `${gate.enabled ? "on" : "off"} · skipped ${gate.skipped_frames}/` +
              `${gate.frames} (${skipRate}%) · changed px ${gate.last_changed_frac}`
            : "— (rtmw3d only)"}
        </span>
      </div>
    </Panel>
  );
});
