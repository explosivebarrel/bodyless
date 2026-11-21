import { memo, useEffect, useRef, useState } from "react";
import {
  api, type Capabilities, type ModelState, type ModelInfo, type SolveStatus,
  type TimingBlock,
} from "../api";
import { toast } from "../toast";
import { Panel } from "./Panel";

// labels for ids served by the backend capability contract; the lists
// themselves come from /api/config/capabilities so they cannot drift
const DETECTOR_LABELS: Record<string, string> = {
  rtmw3d: "rtmw3d (keypoints)",
  multihmr: "Multi-HMR (SMPL-X mesh)",
  instanthmr: "InstantHMR (MHR mesh, fast)",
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

/** Detector / model / solver selectors, all hot-swappable. Every apply
 * sets a busy flag until the server answers: a detector/model rebuild can
 * take seconds (TRT engine builds), and a second concurrent apply would
 * race the first one on the server. */
export const ModelPanel = memo(function ModelPanel({
  model, timing, solve, pose,
}: {
  model?: ModelState | null;
  timing?: Record<string, TimingBlock> | null;
  solve?: SolveStatus | null;
  pose?: { infer_ms?: number } | null;
}) {
  const [models, setModels] = useState<ModelInfo[] | null>(null);
  const [current, setCurrent] = useState<string>("");
  const [busy, setBusy] = useState(false);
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

  return (
    <Panel title="Detector & model" collapsible defaultOpen={false}>
      {busy && <div className="ok">applying — the server is rebuilding…</div>}
      <div className="section-title">Detector (frame → 3D)</div>
      <div className="row">
        <span className="hint">type</span>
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
        {detector === "multihmr" && (
          <>
            <span className="hint">engine</span>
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
            <span className="hint">model</span>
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
          </>
        )}
        {detector === "instanthmr" && (
          <>
            <span className="hint">engine</span>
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
            <span className="hint">TRT engine builds on first switch</span>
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
          <div className="row">
            <span className="hint">precision</span>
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
            <span className="hint">cadence</span>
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
            {(solve?.det_cadence_mode ?? "periodic") === "periodic" && (
              <>
                <span className="hint">interval</span>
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
              </>
            )}
            <span className="hint">min score</span>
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
      <div className="row">
        <span className="hint">model</span>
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
        <span className="hint">precision</span>
        <select
          disabled={busy}
          value={model?.requested_precision ?? "fp32"}
          onChange={(e) => applyModel({ precision: e.target.value })}
        >
          {precisions.map((p) => (
            <option key={p} value={p}>{p}</option>
          ))}
        </select>
        <span className="hint">engine</span>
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
      <div className="row">
        <span className="hint">strategy</span>
        <select
          disabled={busy}
          value={solve?.strategy ?? "keypoint_dz"}
          onChange={(e) =>
            run(`strategy ${e.target.value}`,
                () => api.strategyApply(e.target.value))}
        >
          {caps.solver_strategies.map((id) => {
            const isMeshDet = detector === "multihmr" || detector === "instanthmr";
            const compat = isMeshDet ? id === "mesh" : id !== "mesh";
            return (
              <option key={id} value={id} disabled={!compat}>
                {STRATEGY_LABELS[id] ?? id}{!compat ? " (incompatible)" : ""}
              </option>
            );
          })}
        </select>
        <span className="hint">
          keypoint_dz pairs with rtmw3d; mesh pairs with the mesh detectors
        </span>
      </div>

      <div className="sep" />
      <div className="hint">
        {model
          ? `loaded: ${model.pose_file}` + (model.input_size && model.input_size.length >= 2
            ? ` · input ${model.input_size[1]}×${model.input_size[0]}`
            : "") + " · switching reloads the session live"
          : "pose disabled"}
      </div>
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
