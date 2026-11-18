import { memo, useEffect, useRef, useState } from "react";
import {
  api, type ModelState, type ModelInfo, type SolveStatus, type TimingBlock,
} from "../api";
import { toast } from "../toast";
import { Panel } from "./Panel";

const ENGINES = [
  { id: "cuda", label: "CUDA (default)" },
  { id: "tensorrt", label: "TensorRT FP16 (slow first build)" },
];

const STRATEGIES = [
  { id: "keypoint_dz", label: "keypoint dz (NN depth)" },
  { id: "kinematic", label: "kinematic IK (2D + lengths)" },
  { id: "mesh", label: "mesh (metric joints)" },
];

const DETECTORS = [
  { id: "rtmw3d", label: "rtmw3d (keypoints)" },
  { id: "multihmr", label: "Multi-HMR (SMPL-X mesh)" },
  { id: "instanthmr", label: "InstantHMR (MHR mesh, fast)" },
];

const DETECTOR_ENGINES = [
  { id: "pytorch", label: "PyTorch (reference)" },
  { id: "onnx", label: "ONNX fused FP16" },
  { id: "tensorrt", label: "TensorRT (slow first build)" },
];

const MHMR_VARIANTS = [
  { id: "896_L", label: "896 L (116 ms TRT)" },
  { id: "672_B", label: "672 B (52 ms TRT)" },
  { id: "672_S", label: "672 S (47 ms TRT)" },
];

const fmtTiming = (t?: TimingBlock | null) =>
  t ? `${t.p1} / ${t.p99} ms (n=${t.n})` : "—";

/** Detector / model / solver selectors, all hot-swappable. Every apply
 * sets a busy flag until the server answers: a detector/model rebuild can
 * take seconds (TRT engine builds), and a second concurrent apply would
 * race the first one on the server. */
export const ModelPanel = memo(function ModelPanel({
  model, timing, solve,
}: {
  model?: ModelState | null;
  timing?: Record<string, TimingBlock> | null;
  solve?: SolveStatus | null;
}) {
  const [models, setModels] = useState<ModelInfo[] | null>(null);
  const [current, setCurrent] = useState<string>("");
  const [busy, setBusy] = useState(false);
  const busyRef = useRef(false);
  const busyRefLabel = useRef("");

  useEffect(() => {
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
    run(label, () => api.detectorApply(body.detector as string,
                                       body.engine as string | undefined,
                                       body.variant as string | undefined));
  };

  const gate = model?.gate;
  const skipRate = gate && gate.frames > 0
    ? Math.round((gate.skipped_frames / gate.frames) * 100)
    : null;

  const precisions = selected?.precisions ?? ["fp32", "fp16"];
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
          {DETECTORS.map((p) => (
            <option key={p.id} value={p.id}>{p.label}</option>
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
              {DETECTOR_ENGINES.map((p) => (
                <option key={p.id} value={p.id}>{p.label}</option>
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
              {MHMR_VARIANTS.map((p) => (
                <option key={p.id} value={p.id}>{p.label}</option>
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
              <option value="cuda">CUDA ONNX</option>
              <option value="tensorrt">TensorRT</option>
            </select>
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
          {ENGINES.map((p) => (
            <option key={p.id} value={p.id}>{p.label}</option>
          ))}
        </select>
      </div>
      <div className="hint">
        precision picks the fp32 graph or its *.fp16.onnx tensor-core variant
        (scripts/convert_model.py builds them). Applies to the rtmw3d
        detector only; while a mesh detector is active the choice is saved
        for the next rtmw3d switch.
      </div>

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
          {STRATEGIES.map((p) => (
            <option key={p.id} value={p.id}>{p.label}</option>
          ))}
        </select>
        <span className="hint">
          keypoint_dz pairs with rtmw3d; mesh pairs with the mesh detectors
        </span>
      </div>

      <div className="sep" />
      <div className="hint">
        {model
          ? `loaded: ${model.pose_file}` + (model.input_size
            ? ` · input ${model.input_size[2]}×${model.input_size[1]}`
            : "") + " · switching reloads the session live"
          : "pose disabled"}
      </div>
      <div className="kv">
        <span>infer p1/p99</span>
        <span>{fmtTiming(timing?.infer_ms)}</span>
        <span>e2e p1/p99</span>
        <span>{fmtTiming(timing?.e2e_ms)}</span>
        <span>motion gate</span>
        <span>
          {gate
            ? `${gate.enabled ? "on" : "off"} · skipped ${gate.skipped_frames}/` +
              `${gate.frames} (${skipRate}%) · changed px ${gate.last_changed_frac}`
            : "—"}
        </span>
      </div>
    </Panel>
  );
});
