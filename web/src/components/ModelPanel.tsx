import { memo, useEffect, useState } from "react";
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
  { id: "672_S", label: "672 S (fastest)" },
];

const fmtTiming = (t?: TimingBlock | null) =>
  t ? `${t.p1} / ${t.p99} ms (n=${t.n})` : "—";

/** Model quality selector: model file (two-level: model -> quantization) +
 * solver strategy + pose engine, all switchable live. Shows native input
 * size, the motion-gate counters and infer timing. */
export const ModelPanel = memo(function ModelPanel({
  model, timing, solve,
}: {
  model?: ModelState | null;
  timing?: Record<string, TimingBlock> | null;
  solve?: SolveStatus | null;
}) {
  const [models, setModels] = useState<ModelInfo[] | null>(null);
  const [current, setCurrent] = useState<string>("");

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

  const apply = (patch: {
    precision?: string; engine?: string; model_path?: string;
  }) => {
    api.modelApply(patch)
      .then((r) => toast(
        `model: ${r.pose_file} (${r.precision}, ${r.engine}) applied`, "ok"))
      .catch((e) => toast(String(e), "error"));
    api.modelsList().then((r) => {
      setModels(r.models);
      setCurrent(r.current);
    }).catch(() => undefined);
  };

  const gate = model?.gate;
  const skipRate = gate && gate.frames > 0
    ? Math.round((gate.skipped_frames / gate.frames) * 100)
    : null;

  const precisions = selected?.precisions ?? ["fp32", "fp16"];

  return (
    <Panel title="Model quality" collapsible defaultOpen={false}>
      <div className="row">
        <span className="hint">model</span>
        <select
          value={selected?.file ?? ""}
          onChange={(e) => apply({ model_path: e.target.value })}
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
      <div className="row">
        <span className="hint">precision</span>
        <select
          value={model?.requested_precision ?? "fp32"}
          onChange={(e) => apply({ precision: e.target.value })}
        >
          {precisions.map((p) => (
            <option key={p} value={p}>{p}</option>
          ))}
        </select>
        <span className="hint">detector</span>
        <select
          value={solve?.detector ?? "rtmw3d"}
          onChange={(e) =>
            api.detectorApply(e.target.value)
              .then((r) => toast(
                `detector: ${r.detector}${r.applied ? " applied" : " saved"}`,
                "ok"))
              .catch((err) => toast(String(err), "error"))}
        >
          {DETECTORS.map((p) => (
            <option key={p.id} value={p.id}>{p.label}</option>
          ))}
        </select>
        {solve?.detector === "multihmr" && (
          <>
            <span className="hint">mhmr engine</span>
            <select
              value={solve?.detector_engine ?? "pytorch"}
              onChange={(e) =>
                api.detectorApply("multihmr", e.target.value)
                  .then((r) => toast(
                    `engine: ${r.engine ?? e.target.value}${r.applied ? " applied" : " saved"}`,
                    "ok"))
                  .catch((err) => toast(String(err), "error"))}
            >
              {DETECTOR_ENGINES.map((p) => (
                <option key={p.id} value={p.id}>{p.label}</option>
              ))}
            </select>
            <span className="hint">mhmr model</span>
            <select
              value={solve?.mhmr_variant ?? "896_L"}
              onChange={(e) =>
                api.detectorApply("multihmr", undefined, e.target.value)
                  .then((r) => toast(
                    `mhmr model: ${r.variant ?? e.target.value}${r.applied ? " applied" : " saved"}`,
                    "ok"))
                  .catch((err) => toast(String(err), "error"))}
            >
              {MHMR_VARIANTS.map((p) => (
                <option key={p.id} value={p.id}>{p.label}</option>
              ))}
            </select>
          </>
        )}
        {solve?.detector === "instanthmr" && (
          <>
            <span className="hint">ihmr engine</span>
            <select
              value={["cuda", "tensorrt"].includes(
                  solve?.detector_engine ?? "") ? solve!.detector_engine!
                : "cuda"}
              onChange={(e) =>
                api.detectorApply("instanthmr", e.target.value)
                  .then((r) => toast(
                    `engine: ${r.engine ?? e.target.value}${r.applied ? " applied" : " saved"}`,
                    "ok"))
                  .catch((err) => toast(String(err), "error"))}
            >
              <option value="cuda">CUDA ONNX</option>
              <option value="tensorrt">TensorRT</option>
            </select>
            <span className="hint">TRT engine builds on first switch</span>
          </>
        )}
        <span className="hint">solver</span>
        <select
          value={solve?.strategy ?? "keypoint_dz"}
          onChange={(e) =>
            api.strategyApply(e.target.value)
              .then((r) => toast(
                `solver strategy: ${r.strategy}${r.applied ? " applied" : " saved"}`,
                "ok"))
              .catch((err) => toast(String(err), "error"))}
        >
          {STRATEGIES.map((p) => (
            <option key={p.id} value={p.id}>{p.label}</option>
          ))}
        </select>
        <span className="hint">engine (pose)</span>
        <select
          value={model?.engine ?? "cuda"}
          onChange={(e) => apply({ engine: e.target.value })}
        >
          {ENGINES.map((p) => (
            <option key={p.id} value={p.id}>{p.label}</option>
          ))}
        </select>
      </div>
      <div className="hint">
        precision picks the fp32 graph or its *.fp16.onnx tensor-core variant
        (scripts/convert_model.py builds them). TensorRT builds an fp16 engine
        on first use — minutes and several GB of free RAM — then loads from
        models/trt_cache. The rtmw3d detector stays on CUDA (YOLOX TopK cap);
        Multi-HMR has its own engine selector (needs models/multihmr/ from
        scripts/export_multihmr.py; TRT must build once per graph).
      </div>
      <div className="hint">
        {model
          ? `loaded: ${model.pose_file} · input ${model.input_size[2]}×${model.input_size[1]} · switching reloads the session live`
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
