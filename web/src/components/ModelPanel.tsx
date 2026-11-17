import { memo } from "react";
import { api, type ModelState, type TimingBlock } from "../api";
import { toast } from "../toast";
import { Panel } from "./Panel";

const PRECISIONS = [
  { id: "fp32", label: "FP32 (full precision)", disabled: false },
  { id: "fp16", label: "FP16 (tensor cores)", disabled: false },
  { id: "fp8", label: "FP8 — needs TensorRT (unavailable)",
    disabled: true },
];

const ENGINES = [
  { id: "cuda", label: "CUDA (default)" },
  { id: "tensorrt", label: "TensorRT FP16 (slow first build)" },
];

const fmtTiming = (t?: TimingBlock | null) =>
  t ? `${t.p50} / ${t.p99} ms (n=${t.n})` : "—";

/** Model quality selector: switches the loaded ONNX variant and the pose
 * engine live. Shows native input size, the motion-gate counters and timing
 * percentiles. */
export const ModelPanel = memo(function ModelPanel({
  model, timing,
}: {
  model?: ModelState | null;
  timing?: Record<string, TimingBlock> | null;
}) {
  const apply = (patch: { precision?: string; engine?: string }) => {
    api.modelApply(patch)
      .then((r) => toast(
        `model: ${r.pose_file} (${r.precision}, ${r.engine}) applied`, "ok"))
      .catch((e) => toast(String(e), "error"));
  };

  const gate = model?.gate;
  const skipRate = gate && gate.frames > 0
    ? Math.round((gate.skipped_frames / gate.frames) * 100)
    : null;

  return (
    <Panel title="Model quality" collapsible defaultOpen={false}>
      <div className="row">
        <span className="hint">precision</span>
        <select
          value={model?.requested_precision ?? "fp32"}
          onChange={(e) => apply({ precision: e.target.value })}
        >
          {PRECISIONS.map((p) => (
            <option key={p.id} value={p.id} disabled={p.disabled}>
              {p.label}
            </option>
          ))}
        </select>
        <span className="hint">
          {model ? `input ${model.input_size[2]}×${model.input_size[1]}` : ""}
        </span>
      </div>
      <div className="row">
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
        TensorRT builds an fp16 engine for the pose model on first use —
        minutes and several GB of free RAM required; afterwards it loads from
        the cache (models/trt_cache). The detector always stays on CUDA (its
        TopK exceeds TensorRT's limits).
      </div>
      <div className="hint">
        {model
          ? `pose: ${model.pose_file} · detector: ${model.det_file} · switching reloads the session live`
          : "pose disabled"}
      </div>
      <div className="kv">
        <span>infer p50/p99</span>
        <span>{fmtTiming(timing?.infer_ms)}</span>
        <span>solve p50/p99</span>
        <span>{fmtTiming(timing?.solve_ms)}</span>
        <span>e2e (decode→send) p50/p99</span>
        <span>{fmtTiming(timing?.e2e_ms)}</span>
        <span>motion gate</span>
        <span>
          {gate
            ? `${gate.enabled ? "on" : "off"} · skipped ${gate.skipped_frames}/` +
              `${gate.frames} (${skipRate}%) · changed px ${gate.last_changed_frac}`
            : "—"}
        </span>
      </div>
      <div className="hint">
        motion gate skips inference when the scene is static (&lt;0.1% of the
        probe changed) — trackers reuse the last pose, refreshed at least
        every 30 frames.
      </div>
    </Panel>
  );
});
