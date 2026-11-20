import { memo, useEffect, useRef, useState } from "react";
import { api } from "../api";
import { toast } from "../toast";
import { Panel } from "./Panel";

const FILTER_FIELDS: [string, string, number, number, number, string][] = [
  // key, label, min, max, step, explanation
  ["min_cutoff", "min cutoff", 0.05, 5.0, 0.05,
   "smoothing at rest — lower = steadier standing, higher = less initial lag"],
  ["beta", "beta", 0, 2.5, 0.01,
   "speed response — higher = snappier fast motion, lower latency"],
  ["rot_alpha", "rot alpha", 0.05, 1.0, 0.05,
   "rotation smoothing — higher = snappier orientation, lower = more lag"],
];

const FILTER_PRESETS = [
  {
    name: "⚡ Low Latency",
    desc: "Fast responsive motions, minimal lag (action/gaming)",
    patch: { min_cutoff: 1.2, beta: 0.8, rot_alpha: 0.85 },
  },
  {
    name: "⚖️ Balanced",
    desc: "Optimal balance between smooth standing & fast response",
    patch: { min_cutoff: 0.8, beta: 0.3, rot_alpha: 0.65 },
  },
  {
    name: "🎬 Smooth",
    desc: "Ultra steady & cinematic for slow dance / video recording",
    patch: { min_cutoff: 0.4, beta: 0.05, rot_alpha: 0.30 },
  },
];

const PREDICT_PRESETS = [
  { name: "0 ms (Off)", val: 0 },
  { name: "25 ms (USB / WebCam)", val: 25 },
  { name: "45 ms (Wi-Fi / Scrcpy)", val: 45 },
  { name: "70 ms (High lag)", val: 70 },
];

/** One Euro filter tuning + predictive compensation: sliders apply live
 * (debounced) so the effect is felt immediately in the iso view / preview;
 * values persist to config. */
export const FilteringPanel = memo(function FilteringPanel({
  enabled, minCutoff, beta, rotAlpha, predictMs,
  collapsible = true, defaultOpen = false,
}: {
  enabled?: boolean;
  minCutoff?: number;
  beta?: number;
  rotAlpha?: number;
  predictMs?: number;
  collapsible?: boolean;
  defaultOpen?: boolean;
}) {
  const [vals, setVals] = useState<Record<string, string>>({});
  const [on, setOn] = useState<boolean | null>(null);
  const timer = useRef<number | undefined>(undefined);

  // server echo: when the applied (clamped) value comes back different from
  // a pending local override, drop the override so the UI shows the truth
  const serverVals: Record<string, number | undefined> = {
    min_cutoff: minCutoff, beta, rot_alpha: rotAlpha, predict_ms: predictMs,
  };
  useEffect(() => {
    setVals((v) => {
      const next = { ...v };
      let changed = false;
      for (const [key, sv] of Object.entries(serverVals)) {
        if (sv != null && key in next && parseFloat(next[key]) !== sv) {
          delete next[key];
          changed = true;
        }
      }
      return changed ? next : v;
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [minCutoff, beta, rotAlpha, predictMs]);

  const effective = (key: string, input: string, fb?: number) => {
    const v = parseFloat(input);
    return input !== "" && !isNaN(v) ? v : fb;
  };

  const apply = (patch: Record<string, unknown>, okMsg: string) => {
    api.filterApply(patch)
      .then(() => toast(okMsg, "ok"))
      .catch((e) => toast(String(e), "error"));
  };

  const debounced = (patch: Record<string, unknown>) => {
    if (timer.current) window.clearTimeout(timer.current);
    timer.current = window.setTimeout(
      () => apply(patch, "filter updated"), 300);
  };

  const change = (key: string, input: string) => {
    setVals((v) => ({ ...v, [key]: input }));
    const fb = { min_cutoff: minCutoff, beta, rot_alpha: rotAlpha,
        predict_ms: predictMs }[key];
    const v = effective(key, input, fb);
    if (v != null && !isNaN(v)) {
      debounced({ [key]: v });
    }
  };

  const toggleEnabled = () => {
    const next = !(on ?? enabled ?? true);
    setOn(next);
    apply({ enabled: next }, `OneEuro filter ${next ? "enabled" : "disabled"}`);
  };

  const applyPreset = (patch: Record<string, number>, label: string) => {
    setVals((prev) => {
      const next = { ...prev };
      for (const [k, v] of Object.entries(patch)) {
        next[k] = String(v);
      }
      return next;
    });
    apply(patch, `Preset applied: ${label}`);
  };

  const applyPredict = (val: number) => {
    change("predict_ms", String(val));
    apply({ predict_ms: val }, `Prediction set to ${val} ms`);
  };

  const predictFb = predictMs ?? 0;
  const predictShown = vals["predict_ms"] !== undefined
    ? vals["predict_ms"]
    : String(predictFb);

  return (
    <Panel title="Filtering & Latency Prediction" collapsible={collapsible}
           defaultOpen={defaultOpen}>
      <div className="section-title">OneEuro Jitter Filter</div>
      <div className="row">
        <label className="check">
          <input
            type="checkbox"
            checked={on ?? enabled ?? true}
            onChange={toggleEnabled}
          />
          Filter enabled (smooths position & rotation jitter)
        </label>
      </div>

      <div className="row" style={{ marginTop: "4px", marginBottom: "8px", flexWrap: "wrap", gap: "6px" }}>
        <span className="hint" style={{ alignSelf: "center" }}>Presets:</span>
        {FILTER_PRESETS.map((p) => (
          <button
            key={p.name}
            title={p.desc}
            onClick={() => applyPreset(p.patch, p.name)}
          >
            {p.name}
          </button>
        ))}
      </div>

      {FILTER_FIELDS.map(([key, label, lo, hi, step, expl]) => {
        const fb = { min_cutoff: minCutoff, beta, rot_alpha: rotAlpha }[key];
        const shown = vals[key] !== undefined
          ? vals[key]
          : fb != null ? String(fb) : "";
        return (
          <div key={key}>
            <div className="row">
              <span className="hint">{label}</span>
              <input
                type="range" min={lo} max={hi} step={step}
                value={shown === "" ? (fb ?? lo) : parseFloat(shown)}
                onChange={(e) => change(key, e.target.value)}
              />
              <input
                className="num" value={shown}
                placeholder={fb != null ? String(fb) : ""}
                onChange={(e) => change(key, e.target.value)}
              />
            </div>
            <div className="hint">{expl}</div>
          </div>
        );
      })}

      <div className="sep" />
      <div className="section-title">Predictive Latency Compensation</div>
      <div className="hint" style={{ marginBottom: "6px" }}>
        Extrapolates tracker positions forward in time based on velocity to physically cancel out camera capture, decoding, and network latency (~20–60 ms). 
        <b> Operates independently</b> of the OneEuro filter above.
      </div>

      <div className="row" style={{ marginBottom: "8px", flexWrap: "wrap", gap: "6px" }}>
        <span className="hint" style={{ alignSelf: "center" }}>Quick presets:</span>
        {PREDICT_PRESETS.map((p) => (
          <button
            key={p.name}
            onClick={() => applyPredict(p.val)}
          >
            {p.name}
          </button>
        ))}
      </div>

      <div>
        <div className="row">
          <span className="hint">predict ahead</span>
          <input
            type="range" min={0} max={100} step={1}
            value={predictShown === "" ? (predictMs ?? 0) : parseFloat(predictShown)}
            onChange={(e) => change("predict_ms", e.target.value)}
          />
          <input
            className="num" value={predictShown}
            placeholder={predictMs != null ? String(predictMs) : "0"}
            onChange={(e) => change("predict_ms", e.target.value)}
          />
          <span className="hint">ms</span>
        </div>
        <div className="hint">
          {predictMs && predictMs > 0
            ? `Extrapolating ${predictMs} ms into the future. Higher values eliminate latency but may overshoot on abrupt stops.`
            : "0 ms: Raw poses without forward extrapolation."}
        </div>
      </div>
    </Panel>
  );
});
