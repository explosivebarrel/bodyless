import { memo, useEffect, useRef, useState } from "react";
import { api, type FilterStatus } from "../api";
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
  { name: "35 ms (Balanced)", val: 35 },
  { name: "50 ms (Wi-Fi / Scrcpy)", val: 50 },
];

const PREDICT_METHODS = [
  { id: "linear_ema", label: "Linear EMA (Velocity + Angular Vel)", desc: "Fastest extrapolation based on smoothed velocity vectors." },
  { id: "damped_taylor", label: "Damped Taylor (Kinematic 2nd-order)", desc: "Accounts for limb acceleration with exponential damping to avoid overshoots." },
  { id: "kalman", label: "Kinematic Kalman Filter", desc: "Optimal probabilistic state estimation; suppresses stationary jitter while tracking fast motion." },
  { id: "none", label: "None / Disabled", desc: "Raw poses without future extrapolation." },
];

const INTERP_METHODS = [
  { id: "hermite_slerp", label: "Cubic Hermite Spline + SLERP (Recommended)", desc: "Curved velocity-continuous position interpolation and spherical orientation SLERP." },
  { id: "dead_reckoning", label: "Dead Reckoning Catch-up", desc: "Coasts along current velocity and blends exponentially to new observations." },
  { id: "lerp", label: "Linear LERP", desc: "Direct linear interpolation between keyframes." },
];

const RATES_HZ = [
  { val: 0, label: "0 Hz (Native camera rate / Passthrough)" },
  { val: 60, label: "60 Hz (Standard)" },
  { val: 72, label: "72 Hz (Meta Quest native)" },
  { val: 90, label: "90 Hz (PCVR default — Recommended)" },
  { val: 120, label: "120 Hz (Valve Index / High FPS)" },
  { val: 144, label: "144 Hz (Ultra smooth)" },
];

/** One Euro filter tuning + predictive compensation + high-rate interpolation. */
export const FilteringPanel = memo(function FilteringPanel({
  filter,
  enabled, minCutoff, beta, rotAlpha, predictMs,
  collapsible = true, defaultOpen = false,
}: {
  filter?: FilterStatus | null;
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

  const effEnabled = filter?.enabled ?? enabled ?? true;
  const effMinCutoff = filter?.min_cutoff ?? minCutoff ?? 1.0;
  const effBeta = filter?.beta ?? beta ?? 0.4;
  const effRotAlpha = filter?.rot_alpha ?? rotAlpha ?? 0.75;
  const effPredictMs = filter?.predict_ms ?? predictMs ?? 35.0;
  const effPredictMethod = filter?.predict_method ?? "linear_ema";
  const effInterpEnabled = filter?.interp_enabled ?? true;
  const effInterpMethod = filter?.interp_method ?? "hermite_slerp";
  const effInterpRateHz = filter?.interp_rate_hz ?? 90;
  const effDamping = filter?.damping_factor ?? 0.85;
  const emitterActualHz = filter?.emitter_actual_hz ?? 0;

  const serverVals: Record<string, number | undefined> = {
    min_cutoff: effMinCutoff,
    beta: effBeta,
    rot_alpha: effRotAlpha,
    predict_ms: effPredictMs,
    damping_factor: effDamping,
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
  }, [effMinCutoff, effBeta, effRotAlpha, effPredictMs, effDamping]);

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
    const fb = {
      min_cutoff: effMinCutoff, beta: effBeta, rot_alpha: effRotAlpha,
      predict_ms: effPredictMs, damping_factor: effDamping,
    }[key];
    const v = effective(key, input, fb);
    if (v != null && !isNaN(v)) {
      debounced({ [key]: v });
    }
  };

  const toggleEnabled = () => {
    const next = !(on ?? effEnabled);
    setOn(next);
    apply({ enabled: next }, `OneEuro filter ${next ? "enabled" : "disabled"}`);
  };

  const toggleInterpEnabled = () => {
    const next = !effInterpEnabled;
    apply({ interp_enabled: next }, `High-rate interpolator ${next ? "enabled" : "disabled"}`);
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

  const predictShown = vals["predict_ms"] !== undefined
    ? vals["predict_ms"]
    : String(effPredictMs);

  const dampingShown = vals["damping_factor"] !== undefined
    ? vals["damping_factor"]
    : String(effDamping);

  return (
    <Panel title="Motion, Filtering & High-Rate Interpolation" collapsible={collapsible}
           defaultOpen={defaultOpen}>
      
      {/* SECTION 1: HIGH-RATE INTERPOLATION & EMITTER */}
      <div className="section-title">High-Rate Interpolation & Decoupled Emitter</div>
      <div className="hint" style={{ marginBottom: "6px" }}>
        Генерирует стабильный высокочастотный поток пакетов (60–144 Гц) для VRChat/SteamVR даже при съёмке камеры 25–30 FPS.
        Полностью устраняет стробоскопический эффект и микрофризы движений конечностей аватара в VR-шлеме.
      </div>

      <div className="row" style={{ alignItems: "center", justifyContent: "space-between" }}>
        <label className="check">
          <input
            type="checkbox"
            checked={effInterpEnabled}
            onChange={toggleInterpEnabled}
          />
          <b>High-rate output loop active</b>
        </label>
        {effInterpEnabled && effInterpRateHz > 0 ? (
          <span className="emitter-badge active">
            ⚡ Emitter: {emitterActualHz > 0 ? `${emitterActualHz} Hz` : `Target ${effInterpRateHz} Hz`} (Smooth)
          </span>
        ) : (
          <span className="emitter-badge off">Native Camera Cadence (~25-30 FPS)</span>
        )}
      </div>

      <div className="md3-grid">
        <div className="md3-field">
          <span className="md3-label">Target Output FPS</span>
          <select
            value={effInterpRateHz}
            onChange={(e) => apply({ interp_rate_hz: parseInt(e.target.value, 10) }, `Target rate set to ${e.target.value} Hz`)}
          >
            {RATES_HZ.map((r) => (
              <option key={r.val} value={r.val}>{r.label}</option>
            ))}
          </select>
        </div>
        <div className="md3-field">
          <span className="md3-label">Interpolation technique</span>
          <select
            value={effInterpMethod}
            onChange={(e) => apply({ interp_method: e.target.value }, `Interpolation method set to ${e.target.value}`)}
          >
            {INTERP_METHODS.map((m) => (
              <option key={m.id} value={m.id}>{m.label}</option>
            ))}
          </select>
        </div>
      </div>

      <div className="sep" />

      {/* SECTION 2: MOTION PREDICTION */}
      <div className="section-title">Motion Prediction & Latency Compensation</div>
      <div className="hint" style={{ marginBottom: "6px" }}>
        Экстраполирует положение трекеров вперёд по вектору скорости и ускорения, физически компенсируя задержку захвата камеры, декодирования и сети (~20–60 мс).
      </div>

      <div className="md3-grid">
        <div className="md3-field">
          <span className="md3-label">Prediction model</span>
          <select
            value={effPredictMethod}
            onChange={(e) => apply({ predict_method: e.target.value }, `Prediction model set to ${e.target.value}`)}
          >
            {PREDICT_METHODS.map((m) => (
              <option key={m.id} value={m.id}>{m.label}</option>
            ))}
          </select>
        </div>
        <div className="md3-field">
          <span className="md3-label">predict ahead (ms)</span>
          <input
            value={predictShown}
            placeholder={String(effPredictMs)}
            onChange={(e) => change("predict_ms", e.target.value)}
          />
          <input
            type="range" min={0} max={100} step={1}
            value={predictShown === "" ? effPredictMs : parseFloat(predictShown)}
            onChange={(e) => change("predict_ms", e.target.value)}
          />
        </div>
        <div className="md3-field">
          <span className="md3-label">damping factor</span>
          <input
            value={dampingShown}
            placeholder={String(effDamping)}
            onChange={(e) => change("damping_factor", e.target.value)}
          />
          <input
            type="range" min={0.0} max={1.0} step={0.05}
            value={dampingShown === "" ? effDamping : parseFloat(dampingShown)}
            onChange={(e) => change("damping_factor", e.target.value)}
          />
        </div>
      </div>

      <div className="row" style={{ marginTop: "8px", marginBottom: "8px", flexWrap: "wrap", gap: "6px" }}>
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

      <div className="hint">
        {effPredictMs > 0
          ? `Extrapolating ${effPredictMs} ms into future with ${(effDamping * 100).toFixed(0)}% retention. Damping smoothly scales down momentum on sudden stops.`
          : "0 ms: Raw poses without forward extrapolation."}
      </div>

      <div className="sep" />

      {/* SECTION 3: ONE EURO JITTER FILTER */}
      <div className="section-title">OneEuro Jitter Filter</div>
      <div className="row">
        <label className="check">
          <input
            type="checkbox"
            checked={on ?? effEnabled}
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

      <div className="md3-grid">
        {FILTER_FIELDS.map(([key, label, lo, hi, step, expl]) => {
          const fb = { min_cutoff: effMinCutoff, beta: effBeta, rot_alpha: effRotAlpha }[key];
          const shown = vals[key] !== undefined
            ? vals[key]
            : fb != null ? String(fb) : "";
          return (
            <div key={key} className="md3-field" title={expl}>
              <span className="md3-label">{label}</span>
              <input
                value={shown}
                placeholder={fb != null ? String(fb) : ""}
                onChange={(e) => change(key, e.target.value)}
              />
              <input
                type="range" min={lo} max={hi} step={step}
                value={shown === "" ? (fb ?? lo) : parseFloat(shown)}
                onChange={(e) => change(key, e.target.value)}
              />
              <span className="hint">{expl}</span>
            </div>
          );
        })}
      </div>
    </Panel>
  );
});
