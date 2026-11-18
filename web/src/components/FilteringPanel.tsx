import { memo, useEffect, useRef, useState } from "react";
import { api } from "../api";
import { toast } from "../toast";
import { Panel } from "./Panel";

const FIELDS: [string, string, number, number, number, string][] = [
  // key, label, min, max, step, explanation
  ["min_cutoff", "min cutoff", 0.05, 5, 0.05,
   "smoothing at rest — lower = steadier, more lag"],
  ["beta", "beta", 0, 0.5, 0.005,
   "speed response — higher = snappier fast motion, noisier"],
  ["rot_alpha", "rot alpha", 0.05, 1, 0.05,
   "rotation smoothing — lower = steadier orientation, more lag"],
  ["predict_ms", "predict", 0, 50, 1,
   "extrapolate trackers N ms ahead — compensates pipeline lag; "
   + "too high overshoots on direction changes"],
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
      () => apply(patch, "filter updated"), 400);
  };

  const change = (key: string, input: string) => {
    setVals((v) => ({ ...v, [key]: input }));
    const fb = { min_cutoff: minCutoff, beta, rot_alpha: rotAlpha,
        predict_ms: predictMs }[key];
    const v = effective(key, input, fb);
    if (v != null && !isNaN(v)) {
      // enabled is only sent by the explicit toggle — re-sending it here
      // would override a concurrent toggle with a stale local value
      debounced({ [key]: v });
    }
  };

  const toggleEnabled = () => {
    const next = !(on ?? enabled ?? true);
    setOn(next);
    apply({ enabled: next }, `filter ${next ? "enabled" : "disabled"}`);
  };

  return (
    <Panel title="Filtering (One Euro)" collapsible={collapsible}
           defaultOpen={defaultOpen}>
      <div className="row">
        <label className="check">
          <input
            type="checkbox"
            checked={on ?? enabled ?? true}
            onChange={toggleEnabled}
          />
          filter enabled
        </label>
      </div>
      {FIELDS.map(([key, label, lo, hi, step, expl]) => {
        const fb = { min_cutoff: minCutoff, beta, rot_alpha: rotAlpha,
        predict_ms: predictMs }[key];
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
      <div className="hint">
        changes apply live and are saved to config — watch the trackers table
        and the iso view while tuning.
      </div>
    </Panel>
  );
});
