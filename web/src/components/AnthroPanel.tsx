import { useState } from "react";
import { api } from "../api";
import { toast } from "../toast";
import { Panel } from "./Panel";

const SEGMENTS: [string, string][] = [
  ["torso_len", "Torso length"],
  ["shoulder_w", "Shoulder width"],
  ["hip_w", "Hip width"],
  ["leg", "Leg (hip→ankle)"],
  ["thigh", "Thigh"],
  ["shin", "Shin"],
  ["foot_len", "Foot length"],
  ["upper_arm", "Upper arm"],
  ["forearm", "Forearm"],
];

interface AnthroProps {
  segments: Record<string, number>;
  source: Record<string, string>;
  measuring: boolean;
  frames: number | null;
  measuringDone: boolean;
  onManual: (segments: Record<string, number>) => Promise<unknown>;
  onReset: () => Promise<unknown>;
  collapsible?: boolean;
  defaultOpen?: boolean;
}

/** Anthropometry: T-pose measurement + segment lengths. Read-only by
 * default; editing is an explicit mode so live status updates never fight
 * the user's typing. */
export function AnthroPanel({
  segments, source, measuring, frames, measuringDone,
  onManual, onReset, collapsible = true, defaultOpen = false,
}: AnthroProps) {
  const [editing, setEditing] = useState(false);

  const save = () => {
    const body: Record<string, number> = {};
    for (const [key] of SEGMENTS) {
      const el = document.querySelector<HTMLInputElement>(
        `input[data-seg="${key}"]`);
      const v = el ? parseFloat(el.value) : NaN;
      if (el && !isNaN(v) && v > 0) body[key] = v;
    }
    if (Object.keys(body).length === 0) {
      toast("no values entered", "error");
      return;
    }
    onManual(body)
      .then(() => {
        toast("segment values saved", "ok");
        setEditing(false);
      })
      .catch((e) => toast(String(e), "error"));
  };

  const reset = () => {
    onReset()
      .then(() => {
        toast("priors restored", "ok");
        setEditing(false);
      })
      .catch((e) => toast(String(e), "error"));
  };

  return (
    <Panel title="Anthropometry" collapsible={collapsible} defaultOpen={defaultOpen}>
      <div className="hint">
        T-pose: face the camera, arms horizontal, hold ~1.5 s while measuring.
      </div>
      <div className="row">
        <button
          onClick={() =>
            api.anthroMeasure()
              .then(() => toast("measuring — hold the T-pose", "ok"))
              .catch((e) => toast(String(e), "error"))
          }
          disabled={measuring}
        >
          {measuring ? `measuring… ${frames ?? 0}/45` : "Measure T-pose"}
        </button>
        {editing ? (
          <>
            <button onClick={save}>Save values</button>
            <button onClick={reset}>Reset to priors</button>
            <button onClick={() => setEditing(false)}>Cancel</button>
          </>
        ) : (
          <button onClick={() => setEditing(true)}>Edit values</button>
        )}
      </div>
      {measuringDone && (
        <div className="ok">measured ✓ — values updated below</div>
      )}

      <table className="segments">
        <tbody>
          {SEGMENTS.map(([key, label]) => (
            <tr key={key}>
              <td>{label}</td>
              {editing ? (
                <td>
                  <input
                    data-seg={key}
                    className="num"
                    defaultValue={segments[key] ?? ""}
                    key={`${key}-${segments[key] ?? ""}`}
                  />
                </td>
              ) : (
                <td>{segments[key] != null ? segments[key].toFixed(3) : "—"}</td>
              )}
              <td>m</td>
              <td className="hint">{source[key] ?? ""}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="hint">
        values feed the depth prior and skeleton proportions; a T-pose measure
        overwrites all fields
      </div>
    </Panel>
  );
}
