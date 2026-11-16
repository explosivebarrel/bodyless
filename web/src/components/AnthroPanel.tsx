import { useState } from "react";
import { api, type AnthroState } from "../api";
import { Panel } from "./Panel";

const SEGMENTS = [
  "torso_len", "shoulder_w", "hip_w", "leg", "thigh",
  "shin", "foot_len", "upper_arm", "forearm",
];

export function AnthroPanel({
  anthro,
  onManual,
  onReset,
}: {
  anthro: AnthroState | null;
  onManual: (segments: Record<string, number>) => void;
  onReset: () => void;
}) {
  const [msg, setMsg] = useState("");

  const save = () => {
    const body: Record<string, number> = {};
    for (const s of SEGMENTS) {
      const inp = document.querySelector(
        `input[data-seg="${s}"]`
      ) as HTMLInputElement | null;
      if (inp && inp.value) {
        const v = parseFloat(inp.value);
        if (v > 0) body[s] = v;
      }
    }
    if (Object.keys(body).length === 0) {
      setMsg("no values entered");
      return;
    }
    onManual(body);
    setMsg("saved: " + JSON.stringify(body));
  };

  return (
    <Panel title="Anthropometry">
      <div className="hint">
        T-pose: face the camera, arms horizontal, hold ~1.5 s while measuring
      </div>
      <div className="row">
        <button
          onClick={() =>
            api
              .anthroMeasure()
              .then((r) => setMsg(`measuring… ${r.frames_needed} frames, hold the T-pose`))
              .catch((e) => setMsg(String(e)))
          }
        >
          Measure T-pose
        </button>
        <button onClick={onReset}>Reset to priors</button>
      </div>
      <div className="hint">
        {anthro?.measuring
          ? `measuring… frames ${anthro.frames ?? 0}/45`
          : anthro?.result != null
          ? JSON.stringify(anthro.result)
          : "no measurement yet"}
      </div>
      <div className="sep" />
      <table className="segments">
        <tbody>
          {SEGMENTS.map((s) => (
            <tr key={s}>
              <td>{s}</td>
              <td>
                <input
                  data-seg={s}
                  className="num"
                  defaultValue={anthro?.segments_m[s] ?? ""}
                  key={`${s}-${anthro?.segments_m[s] ?? ""}`}
                />
              </td>
              <td>m</td>
              <td className="hint">{anthro?.source[s] || ""}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <button onClick={save}>Save manual values</button>
      <div className="hint">
        values feed the depth prior and skeleton proportions; a T-pose measure
        overwrites all fields
      </div>
      <div className="msg">{msg}</div>
    </Panel>
  );
}
