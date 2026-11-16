import { useState } from "react";
import { api } from "../api";
import { Panel } from "./Panel";

export function CalibrationPanel({ height }: { height: number | undefined }) {
  const [msg, setMsg] = useState("");
  const [h, setH] = useState<string>("");

  const act = (fn: () => Promise<unknown>) =>
    fn().then((r) => setMsg(JSON.stringify(r))).catch((e) => setMsg(String(e)));

  const shown = h !== "" ? h : (height != null ? String(height) : "");

  return (
    <Panel title="Calibration">
      <div className="hint">stand straight, facing camera, whole body in frame</div>
      <div className="row">
        <span>height, m</span>
        <input
          className="num"
          value={shown}
          onChange={(e) => setH(e.target.value)}
          placeholder={height != null ? String(height) : "1.85"}
        />
        <button onClick={() => act(() => api.setHeight(parseFloat(h))).then(() => act(api.calibReset))}>
          Set
        </button>
      </div>
      <div className="row">
        <button onClick={() => act(api.calibScale)}>Calibrate scale (standing)</button>
        <button onClick={() => act(api.calibYaw)}>Calibrate yaw</button>
        <button onClick={() => act(api.calibReset)}>Reset</button>
        <button onClick={() => act(api.reloadConfig)}>Reload config.json</button>
      </div>
      <div className="msg">{msg}</div>
    </Panel>
  );
}
