import { useState } from "react";
import { api, SteamVRStatus } from "../api";
import { Panel } from "./Panel";

export function CalibrationPanel({
  height,
  steamvr,
}: {
  height: number | undefined;
  steamvr?: SteamVRStatus;
}) {
  const [msg, setMsg] = useState("");
  const [h, setH] = useState<string>("");

  const act = (fn: () => Promise<unknown>) =>
    fn()
      .then((r) => setMsg(JSON.stringify(r)))
      .catch((e) => setMsg(String(e)));

  const shown = h !== "" ? h : height != null ? String(height) : "";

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
        <button
          onClick={() => {
            const val = parseFloat(h !== "" ? h : height != null ? String(height) : "1.85");
            if (!isNaN(val) && val > 0.5) {
              act(() => api.setHeight(val)).then(() => act(api.calibReset));
            } else {
              setMsg("invalid height");
            }
          }}
        >
          Set
        </button>
      </div>

      {steamvr?.enabled && (
        <div className="row" style={{ marginTop: "8px", borderTop: "1px solid #333", paddingTop: "8px" }}>
          <button
            style={{
              background: steamvr?.connected ? "#2e7d32" : "#555",
              fontWeight: "bold",
              color: "#fff",
            }}
            onClick={() => act(api.steamvrCalibrate)}
            title="Aligns tracking scale and yaw directly with SteamVR HMD headset (legacy named-pipe driver path)"
          >
            SteamVR Calibrate (HMD Anchor)
          </button>
          <span style={{ fontSize: "0.85em", opacity: 0.8, alignSelf: "center" }}>
            {steamvr?.connected
              ? `SteamVR: Connected ${steamvr.calibrated ? `(scale: ${steamvr.scale?.toFixed(2)}, yaw: ${steamvr.yaw_deg?.toFixed(1)}°)` : "(Ready for calibration)"}`
              : "SteamVR Driver: Offline"}
          </span>
        </div>
      )}

      <div className="row">
        <button onClick={() => act(api.calibScale)}>Calibrate scale (standing)</button>
        <button onClick={() => act(api.calibYaw)}>Calibrate yaw</button>
        <button onClick={() => act(api.calibReset)}>Reset</button>
        <button onClick={() => act(api.reloadConfig)}>Reload config.json</button>
      </div>
      <div className="hint">
        SteamVR-tracker calibration lives in VRChat (Tracker: System →
        Calibrate); these buttons tune the solver itself.
      </div>
      <div className="msg">{msg}</div>
    </Panel>
  );
}
