import { useState } from "react";
import { api, SolveStatus, SteamVRStatus } from "../api";
import { Panel } from "./Panel";

export function CalibrationPanel({
  height,
  steamvr,
  solve,
}: {
  height: number | undefined;
  steamvr?: SteamVRStatus;
  solve?: SolveStatus | null;
}) {
  const [msg, setMsg] = useState("");
  const [h, setH] = useState<string>("");

  const act = (fn: () => Promise<unknown>) =>
    fn()
      .then((r) => setMsg(JSON.stringify(r)))
      .catch((e) => setMsg(String(e)));

  const shown = h !== "" ? h : height != null ? String(height) : "";

  // camera geometry inputs: empty string = follow what the server runs now
  const [camH, setCamH] = useState("");
  const [pitch, setPitch] = useState("");
  const [roll, setRoll] = useState("");
  const [hipH, setHipH] = useState("");
  const [anchor, setAnchor] = useState("");
  const [dzGain, setDzGain] = useState("");
  const cur: Partial<SolveStatus> = solve ?? {};
  const geomVal = (input: string, fallback?: number) =>
    input !== "" ? parseFloat(input) : fallback;
  const applyGeometry = () => {
    const patch: Record<string, unknown> = {};
    for (const [k, v] of [
      ["camera_height_m", geomVal(camH, cur.camera_height_m)],
      ["camera_pitch_deg", geomVal(pitch, cur.camera_pitch_deg)],
      ["camera_roll_deg", geomVal(roll, cur.camera_roll_deg)],
      ["hip_height_m", geomVal(hipH, cur.hip_height_m)],
      ["hip_depth_m", geomVal(anchor, cur.hip_depth_m)],
      ["dz_gain", geomVal(dzGain, cur.dz_gain)],
    ] as const) {
      if (v !== undefined && !isNaN(v)) patch[k] = v;
    }
    if (Object.keys(patch).length > 0) act(() => api.cameraGeometry(patch));
  };

  // fov anchor calibration
  const [fovDist, setFovDist] = useState("");
  const calibFov = () => {
    const d = parseFloat(fovDist);
    if (isNaN(d) || d <= 0) { setMsg("invalid anchor distance"); return; }
    act(() => api.calibFov(d));
  };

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

      <div className="sep" />
      <div className="panel-title" style={{ fontSize: "0.95em" }}>Camera geometry (depth anchor)</div>
      <div className="row">
        <span className="hint">mode</span>
        <select
          value={cur.depth_mode ?? "body_size"}
          onChange={(e) => act(() => api.cameraGeometry({ depth_mode: e.target.value }))}
        >
          <option value="body_size">body_size</option>
          <option value="ground">ground</option>
          <option value="fixed">fixed</option>
        </select>
      </div>
      <div className="row">
        <span className="hint">cam height</span>
        <input className="num" value={camH} placeholder={cur.camera_height_m != null ? String(cur.camera_height_m) : "1.2"}
               onChange={(e) => setCamH(e.target.value)} />
        <span className="hint">pitch °</span>
        <input className="num" value={pitch} placeholder={cur.camera_pitch_deg != null ? String(cur.camera_pitch_deg) : "0"}
               onChange={(e) => setPitch(e.target.value)} />
      </div>
      <div className="row">
        <span className="hint">roll °</span>
        <input className="num" value={roll} placeholder={cur.camera_roll_deg != null ? String(cur.camera_roll_deg) : "0"}
               onChange={(e) => setRoll(e.target.value)} />
        <span className="hint">camera lean sideways</span>
      </div>
      <div className="row">
        <span className="hint">hip height</span>
        <input className="num" value={hipH} placeholder={cur.hip_height_m != null ? String(cur.hip_height_m) : "1.0"}
               onChange={(e) => setHipH(e.target.value)} />
        <span className="hint">anchor m</span>
        <input className="num" value={anchor} placeholder={cur.hip_depth_m != null ? String(cur.hip_depth_m) : "2.5"}
               onChange={(e) => setAnchor(e.target.value)} />
      </div>
      <div className="row">
        <span className="hint">dz gain</span>
        <input className="num" value={dzGain} placeholder={cur.dz_gain != null ? String(cur.dz_gain) : "1.0"}
               onChange={(e) => setDzGain(e.target.value)} />
        <button onClick={applyGeometry}>Apply</button>
      </div>
      <div className="hint">
        ground mode: camera above hip level, height+pitch below must match the
        real stand. dz gain: RTMW3D reports depth offsets 2–4× small — raise
        until forward leg lifts look right (iso view).
      </div>

      <div className="sep" />
      <div className="panel-title" style={{ fontSize: "0.95em" }}>FOV calibration (zoom-proof)</div>
      <div className="row">
        <span className="hint">stand at</span>
        <input className="num" value={fovDist} placeholder="2.5" onChange={(e) => setFovDist(e.target.value)} />
        <span className="hint">m, face the camera</span>
        <button onClick={calibFov}>Calibrate FOV</button>
      </div>
      <div className="hint">
        Measures the real focal length from your torso size at a known
        distance — compensates any phone zoom.
      </div>

      <div className="msg">{msg}</div>
    </Panel>
  );
}
