import { useState } from "react";
import { api, type ResolutionState, type Status } from "../api";
import { CameraPreview } from "./CameraPreview";
import { Panel } from "./Panel";

export function CameraPanel({
  status,
  resolution,
  onMirror,
  onResolution,
}: {
  status: Status | null;
  resolution: ResolutionState | null;
  onMirror: (v: boolean) => void;
  onResolution: (w: number, h: number) => void;
}) {
  const [w, setW] = useState<string>("");
  const [h, setH] = useState<string>("");
  const cam = status?.camera;
  const mirror = cam?.mirror ?? false;
  const res = resolution;

  const apply = () => {
    const width = parseInt(w), height = parseInt(h);
    if (width > 0 && height > 0) onResolution(width, height);
  };

  return (
    <Panel title="Camera">
      <CameraPreview />
      <div className="kv">
        <span className={cam?.opened ? "ok" : "bad"}>
          cam {cam?.index}: {cam?.opened ? "ok" : "CLOSED"}
        </span>
        <span>
          {cam?.width}×{cam?.height} · {cam?.fps?.toFixed(1)} fps
        </span>
        <span className="hint">last frame {cam?.last_frame_age_s ?? "?"} s ago</span>
      </div>

      <div className="sep" />
      <div className="kv">
        <span>requested</span>
        <span>
          {res ? `${res.requested.width}×${res.requested.height}` : "…"}
        </span>
        <span>actual</span>
        <span>{res?.actual ? `${res.actual[0]}×${res.actual[1]}` : "…"}</span>
      </div>
      <div className="row">
        <input className="num" value={w} onChange={(e) => setW(e.target.value)} placeholder="1280" />
        <span>×</span>
        <input className="num" value={h} onChange={(e) => setH(e.target.value)} placeholder="720" />
        <button onClick={apply}>Apply</button>
      </div>
      <div className="hint">OBS canvas and scrcpy window must match this aspect.</div>

      <div className="sep" />
      <label className="check">
        <input
          type="checkbox"
          checked={mirror}
          onChange={(e) => onMirror(e.target.checked)}
        />
        mirror video
      </label>
    </Panel>
  );
}
