import { useCallback, useEffect, useState } from "react";
import {
  api, type AdbDevice, type PhoneCamera, type ResolutionState,
  type SourceInfo, type Status,
} from "../api";
import { CameraPreview } from "./CameraPreview";
import { Panel } from "./Panel";

const SIZE_CAPS = [960, 1280, 1600, 1920, 2560];
const ORIENTATIONS = [0, 90, 180, 270];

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
  const src = status?.source;
  const mirror = cam?.mirror ?? false;
  const res = resolution;

  // source picker: null = follow whatever the server runs now
  const [picked, setPicked] = useState<string | null>(null);
  const [transport, setTransport] = useState<"usb" | "wifi">("usb");
  const [addr, setAddr] = useState("");
  const [devices, setDevices] = useState<AdbDevice[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const active = picked ?? cam?.kind ?? "opencv";

  // phone camera settings; null/"" = follow what the server runs now
  const [cameras, setCameras] = useState<PhoneCamera[] | null>(null);
  const [selCam, setSelCam] = useState<string | null>(null);
  const [zoom, setZoom] = useState<string>("");
  const [fps, setFps] = useState<string>("");
  const [sizeCap, setSizeCap] = useState<string>("");
  const [orient, setOrient] = useState<string>("");

  const cur: Partial<SourceInfo> = src ?? {};
  const activeCam = selCam !== null ? selCam
    : (cur.camera_id ? cur.camera_id : "auto");
  const camMeta = cameras?.find((c) => c.id === activeCam);
  const zoomVal = zoom !== "" ? parseFloat(zoom) : (cur.camera_zoom ?? 1);
  const [zoomLo, zoomHi] = camMeta?.zoom_range ?? [1, 10];
  const fpsOptions = camMeta?.fps ?? [15, 30, 60];
  const fpsVal = fps !== "" ? parseInt(fps) : (cur.max_fps ?? 30);
  const sizeVal = sizeCap !== "" ? parseInt(sizeCap) : (cur.max_size ?? 1280);
  const orientVal = orient !== "" ? parseInt(orient) : (cur.orientation ?? 0);

  const refreshDevices = useCallback(() => {
    api.adbDevices().then((d) => setDevices(d.devices)).catch(() => setDevices([]));
  }, []);

  const refreshCameras = useCallback(() => {
    setCameras(null);
    api.sourceCameras()
      .then((r) => setCameras(r.cameras ?? []))
      .catch(() => setCameras([]));
  }, []);

  useEffect(() => {
    if (active === "scrcpy" && devices === null) refreshDevices();
  }, [active, devices, refreshDevices]);

  useEffect(() => {
    if (active === "scrcpy" && cameras === null) refreshCameras();
  }, [active, cameras, refreshCameras]);

  const apply = () => {
    const width = parseInt(w), height = parseInt(h);
    if (width > 0 && height > 0) onResolution(width, height);
  };

  const switchSource = async () => {
    setBusy(true);
    setErr(null);
    try {
      const patch: Record<string, unknown> = { type: active };
      if (active === "scrcpy") {
        patch.transport = transport;
        if (transport === "wifi") patch.wifi_addr = addr.trim();
      }
      await api.sourceSwitch(patch);
      setPicked(null);
      refreshDevices();
    } catch (e) {
      setErr(String(e));
    } finally {
      setBusy(false);
    }
  };

  const applyPhone = async () => {
    setBusy(true);
    setErr(null);
    try {
      await api.sourceSwitch({
        camera_id: activeCam === "auto" ? "" : activeCam,
        camera_zoom: Number.isFinite(zoomVal) ? zoomVal : 1,
        max_fps: Number.isFinite(fpsVal) ? fpsVal : 30,
        max_size: Number.isFinite(sizeVal) ? sizeVal : 1280,
        orientation: Number.isFinite(orientVal) ? orientVal : 0,
      });
      refreshCameras();
    } catch (e) {
      setErr(String(e));
    } finally {
      setBusy(false);
    }
  };

  const connectWifi = async () => {
    if (!addr.trim()) return;
    setBusy(true);
    setErr(null);
    try {
      await api.adbConnect(addr.trim());
      refreshDevices();
    } catch (e) {
      setErr(String(e));
    } finally {
      setBusy(false);
    }
  };

  const [tiltMsg, setTiltMsg] = useState<string | null>(null);
  const readTilt = async () => {
    setTiltMsg(null);
    try {
      const r = await api.phoneTilt();
      // apply straight to the solver + config: re-read anytime, the values
      // are estimates but overridable in Calibration → Camera geometry
      await api.cameraGeometry({
        camera_pitch_deg: r.pitch_deg_est,
        camera_roll_deg: r.roll_deg_est,
      });
      setTiltMsg(`applied: pitch ${r.pitch_deg_est}° · roll ${r.roll_deg_est}° (saved to config)`);
    } catch (e) {
      setTiltMsg(String(e));
    }
  };

  const camLabel = cam?.kind === "scrcpy"
    ? `phone (${src?.transport ?? "?"}/${src?.mode ?? "?"})`
    : `webcam ${cam?.index ?? "?"}`;

  return (
    <Panel title="Camera">
      <div className="row">
        <button
          className={active === "opencv" ? "chip on" : "chip"}
          onClick={() => setPicked("opencv")}
          style={active === "opencv" ? { borderColor: "#4caf50", color: "#a5d6a7" } : undefined}
        >
          Webcam
        </button>
        <button
          className={active === "scrcpy" ? "chip on" : "chip"}
          onClick={() => setPicked("scrcpy")}
          style={active === "scrcpy" ? { borderColor: "#4caf50", color: "#a5d6a7" } : undefined}
        >
          Phone (scrcpy)
        </button>
        <button onClick={switchSource} disabled={busy || (picked === null)}>
          {busy ? "…" : "Switch"}
        </button>
      </div>

      {active === "scrcpy" && (
        <>
          <div className="row">
            <button
              className={transport === "usb" ? "chip on" : "chip"}
              onClick={() => setTransport("usb")}
              style={transport === "usb" ? { borderColor: "#4caf50", color: "#a5d6a7" } : undefined}
            >
              USB
            </button>
            <button
              className={transport === "wifi" ? "chip on" : "chip"}
              onClick={() => setTransport("wifi")}
              style={transport === "wifi" ? { borderColor: "#4caf50", color: "#a5d6a7" } : undefined}
            >
              Wi-Fi adb
            </button>
          </div>
          {transport === "wifi" && (
            <div className="row">
              <input
                value={addr}
                onChange={(e) => setAddr(e.target.value)}
                placeholder="192.168.x.x:port"
              />
              <button onClick={connectWifi} disabled={busy || !addr.trim()}>
                Connect
              </button>
            </div>
          )}
          <div className="hint">
            {devices === null
              ? "adb: …"
              : devices.length === 0
                ? "adb: no devices"
                : devices.map((d) => `${d.serial} (${d.state})`).join(", ")}
          </div>

          <div className="sep" />
          <div className="row">
            <span className="hint">camera</span>
            <select value={activeCam}
                    onChange={(e) => setSelCam(e.target.value)}>
              <option value="auto">auto ({cur.camera_facing ?? "back"})</option>
              {(cameras ?? []).map((c) => (
                <option key={c.id} value={c.id}>
                  {c.id}: {c.facing} ({c.max_resolution})
                </option>
              ))}
            </select>
            <button onClick={refreshCameras} disabled={busy}>↻</button>
          </div>
          {camMeta && (
            <div className="hint">
              fps: {camMeta.fps.join(", ")} · zoom {camMeta.zoom_range[0]}–
              {camMeta.zoom_range[1]} · {camMeta.sizes.length} capture sizes
            </div>
          )}
          <div className="row">
            <span className="hint">zoom</span>
            <input
              type="range" min={zoomLo} max={zoomHi} step={0.1}
              value={Number.isFinite(zoomVal) ? zoomVal : 1}
              onChange={(e) => setZoom(e.target.value)}
            />
            <input
              className="num" value={zoom}
              placeholder={String(cur.camera_zoom ?? 1)}
              onChange={(e) => setZoom(e.target.value)}
            />
          </div>
          <div className="row">
            <span className="hint">fps</span>
            <select value={String(fpsVal)}
                    onChange={(e) => setFps(e.target.value)}>
              {fpsOptions.map((f) => (
                <option key={f} value={String(f)}>{f}</option>
              ))}
            </select>
            <span className="hint">max size</span>
            <select value={String(sizeVal)}
                    onChange={(e) => setSizeCap(e.target.value)}>
              {SIZE_CAPS.map((s) => (
                <option key={s} value={String(s)}>{s}</option>
              ))}
            </select>
          </div>
          <div className="row">
            <span className="hint">orientation</span>
            <select value={String(orientVal)}
                    onChange={(e) => setOrient(e.target.value)}>
              {ORIENTATIONS.map((o) => (
                <option key={o} value={String(o)}>{o}°</option>
              ))}
            </select>
            <button onClick={applyPhone} disabled={busy}>
              {busy ? "…" : "Apply phone"}
            </button>
          </div>
          <div className="row">
            <button onClick={readTilt} disabled={busy}>
              Read phone tilt
            </button>
            {tiltMsg && <span className="hint">{tiltMsg}</span>}
          </div>
          <div className="hint">
            Apply restarts the phone stream with these settings (persisted).
          </div>

          <div className="hint">
            {src?.state ?? "—"}
            {src?.serial ? ` · ${src.serial}` : ""}
            {src?.frame_ms
              ? ` · frames p50 ${src.frame_ms.p50}/p90 ${src.frame_ms.p90}/max ${src.frame_ms.max} ms`
              : ""}
            {src?.phone_temp != null
              ? (src.phone_temp >= 39
                  ? ` · phone ${src.phone_temp.toFixed(1)}°C (hot!)`
                  : ` · phone ${src.phone_temp.toFixed(1)}°C`)
              : ""}
            {src?.error ? ` · ${src.error}` : ""}
          </div>
        </>
      )}
      {err && <div className="hint" style={{ color: "#e57373" }}>{err}</div>}

      <div className="sep" />
      <CameraPreview />
      <div className="kv">
        <span className={cam?.opened ? "ok" : "bad"}>
          {camLabel}: {cam?.opened ? "ok" : "CLOSED"}
        </span>
        <span>
          {cam?.width ?? "?"}×{cam?.height ?? "?"} · {cam?.fps?.toFixed(1)} fps
        </span>
        <span className="hint">last frame {cam?.last_frame_age_s ?? "?"} s ago</span>
      </div>

      <div className="sep" />
      <div className="kv">
        <span>requested</span>
        <span>
          {res
            ? `${res.requested.width}${res.requested.height ? `×${res.requested.height}` : " (max size)"}`
            : "…"}
        </span>
        <span>actual</span>
        <span>{res?.actual ? `${res.actual[0]}×${res.actual[1]}` : "…"}</span>
      </div>
      {cam?.kind !== "scrcpy" && (
        <div className="row">
          <input className="num" value={w} onChange={(e) => setW(e.target.value)} placeholder="1280" />
          <span>×</span>
          <input className="num" value={h} onChange={(e) => setH(e.target.value)} placeholder="720" />
          <button onClick={apply}>Apply</button>
        </div>
      )}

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
