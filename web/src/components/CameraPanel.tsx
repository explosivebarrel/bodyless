import { useCallback, useEffect, useState } from "react";
import { api, type AdbDevice, type ResolutionState, type Status } from "../api";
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

  const refreshDevices = useCallback(() => {
    api.adbDevices().then((d) => setDevices(d.devices)).catch(() => setDevices([]));
  }, []);

  useEffect(() => {
    if (active === "scrcpy" && devices === null) refreshDevices();
  }, [active, devices, refreshDevices]);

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
          <div className="hint">
            {src?.state ?? "—"}
            {src?.serial ? ` · ${src.serial}` : ""}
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
      <div className="row">
        <input className="num" value={w} onChange={(e) => setW(e.target.value)} placeholder="1280" />
        <span>×</span>
        <input className="num" value={h} onChange={(e) => setH(e.target.value)} placeholder="720" />
        <button onClick={apply}>Apply</button>
      </div>
      <div className="hint">
        {cam?.kind === "scrcpy"
          ? "phone stream: the larger side is capped by this size."
          : "OBS canvas and scrcpy window must match this aspect."}
      </div>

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
