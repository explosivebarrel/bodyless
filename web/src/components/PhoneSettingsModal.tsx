import { useCallback, useEffect, useState } from "react";
import {
  api, type AdbDevice, type PhoneCamera, type SourceInfo, type Status,
} from "../api";
import { toast } from "../toast";
import { Modal } from "./Modal";

const SIZE_CAPS = [960, 1280, 1600, 1920, 2560];
const ORIENTATIONS: { value: number; label: string }[] = [
  { value: 0, label: "0° (raw sensor / landscape)" },
  { value: 90, label: "90° (portrait)" },
  { value: 180, label: "180° (landscape flipped)" },
  { value: 270, label: "270° (portrait flipped)" },
];

/** Phone (scrcpy) stream configuration: transport, adb, camera selection,
 * zoom/fps/size/orientation, tilt read. Lives in a modal — the Camera panel
 * only keeps a compact summary. */
export function PhoneSettingsModal({
  status, onClose,
}: {
  status: Status | null;
  onClose: () => void;
}) {
  const cur: Partial<SourceInfo> = status?.source ?? {};
  const [transport, setTransport] = useState<"usb" | "wifi">(
    (cur.transport as "usb" | "wifi") ?? "usb");
  const [addr, setAddr] = useState("");
  const [devices, setDevices] = useState<AdbDevice[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [cameras, setCameras] = useState<PhoneCamera[] | null>(null);
  const [selCam, setSelCam] = useState<string>(
    cur.camera_id ? cur.camera_id : "auto");
  const [zoom, setZoom] = useState("");
  const [fps, setFps] = useState("");
  const [sizeCap, setSizeCap] = useState("");
  const [orient, setOrient] = useState("");

  const activeCam = selCam;
  const camMeta = cameras?.find((c) => c.id === activeCam);
  const [zoomLo, zoomHi] = camMeta?.zoom_range ?? [1, 10];
  const zoomVal = zoom !== "" ? parseFloat(zoom) : (cur.camera_zoom ?? 1);
  const fpsOptions = camMeta?.fps ?? [15, 30, 60];
  const fpsVal = fps !== "" ? parseInt(fps) : (cur.max_fps ?? 30);
  const sizeVal = sizeCap !== "" ? parseInt(sizeCap) : (cur.max_size ?? 1280);
  const orientVal = orient !== "" ? parseInt(orient) : (cur.orientation ?? 0);

  const refreshDevices = useCallback(() => {
    api.adbDevices().then((d) => setDevices(d.devices)).catch(() => setDevices([]));
  }, []);

  // Wi-Fi adb serials look like "192.168.x.x:port" — plain hex strings are USB
  const wifiDevs = (devices ?? []).filter((d) => d.serial.includes(":"));
  const usbDevs = (devices ?? []).filter((d) => !d.serial.includes(":"));

  const disconnectWifi = async (serial: string) => {
    setBusy(true);
    try {
      await api.adbDisconnect(serial);
      toast(`adb disconnected ${serial}`, "ok");
      refreshDevices();
    } catch (e) {
      toast(String(e), "error");
    } finally {
      setBusy(false);
    }
  };

  const switchTransport = async (t: "usb" | "wifi") => {
    setBusy(true);
    try {
      if (t === "wifi") {
        if (!addr.trim()) {
          toast("enter a Wi-Fi adb address first", "error");
          setBusy(false);
          return;
        }
        await api.adbConnect(addr.trim());
      }
      await api.sourceSwitch({ transport: t,
                               device_serial: t === "usb" ? "" : addr.trim() });
      toast(`switched to ${t} — stream restarting`, "ok");
      refreshDevices();
      refreshCameras();
    } catch (e) {
      toast(String(e), "error");
    } finally {
      setBusy(false);
    }
  };


  const refreshCameras = useCallback(() => {
    setCameras(null);
    api.sourceCameras()
      .then((r) => setCameras(r.cameras ?? []))
      .catch(() => setCameras([]));
  }, []);

  useEffect(() => {
    refreshDevices();
    refreshCameras();
  }, [refreshDevices, refreshCameras]);

  const connectWifi = async () => {
    if (!addr.trim()) return;
    setBusy(true);
    try {
      await api.adbConnect(addr.trim());
      toast(`adb connected ${addr.trim()}`, "ok");
      refreshDevices();
    } catch (e) {
      toast(String(e), "error");
    } finally {
      setBusy(false);
    }
  };

  const applyPhone = async () => {
    setBusy(true);
    try {
      const patch: Record<string, unknown> = {
        transport,
        camera_id: activeCam === "auto" ? "" : activeCam,
        camera_zoom: Number.isFinite(zoomVal) ? zoomVal : 1,
        max_fps: Number.isFinite(fpsVal) ? fpsVal : 30,
        max_size: Number.isFinite(sizeVal) ? sizeVal : 1280,
        orientation: Number.isFinite(orientVal) ? orientVal : 0,
      };
      if (transport === "wifi" && addr.trim()) patch.wifi_addr = addr.trim();
      await api.sourceSwitch(patch);
      toast("phone stream settings applied", "ok");
      refreshCameras();
    } catch (e) {
      toast(String(e), "error");
    } finally {
      setBusy(false);
    }
  };

  const readTilt = async () => {
    setBusy(true);
    try {
      const r = await api.phoneTilt();
      const patch: Record<string, unknown> = {
        camera_pitch_deg: r.pitch_deg_est,
      };
      let note = `pitch ${r.pitch_deg_est}°`;
      if (r.roll_deg_est != null) {
        patch.camera_roll_deg = r.roll_deg_est;
        note += ` · roll ${r.roll_deg_est}°`;
      } else if (r.note) {
        note += ` — ${r.note}`;
      }
      await api.cameraGeometry(patch);
      toast(`tilt applied: ${note} (saved to config)`, "ok");
    } catch (e) {
      toast(String(e), "error");
    } finally {
      setBusy(false);
    }
  };

  return (
    <Modal title="Phone camera settings" onClose={onClose}>
      <div className="row">
        <button
          className={transport === "usb" ? "chip on" : "chip"}
          onClick={() => setTransport("usb")}
        >
          USB
        </button>
        <button
          className={transport === "wifi" ? "chip on" : "chip"}
          onClick={() => setTransport("wifi")}
        >
          Wi-Fi adb
        </button>
        {transport === "wifi" && (
          <>
            <input
              value={addr}
              onChange={(e) => setAddr(e.target.value)}
              placeholder="192.168.x.x:port"
            />
            <button onClick={connectWifi} disabled={busy || !addr.trim()}>
              Connect
            </button>
          </>
        )}
      </div>
      <div className="hint">
        connections — USB: {usbDevs.length === 0 ? "none" : usbDevs.map((d) => d.serial).join(", ")}
        {" · Wi-Fi: "}
        {wifiDevs.length === 0 ? "none" : wifiDevs.map((d) => d.serial).join(", ")}
      </div>
      <div className="row">
        <button onClick={() => switchTransport("usb")} disabled={busy || usbDevs.length === 0}>
          Switch to USB
        </button>
        <button onClick={() => switchTransport("wifi")}
                disabled={busy || (!addr.trim() && wifiDevs.length === 0)}>
          Switch to Wi-Fi
        </button>
        {wifiDevs.map((d) => (
          <button key={d.serial} onClick={() => disconnectWifi(d.serial)}
                  disabled={busy} title="drop this wireless adb connection">
            ✕ {d.serial}
          </button>
        ))}
      </div>
      <div className="hint">
        a Wi-Fi connection blocks nothing automatically — disconnect it here
        first if USB does not pick up (adb can hold one transport per device).
      </div>

      <div className="sep" />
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
            <option key={o.value} value={String(o.value)}>{o.label}</option>
          ))}
        </select>
        <button onClick={applyPhone} disabled={busy}>
          {busy ? "…" : "Apply — restart stream"}
        </button>
      </div>
      {cur.fps_clamped && (
        <div className="hint" style={{ color: "var(--bad, #e57373)" }}>
          requested {cur.max_fps} fps, the camera delivers {cur.fps} — the
          device clamped it silently (not supported at this size, or thermal
          throttling). max_fps is only a hint to scrcpy; try a smaller size or
          accept the lower rate.
        </div>
      )}
      <div className="row">
        <button onClick={readTilt} disabled={busy}>Read phone tilt</button>
      </div>
      <div className="hint">
        tilt = pitch (camera down/up from gravity) + roll (lean around the
        view axis; ~0 for a level stand). Press it AFTER the phone is on its
        stand — a flat phone refuses to apply. Yaw is not measurable from an
        accelerometer and VRChat calibration absorbs it anyway.
      </div>
      <div className="hint">
        Apply restarts the phone stream with these settings (persisted).
        Camera/zoom changes shift the real focal length — re-run FOV
        calibration afterwards.
      </div>
    </Modal>
  );
}
