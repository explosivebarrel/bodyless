import { useState } from "react";
import { api, type ResolutionState, type Status } from "../api";
import { toast } from "../toast";
import { CameraPreview } from "./CameraPreview";
import { PhoneSettingsModal } from "./PhoneSettingsModal";
import { Panel } from "./Panel";

export function CameraPanel({
  status,
  resolution,
  onMirror,
  onMirrorTrackers,
  onAnchorRelative,
  onOutputs,
  onResolution,
  onGear,
}: {
  status: Status | null;
  resolution: ResolutionState | null;
  onMirror: (v: boolean) => void;
  onMirrorTrackers: (v: boolean) => void;
  onAnchorRelative?: (v: boolean) => void;
  onOutputs: (osc?: boolean, slimevr?: boolean) => void;
  onResolution: (w: number, h: number) => void;
  onGear: () => void;
}) {
  const cam = status?.camera;
  const src = status?.source;
  const mirror = cam?.mirror ?? false;
  const res = resolution;

  const [picked, setPicked] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [tiltBusy, setTiltBusy] = useState(false);
  const [showPhone, setShowPhone] = useState(false);
  const [w, setW] = useState<string>("");
  const [h, setH] = useState<string>("");

  const active = picked ?? cam?.kind ?? "opencv";

  const readTilt = async () => {
    setTiltBusy(true);
    try {
      const r = await api.phoneTilt();
      const patch: Record<string, unknown> = {
        camera_pitch_deg: r.pitch_deg_est,
      };
      let note = `pitch ${r.pitch_deg_est}°`;
      if (r.roll_deg_est != null) {
        patch.camera_roll_deg = r.roll_deg_est;
        note += `, roll ${r.roll_deg_est}°`;
      }
      await api.cameraGeometry(patch);
      toast(`tilt applied: ${note} (saved)`, "ok");
    } catch (e) {
      toast(String(e), "error");
    } finally {
      setTiltBusy(false);
    }
  };

  const switchSource = async () => {
    setBusy(true);
    try {
      await api.sourceSwitch({ type: active });
      setPicked(null);
    } catch (e) {
      toast(String(e), "error");
    } finally {
      setBusy(false);
    }
  };

  const applyRes = () => {
    const width = parseInt(w), height = parseInt(h);
    if (width > 0 && height > 0) {
      onResolution(width, height);
    } else {
      toast("resolution: enter two positive integers", "error");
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
        >
          Webcam
        </button>
        <button
          className={active === "scrcpy" ? "chip on" : "chip"}
          onClick={() => setPicked("scrcpy")}
        >
          Phone (scrcpy)
        </button>
        <button onClick={switchSource} disabled={busy || picked === null}>
          {busy ? "…" : "Switch"}
        </button>
        {active === "scrcpy" ? (
          <>
            <button onClick={() => setShowPhone(true)}>Configure phone…</button>
            <button onClick={readTilt} disabled={tiltBusy}
                    title="Запросить углы pitch и roll с акселерометра телефона через adb и обновить наклон камеры">
              {tiltBusy ? "…" : "📐 Read tilt"}
            </button>
          </>
        ) : (
          <button
            disabled={tiltBusy}
            onClick={async () => {
              setTiltBusy(true);
              try {
                const r = await api.calibCameraAuto({ mode: "auto", marker_size_cm: 16, apply: true });
                if (r.error) toast(r.error, "error");
                else toast(
                  `CV (${r.method}): pitch ${r.pitch_deg}°, roll ${r.roll_deg}°`
                  + (r.camera_height_m != null ? `, height ${r.camera_height_m}m` : ""),
                  "ok"
                );
              } catch (e) {
                toast(String(e), "error");
              } finally {
                setTiltBusy(false);
              }
            }}
            title="Автоматически определить pitch/roll вебкамеры (по ArUco-маркеру на полу или вертикалям комнаты)"
          >
            {tiltBusy ? "…" : "📐 Auto-tilt (CV)"}
          </button>
        )}
      </div>

      <div className="kv">
        <span className={cam?.opened ? "ok" : "bad"}>
          {camLabel}: {cam?.opened ? "ok" : "CLOSED"}
        </span>
        <span>
          {cam?.width ?? "?"}×{cam?.height ?? "?"} · {cam?.fps?.toFixed(1)} fps
        </span>
        <span className="hint">
          tilt: {status?.solve?.camera_pitch_deg != null ? `${status.solve.camera_pitch_deg.toFixed(1)}°` : "—"}
          {status?.solve?.camera_roll_deg ? ` · roll ${status.solve.camera_roll_deg.toFixed(1)}°` : ""}
        </span>
      </div>
      {cam?.kind === "scrcpy" && (
        <div className="hint">
          {src?.state ?? "—"}
          {src?.serial ? ` · ${src.serial}` : ""}
          {src?.frame_ms
            ? ` · frames p50 ${src.frame_ms.p50}/p90 ${src.frame_ms.p90} ms`
            : ""}
          {src?.phone_temp != null
            ? ` · phone ${src.phone_temp.toFixed(1)}°C`
              + (src.phone_temp >= 39 ? " (hot!)" : "")
            : ""}
          {src?.error ? ` · ${src.error}` : ""}
        </div>
      )}
      {cam?.kind === "scrcpy" && src?.fps_clamped && (
        <div className="bad">
          camera clamps to {cam.fps?.toFixed(1)} fps — the device rejects the
          requested rate at this size (details in Configure phone)
        </div>
      )}

      <div className="sep" />
      <CameraPreview />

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
        {cam?.kind !== "scrcpy" && (
          <>
            <input className="num" value={w} onChange={(e) => setW(e.target.value)} placeholder="1280" />
            <span>×</span>
            <input className="num" value={h} onChange={(e) => setH(e.target.value)} placeholder="720" />
            <button onClick={applyRes}>Apply</button>
          </>
        )}
        <label className="check"
               title="Зеркалит входной видеопоток (горизонтальный флип). Включайте ТОЛЬКО для фронтальных селфи-камер, которые аппаратное зеркалят картинку! Для обычных камер держите выключенным.">
          <input
            type="checkbox"
            checked={mirror}
            onChange={(e) => onMirror(e.target.checked)}
          />
          mirror video
        </label>
        <label className="check"
               title="Зеркалирует 3D-трекеры в пространстве (X -> -X) с автоматической сменой сторон (R <-> L), исключая перекрещивание ног.">
          <input
            type="checkbox"
            checked={status?.solve?.mirror_trackers ?? false}
            onChange={(e) => onMirrorTrackers(e.target.checked)}
          />
          mirror trackers
        </label>
        <label className="check"
               title="Передавать координаты трекеров относительно точки якоря (P - P_anchor). Стоя на якоре, трекеры будут в нуле (0, Y, 0) игрового пространства VRChat.">
          <input
            type="checkbox"
            checked={status?.solve?.anchor_relative ?? false}
            onChange={(e) => onAnchorRelative?.(e.target.checked)}
          />
          anchor relative
        </label>
        <label className="check"
               title="VRChat OSC trackers directly (positions + rotations, lowest latency)">
          <input
            type="checkbox"
            checked={status?.outputs?.osc ?? false}
            onChange={(e) => onOutputs(e.target.checked, undefined)}
          />
          OSC
        </label>
        <label className="check"
               title="SlimeVR feeder (server FKs its own skeleton, SteamVR trackers)">
          <input
            type="checkbox"
            checked={status?.outputs?.slimevr ?? false}
            onChange={(e) => onOutputs(undefined, e.target.checked)}
          />
          SlimeVR
        </label>
        <button className="chip" title="overlay style"
                onClick={onGear}>⚙ overlay</button>
      </div>

      {showPhone && (
        <PhoneSettingsModal status={status} onClose={() => setShowPhone(false)} />
      )}
    </Panel>
  );
}
