import { useEffect, useState } from "react";
import { useI18n } from "../i18n";
import { Icon } from "./Icon";
import {
  api,
  type CameraMode,
  type CameraSlotStatus,
  type CaptureDevice,
  type ResolutionState,
  type Status,
} from "../api";
import { toast } from "../toast";
import { CameraPreview, MjpegImg, PREVIEW_RESOLUTIONS } from "./CameraPreview";
import { PhoneSettingsModal } from "./PhoneSettingsModal";
import { PrivacyModal } from "./PrivacyModal";
import { OutputsControls } from "./OutputsControls";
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
  onOutputs: (osc?: boolean, slimevr?: boolean, vmt?: boolean, openvr_native?: boolean) => void;
  onResolution: (w: number, h: number) => void;
  onGear: () => void;
}) {
  const { t } = useI18n();
  const cam = status?.camera;
  const src = status?.source;
  const slots: CameraSlotStatus[] = status?.cameras ?? (cam ? [{
    slot: 0,
    role: "primary",
    enabled: true,
    type: cam.kind,
    index: cam.index ?? 0,
    opened: cam.opened,
    fps: cam.fps ?? 0,
    size: (resolution?.actual && resolution.actual[0] != null && resolution.actual[1] != null)
      ? [resolution.actual[0], resolution.actual[1]]
      : null,
    rotate_deg: 0,
    autofocus: true,
    mirror_input: cam.mirror,
    fov_deg: status?.solve?.fov_deg ?? 100,
    pitch_deg: status?.solve?.camera_pitch_deg ?? 0,
    roll_deg: status?.solve?.camera_roll_deg ?? 0,
    height_m: status?.solve?.camera_height_m ?? 1.2,
    calibrated: true,
  }] : []);

  const [devices, setDevices] = useState<CaptureDevice[]>([]);
  const [devLoading, setDevLoading] = useState(false);
  const [activeSlot, setActiveSlot] = useState<number>(0);
  const [splitGrid, setSplitGrid] = useState<boolean>(false);
  const [pickedType, setPickedType] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [tiltBusy, setTiltBusy] = useState(false);
  const [multiBusy, setMultiBusy] = useState(false);
  const [showPhone, setShowPhone] = useState(false);
  const [showPrivacyCfg, setShowPrivacyCfg] = useState(false);
  const [w, setW] = useState<string>("");
  const [h, setH] = useState<string>("");
  const [fovIn, setFovIn] = useState<string>("");
  const [zoomIn, setZoomIn] = useState<string>("");
  const [splitRes, setSplitRes] = useState<string>(() => localStorage.getItem("preview_res") ?? "480p");
  const [splitFps, setSplitFps] = useState<string>(() => localStorage.getItem("preview_fps") ?? "10");
  const [splitNonce, setSplitNonce] = useState<number>(0);

  const refreshDevices = async () => {
    setDevLoading(true);
    try {
      const r = await api.sourceDevices();
      setDevices(r.devices ?? []);
    } catch {
      /* server might be offline */
    } finally {
      setDevLoading(false);
    }
  };

  useEffect(() => {
    void refreshDevices();
  }, []);

  // Clamp activeSlot if a camera was removed
  const currentSlot = slots.find((s) => s.slot === activeSlot) ?? slots[0];
  const slotId = currentSlot?.slot ?? 0;
  const isPrimary = slotId === 0;
  const activeType = isPrimary ? (pickedType ?? cam?.kind ?? "opencv") : "opencv";

  const [modes, setModes] = useState<(CameraMode & { verified?: boolean; fps_actual?: number })[]>([]);
  const [modesNonce, setModesNonce] = useState(0);
  const [probeState, setProbeState] = useState<{ running: boolean; progress_pct: number; message: string; error: string | null } | null>(null);

  useEffect(() => {
    if (!currentSlot || activeType === "scrcpy") {
      setModes([]);
      return;
    }
    const dev = devices.find((d) => d.index === currentSlot.index);
    let cancelled = false;
    api.cameraModes(currentSlot.index, dev?.name, currentSlot.dshow)
      .then((r) => { if (!cancelled) setModes((r.modes ?? []) as (CameraMode & { verified?: boolean; fps_actual?: number })[]); })
      .catch(() => { if (!cancelled) setModes([]); });
    return () => { cancelled = true; };
  }, [currentSlot?.index, currentSlot?.dshow, activeType, devices, modesNonce]);

  useEffect(() => {
    if (!probeState?.running) return;
    let alive = true;
    const id = window.setInterval(() => {
      fetch("/api/camera/probe/status")
        .then((r) => (r.ok ? r.json() : null))
        .then((st) => {
          if (!alive || !st) return;
          setProbeState(st);
          if (!st.running) {
            if (st.error) toast(st.error, "error");
            else toast(`${t("cam.probeDone")} (${st.modes_found ?? 0})`, "ok");
            setModesNonce((n) => n + 1);
          }
        })
        .catch(() => {});
    }, 500);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, [probeState?.running, t]);

  const startProbe = () => {
    if (!currentSlot) return;
    fetch("/api/camera/probe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        slot: slotId,
        index: currentSlot.index,
        dshow: currentSlot.dshow,
        force: true,
      }),
    })
      .then((r) => r.json())
      .then((st) => setProbeState(st))
      .catch((e) => toast(String(e), "error"));
  };

  const deviceLabel = (idx: number) => {
    const found = devices.find((d) => d.index === idx);
    return found ? found.label : `#${idx} USB Camera`;
  };

  const readPhoneTilt = async () => {
    setTiltBusy(true);
    try {
      const r = await api.phoneTilt();
      const patch: Record<string, unknown> = { camera_pitch_deg: r.pitch_deg_est };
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

  const getMarkerCm = () => {
    try {
      const v = parseFloat(localStorage.getItem("aruco_marker_cm") || "16");
      return isNaN(v) || v <= 0 ? 16 : v;
    } catch {
      return 16;
    }
  };

  const autoTiltCV = async (targetSlot: number) => {
    setTiltBusy(true);
    try {
      const r = await api.calibCameraAuto({
        mode: "auto",
        marker_size_cm: getMarkerCm(),
        apply: true,
        slot: targetSlot,
      });
      if (r.error) toast(r.error, "error");
      else toast(
        `Cam #${targetSlot} (${r.method}): pitch ${r.pitch_deg}°, roll ${r.roll_deg}°`
        + (r.camera_height_m != null ? `, height ${r.camera_height_m}m` : ""),
        "ok"
      );
    } catch (e) {
      toast(String(e), "error");
    } finally {
      setTiltBusy(false);
    }
  };

  const switchPrimaryType = async (nextType: string) => {
    setPickedType(nextType);
    setBusy(true);
    try {
      await api.sourceSwitch({ type: nextType });
      setPickedType(null);
      toast(`Switched to ${nextType === "scrcpy" ? "Phone (scrcpy)" : "Webcam"}`, "ok");
    } catch (e) {
      toast(String(e), "error");
    } finally {
      setBusy(false);
    }
  };

  const addCamera = async () => {
    setBusy(true);
    try {
      // Pick first unused device index if available
      const used = new Set(slots.map((s) => s.index));
      const freeDev = devices.find((d) => !used.has(d.index));
      const nextIdx = freeDev ? freeDev.index : slots.length;
      const r = await api.configCameras({ action: "add", index: nextIdx, rotate_deg: 0, fov_deg: 80 });
      if (r.slot != null) setActiveSlot(r.slot);
      toast(`Added camera slot #${r.slot ?? slots.length} (${deviceLabel(nextIdx)})`, "ok");
    } catch (e) {
      toast(String(e), "error");
    } finally {
      setBusy(false);
    }
  };

  const removeCamera = async (targetSlot: number) => {
    setBusy(true);
    try {
      await api.configCameras({ action: "remove", slot: targetSlot });
      setActiveSlot(0);
      toast(`Removed camera #${targetSlot}`, "ok");
    } catch (e) {
      toast(String(e), "error");
    } finally {
      setBusy(false);
    }
  };

  const updateSlot = async (targetSlot: number, patch: Record<string, unknown>, msg?: string) => {
    try {
      await api.configCameras({ action: "update", slot: targetSlot, ...patch });
      if (msg) toast(msg, "ok");
    } catch (e) {
      toast(String(e), "error");
    }
  };

  const applyRes = () => {
    const width = parseInt(w, 10), height = parseInt(h, 10);
    if (width > 0 && height > 0) {
      if (isPrimary) {
        onResolution(width, height);
      } else {
        void updateSlot(slotId, { width, height }, `Cam #${slotId}: ${width}×${height}`);
      }
      setW("");
      setH("");
    } else {
      toast("resolution: enter two positive integers", "error");
    }
  };

  return (
    <Panel title={`Cameras (${slots.length})`}>
      {/* Camera slot tabs + Add Camera + Split View */}
      <div className="row" style={{ flexWrap: "wrap", gap: 6, marginBottom: 6 }}>
        {slots.map((s) => {
          const isSel = s.slot === slotId;
          const shortName = s.type === "scrcpy"
            ? `Cam ${s.slot}: Phone`
            : `Cam ${s.slot}: ${deviceLabel(s.index)}`;
          return (
            <button
              key={s.slot}
              className={isSel ? "chip on" : "chip"}
              onClick={() => setActiveSlot(s.slot)}
              title={`${shortName} (${s.opened ? `${s.fps} fps` : "offline"})`}
            >
              <span style={{ color: s.opened ? "#22d3ee" : "#f97316", marginRight: 5 }}>●</span>
              {shortName}
            </button>
          );
        })}
        <button
          className="chip"
          disabled={busy}
          onClick={addCamera}
          title={t("cam.addCamera")}
        >
          {t("cam.addCamera")}
        </button>
        {slots.length > 1 && (
          <>
            <button
              className={splitGrid ? "chip on" : "chip"}
              onClick={() => setSplitGrid((v) => !v)}
              title={t("cam.splitView")}
            >
              <Icon name="grid_view" size={14} /> {t("cam.splitView")}
            </button>
            {(() => {
              const privMode = status?.overlay?.privacy_mode ?? "off";
              const isOff = privMode === "off";
              return (
                <select
                  value={privMode}
                  disabled={busy}
                  onChange={(e) => {
                    const mode = e.target.value as "off" | "hide" | "skeleton" | "contours" | "posterize" | "body_mosaic";
                    if (mode === "off" && privMode !== "off") {
                      const ok = window.confirm(t("privacy.confirmOff"));
                      if (!ok) return;
                    }
                    setBusy(true);
                    api
                      .setOverlay({ privacy_mode: mode })
                      .then(() => toast(t("privacy.updated"), mode === "off" ? "error" : "ok"))
                      .catch((err) => toast(String(err), "error"))
                      .finally(() => setBusy(false));
                  }}
                  title={t("privacy.modalTitle")}
                  style={{
                    height: 30,
                    fontSize: 12,
                    padding: "2px 8px",
                    ...(isOff
                      ? {
                          borderColor: "#ef4444",
                          background: "rgba(239, 68, 68, 0.22)",
                          color: "#fecaca",
                          fontWeight: 600,
                        }
                      : {}),
                  }}
                >
                  <option value="off" style={{ background: "#7f1d1d", color: "#fecaca" }}>
                    {t("privacy.mode.off")}
                  </option>
                  <option value="hide">{t("privacy.mode.hide")}</option>
                  <option value="skeleton">{t("privacy.mode.skeleton")}</option>
                  <option value="contours">{t("privacy.mode.contours")}</option>
                  <option value="posterize">{t("privacy.mode.posterize")}</option>
                  <option value="body_mosaic">{t("privacy.mode.body_mosaic")}</option>
                </select>
              );
            })()}
            <button
              className="chip"
              title={t("privacy.settings")}
              onClick={() => setShowPrivacyCfg(true)}
              style={{ height: 30, padding: "0 10px" }}
            >
              <Icon name="settings" size={14} />
            </button>
            {(() => {
              const syncMode = status?.solve?.multicam_sync_mode ?? "sync";
              const isLatest = syncMode === "latest";
              const triOn = status?.solve?.multicam_triangulate ?? true;
              return (
                <>
                  <button
                    className={triOn ? "chip on" : "chip"}
                    disabled={busy}
                    onClick={() => {
                      const next = !triOn;
                      setBusy(true);
                      api
                        .configMulticamSync({ triangulate: next })
                        .then(() =>
                          toast(next ? t("cam.triOn") : t("cam.triOff"), "ok"),
                        )
                        .catch((e) => toast(String(e), "error"))
                        .finally(() => setBusy(false));
                    }}
                    title={`${t("cam.triOn")} / ${t("cam.triOff")}`}
                  >
                    {triOn ? <><Icon name="view_in_ar" size={14} /> {t("cam.triOn")}</> : <><Icon name="bolt" size={14} /> {t("cam.triOff")}</>}
                  </button>
                  <button
                    className={isLatest ? "chip on" : "chip"}
                    disabled={busy || !triOn}
                    onClick={() => {
                      const next = isLatest ? "sync" : "latest";
                      setBusy(true);
                      api
                        .configMulticamSync({ mode: next })
                        .then(() =>
                          toast(next === "latest" ? t("cam.pairLatest") : t("cam.pairSync"), "ok"),
                        )
                        .catch((e) => toast(String(e), "error"))
                        .finally(() => setBusy(false));
                    }}
                    title={`${t("cam.pairLatest")} / ${t("cam.pairSync")}`}
                  >
                    {isLatest ? <><Icon name="bolt" size={14} /> {t("cam.pairLatest")}</> : <><Icon name="schedule" size={14} /> {t("cam.pairSync")}</>}
                  </button>
                </>
              );
            })()}
          </>
        )}
        <button
          className="chip"
          disabled={devLoading}
          onClick={refreshDevices}
          title={t("cam.devices")}
        >
          {devLoading ? "…" : <><Icon name="refresh" size={14} /> {t("cam.devices")}</>}
        </button>
      </div>

      {/* Selected camera header & device picker */}
      {currentSlot && (
        <div
          style={{
            border: "1px solid #2b303b",
            borderRadius: 6,
            padding: "8px 10px",
            marginBottom: 8,
            background: "rgba(255,255,255,0.02)",
          }}
        >
          <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
            {isPrimary && (
              <>
                <button
                  className={activeType === "opencv" ? "chip on" : "chip"}
                  disabled={busy}
                  onClick={() => switchPrimaryType("opencv")}
                >
                  Webcam
                </button>
                <button
                  className={activeType === "scrcpy" ? "chip on" : "chip"}
                  disabled={busy}
                  onClick={() => switchPrimaryType("scrcpy")}
                >
                  Phone (scrcpy)
                </button>
              </>
            )}

            {activeType === "opencv" ? (
              <>
                <span className="hint">device</span>
                <select
                  value={String(currentSlot.index)}
                  onChange={(e) => {
                    const nextIdx = parseInt(e.target.value, 10);
                    void updateSlot(
                      slotId,
                      { index: nextIdx },
                      `Cam #${slotId} → ${deviceLabel(nextIdx)}`,
                    );
                  }}
                  style={{ maxWidth: 230 }}
                >
                  {devices.length > 0 ? (
                    <>
                      {!devices.some((d) => d.index === currentSlot.index) && (
                        <option value={String(currentSlot.index)}>
                          #{currentSlot.index} (disconnected / unknown)
                        </option>
                      )}
                      {devices.map((d) => {
                        const usedBy = slots.find((s) => s.slot !== slotId && s.type === "opencv" && s.index === d.index);
                        return (
                          <option key={d.index} value={String(d.index)}>
                            {d.label}{usedBy ? ` (in use: Cam #${usedBy.slot})` : ""}
                          </option>
                        );
                      })}
                    </>
                  ) : (
                    <option value={String(currentSlot.index)}>
                      #{currentSlot.index} USB Camera
                    </option>
                  )}
                </select>
                <button
                  onClick={() => void autoTiltCV(slotId)}
                  disabled={tiltBusy || !currentSlot.opened}
                  title="Автоматически определить pitch/roll/height этой камеры по ArUco на полу или вертикалям комнаты"
                >
                  {tiltBusy ? "…" : <><Icon name="straighten" size={14} /> Auto-tilt (CV)</>}
                </button>
              </>
            ) : (
              <>
                <button onClick={() => setShowPhone(true)}>Configure phone…</button>
                <button
                  onClick={readPhoneTilt}
                  disabled={tiltBusy}
                  title="Запросить углы pitch и roll с акселерометра телефона через adb"
                >
                  {tiltBusy ? "…" : <><Icon name="straighten" size={14} /> Read tilt</>}
                </button>
              </>
            )}

            {!isPrimary && (
              <button
                className="chip"
                style={{ marginLeft: "auto", color: "#fb923c" }}
                onClick={() => void removeCamera(slotId)}
                title="Удалить эту камеру"
              >
                <Icon name="close" size={14} /> Remove
              </button>
            )}
          </div>

          <div className="kv" style={{ marginTop: 6 }}>
            <span className={currentSlot.opened ? "ok" : "bad"}>
              {currentSlot.type === "scrcpy"
                ? `phone (${src?.transport ?? "?"}/${src?.mode ?? "?"})`
                : deviceLabel(currentSlot.index)}
              : {currentSlot.opened ? "ONLINE" : "OFFLINE"}
            </span>
            <span>
              {currentSlot.size ? `${currentSlot.size[0]}×${currentSlot.size[1]}` : "—"} ·{" "}
              {currentSlot.fps.toFixed(1)} fps
            </span>
            <span className="hint">
              tilt {currentSlot.pitch_deg.toFixed(1)}° · roll {currentSlot.roll_deg.toFixed(1)}° · h{" "}
              {currentSlot.height_m.toFixed(2)}m · FOV {currentSlot.fov_deg}°
              {!isPrimary && (
                <span className={currentSlot.calibrated ? "ok" : "warn"} style={{ marginLeft: 6 }}>
                  {currentSlot.calibrated ? "· calibrated" : "· not calibrated"}
                </span>
              )}
            </span>
          </div>

          {isPrimary && cam?.kind === "scrcpy" && src?.fps_clamped && (
            <div className="bad">
              camera clamps to {cam.fps?.toFixed(1)} fps — the device rejects the
              requested rate at this size (details in Configure phone)
            </div>
          )}

          {/* Per-camera controls: rotate, autofocus, FOV, mirror, resolution */}
          <div className="md3-grid" style={{ marginTop: 8 }}>
            {activeType === "opencv" && (
              <div className="md3-field">
                <span className="md3-label">rotate</span>
                <select
                  value={String(currentSlot.rotate_deg)}
                  onChange={(e) => {
                    const deg = parseInt(e.target.value, 10);
                    void updateSlot(slotId, { rotate_deg: deg }, `Cam #${slotId} rotated ${deg}°`);
                  }}
                >
                  <option value="0">0° (landscape)</option>
                  <option value="90">90° (portrait CW)</option>
                  <option value="180">180°</option>
                  <option value="270">270° (portrait CCW)</option>
                </select>
              </div>
            )}
            <div className="md3-field">
              <span className="md3-label">FOV °</span>
              <input
                value={fovIn}
                placeholder={String(currentSlot.fov_deg)}
                onChange={(e) => setFovIn(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    const v = parseFloat(fovIn);
                    if (!isNaN(v) && v >= 30 && v <= 160) {
                      void updateSlot(slotId, { fov_deg: v }, `Cam #${slotId} FOV ${v}°`);
                      setFovIn("");
                    }
                  }
                }}
                onBlur={() => {
                  const v = parseFloat(fovIn);
                  if (!isNaN(v) && v >= 30 && v <= 160) {
                    void updateSlot(slotId, { fov_deg: v }, `Cam #${slotId} FOV ${v}°`);
                    setFovIn("");
                  }
                }}
              />
            </div>
            {activeType === "opencv" && (
              <div className="md3-field">
                <span className="md3-label">UVC zoom</span>
                <input
                  value={zoomIn}
                  placeholder={currentSlot.zoom != null ? String(currentSlot.zoom) : "0"}
                  title="Аппаратный зум камеры (CAP_PROP_ZOOM). Обычно 0 или 100 = без зума. Enter/Apply для применения."
                  onChange={(e) => setZoomIn(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      const v = parseFloat(zoomIn);
                      if (!isNaN(v)) {
                        void updateSlot(slotId, { zoom: v }, `Cam #${slotId} zoom → ${v}`);
                        setZoomIn("");
                      }
                    }
                  }}
                  onBlur={() => {
                    const v = parseFloat(zoomIn);
                    if (!isNaN(v)) {
                      void updateSlot(slotId, { zoom: v }, `Cam #${slotId} zoom → ${v}`);
                      setZoomIn("");
                    }
                  }}
                />
              </div>
            )}
            {activeType !== "scrcpy" && modes.length > 0 && (
              <div className="md3-field" style={{ gridColumn: "span 2" }}>
                <span className="md3-label" style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
                  <span>mode</span>
                  <button
                    type="button"
                    className="chip"
                    style={{ padding: "2px 8px", fontSize: 11 }}
                    disabled={Boolean(probeState?.running)}
                    onClick={startProbe}
                    title={t("cam.probeHint")}
                  >
                    <Icon name={probeState?.running ? "progress_activity" : "refresh"} size={13} />
                    {probeState?.running
                      ? `${t("cam.probing")} ${Math.round(probeState.progress_pct)}%`
                      : t("cam.probeBtn")}
                  </button>
                </span>
                <select
                  value={
                    currentSlot.size
                      ? `${currentSlot.size[0]}x${currentSlot.size[1]}@${currentSlot.target_fps ?? Math.round(currentSlot.fps || 30)}`
                      : ""
                  }
                  onChange={(e) => {
                    const m = modes.find((x) => `${x.width}x${x.height}@${x.fps}` === e.target.value);
                    if (!m) return;
                    void updateSlot(
                      slotId,
                      { width: m.width, height: m.height, fps: m.fps },
                      `Cam #${slotId} → ${m.label}`,
                    );
                  }}
                  title="Аппаратные режимы (разрешение, max FPS и форматы), поддерживаемые камерой"
                >
                  <option value="" disabled>
                    {currentSlot.size ? `${currentSlot.size[0]}×${currentSlot.size[1]}` : "select mode…"}
                  </option>
                  {modes.map((m) => (
                    <option key={`${m.width}x${m.height}@${m.fps}-${m.fourccs?.join(",") ?? ""}`} value={`${m.width}x${m.height}@${m.fps}`}>
                      {m.label}{m.fourccs?.length ? ` · ${m.fourccs.join("/")}` : ""}{m.verified ? ` (${t("cam.verified")})` : ""}
                    </option>
                  ))}
                </select>
                {probeState?.running && (
                  <div className="hint" style={{ fontSize: 11, marginTop: 2 }}>
                    {probeState.message}
                  </div>
                )}
              </div>
            )}
            {activeType !== "scrcpy" && (
              <>
                <div className="md3-field">
                  <span className="md3-label">width (px)</span>
                  <input value={w} onChange={(e) => setW(e.target.value)} placeholder="1280" />
                </div>
                <div className="md3-field">
                  <span className="md3-label">height (px)</span>
                  <input value={h} onChange={(e) => setH(e.target.value)} placeholder="720" />
                </div>
                <div className="md3-field">
                  <span className="md3-label">backend</span>
                  <select
                    value={currentSlot.dshow === false ? "msmf" : "dshow"}
                    onChange={(e) => {
                      const useDshow = e.target.value === "dshow";
                      void updateSlot(
                        slotId,
                        { dshow: useDshow },
                        `Cam #${slotId} backend → ${useDshow ? "DSHOW" : "MSMF"}`,
                      );
                    }}
                    title="Бэкенд захвата Windows: MSMF (1080p/720p @ 30fps, буфер ~2–3 кадра) или DSHOW (на 480p мин. буфер ~1 кадр)"
                  >
                    <option value="msmf">MSMF (1080p/720p 30fps)</option>
                    <option value="dshow">DSHOW (480p min buffer)</option>
                  </select>
                </div>
                <div className="md3-field">
                  <span className="md3-label">stream format</span>
                  <select
                    value={currentSlot.fourcc ?? "MJPG"}
                    onChange={(e) => {
                      const fmt = e.target.value;
                      void updateSlot(slotId, { fourcc: fmt }, `Cam #${slotId} format → ${fmt || "auto"}`);
                    }}
                    title="Формат потока камеры: MJPG (меньше USB-трафика) или YUY2 (несжатый, на 480p часто ниже задержка)"
                  >
                    <option value="MJPG">MJPG</option>
                    <option value="YUY2">YUY2</option>
                    <option value="NV12">NV12</option>
                    <option value="">auto</option>
                  </select>
                </div>
              </>
            )}
          </div>

          <div className="row" style={{ flexWrap: "wrap", gap: 8, marginTop: 8 }}>
            {activeType !== "scrcpy" && (
              <>
                <button onClick={applyRes}>Apply Size</button>
                <button className="chip" onClick={() => isPrimary ? onResolution(1280, 720) : void updateSlot(slotId, { width: 1280, height: 720 })}>720p</button>
                <button className="chip" onClick={() => isPrimary ? onResolution(640, 480) : void updateSlot(slotId, { width: 640, height: 480 })}>480p</button>
              </>
            )}
            {activeType === "opencv" && (
              <>
                <label
                  className="check"
                  title="Заблокировать автофокус (CAP_PROP_AUTOFOCUS=0), чтобы фокус не плавал"
                >
                  <input
                    type="checkbox"
                    checked={!currentSlot.autofocus}
                    onChange={(e) =>
                      void updateSlot(
                        slotId,
                        { autofocus: !e.target.checked },
                        `Cam #${slotId} autofocus ${e.target.checked ? "locked" : "auto"}`,
                      )
                    }
                  />
                  <Icon name="lock" size={14} /> Lock AF
                </label>
                <button
                  className="chip"
                  onClick={() => void updateSlot(slotId, { zoom: 0 }, `Cam #${slotId} zoom reset (0)`)}
                  title="Сбросить аппаратный UVC-зум (CAP_PROP_ZOOM=0)"
                >
                  Reset Zoom (0)
                </button>
              </>
            )}
            <label
              className="check"
              title="Зеркалит входной видеопоток (только для фронтальных селфи-камер)"
            >
              <input
                type="checkbox"
                checked={currentSlot.mirror_input}
                onChange={(e) => {
                  if (isPrimary) onMirror(e.target.checked);
                  else void updateSlot(slotId, { mirror_input: e.target.checked });
                }}
              />
              mirror video
            </label>
          </div>

          {activeType !== "scrcpy" && (
            <>
              {(() => {
                const supportedFourccs = Array.from(new Set(modes.flatMap((m) => m.fourccs ?? [])));
                const reqFmt = (currentSlot.fourcc ?? "MJPG").toUpperCase();
                const mjpgUnsupported =
                  modes.length > 0 &&
                  supportedFourccs.length > 0 &&
                  reqFmt === "MJPG" &&
                  !supportedFourccs.includes("MJPG");
                const lowFpsAutoExp =
                  currentSlot.opened &&
                  (currentSlot.target_fps ?? 0) > 0 &&
                  currentSlot.fps > 0 &&
                  currentSlot.fps < (currentSlot.target_fps ?? 30) * 0.75 &&
                  !currentSlot.manual_exposure;
                if (!mjpgUnsupported && !lowFpsAutoExp) return null;
                const fallbackFmt = supportedFourccs.includes("YUY2") ? "YUY2" : supportedFourccs[0];
                return (
                  <div style={{ display: "flex", flexDirection: "column", gap: 4, marginTop: 6 }}>
                    {mjpgUnsupported && (
                      <div className="warn" style={{ fontSize: 12, display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                        <span>
                          Камера не поддерживает MJPG (доступно: {supportedFourccs.join(", ")}) — работает в несжатом режиме (720p/1080p ограничены шиной USB).
                        </span>
                        <button
                          className="chip"
                          onClick={() =>
                            void updateSlot(slotId, { fourcc: fallbackFmt }, `Cam #${slotId} format → ${fallbackFmt}`)
                          }
                        >
                          Переключить на {fallbackFmt}
                        </button>
                      </div>
                    )}
                    {lowFpsAutoExp && (
                      <div className="warn" style={{ fontSize: 12, display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                        <span>
                          FPS камеры ({currentSlot.fps.toFixed(1)}) ниже целевого ({currentSlot.target_fps}) — возможно, автоэкспозиция в темноте удлиняет выдержку.
                        </span>
                        <button
                          className="chip"
                          onClick={() =>
                            void updateSlot(
                              slotId,
                              { manual_exposure: true, exposure: currentSlot.exposure ?? -5, gain: currentSlot.gain ?? 64 },
                              `Cam #${slotId} manual exp (unlock FPS)`,
                            )
                          }
                        >
                          <Icon name="bolt" size={14} /> Включить manual exp
                        </button>
                      </div>
                    )}
                  </div>
                );
              })()}
              <div className="row" style={{ marginTop: 6, gap: 6, flexWrap: "wrap" }}>
                <button
                  className={currentSlot.manual_exposure ? "chip on" : "chip"}
                  onClick={() =>
                    void updateSlot(
                      slotId,
                      {
                        manual_exposure: !currentSlot.manual_exposure,
                        exposure: currentSlot.exposure ?? -5,
                        gain: currentSlot.gain ?? 64,
                      },
                      `Cam #${slotId} ${!currentSlot.manual_exposure ? "manual exp (30fps)" : "auto exposure"}`,
                    )
                  }
                  title="Отключить автоэкспозицию UVC (которая режет FPS до ~13 в помещении) и зафиксировать короткую выдержку для 30 FPS"
                >
                  {currentSlot.manual_exposure ? <><Icon name="bolt" size={14} /> 30fps (manual exp)</> : "Auto exp (unlock 30fps)"}
                </button>
                {currentSlot.manual_exposure && (
                  <>
                    <span className="hint">exp</span>
                    <input
                      type="number"
                      className="num"
                      style={{ width: "3.2rem" }}
                      min={-10}
                      max={-1}
                      step={1}
                      value={currentSlot.exposure ?? -5}
                      onChange={(e) => {
                        const v = parseFloat(e.target.value);
                        if (!isNaN(v)) void updateSlot(slotId, { manual_exposure: true, exposure: v });
                      }}
                      title="Выдержка (log2 сек: -5 ≈ 1/32с -> 30fps, -6 ≈ 1/64с -> светлее/темнее)"
                    />
                    <span className="hint">gain</span>
                    <input
                      type="number"
                      className="num"
                      style={{ width: "3.5rem" }}
                      min={0}
                      max={255}
                      step={8}
                      value={currentSlot.gain ?? 64}
                      onChange={(e) => {
                        const v = parseFloat(e.target.value);
                        if (!isNaN(v)) void updateSlot(slotId, { manual_exposure: true, gain: v });
                      }}
                      title="Усиление яркости (gain 0..255) при короткой выдержке"
                    />
                  </>
                )}
              </div>
            </>
          )}
        </div>
      )}

      {/* Preview area: either Split Grid (all active cameras) or selected camera */}
      {!status || (status.overlay?.privacy_mode ?? "hide") === "hide" ? (
        <div
          className="hint"
          style={{
            padding: "42px 12px",
            textAlign: "center",
            background: "var(--surface-low)",
            border: "1px solid var(--border)",
            borderRadius: 8,
            marginBottom: 8,
          }}
        >
          <Icon name="visibility_off" size={16} /> {t("privacy.hiddenBanner")}
        </div>
      ) : splitGrid && slots.length > 1 ? (
        <div style={{ marginBottom: 8 }}>
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))",
              gap: 8,
              marginBottom: 6,
            }}
          >
            {slots.map((s) => (
              <div key={s.slot} style={{ border: "1px solid #2b303b", borderRadius: 4, padding: 4 }}>
                <div className="hint" style={{ marginBottom: 3, display: "flex", justifyContent: "space-between" }}>
                  <span>
                    Cam #{s.slot} · {s.type === "scrcpy" ? "Phone" : deviceLabel(s.index)} ({s.fps.toFixed(1)} fps)
                  </span>
                  {s.slot >= 1 && (
                    <span className={s.calibrated ? "ok" : "warn"}>
                      {s.calibrated ? <Icon name="check" size={13} /> : "uncal"}
                    </span>
                  )}
                </div>
                {s.opened ? (
                  <MjpegImg
                    src={
                      s.slot === 0
                        ? `/video.mjpeg?res=${splitRes}&fps=${splitFps}&ts=${splitNonce}`
                        : `/video_cam/${s.slot}.mjpeg?res=${splitRes}&fps=${splitFps}&ts=${splitNonce}`
                    }
                    alt={`cam ${s.slot}`}
                    style={{ width: "100%", borderRadius: 3, display: "block" }}
                  />
                ) : (
                  <div className="hint" style={{ padding: "24px 8px", textAlign: "center", background: "#14161b" }}>
                    offline — check USB index
                  </div>
                )}
              </div>
            ))}
          </div>
          <div className="row">
            <span className="hint">preview</span>
            <select
              value={splitRes}
              onChange={(e) => {
                localStorage.setItem("preview_res", e.target.value);
                setSplitRes(e.target.value);
                setSplitNonce((n) => n + 1);
              }}
              title="preview resolution"
            >
              {PREVIEW_RESOLUTIONS.map((r) => (
                <option key={r} value={r}>
                  {r}
                </option>
              ))}
            </select>
            <select
              value={splitFps}
              onChange={(e) => {
                localStorage.setItem("preview_fps", e.target.value);
                setSplitFps(e.target.value);
                setSplitNonce((n) => n + 1);
              }}
              title="max preview fps"
            >
              {["0", "5", "10", "15", "30"].map((f) => (
                <option key={f} value={f}>
                  {f === "0" ? "fps: all" : `${f} fps`}
                </option>
              ))}
            </select>
          </div>
        </div>
      ) : slotId === 0 ? (
        <CameraPreview />
      ) : currentSlot?.opened ? (
        <CameraPreview url={`/video_cam/${slotId}.mjpeg`} />
      ) : (
        <div className="hint" style={{ padding: "24px 8px", textAlign: "center", background: "#14161b", borderRadius: 4, marginBottom: 8 }}>
          Cam #{slotId} offline — select a working #id device above
        </div>
      )}

      {/* Multi-Cam calibration bar when 2+ cameras are active */}
      {slots.length > 1 && (() => {
        const extraSlots = slots.filter((s) => s.slot >= 1 && s.enabled);
        const calCount = extraSlots.filter((s) => s.calibrated).length;
        const allCal = extraSlots.length > 0 && calCount === extraSlots.length;
        const uncal = extraSlots.filter((s) => !s.calibrated).map((s) => `#${s.slot}`);
        return (
          <div className="row" style={{ marginBottom: 8, gap: 8, flexWrap: "wrap" }}>
            <button
              disabled={multiBusy}
              onClick={async () => {
                setMultiBusy(true);
                try {
                  const r = await api.calibMulticamAruco({ marker_size_cm: getMarkerCm() });
                  if (r.error) {
                    toast(r.error, "error");
                  } else {
                    const cSlots = r.calibrated_slots?.map((s) => `#${s}`).join(", ") ?? "all";
                    const mkStr = r.markers_used?.length ? ` · markers [${r.markers_used.join(",")}]` : "";
                    const errCount = r.errors ? Object.keys(r.errors).length : 0;
                    toast(
                      `Multi-Cam (${cSlots}${mkStr}): baseline ${r.baseline_m ?? "?"}m, angle ${r.convergence_deg ?? "?"}°`
                      + (errCount > 0 ? ` (${errCount} slot(s) missed marker)` : ""),
                      errCount > 0 ? "info" : "ok",
                    );
                  }
                } catch (err) {
                  toast(String(err), "error");
                } finally {
                  setMultiBusy(false);
                }
              }}
              title="Откалибровать все активные камеры одновременно по общему ArUco-маркеру ID 0 на полу"
            >
              {multiBusy ? "…" : <><Icon name="square_foot" size={14} /> Calibrate Multi-Cam (ArUco)</>}
            </button>
            <span className={allCal ? "ok" : "warn"}>
              {allCal
                ? `Multi-Cam calibrated (${calCount}/${extraSlots.length})`
                : `${calCount}/${extraSlots.length} calibrated (needs ArUco: Cam ${uncal.join(", ")})`}
            </span>
          </div>
        );
      })()}

      <div className="sep" />
      <OutputsControls
        status={status}
        onMirrorTrackers={onMirrorTrackers}
        onAnchorRelative={onAnchorRelative}
        onOutputs={onOutputs}
        onGear={onGear}
      />

      {showPhone && (
        <PhoneSettingsModal status={status} onClose={() => setShowPhone(false)} />
      )}
      {showPrivacyCfg && status?.overlay && (
        <PrivacyModal overlay={status.overlay} onClose={() => setShowPrivacyCfg(false)} />
      )}
    </Panel>
  );
}
