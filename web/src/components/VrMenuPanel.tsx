import { useEffect, useState } from "react";
import { api, type Status } from "../api";
import { useI18n } from "../i18n";
import { toast } from "../toast";
import { Panel } from "./Panel";
import { Icon } from "./Icon";

type VrMode = "dashboard" | "left_hand" | "right_hand" | "hmd" | "world";

interface VrPreset {
  id:
    | "custom_1"
    | "dashboard"
    | "left_wrist_outer"
    | "left_wrist_inner"
    | "right_wrist_outer"
    | "right_wrist_inner"
    | "hmd_hud"
    | "world_floor";
  mode: VrMode;
  width_m: number;
  pos_x: number;
  pos_y: number;
  pos_z: number;
  rot_pitch: number;
  rot_yaw: number;
  rot_roll: number;
  gaze_fade_deg: number;
  alpha?: number;
}

const DEFAULT_CUSTOM_1: VrPreset = {
  id: "custom_1",
  mode: "left_hand",
  width_m: 0.19,
  pos_x: -0.06,
  pos_y: -0.13,
  pos_z: 0.14,
  rot_pitch: 0,
  rot_yaw: 90,
  rot_roll: 155,
  gaze_fade_deg: 35,
  alpha: 0.4,
};

function loadCustom1(): VrPreset {
  try {
    const raw = localStorage.getItem("vr_menu_custom_1");
    if (raw) return { ...DEFAULT_CUSTOM_1, ...JSON.parse(raw), id: "custom_1" };
  } catch {}
  return DEFAULT_CUSTOM_1;
}

const VR_PRESETS: VrPreset[] = [
  {
    id: "dashboard",
    mode: "dashboard",
    width_m: 1.6,
    pos_x: 0.0,
    pos_y: 0.08,
    pos_z: -0.15,
    rot_pitch: -25,
    rot_yaw: 0,
    rot_roll: 0,
    gaze_fade_deg: 0,
  },
  {
    id: "left_wrist_outer",
    mode: "left_hand",
    width_m: 0.28,
    pos_x: 0.0,
    pos_y: 0.05,
    pos_z: 0.13,
    rot_pitch: 0,
    rot_yaw: 90,
    rot_roll: 90,
    gaze_fade_deg: 60,
  },
  {
    id: "left_wrist_inner",
    mode: "left_hand",
    width_m: 0.28,
    pos_x: 0.05,
    pos_y: 0.04,
    pos_z: 0.10,
    rot_pitch: -30,
    rot_yaw: 65,
    rot_roll: 0,
    gaze_fade_deg: 60,
  },
  {
    id: "right_wrist_outer",
    mode: "right_hand",
    width_m: 0.28,
    pos_x: 0.0,
    pos_y: 0.05,
    pos_z: 0.13,
    rot_pitch: 0,
    rot_yaw: -90,
    rot_roll: -90,
    gaze_fade_deg: 60,
  },
  {
    id: "right_wrist_inner",
    mode: "right_hand",
    width_m: 0.28,
    pos_x: -0.05,
    pos_y: 0.04,
    pos_z: 0.10,
    rot_pitch: -30,
    rot_yaw: -65,
    rot_roll: 0,
    gaze_fade_deg: 60,
  },
  {
    id: "hmd_hud",
    mode: "hmd",
    width_m: 0.65,
    pos_x: 0.0,
    pos_y: -0.18,
    pos_z: -1.1,
    rot_pitch: -10,
    rot_yaw: 0,
    rot_roll: 0,
    gaze_fade_deg: 0,
  },
  {
    id: "world_floor",
    mode: "world",
    width_m: 0.8,
    pos_x: -0.65,
    pos_y: 0.95,
    pos_z: -0.75,
    rot_pitch: -20,
    rot_yaw: 35,
    rot_roll: 0,
    gaze_fade_deg: 70,
  },
];

function SliderRow({
  label,
  valueText,
  min,
  max,
  step,
  value,
  onChange,
  onCommit,
}: {
  label: string;
  valueText: string;
  min: number;
  max: number;
  step: number;
  value: number;
  onChange: (v: number) => void;
  onCommit: (v: number) => void;
}) {
  return (
    <label className="md3-field" style={{ gap: 6, height: "100%", justifyContent: "space-between", alignSelf: "stretch" }}>
      <div className="row" style={{ justifyContent: "space-between", alignItems: "baseline", flexWrap: "nowrap", gap: 6, fontSize: 12 }}>
        <span className="md3-label" style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{label}</span>
        <span style={{ color: "var(--accent)", fontWeight: 600, whiteSpace: "nowrap", flexShrink: 0 }}>{valueText}</span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        style={{ marginTop: "auto" }}
        onChange={(e) => onChange(Number(e.target.value))}
        onMouseUp={(e) => onCommit(Number((e.target as HTMLInputElement).value))}
        onTouchEnd={(e) => onCommit(Number((e.target as HTMLInputElement).value))}
      />
    </label>
  );
}

export function VrMenuPanel({
  vrOverlay,
  defaultOpen = false,
}: {
  vrOverlay?: Status["vr_overlay"];
  defaultOpen?: boolean;
}) {
  const { t } = useI18n();
  const [presetId, setPresetId] = useState<string>("custom_1");
  const [custom1, setCustom1] = useState<VrPreset>(loadCustom1);
  const allPresets = [custom1, ...VR_PRESETS];
  const [mode, setMode] = useState<VrMode>(vrOverlay?.mode ?? "dashboard");
  const [widthM, setWidthM] = useState<number>(vrOverlay?.width_m ?? 1.6);
  const [fps, setFps] = useState<number>(vrOverlay?.fps ?? 12);
  const [alpha, setAlpha] = useState<number>(vrOverlay?.alpha ?? 0.95);
  const [gazeDeg, setGazeDeg] = useState<number>(vrOverlay?.gaze_fade_deg ?? 0.0);
  const [posX, setPosX] = useState<number>(vrOverlay?.pos_x ?? 0.0);
  const [posY, setPosY] = useState<number>(vrOverlay?.pos_y ?? 0.08);
  const [posZ, setPosZ] = useState<number>(vrOverlay?.pos_z ?? -0.15);
  const [pitch, setPitch] = useState<number>(vrOverlay?.rot_pitch ?? -25.0);
  const [yaw, setYaw] = useState<number>(vrOverlay?.rot_yaw ?? 0.0);
  const [roll, setRoll] = useState<number>(vrOverlay?.rot_roll ?? 0.0);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!vrOverlay) return;
    if (vrOverlay.mode) setMode(vrOverlay.mode);
    if (vrOverlay.width_m !== undefined) setWidthM(vrOverlay.width_m);
    if (vrOverlay.fps !== undefined) setFps(vrOverlay.fps);
    if (vrOverlay.alpha !== undefined) setAlpha(vrOverlay.alpha);
    if (vrOverlay.gaze_fade_deg !== undefined) setGazeDeg(vrOverlay.gaze_fade_deg);
    if (vrOverlay.pos_x !== undefined) setPosX(vrOverlay.pos_x);
    if (vrOverlay.pos_y !== undefined) setPosY(vrOverlay.pos_y);
    if (vrOverlay.pos_z !== undefined) setPosZ(vrOverlay.pos_z);
    if (vrOverlay.rot_pitch !== undefined) setPitch(vrOverlay.rot_pitch);
    if (vrOverlay.rot_yaw !== undefined) setYaw(vrOverlay.rot_yaw);
    if (vrOverlay.rot_roll !== undefined) setRoll(vrOverlay.rot_roll);
  }, [
    vrOverlay?.mode,
    vrOverlay?.width_m,
    vrOverlay?.fps,
    vrOverlay?.alpha,
    vrOverlay?.gaze_fade_deg,
    vrOverlay?.pos_x,
    vrOverlay?.pos_y,
    vrOverlay?.pos_z,
    vrOverlay?.rot_pitch,
    vrOverlay?.rot_yaw,
    vrOverlay?.rot_roll,
  ]);

  const enabled = vrOverlay?.enabled ?? false;
  const connected = vrOverlay?.connected ?? false;
  const visible = vrOverlay?.visible ?? false;

  const badge = enabled
    ? connected
      ? visible
        ? "SteamVR: Visible"
        : "SteamVR: Connected"
      : "Waiting SteamVR…"
    : "Disabled";

  const pushConfig = (patch: Partial<{
    enabled: boolean;
    mode: VrMode;
    width_m: number;
    fps: number;
    alpha: number;
    gaze_fade_deg: number;
    pos_x: number;
    pos_y: number;
    pos_z: number;
    rot_pitch: number;
    rot_yaw: number;
    rot_roll: number;
  }>, silent = true) => {
    api
      .configVrOverlay(patch)
      .then(() => { if (!silent) toast("Настройки VR Menu применены", "ok"); })
      .catch((e) => toast(String(e), "error"));
  };

  const applyPreset = (p: VrPreset) => {
    setPresetId(p.id);
    setMode(p.mode);
    setWidthM(p.width_m);
    setPosX(p.pos_x);
    setPosY(p.pos_y);
    setPosZ(p.pos_z);
    setPitch(p.rot_pitch);
    setYaw(p.rot_yaw);
    setRoll(p.rot_roll);
    setGazeDeg(p.gaze_fade_deg);
    if (p.alpha !== undefined) setAlpha(p.alpha);
    setBusy(true);
    api
      .configVrOverlay({
        enabled,
        mode: p.mode,
        width_m: p.width_m,
        pos_x: p.pos_x,
        pos_y: p.pos_y,
        pos_z: p.pos_z,
        rot_pitch: p.rot_pitch,
        rot_yaw: p.rot_yaw,
        rot_roll: p.rot_roll,
        gaze_fade_deg: p.gaze_fade_deg,
        ...(p.alpha !== undefined ? { alpha: p.alpha } : {}),
      })
      .then(() => toast(`${t("vr.preset")}: ${t(`vr.preset.${p.id}`)}`, "ok"))
      .catch((e) => toast(String(e), "error"))
      .finally(() => setBusy(false));
  };

  const posMin = mode === "world" ? -2.0 : -0.4;
  const posMax = mode === "world" ? 2.5 : 0.4;

  return (
    <Panel title={t("vr.title")} collapsible defaultOpen={defaultOpen}>
      <div className="row" style={{ flexWrap: "wrap", gap: 8, marginBottom: 10 }}>
        <button
          className={`chip${enabled ? " active" : ""}`}
          disabled={busy}
          onClick={() => pushConfig({ enabled: !enabled }, false)}
        >
          {enabled ? <><Icon name="vrpano" size={15} /> {t("vr.disable")}</> : <><Icon name="vrpano" size={15} /> {t("vr.enable")}</>}
        </button>
        <span className="chip">{badge}</span>
        <span className="muted" style={{ fontSize: 12 }}>
          {t("vr.desc")}
        </span>
      </div>

      {vrOverlay?.error && (
        <div className="muted" style={{ color: "#fca5a5", fontSize: 12, marginBottom: 8 }}>
          SteamVR status: {vrOverlay.error}
        </div>
      )}

      <div className="row" style={{ gap: 10, flexWrap: "wrap", alignItems: "flex-end", marginBottom: 12 }}>
        <label className="md3-field" style={{ flex: "1 1 260px" }}>
          <span className="md3-label">{t("vr.preset")}</span>
          <select
            value={presetId}
            disabled={busy}
            onChange={(e) => {
              const found = allPresets.find((x) => x.id === e.target.value);
              if (found) applyPreset(found);
            }}
          >
            {allPresets.map((p) => (
              <option key={p.id} value={p.id}>
                {t(`vr.preset.${p.id}`)}
              </option>
            ))}
          </select>
        </label>
        <label className="md3-field" style={{ flex: "0 1 190px" }}>
          <span className="md3-label">{t("vr.attachTo")}</span>
          <select
            value={mode}
            disabled={busy}
            onChange={(e) => {
              const nextMode = e.target.value as VrMode;
              setMode(nextMode);
              pushConfig({ mode: nextMode });
            }}
          >
            <option value="dashboard">{t("vr.mode.dashboard")}</option>
            <option value="left_hand">{t("vr.mode.left_hand")}</option>
            <option value="right_hand">{t("vr.mode.right_hand")}</option>
            <option value="hmd">{t("vr.mode.hmd")}</option>
            <option value="world">{t("vr.mode.world")}</option>
          </select>
        </label>
        <button
          className="chip"
          style={{ height: 36 }}
          disabled={busy}
          title={t("vr.saveCustom1.hint")}
          onClick={() => {
            const updated: VrPreset = {
              id: "custom_1",
              mode,
              width_m: widthM,
              pos_x: posX,
              pos_y: posY,
              pos_z: posZ,
              rot_pitch: pitch,
              rot_yaw: yaw,
              rot_roll: roll,
              gaze_fade_deg: gazeDeg,
              alpha,
            };
            setCustom1(updated);
            setPresetId("custom_1");
            try { localStorage.setItem("vr_menu_custom_1", JSON.stringify(updated)); } catch {}
            toast(t("vr.savedCustom1"), "ok");
          }}
        >
          <Icon name="save" size={14} /> {t("vr.saveCustom1")}
        </button>
        <button
          className="chip"
          style={{ height: 36 }}
          disabled={busy}
          onClick={() => {
            const cur = allPresets.find((x) => x.id === presetId) ?? allPresets.find((x) => x.mode === mode) ?? allPresets[0];
            applyPreset(cur);
          }}
        >
          <Icon name="restart_alt" size={15} /> {t("vr.reset")}
        </button>
      </div>

      <div className="md3-grid">
        <SliderRow
          label={t("vr.width")}
          valueText={`${widthM.toFixed(2)} m`}
          min={0.15}
          max={2.5}
          step={0.01}
          value={widthM}
          onChange={setWidthM}
          onCommit={(v) => pushConfig({ width_m: v })}
        />
        <SliderRow
          label={t("vr.opacity")}
          valueText={`${Math.round(alpha * 100)}%`}
          min={0.1}
          max={1.0}
          step={0.05}
          value={alpha}
          onChange={setAlpha}
          onCommit={(v) => pushConfig({ alpha: v })}
        />
        <SliderRow
          label={t("vr.gazeFade")}
          valueText={gazeDeg <= 0 ? t("vr.off") : `${Math.round(gazeDeg)}°`}
          min={0}
          max={120}
          step={5}
          value={gazeDeg}
          onChange={setGazeDeg}
          onCommit={(v) => pushConfig({ gaze_fade_deg: v })}
        />
        <SliderRow
          label={t("vr.fps")}
          valueText={`${fps}`}
          min={2}
          max={30}
          step={1}
          value={fps}
          onChange={setFps}
          onCommit={(v) => pushConfig({ fps: v })}
        />
      </div>

      {mode !== "dashboard" && (
        <>
          <div className="muted" style={{ fontSize: 12, marginTop: 12, marginBottom: 4 }}>
            {t("vr.posTitle")}
          </div>
          <div className="md3-grid">
            <SliderRow
              label={t("vr.posX")}
              valueText={`${posX.toFixed(2)} m`}
              min={posMin}
              max={posMax}
              step={0.01}
              value={posX}
              onChange={setPosX}
              onCommit={(v) => pushConfig({ pos_x: v })}
            />
            <SliderRow
              label={t("vr.posY")}
              valueText={`${posY.toFixed(2)} m`}
              min={posMin}
              max={posMax}
              step={0.01}
              value={posY}
              onChange={setPosY}
              onCommit={(v) => pushConfig({ pos_y: v })}
            />
            <SliderRow
              label={t("vr.posZ")}
              valueText={`${posZ.toFixed(2)} m`}
              min={posMin}
              max={posMax}
              step={0.01}
              value={posZ}
              onChange={setPosZ}
              onCommit={(v) => pushConfig({ pos_z: v })}
            />
          </div>

          <div className="muted" style={{ fontSize: 12, marginTop: 12, marginBottom: 4 }}>
            {t("vr.rotTitle")}
          </div>
          <div className="md3-grid">
            <SliderRow
              label={t("vr.rotX")}
              valueText={`${Math.round(pitch)}°`}
              min={-180}
              max={180}
              step={5}
              value={pitch}
              onChange={setPitch}
              onCommit={(v) => pushConfig({ rot_pitch: v })}
            />
            <SliderRow
              label={t("vr.rotY")}
              valueText={`${Math.round(yaw)}°`}
              min={-180}
              max={180}
              step={5}
              value={yaw}
              onChange={setYaw}
              onCommit={(v) => pushConfig({ rot_yaw: v })}
            />
            <SliderRow
              label={t("vr.rotZ")}
              valueText={`${Math.round(roll)}°`}
              min={-180}
              max={180}
              step={5}
              value={roll}
              onChange={setRoll}
              onCommit={(v) => pushConfig({ rot_roll: v })}
            />
          </div>
        </>
      )}
    </Panel>
  );
}
