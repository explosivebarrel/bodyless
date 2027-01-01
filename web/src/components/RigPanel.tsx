import { memo, useState } from "react";
import { api, type RigConfigState, type RigSlot } from "../api";
import { toast } from "../toast";
import { Panel } from "./Panel";

const TRACKER_KEYS = [
  "chest", "hip", "r_foot", "l_foot", "r_knee", "l_knee", "r_ankle", "l_ankle", "r_elbow", "l_elbow"
] as const;

const AVAILABLE_BONES = [
  "spine", "r_thigh", "l_thigh", "r_shin", "l_shin", "r_foot", "l_foot",
  "r_upper_arm", "l_upper_arm", "r_forearm", "l_forearm"
];

const TRACKER_LABELS: Record<string, string> = {
  chest: "Chest (Sternum)",
  hip: "Hip (Pelvis)",
  r_foot: "R Foot (Instep)",
  l_foot: "L Foot (Instep)",
  r_knee: "R Knee (Pole Target)",
  l_knee: "L Knee (Pole Target)",
  r_ankle: "R Ankle (Lower Leg)",
  l_ankle: "L Ankle (Lower Leg)",
  r_elbow: "R Elbow (OSC #7)",
  l_elbow: "L Elbow (OSC #8)",
};

const PRESETS = [
  { id: "vrchat", label: "VRChat Humanoid", desc: "Lower chest (42%), instep feet, and forward knee pole targets for VRChat IK." },
  { id: "slimevr", label: "SlimeVR Straps", desc: "Midpoint (50%) of limbs where physical SlimeVR straps are worn." },
  { id: "joints", label: "Joints (Exact)", desc: "Exact joint centers (0 radius). Used for raw skeletal diagnostics." },
];

export const RigPanel = memo(function RigPanel({
  rig,
  collapsible = true,
  defaultOpen = false,
}: {
  rig?: RigConfigState | null;
  collapsible?: boolean;
  defaultOpen?: boolean;
}) {
  const [selectedSlot, setSelectedSlot] = useState<string>("chest");
  const [busy, setBusy] = useState(false);

  const activePreset = rig?.preset ?? "vrchat";
  const slots = rig?.slots ?? {};
  const currentSlot: RigSlot = slots[selectedSlot] ?? {
    bone: selectedSlot.includes("elbow")
      ? (selectedSlot.startsWith("r_") ? "r_upper_arm" : "l_upper_arm")
      : selectedSlot.includes("foot") ? "r_foot" : selectedSlot.includes("thigh") ? "r_thigh" : "spine",
    t: selectedSlot.includes("elbow") ? 1.0 : 0.5,
    radius_cm: selectedSlot.includes("elbow") ? 3.0 : 5.0,
    azimuth_deg: selectedSlot.includes("elbow") ? 180.0 : 0.0,
    twist_deg: 0.0,
    pitch_deg: 0.0,
    yaw_deg: 0.0,
    enabled: !selectedSlot.includes("elbow"),
  };
  const elbowsEnabled = Boolean(slots["r_elbow"]?.enabled || slots["l_elbow"]?.enabled);

  const toggleElbows = async (enable: boolean) => {
    try {
      for (const name of ["r_elbow", "l_elbow"] as const) {
        const s = slots[name] ?? {
          bone: name === "r_elbow" ? "r_upper_arm" : "l_upper_arm",
          t: 1.0, radius_cm: 3.0, azimuth_deg: 180.0,
          twist_deg: 0.0, pitch_deg: 0.0, yaw_deg: 0.0,
        };
        await api.setRigSlot({ slot: name, ...s, enabled: enable });
      }
      toast(`Elbow trackers ${enable ? "enabled (OSC #7/#8)" : "disabled"}`, "ok");
    } catch (e: any) {
      toast(`Failed to toggle elbows: ${e.message}`, "error");
    }
  };

  const handlePreset = async (presetId: string) => {
    setBusy(true);
    try {
      await api.setRigPreset(presetId);
      toast(`Applied ${presetId} rig preset`, "info");
    } catch (e: any) {
      toast(`Failed to set preset: ${e.message}`, "error");
    } finally {
      setBusy(false);
    }
  };

  const updateSlotField = async (patch: Partial<RigSlot>) => {
    try {
      await api.setRigSlot({
        slot: selectedSlot,
        bone: patch.bone ?? currentSlot.bone,
        t: patch.t ?? currentSlot.t,
        radius_cm: patch.radius_cm ?? currentSlot.radius_cm,
        azimuth_deg: patch.azimuth_deg ?? currentSlot.azimuth_deg,
        twist_deg: patch.twist_deg ?? currentSlot.twist_deg,
        pitch_deg: patch.pitch_deg ?? currentSlot.pitch_deg,
        yaw_deg: patch.yaw_deg ?? currentSlot.yaw_deg,
        enabled: patch.enabled ?? currentSlot.enabled ?? true,
      });
    } catch (e: any) {
      toast(`Failed to update slot: ${e.message}`, "error");
    }
  };

  return (
    <Panel title="Biomechanical Rig & Virtual Mounts" collapsible={collapsible} defaultOpen={defaultOpen}>
      <div className="section-title">Rig Presets</div>
      <div className="row" style={{ flexWrap: "wrap", gap: 6, marginBottom: 8 }}>
        {PRESETS.map((p) => {
          const isActive = activePreset === p.id;
          return (
            <button
              key={p.id}
              className={`chip ${isActive ? "active" : ""}`}
              disabled={busy}
              onClick={() => handlePreset(p.id)}
              style={{
                background: isActive ? "var(--md-sys-color-secondary-container)" : undefined,
                color: isActive ? "var(--md-sys-color-on-secondary-container)" : undefined,
                fontWeight: isActive ? 600 : 500,
              }}
            >
              {p.label}
            </button>
          );
        })}
        {activePreset === "custom" && (
          <span
            style={{
              fontSize: 11,
              fontWeight: 600,
              padding: "4px 10px",
              background: "rgba(250, 204, 21, 0.14)",
              color: "var(--warn)",
              borderRadius: "var(--md-sys-shape-full)",
            }}
          >
            Custom Tuned
          </span>
        )}
      </div>

      <div className="hint" style={{ marginBottom: 12 }}>
        {PRESETS.find((p) => p.id === activePreset)?.desc ?? "Custom virtual tracker offsets active."}
      </div>

      <div className="sep" />
      <div className="section-title">Virtual Tracker Selection</div>
      <div className="row" style={{ flexWrap: "wrap", gap: 4, marginBottom: 8 }}>
        {TRACKER_KEYS.map((k) => {
          const isSel = selectedSlot === k;
          const isOff = slots[k]?.enabled === false;
          return (
            <button
              key={k}
              className="chip"
              onClick={() => setSelectedSlot(k)}
              style={{
                fontSize: 12,
                padding: "4px 10px",
                background: isSel
                  ? "var(--md-sys-color-secondary-container)"
                  : "var(--md-sys-color-surface-container-high)",
                color: isSel
                  ? "var(--md-sys-color-on-secondary-container)"
                  : isOff
                    ? "var(--md-sys-color-on-surface-variant)"
                    : "var(--md-sys-color-on-surface)",
                fontWeight: isSel ? 600 : 500,
                opacity: isOff && !isSel ? 0.55 : 1,
              }}
            >
              {k}{isOff ? " (off)" : ""}
            </button>
          );
        })}
      </div>
      <div className="row" style={{ marginBottom: 10 }}>
        <label className="check" title="Включить или отключить виртуальные трекеры локтей (VRChat OSC слоты #7 и #8)">
          <input
            type="checkbox"
            checked={elbowsEnabled}
            onChange={(e) => void toggleElbows(e.target.checked)}
          />
          Enable Elbow Trackers (r_elbow / l_elbow · OSC #7/#8)
        </label>
      </div>

      <div
        style={{
          background: "var(--md-sys-color-surface-container-high)",
          padding: "12px 14px",
          borderRadius: "var(--md-sys-shape-md)",
          marginBottom: 8,
        }}
      >
        <div
          style={{
            fontWeight: 600,
            color: "var(--md-sys-color-primary)",
            marginBottom: 8,
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
          }}
        >
          <span>{TRACKER_LABELS[selectedSlot] ?? selectedSlot}</span>
          {selectedSlot.includes("elbow") && (
            <label className="check" style={{ fontWeight: "normal", fontSize: 12 }}>
              <input
                type="checkbox"
                checked={currentSlot.enabled !== false}
                onChange={(e) => void updateSlotField({ enabled: e.target.checked })}
              />
              enabled
            </label>
          )}
        </div>

        {/* Host Bone */}
        <div className="row" style={{ marginBottom: 6 }}>
          <span className="hint" style={{ width: 140 }}>Host Bone:</span>
          <select
            value={currentSlot.bone}
            onChange={(e) => updateSlotField({ bone: e.target.value })}
            style={{
              background: "var(--md-sys-color-surface-container-low)",
              color: "var(--md-sys-color-on-surface)",
              border: "1px solid var(--md-sys-color-outline-variant)",
              borderRadius: "var(--md-sys-shape-sm)",
              padding: "4px 8px",
            }}
          >
            {AVAILABLE_BONES.map((b) => (
              <option key={b} value={b}>{b}</option>
            ))}
          </select>
        </div>

        {/* Position along bone t */}
        <div className="row" style={{ marginBottom: 6 }}>
          <span className="hint" style={{ width: 140 }}>Along Bone (t):</span>
          <input
            type="range" min={0.0} max={1.0} step={0.01}
            value={currentSlot.t}
            onChange={(e) => updateSlotField({ t: parseFloat(e.target.value) })}
            style={{ flex: 1 }}
          />
          <span style={{ width: 75, textAlign: "right", fontFamily: "monospace" }}>
            {Math.round(currentSlot.t * 100)}%
          </span>
        </div>
        {selectedSlot === "chest" && (
          <div className="hint" style={{ fontSize: 11, marginBottom: 6 }}>
            Recommended: 40-45%. Lower values prevent avatar spine over-extension in VRChat.
          </div>
        )}
        {selectedSlot.includes("foot") && (
          <div className="hint" style={{ fontSize: 11, marginBottom: 6 }}>
            45% sits on the instep/laces (sole contact level). 0% sits at the high ankle joint.
          </div>
        )}
        {selectedSlot.includes("elbow") && (
          <div className="hint" style={{ fontSize: 11, marginBottom: 6 }}>
            100% on upper_arm sits at the elbow joint; azimuth 180° offsets the pole target slightly backward.
          </div>
        )}

        {/* Radius r */}
        <div className="row" style={{ marginBottom: 6 }}>
          <span className="hint" style={{ width: 140 }}>Limb Radius (r):</span>
          <input
            type="range" min={0.0} max={20.0} step={0.5}
            value={currentSlot.radius_cm}
            onChange={(e) => updateSlotField({ radius_cm: parseFloat(e.target.value) })}
            style={{ flex: 1 }}
          />
          <span style={{ width: 75, textAlign: "right", fontFamily: "monospace" }}>
            {currentSlot.radius_cm.toFixed(1)} cm
          </span>
        </div>

        {/* Azimuth angle phi */}
        <div className="row" style={{ marginBottom: 6 }}>
          <span className="hint" style={{ width: 140 }}>Azimuth Angle (φ):</span>
          <input
            type="range" min={-180} max={180} step={5}
            value={currentSlot.azimuth_deg}
            onChange={(e) => updateSlotField({ azimuth_deg: parseFloat(e.target.value) })}
            style={{ flex: 1 }}
          />
          <span style={{ width: 75, textAlign: "right", fontFamily: "monospace" }}>
            {currentSlot.azimuth_deg}°
          </span>
        </div>

        {/* Twist psi */}
        <div className="row">
          <span className="hint" style={{ width: 140 }}>Sensor Twist (ψ):</span>
          <input
            type="range" min={-180} max={180} step={5}
            value={currentSlot.twist_deg}
            onChange={(e) => updateSlotField({ twist_deg: parseFloat(e.target.value) })}
            style={{ flex: 1 }}
          />
          <span style={{ width: 75, textAlign: "right", fontFamily: "monospace" }}>
            {currentSlot.twist_deg}°
          </span>
        </div>
      </div>

      <div className="hint">
        Sliders adjust virtual tracker placement relative to the solved 3D skeleton in real time.
        Watch the Iso View to inspect bone alignment and tracker orientations.
      </div>
    </Panel>
  );
});
