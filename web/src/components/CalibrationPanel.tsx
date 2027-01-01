import { useState } from "react";
import { api, CameraSlotStatus, SolveStatus, SteamVRStatus } from "../api";
import { toast } from "../toast";
import { Panel } from "./Panel";
import { Icon } from "./Icon";

const GEOM_LABELS: Record<string, string> = {
  camera_height_m: "cam height",
  camera_pitch_deg: "pitch",
  camera_roll_deg: "roll",
  hip_height_m: "hip height",
  hip_depth_m: "anchor",
  dz_gain: "dz gain",
  leg_dz_gain: "leg dz gain",
  leg_dz_max_m: "leg dz cap",
  kin_z_prior: "kin z prior",
  kin_flip_deg: "kin flip",
  reproj_max_px: "reproj max px",
  limb_max_step_m: "limb max step m",
  bone_len_tol: "bone len tol",
  knee_blend_m: "knee blend m",
};

export function CalibrationPanel({
  height, steamvrEnabled, steamvrConnected, steamvrCalibrated,
  scaleM, yawDeg, depthMode, fovDeg, camHeight, pitchDeg, rollDeg,
  hipHeight, hipHeightAuto, anchorM, anchorX, hipYOffsetM, floorClamp,
  dzGain, legDzGain, legDzMax, kinZPrior, kinFlipDeg,
  reprojMaxPx, limbMaxStepM, boneLenTol, kneeBlendM, cameras,
  collapsible = true, defaultOpen = true,
}: {
  height: number | undefined;
  collapsible?: boolean;
  defaultOpen?: boolean;
  steamvrEnabled?: boolean;
  steamvrConnected?: boolean;
  steamvrCalibrated?: boolean;
  scaleM?: number;
  yawDeg?: number;
  depthMode?: string;
  fovDeg?: number;
  camHeight?: number;
  pitchDeg?: number;
  rollDeg?: number;
  hipHeight?: number;
  hipHeightAuto?: boolean;
  anchorM?: number;
  anchorX?: number;
  hipYOffsetM?: number;
  floorClamp?: boolean;
  dzGain?: number;
  legDzGain?: number;
  legDzMax?: number;
  kinZPrior?: number | null;
  kinFlipDeg?: number | null;
  reprojMaxPx?: number;
  limbMaxStepM?: number;
  boneLenTol?: number;
  kneeBlendM?: number;
  cameras?: CameraSlotStatus[];
}) {
  // input values: empty string = "leave as the server has it"
  const [h, setH] = useState("");
  const [manualScale, setManualScale] = useState("");
  const [manualYaw, setManualYaw] = useState("");
  const [camH, setCamH] = useState("");
  const [pitch, setPitch] = useState("");
  const [roll, setRoll] = useState("");
  const [hipH, setHipH] = useState("");
  const [anchor, setAnchor] = useState("");
  const [anchorXIn, setAnchorXIn] = useState("");
  const [floorOffsetCm, setFloorOffsetCm] = useState("");
  const [geomSlot, setGeomSlot] = useState(0);
  const [fovSlot, setFovSlot] = useState(0);
  const [dzGainIn, setDzGainIn] = useState("");
  const [legDzGainIn, setLegDzGainIn] = useState("");
  const [legDzMaxIn, setLegDzMaxIn] = useState("");
  const [kinZPriorIn, setKinZPriorIn] = useState("");
  const [kinFlipIn, setKinFlipIn] = useState("");
  const [reprojMaxIn, setReprojMaxIn] = useState("");
  const [limbStepIn, setLimbStepIn] = useState("");
  const [boneTolIn, setBoneTolIn] = useState("");
  const [kneeBlendIn, setKneeBlendIn] = useState("");
  const [fovDist, setFovDist] = useState("");
  const [humanRefining, setHumanRefining] = useState(false);
  const [lensMode, setLensMode] = useState<"charuco" | "aruco">("charuco");
  const [lensState, setLensState] = useState<{ active: boolean; collected: number; target: number } | null>(null);
  const [lensResult, setLensResult] = useState<{
    slot: number;
    fov_deg?: number;
    rms_px?: number;
    frames_used?: number;
    profile_key?: string;
    dist_coeffs?: number[];
    error?: string;
  } | null>(null);
  const [markerCm, setMarkerCm] = useState(() => {
    try {
      return localStorage.getItem("aruco_marker_cm") || "16";
    } catch {
      return "16";
    }
  });

  const act = (fn: () => Promise<unknown>, okMsg?: (r: unknown) => string) =>
    fn()
      .then((r) => {
        // calib endpoints may return 200 with {"error": ...} on refusal
        const err = (r as { error?: string })?.error;
        if (err) {
          toast(err, "error");
          return;
        }
        toast(okMsg ? okMsg(r) : "done", "ok");
      })
      .catch((e) => toast(String(e), "error"));

  const setHeight = () => {
    const val = parseFloat(h !== "" ? h : height != null ? String(height) : "");
    if (isNaN(val) || val <= 0.5) {
      toast("invalid height", "error");
      return;
    }
    act(() => api.setHeight(val), () => `height set to ${val} m`)
      .then(() => act(api.calibReset, () => "calibration reset"));
  };

  const activeGeomSlot = cameras?.some((c) => c.slot === geomSlot) ? geomSlot : 0;
  const geomCam = cameras?.find((c) => c.slot === activeGeomSlot);

  const applyGeometry = async () => {
    const patch: Record<string, unknown> = {};
    const num = (input: string) =>
      input !== "" && !isNaN(parseFloat(input)) ? parseFloat(input) : null;

    if (activeGeomSlot === 0) {
      const hVal = num(camH), pVal = num(pitch), rVal = num(roll);
      if (hVal !== null) patch["camera_height_m"] = hVal;
      if (pVal !== null) patch["camera_pitch_deg"] = pVal;
      if (rVal !== null) patch["camera_roll_deg"] = rVal;
    } else {
      const slotPatch: Record<string, unknown> = {};
      const hVal = num(camH), pVal = num(pitch), rVal = num(roll);
      if (hVal !== null) slotPatch["height_m"] = hVal;
      if (pVal !== null) slotPatch["pitch_deg"] = pVal;
      if (rVal !== null) slotPatch["roll_deg"] = rVal;
      if (Object.keys(slotPatch).length > 0) {
        await act(
          () => api.configCameras({ action: "update", slot: activeGeomSlot, ...slotPatch }),
          () => `Cam #${activeGeomSlot} geometry saved`,
        );
      }
    }

    const pairs: [string, string][] = [
      ["hip_height_m", hipH],
      ["hip_depth_m", anchor],
      ["anchor_x_m", anchorXIn],
      ["dz_gain", dzGainIn],
      ["leg_dz_gain", legDzGainIn],
      ["leg_dz_max_m", legDzMaxIn],
      ["kin_z_prior", kinZPriorIn],
      ["kin_flip_deg", kinFlipIn],
      ["reproj_max_px", reprojMaxIn],
      ["limb_max_step_m", limbStepIn],
      ["bone_len_tol", boneTolIn],
      ["knee_blend_m", kneeBlendIn],
    ];
    for (const [key, input] of pairs) {
      const v = num(input);
      if (v !== null) patch[key] = v;
    }
    if (floorOffsetCm.trim() !== "" && !isNaN(parseFloat(floorOffsetCm))) {
      patch["hip_y_offset_m"] = parseFloat(floorOffsetCm) / 100.0;
    }
    if (Object.keys(patch).length > 0) {
      act(() => api.cameraGeometry(patch), () => {
        const parts = Object.entries(patch).map(
          ([k, v]) => `${GEOM_LABELS[k] ?? k} ${v as number}`);
        return `applied: ${parts.join(" · ")}`;
      });
    } else if (activeGeomSlot === 0 || (num(camH) === null && num(pitch) === null && num(roll) === null)) {
      toast("nothing to apply — fill a field first", "error");
      return;
    }
    setCamH(""); setPitch(""); setRoll(""); setHipH(""); setAnchor(""); setAnchorXIn(""); setFloorOffsetCm("");
    setDzGainIn(""); setLegDzGainIn(""); setLegDzMaxIn("");
    setKinZPriorIn(""); setKinFlipIn("");
    setReprojMaxIn(""); setLimbStepIn(""); setBoneTolIn(""); setKneeBlendIn("");
  };

  const calibFov = () => {
    const d = parseFloat(fovDist);
    if (isNaN(d) || d <= 0) {
      toast("invalid anchor distance", "error");
      return;
    }
    act(() => api.calibFov(d, fovSlot), (raw) => {
      const r = raw as { fov_deg?: number; spread_deg?: number; error?: string };
      if (r.error) return r.error;
      const spread = r.spread_deg ?? 0;
      return `Cam #${fovSlot} FOV calibrated: ${r.fov_deg}°`
        + (spread > 5 ? ` — spread ${spread}° is wide: stand still, try again`
                      : ` (spread ${spread}°)`);
    });
  };

  const shown = h !== "" ? h : height != null ? String(height) : "";

  return (
    <Panel title="Calibration" collapsible={collapsible} defaultOpen={defaultOpen}>
      <div className="section-title">Order (do the steps in this sequence)</div>
      <div className="steps">
        <div><b>1.</b> put the phone on its stand → Camera panel → <i>Read phone tilt</i> (applies pitch/roll)</div>
        <div><b>2.</b> set cam height = the real lens height → Apply</div>
        <div><b>3.</b> set anchor m = the distance you will stand at → Apply</div>
        <div><b>4.</b> stand ON the anchor → Calibrate FOV (re-run after any camera/zoom change)</div>
        <div><b>5.</b> stand straight → Calibrate scale</div>
        <div><b>6.</b> face the camera → Calibrate yaw</div>
      </div>

      <div className="sep" />
      <div className="section-title">Body</div>
      <div className="md3-grid">
        <div className="md3-field">
          <span className="md3-label">height (m)</span>
          <input value={shown}
                 onChange={(e) => setH(e.target.value)}
                 placeholder={height != null ? String(height) : "1.85"} />
        </div>
        <div>
          <button onClick={setHeight}>Set</button>
        </div>
      </div>
      <div className="row">
        <button onClick={() => act(api.calibScale, () => "scale calibrated")}>
          Calibrate scale (standing)
        </button>
        <button onClick={() => act(api.calibYaw, () => "yaw calibrated")}>
          Calibrate yaw
        </button>
        <button onClick={() => act(api.calibReset, () => "calibration reset")}>
          Reset
        </button>
        <button onClick={() => act(api.reloadConfig, () => "config reloaded")}>
          Reload config.json
        </button>
      </div>
      <div className="md3-grid">
        <div className="md3-field">
          <span className="md3-label">scale</span>
          <input
            value={manualScale}
            placeholder={scaleM != null ? String(scaleM) : "1.0"}
            onChange={(e) => setManualScale(e.target.value)}
          />
        </div>
        <div className="md3-field">
          <span className="md3-label">yaw °</span>
          <input
            value={manualYaw}
            placeholder={yawDeg != null ? String(yawDeg) : "0"}
            onChange={(e) => setManualYaw(e.target.value)}
          />
        </div>
        <div>
          <button
            onClick={() => {
              const body: { scale_m?: number; yaw_offset_deg?: number } = {};
              if (manualScale.trim() !== "") {
                const v = parseFloat(manualScale);
                if (isNaN(v)) { toast("invalid scale", "error"); return; }
                body.scale_m = v;
              }
              if (manualYaw.trim() !== "") {
                const v = parseFloat(manualYaw);
                if (isNaN(v)) { toast("invalid yaw", "error"); return; }
                body.yaw_offset_deg = v;
              }
              if (Object.keys(body).length === 0) return;
              act(
                () => api.calibManual(body),
                (r) => {
                  const res = r as { scale_m: number; yaw_offset_deg: number };
                  setManualScale("");
                  setManualYaw("");
                  return `manual calib: scale ${res.scale_m}, yaw ${res.yaw_offset_deg}°`;
                },
              );
            }}
          >
            Apply
          </button>
        </div>
      </div>
      {steamvrEnabled && (
        <div className="row">
          <button
            style={{
              background: steamvrConnected ? "var(--ok)" : "#555",
              fontWeight: "bold",
              color: "#fff",
            }}
            onClick={() => act(api.steamvrCalibrate)}
            title="Aligns tracking scale and yaw with the SteamVR HMD (legacy named-pipe driver path)"
          >
            SteamVR Calibrate (HMD Anchor)
          </button>
          <span className="hint">
            {steamvrConnected
              ? (steamvrCalibrated ? "calibrated" : "ready")
              : "offline"}
          </span>
        </div>
      )}
      <div className="hint">
        scale {scaleM ?? "—"} · yaw {yawDeg ?? "—"}° · in-game tracker
        calibration is done in VRChat (Tracker: System → Calibrate)
      </div>

      <div className="sep" />
      <div className="section-title" style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
        <span>Camera geometry (Cam #{activeGeomSlot} · depth anchor)</span>
        {cameras && cameras.length > 1 && (
          <select
            value={activeGeomSlot}
            onChange={(e) => {
              setGeomSlot(Number(e.target.value));
              setCamH("");
              setPitch("");
              setRoll("");
            }}
          >
            {cameras.map((c) => (
              <option key={c.slot} value={c.slot}>
                Cam #{c.slot}{c.slot === 0 ? " (primary)" : ""}
              </option>
            ))}
          </select>
        )}
      </div>
      <div className="md3-grid">
        <div className="md3-field">
          <span className="md3-label">depth mode</span>
          <select
            value={depthMode ?? "body_size"}
            onChange={(e) =>
              act(() => api.cameraGeometry({ depth_mode: e.target.value }),
                () => `depth mode: ${e.target.value}`)
            }
          >
            <option value="body_size">body_size</option>
            <option value="ground">ground</option>
            <option value="fixed">fixed</option>
          </select>
        </div>
        <div className="md3-field">
          <span className="md3-label">cam height (m)</span>
          <input value={camH}
                 placeholder={activeGeomSlot === 0
                   ? (camHeight != null ? String(camHeight) : "1.2")
                   : (geomCam ? String(geomCam.height_m) : "1.2")}
                 onChange={(e) => setCamH(e.target.value)} />
        </div>
        <div className="md3-field">
          <span className="md3-label">pitch °</span>
          <input value={pitch}
                 placeholder={activeGeomSlot === 0
                   ? (pitchDeg != null ? String(pitchDeg) : "0")
                   : (geomCam ? String(geomCam.pitch_deg) : "0")}
                 onChange={(e) => setPitch(e.target.value)} />
        </div>
        <div className="md3-field">
          <span className="md3-label">roll °</span>
          <input value={roll}
                 placeholder={activeGeomSlot === 0
                   ? (rollDeg != null ? String(rollDeg) : "0")
                   : (geomCam ? String(geomCam.roll_deg) : "0")}
                 onChange={(e) => setRoll(e.target.value)} />
        </div>
        <div className="md3-field">
          <span className="md3-label">marker size (cm)</span>
          <input
            value={markerCm}
            onChange={(e) => {
              setMarkerCm(e.target.value);
              try {
                localStorage.setItem("aruco_marker_cm", e.target.value);
              } catch { /* ignore */ }
            }}
          />
        </div>
      </div>
      <div className="row">
        <button
          onClick={() => {
            const cm = parseFloat(markerCm) || 16;
            act(
              () => api.calibCameraAuto({ mode: "auto", marker_size_cm: cm, apply: true, slot: activeGeomSlot }),
              (r) => {
                const res = r as { method?: string; pitch_deg?: number; roll_deg?: number; camera_height_m?: number };
                return `Cam #${activeGeomSlot} (${res.method}): pitch ${res.pitch_deg}°, roll ${res.roll_deg}°`
                  + (res.camera_height_m != null ? `, height ${res.camera_height_m}m` : "");
              },
            );
          }}
          title="Определить pitch, roll (и высоту по ArUco-маркеру) выбранной камеры без IMU"
        >
          <Icon name="square_foot" size={14} /> Auto-Calibrate Cam #{activeGeomSlot} (ArUco / Room)
        </button>
        {[0, 1, 2, 3].map((mid) => (
          <a
            key={mid}
            href={`/api/calib/aruco_marker.png?marker_id=${mid}`}
            target="_blank"
            rel="noreferrer"
            className="chip"
            style={{ textDecoration: "none" }}
            title={`Открыть/скачать лист с ArUco-маркером ID ${mid} (4x4) — можно положить 1–4 разных маркера на пол`}
          >
            ArUco #{mid}
          </a>
        ))}
      </div>
      {cameras && cameras.length > 1 && (
        <div className="row" style={{ flexWrap: "wrap", gap: "6px 10px", margin: "4px 0 6px" }}>
          <button
            className="chip"
            onClick={() => {
              const cm = parseFloat(markerCm) || 16;
              act(
                () => api.calibMulticamAruco({ marker_size_cm: cm }),
                (raw) => {
                  const r = raw as { calibrated_slots?: number[]; markers_used?: number[]; baseline_m?: number; convergence_deg?: number };
                  const cSlots = r.calibrated_slots?.map((s) => `#${s}`).join(", ") ?? "all";
                  const mkStr = r.markers_used?.length ? ` · markers [${r.markers_used.join(",")}]` : "";
                  return `Multi-Cam (${cSlots}${mkStr}): baseline ${r.baseline_m ?? "?"}m, angle ${r.convergence_deg ?? "?"}°`;
                },
              );
            }}
            title="Откалибровать все активные камеры одновременно по общим ArUco-маркерам на полу"
          >
            <Icon name="square_foot" size={14} /> Calibrate Multi-Cam (ArUco)
          </button>
          <button
            className="chip"
            onClick={() => {
              act(
                () => api.calibMulticamAruco({ target: "charuco" }),
                (raw) => {
                  const r = raw as { calibrated_slots?: number[]; baseline_m?: number; convergence_deg?: number };
                  const cSlots = r.calibrated_slots?.map((s) => `#${s}`).join(", ") ?? "all";
                  return `Multi-Cam ChArUco (${cSlots}): baseline ${r.baseline_m ?? "?"}m, angle ${r.convergence_deg ?? "?"}°`;
                },
              );
            }}
            title="Положите лист ChArUco плашмя на пол в зоне видимости обеих камер — намного точнее одиночного ArUco"
          >
            <Icon name="grid_on" size={14} /> Multi-Cam (ChArUco Floor)
          </button>
          <button
            className={`chip ${humanRefining ? "on" : ""}`}
            disabled={humanRefining}
            onClick={() => {
              setHumanRefining(true);
              api.calibMulticamHumanStart(5.0)
                .then(() => {
                  toast("Походите перед камерами 5 сек — идёт сбор точек…", "ok");
                  setTimeout(() => {
                    api.calibMulticamHumanFinish()
                      .then((res) => {
                        const first = Object.entries(res.refined ?? {})[0];
                        if (first) {
                          const [slot, info] = first;
                          toast(
                            `Cam #${slot} уточнена: ошибка ${info.before_px}px → ${info.after_px}px (${info.pairs_used} пар)`,
                            "ok",
                          );
                        } else {
                          toast("Уточнение по человеку завершено", "ok");
                        }
                      })
                      .catch((e) => toast(String(e), "error"))
                      .finally(() => setHumanRefining(false));
                  }, 5200);
                })
                .catch((e) => {
                  toast(String(e), "error");
                  setHumanRefining(false);
                });
            }}
            title="Уточнить взаимное положение камер по человеку (5 сек движения перед камерами поверх ArUco)"
          >
            {humanRefining ? "Collecting (5s)…" : <><Icon name="accessibility_new" size={14} /> Refine from Person (5s)</>}
          </button>
          {cameras.map((c) => (
            <span key={c.slot} className="hint">
              <b>Cam #{c.slot}</b>:{" "}
              <span className={c.calibrated ? "ok" : "warn"}>
                {c.calibrated ? "calibrated" : "not calibrated"}
              </span>{" "}
              (h {c.height_m.toFixed(2)}m, pitch {c.pitch_deg.toFixed(1)}°, roll {c.roll_deg.toFixed(1)}°, FOV{" "}
              {c.fov_deg}°)
            </span>
          ))}
        </div>
      )}
      <div className="md3-grid">
        <div className="md3-field">
          <span className="md3-label">hip height (m)</span>
          <input value={hipH}
                 placeholder={hipHeightAuto
                   ? `auto ${hipHeight ?? "?"} m`
                   : String(hipHeight ?? "?")}
                 onChange={(e) => setHipH(e.target.value)} />
        </div>
        <div className="md3-field">
          <span className="md3-label">anchor X (m)</span>
          <input value={anchorXIn}
                 placeholder={anchorX != null ? String(anchorX) : "0"}
                 onChange={(e) => setAnchorXIn(e.target.value)} />
        </div>
        <div className="md3-field">
          <span className="md3-label">anchor Z (m)</span>
          <input value={anchor}
                 placeholder={anchorM != null ? String(anchorM) : "2.5"}
                 onChange={(e) => setAnchor(e.target.value)} />
        </div>
        <div className="md3-field">
          <span className="md3-label">dz gain</span>
          <input value={dzGainIn}
                 placeholder={dzGain != null ? String(dzGain) : "1.0"}
                 onChange={(e) => setDzGainIn(e.target.value)} />
        </div>
        <div className="md3-field">
          <span className="md3-label">leg dz gain</span>
          <input value={legDzGainIn}
                 placeholder={legDzGain != null ? String(legDzGain) : "1.0"}
                 onChange={(e) => setLegDzGainIn(e.target.value)} />
        </div>
        <div className="md3-field">
          <span className="md3-label">leg dz cap (m)</span>
          <input value={legDzMaxIn}
                 placeholder={legDzMax != null ? String(legDzMax) : "0.4"}
                 onChange={(e) => setLegDzMaxIn(e.target.value)} />
        </div>
        <div className="md3-field">
          <span className="md3-label">kin z prior (IK)</span>
          <input value={kinZPriorIn}
                 placeholder={kinZPrior != null ? String(kinZPrior) : "0.2"}
                 onChange={(e) => setKinZPriorIn(e.target.value)} />
        </div>
        <div className="md3-field">
          <span className="md3-label">kin flip ° (IK)</span>
          <input value={kinFlipIn}
                 placeholder={kinFlipDeg != null ? String(kinFlipDeg) : "25"}
                 onChange={(e) => setKinFlipIn(e.target.value)} />
        </div>
        <div className="md3-field">
          <span className="md3-label">floor offset (cm)</span>
          <input
            value={floorOffsetCm}
            placeholder={hipYOffsetM != null ? String(Math.round(hipYOffsetM * 100)) : "0"}
            onChange={(e) => setFloorOffsetCm(e.target.value)}
            title="Сдвиг уровня пола по высоте в см (+ вверх, - вниз)"
          />
        </div>
      </div>
      <div className="row">
        <button onClick={applyGeometry}>Apply</button>
        <button
          className="chip"
          onClick={() =>
            act(api.calibAnchorAuto, (raw) => {
              const r = raw as { anchor_x_m?: number; hip_depth_m?: number };
              return `Anchor auto-centered: X ${r.anchor_x_m}m, Z ${r.hip_depth_m}m`;
            })
          }
          title="Вычислить 3D-якорь на полу в точке схождения лучей всех откалиброванных камер"
        >
          Auto-Center Anchor
        </button>
        {hipHeight != null && !hipHeightAuto && (
          <button
            className="chip"
            onClick={() => act(() => api.cameraGeometry({ hip_height_m: null }),
              () => "hip height switched to auto")}
            title="clear the override: derive from the measured leg + ankle height"
          >
            hip height: auto
          </button>
        )}
        <label className="check" title="Запретить трекерам проваливаться ниже пола (y >= 2см)">
          <input
            type="checkbox"
            checked={floorClamp ?? false}
            onChange={(e) =>
              act(
                () => api.cameraGeometry({ floor_clamp: e.target.checked }),
                () => `Floor clamp ${e.target.checked ? "ON" : "OFF"}`,
              )
            }
          />
          Floor clamp (y ≥ 0)
        </label>
        <span className="hint">empty fields stay unchanged</span>
      </div>
      <div className="hint">
        hip height auto = measured leg + ankle height — fill it only for an
        unusual stand. dz gain: RTMW3D reports depth offsets 2–4× small —
        raise until forward leg lifts look right (iso view). leg dz: the
        model's ankle/heel depth is biased (measured 13–20 cm off the hip
        plane standing still) — gain &lt; 1 and a tight cap keep the legs
        under the body; raise if kicks forward stop registering. kinematic:
        z prior = how much the NN's relative depth steers the IK (0 = pure
        2D + anthropometry), flip° = angle needed before a knee bend side
        is allowed to switch.
      </div>

      <div className="sep" />
      <div className="section-title">Occlusion &amp; Limb Stability (3D Solver)</div>
      <div className="md3-grid">
        <div className="md3-field" title="Макс. ошибка репроекции (px) при мульти-камерной триангуляции">
          <span className="md3-label">reproj max (px)</span>
          <input value={reprojMaxIn}
                 placeholder={reprojMaxPx != null ? String(reprojMaxPx) : "28"}
                 onChange={(e) => setReprojMaxIn(e.target.value)} />
        </div>
        <div className="md3-field" title="Анти-телепорт: макс. шаг сустава конечности за кадр (м); 0 = выкл">
          <span className="md3-label">max step (m)</span>
          <input value={limbStepIn}
                 placeholder={limbMaxStepM != null ? String(limbMaxStepM) : "0.28"}
                 onChange={(e) => setLimbStepIn(e.target.value)} />
        </div>
        <div className="md3-field" title="Допуск растяжения/сжатия длины кости (0.45 = ±45% от нормы)">
          <span className="md3-label">bone tol</span>
          <input value={boneTolIn}
                 placeholder={boneLenTol != null ? String(boneLenTol) : "0.45"}
                 onChange={(e) => setBoneTolIn(e.target.value)} />
        </div>
        <div className="md3-field" title="Зона плавного сглаживания направления колена на прямой ноге (м)">
          <span className="md3-label">knee blend (m)</span>
          <input value={kneeBlendIn}
                 placeholder={kneeBlendM != null ? String(kneeBlendM) : "0.10"}
                 onChange={(e) => setKneeBlendIn(e.target.value)} />
        </div>
        <div>
          <button onClick={applyGeometry}>Apply</button>
        </div>
      </div>
      <div className="hint">
        Ограничивают скачки и растяжения рук/ног при перекрытии в камерах (0 в max step отключает анти-телепорт).
      </div>

      <div className="sep" />
      <div className="section-title">Lens &amp; FOV Calibration (ChArUco / ArUco)</div>
      <div className="md3-grid">
        {cameras && cameras.length > 1 && (
          <div className="md3-field">
            <span className="md3-label">camera slot</span>
            <select value={fovSlot} onChange={(e) => setFovSlot(Number(e.target.value))}>
              {cameras.map((c) => (
                <option key={c.slot} value={c.slot}>
                  Cam #{c.slot}
                </option>
              ))}
            </select>
          </div>
        )}
        <div className="md3-field">
          <span className="md3-label">lens target</span>
          <select value={lensMode} onChange={(e) => setLensMode(e.target.value as "charuco" | "aruco")}>
            <option value="charuco">ChArUco Board (A4, точный)</option>
            <option value="aruco">Single ArUco (уже распечатанный)</option>
          </select>
        </div>
        <div className="md3-field">
          <span className="md3-label">stand distance (m, fallback)</span>
          <input value={fovDist} placeholder="2.5"
                 onChange={(e) => setFovDist(e.target.value)} />
        </div>
      </div>
      <div className="row" style={{ flexWrap: "wrap", gap: 8 }}>
        <button
          className={`chip ${lensState?.active ? "on" : ""}`}
          disabled={Boolean(lensState?.active)}
          onClick={() => {
            const cm = parseFloat(markerCm) || 16;
            setLensResult(null);
            setLensState({ active: true, collected: 0, target: 24 });
            api.calibLensStart({ slot: fovSlot, mode: lensMode, duration_s: 12.0, marker_size_cm: cm })
              .then(() => {
                toast(`Cam #${fovSlot}: двигайте ${lensMode === "charuco" ? "ChArUco-лист" : "ArUco-маркер"} перед камерой 12 сек…`, "ok");
                const timer = setInterval(() => {
                  api.calibLensStatus()
                    .then((st) => {
                      setLensState({ active: st.active, collected: st.collected ?? 0, target: st.target ?? 24 });
                      if (!st.active) {
                        clearInterval(timer);
                        setLensState(null);
                        const res = st.result ?? { error: "Калибровка завершилась без результата" };
                        setLensResult({ slot: fovSlot, ...res });
                        if (res.error) {
                          toast(res.error, "error");
                        } else if (res.fov_deg != null) {
                          toast(
                            `Cam #${fovSlot} (${res.profile_key ?? ""}): FOV = ${res.fov_deg}°, RMS = ${res.rms_px} px (${res.frames_used} кадров)`,
                            "ok",
                          );
                        }
                      }
                    })
                    .catch((e) => {
                      clearInterval(timer);
                      setLensState(null);
                      setLensResult({ slot: fovSlot, error: String(e) });
                    });
                }, 400);
              })
              .catch((e) => {
                toast(String(e), "error");
                setLensState(null);
                setLensResult({ slot: fovSlot, error: String(e) });
              });
          }}
          title="Калибрует точный FOV и дисторсию линзы для текущего разрешения камеры за 12 секунд"
        >
          {lensState?.active
            ? `⏳ Collecting (${lensState.collected}/${lensState.target})…`
            : <><Icon name="photo_camera" size={14} /> Calibrate Lens Cam #{fovSlot} (12s)</>}
        </button>
        <a
          href="/api/calib/charuco_board.png"
          target="_blank"
          rel="noreferrer"
          className="chip"
          style={{ textDecoration: "none" }}
          title="Скачать/распечатать ChArUco-доску 4×5 на лист A4 (100% масштаб)"
        >
          <Icon name="print" size={14} /> ChArUco A4
        </a>
        <button className="chip" onClick={calibFov} title="Быстрая оценка FOV по росту/дистанции">
          Quick FOV (torso)
        </button>
        {(() => {
          const fc = cameras?.find((c) => c.slot === fovSlot);
          return (
            <span className="hint">
              current fov {fc?.fov_deg ?? fovDeg ?? "—"}°
              {fc?.size ? ` (${fc.size[0]}×${fc.size[1]})` : ""}
            </span>
          );
        })()}
      </div>
      {lensResult && (
        <div
          className="hint"
          style={{
            marginTop: 6,
            padding: "8px 12px",
            borderRadius: 8,
            background: "var(--surface-low)",
            border: `1px solid ${lensResult.error ? "var(--bad)" : "var(--accent)"}`,
            color: lensResult.error ? "var(--bad)" : "var(--text)",
          }}
        >
          {lensResult.error ? (
            <><Icon name="error" size={14} /> Cam #{lensResult.slot}: {lensResult.error}</>
          ) : (
            <>
              <span className="ok"><Icon name="check_circle" size={14} /> Откалибровано:</span> Cam #{lensResult.slot}
              {lensResult.profile_key ? ` (${lensResult.profile_key})` : ""} —{" "}
              <b>FOV = {lensResult.fov_deg}°</b> · RMS = {lensResult.rms_px} px · {lensResult.frames_used} кадров
              {lensResult.dist_coeffs && lensResult.dist_coeffs.length > 0 && (
                <> · dist = [{lensResult.dist_coeffs.slice(0, 5).map((v) => v.toFixed(3)).join(", ")}]</>
              )}
            </>
          )}
        </div>
      )}
      <div className="hint">
        ChArUco за 12 сек вычисляет точный FOV и дисторсию линзы для текущего разрешения (сохраняется отдельно для каждой камеры и разрешения).
      </div>
    </Panel>
  );
}
