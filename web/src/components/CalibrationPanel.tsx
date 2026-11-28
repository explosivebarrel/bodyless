import { useState } from "react";
import { api, CameraSlotStatus, SolveStatus, SteamVRStatus } from "../api";
import { toast } from "../toast";
import { Panel } from "./Panel";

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
      <div className="row">
        <span>height, m</span>
        <input className="num" value={shown}
               onChange={(e) => setH(e.target.value)}
               placeholder={height != null ? String(height) : "1.85"} />
        <button onClick={setHeight}>Set</button>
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
      <div className="row">
        <span className="hint">scale</span>
        <input
          className="num"
          value={manualScale}
          placeholder={scaleM != null ? String(scaleM) : "1.0"}
          onChange={(e) => setManualScale(e.target.value)}
        />
        <span className="hint">yaw °</span>
        <input
          className="num"
          value={manualYaw}
          placeholder={yawDeg != null ? String(yawDeg) : "0"}
          onChange={(e) => setManualYaw(e.target.value)}
        />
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
      <div className="row">
        <span className="hint">mode</span>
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
        <span className="hint">
          {depthMode === "ground"
            ? "depth from the floor: needs camera height + pitch below"
            : depthMode === "fixed"
              ? "constant distance (anchor below)"
              : "depth from body size — works on any stand"}
        </span>
      </div>
      <div className="row">
        <span className="hint">cam height</span>
        <input className="num" value={camH}
               placeholder={activeGeomSlot === 0
                 ? (camHeight != null ? String(camHeight) : "1.2")
                 : (geomCam ? String(geomCam.height_m) : "1.2")}
               onChange={(e) => setCamH(e.target.value)} />
        <span className="hint">pitch °</span>
        <input className="num" value={pitch}
               placeholder={activeGeomSlot === 0
                 ? (pitchDeg != null ? String(pitchDeg) : "0")
                 : (geomCam ? String(geomCam.pitch_deg) : "0")}
               onChange={(e) => setPitch(e.target.value)} />
        <span className="hint">roll °</span>
        <input className="num" value={roll}
               placeholder={activeGeomSlot === 0
                 ? (rollDeg != null ? String(rollDeg) : "0")
                 : (geomCam ? String(geomCam.roll_deg) : "0")}
               onChange={(e) => setRoll(e.target.value)} />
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
          📐 Auto-Calibrate Cam #{activeGeomSlot} (ArUco / Room)
        </button>
        <span className="hint">marker cm</span>
        <input
          className="num"
          value={markerCm}
          onChange={(e) => {
            setMarkerCm(e.target.value);
            try {
              localStorage.setItem("aruco_marker_cm", e.target.value);
            } catch { /* ignore */ }
          }}
          style={{ width: "3.2rem" }}
        />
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
            title="Откалибровать все активные камеры одновременно по общему ArUco-маркеру ID 0 на полу"
          >
            📐 Calibrate Multi-Cam (ArUco)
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
            {humanRefining ? "⏳ Collecting (5s)…" : "🏃 Refine from Person (5s)"}
          </button>
          {cameras.map((c) => (
            <span key={c.slot} className="hint">
              <b>Cam #{c.slot}</b>:{" "}
              <span className={c.calibrated ? "ok" : "warn"}>
                {c.calibrated ? "calibrated ✓" : "not calibrated"}
              </span>{" "}
              (h {c.height_m.toFixed(2)}m, pitch {c.pitch_deg.toFixed(1)}°, roll {c.roll_deg.toFixed(1)}°, FOV{" "}
              {c.fov_deg}°)
            </span>
          ))}
        </div>
      )}
      <div className="row">
        <span className="hint">hip height</span>
        <input className="num" value={hipH}
               placeholder={hipHeightAuto
                 ? `auto ${hipHeight ?? "?"} m`
                 : String(hipHeight ?? "?")}
               onChange={(e) => setHipH(e.target.value)} />
        {hipHeight != null && !hipHeightAuto && (
          <button
            onClick={() => act(() => api.cameraGeometry({ hip_height_m: null }),
              () => "hip height switched to auto")}
            title="clear the override: derive from the measured leg + ankle height"
          >
            auto
          </button>
        )}
        <span className="hint">anchor X</span>
        <input className="num" value={anchorXIn}
               placeholder={anchorX != null ? String(anchorX) : "0"}
               onChange={(e) => setAnchorXIn(e.target.value)} />
        <span className="hint">anchor Z</span>
        <input className="num" value={anchor}
               placeholder={anchorM != null ? String(anchorM) : "2.5"}
               onChange={(e) => setAnchor(e.target.value)} />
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
          Auto-Center
        </button>
        <span className="hint">dz gain</span>
        <input className="num" value={dzGainIn}
               placeholder={dzGain != null ? String(dzGain) : "1.0"}
               onChange={(e) => setDzGainIn(e.target.value)} />
        <span className="hint">leg dz gain</span>
        <input className="num" value={legDzGainIn}
               placeholder={legDzGain != null ? String(legDzGain) : "1.0"}
               onChange={(e) => setLegDzGainIn(e.target.value)} />
        <span className="hint">leg dz cap m</span>
        <input className="num" value={legDzMaxIn}
               placeholder={legDzMax != null ? String(legDzMax) : "0.4"}
               onChange={(e) => setLegDzMaxIn(e.target.value)} />
      </div>
      <div className="row">
        <span className="hint">kin z prior</span>
        <input className="num" value={kinZPriorIn}
               placeholder={kinZPrior != null ? String(kinZPrior) : "0.2"}
               onChange={(e) => setKinZPriorIn(e.target.value)} />
        <span className="hint">kin flip °</span>
        <input className="num" value={kinFlipIn}
               placeholder={kinFlipDeg != null ? String(kinFlipDeg) : "25"}
               onChange={(e) => setKinFlipIn(e.target.value)} />
        <span className="hint">kinematic strategy only</span>
      </div>
      <div className="row">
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
        <span className="hint">floor offset, cm</span>
        <input
          className="num"
          value={floorOffsetCm}
          placeholder={hipYOffsetM != null ? String(Math.round(hipYOffsetM * 100)) : "0"}
          onChange={(e) => setFloorOffsetCm(e.target.value)}
          title="Сдвиг уровня пола по высоте в см (+ вверх, - вниз)"
        />
      </div>
      <div className="row">
        <button onClick={applyGeometry}>Apply</button>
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
      <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
        <span className="hint" title="Макс. ошибка репроекции (px) при мульти-камерной триангуляции; меньше = строже отбрасывает перекрытые камеры">
          reproj px
        </span>
        <input className="num" value={reprojMaxIn}
               placeholder={reprojMaxPx != null ? String(reprojMaxPx) : "28"}
               onChange={(e) => setReprojMaxIn(e.target.value)} />
        <span className="hint" title="Анти-телепорт: макс. шаг сустава конечности за кадр (м); 0 = выкл">
          max step m
        </span>
        <input className="num" value={limbStepIn}
               placeholder={limbMaxStepM != null ? String(limbMaxStepM) : "0.28"}
               onChange={(e) => setLimbStepIn(e.target.value)} />
        <span className="hint" title="Допуск растяжения/сжатия длины кости (0.45 = ±45% от нормы)">
          bone tol
        </span>
        <input className="num" value={boneTolIn}
               placeholder={boneLenTol != null ? String(boneLenTol) : "0.45"}
               onChange={(e) => setBoneTolIn(e.target.value)} />
        <span className="hint" title="Зона плавного сглаживания направления колена на прямой ноге (м)">
          knee blend m
        </span>
        <input className="num" value={kneeBlendIn}
               placeholder={kneeBlendM != null ? String(kneeBlendM) : "0.10"}
               onChange={(e) => setKneeBlendIn(e.target.value)} />
        <button onClick={applyGeometry}>Apply</button>
      </div>
      <div className="hint">
        Ограничивают скачки и растяжения рук/ног при перекрытии в камерах (0 в max step отключает анти-телепорт).
      </div>

      <div className="sep" />
      <div className="section-title">FOV calibration (zoom-proof)</div>
      <div className="row">
        {cameras && cameras.length > 1 && (
          <select value={fovSlot} onChange={(e) => setFovSlot(Number(e.target.value))}>
            {cameras.map((c) => (
              <option key={c.slot} value={c.slot}>
                Cam #{c.slot}
              </option>
            ))}
          </select>
        )}
        <span className="hint">stand at</span>
        <input className="num" value={fovDist} placeholder="2.5"
               onChange={(e) => setFovDist(e.target.value)} />
        <span className="hint">m, face the camera</span>
        <button onClick={calibFov}>Calibrate FOV</button>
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
      <div className="hint">
        Measures the real focal length from your torso size at a known
        distance — compensates any phone zoom.
      </div>
    </Panel>
  );
}
