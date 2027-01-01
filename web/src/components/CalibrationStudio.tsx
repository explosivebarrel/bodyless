import { memo, useEffect, useState, type ReactNode } from "react";
import { api, type Status } from "../api";
import { toast } from "../toast";
import { useI18n } from "../i18n";
import { Icon } from "./Icon";
import { MjpegImg } from "./CameraPreview";
import { IsoView } from "./IsoView";

interface LiveMarker {
  id: number;
  corners: [number, number][];
}

interface LiveSlotDet {
  ids: number[];
  markers: LiveMarker[];
  corners: [number, number][];
  count: number;
  ready: boolean;
}

export const CalibrationStudio = memo(function CalibrationStudio({
  status,
  onGear,
  children,
}: {
  status: Status | null;
  onGear: () => void;
  children: ReactNode;
}) {
  const { t } = useI18n();
  const [step, setStep] = useState<"aruco" | "lens" | "refine">("aruco");
  const [liveDet, setLiveDet] = useState<{
    shared_ids: number[];
    slots: Record<string, LiveSlotDet>;
  } | null>(null);
  const [markerSizeCm, setMarkerSizeCm] = useState("16");
  const [nFrames, setNFrames] = useState("15");
  const [busy, setBusy] = useState(false);
  const [lastResult, setLastResult] = useState<{
    baseline_m: number | null;
    convergence_deg: number | null;
    markers_used: number[];
    frames_used: Record<string, number>;
  } | null>(null);

  // Coverage-guided Lens Calibration Studio state
  const [lensSlot, setLensSlot] = useState<number>(0);
  const [lensCapturing, setLensCapturing] = useState(false);
  const [lensState, setLensState] = useState<{
    count: number;
    target: number;
    grid_3x3: number[];
    coverage_pct: number;
    covered_cells: number;
    scales: { near: number; mid: number; far: number };
    reason: string;
    accepted: boolean;
    locked_spec: string | null;
  } | null>(null);
  const [lensPreview, setLensPreview] = useState<{
    slot: number;
    width: number;
    height: number;
    fov_deg: number;
    dist_coeffs: number[];
    rms_px: number;
    quality: "excellent" | "good" | "poor";
    frames_used: number;
    outliers_dropped: number;
    coverage_pct: number;
    locked_spec: string | null;
  } | null>(null);
  const [lensBusy, setLensBusy] = useState(false);

  const slots = (status?.cameras ?? []).filter((s) => s.enabled !== false);
  const solve = status?.solve;
  const pose = status?.pose;

  // Poll coverage-guided lens step at ~3 Hz while capturing
  useEffect(() => {
    if (!lensCapturing || step !== "lens") return;
    let alive = true;
    const id = window.setInterval(async () => {
      try {
        const res = await api.lensStudioStep();
        if (!alive || res.error) return;
        setLensState({
          count: res.count,
          target: res.target,
          grid_3x3: res.grid_3x3,
          coverage_pct: res.coverage_pct,
          covered_cells: res.covered_cells,
          scales: res.scales,
          reason: res.reason,
          accepted: res.accepted,
          locked_spec: res.locked_spec,
        });
        if (res.count >= res.target) {
          setLensCapturing(false);
          toast(`Collected ${res.count}/${res.target} diverse views — click Solve (Preview)`, "ok");
        }
      } catch {
        /* ignore transient errors */
      }
    }, 350);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, [lensCapturing, step]);

  const startLensCapture = async () => {
    try {
      setLensPreview(null);
      await api.lensStudioStart(lensSlot, 60);
      setLensState({
        count: 0,
        target: 60,
        grid_3x3: [0, 0, 0, 0, 0, 0, 0, 0, 0],
        coverage_pct: 0,
        covered_cells: 0,
        scales: { near: 0, mid: 0, far: 0 },
        reason: "show ChArUco board — wave/tilt across frame",
        accepted: false,
        locked_spec: null,
      });
      setLensCapturing(true);
    } catch (e) {
      toast(String(e), "error");
    }
  };

  const solveLensPreview = async () => {
    setLensCapturing(false);
    setLensBusy(true);
    try {
      const res = await api.lensStudioSolve();
      if (res.error) {
        toast(res.error, "error");
        return;
      }
      setLensPreview(res);
      toast(`Solved: FOV ${res.fov_deg}° · RMS ${res.rms_px} px (${res.quality})`, "ok");
    } catch (e) {
      toast(String(e), "error");
    } finally {
      setLensBusy(false);
    }
  };

  const applyLensPreview = async () => {
    setLensBusy(true);
    try {
      const res = await api.lensStudioApply();
      if (res.error) {
        toast(res.error, "error");
        return;
      }
      toast(`Saved ${res.profile}: FOV ${res.fov_deg}° (RMS ${res.rms_px} px)`, "ok");
    } catch (e) {
      toast(String(e), "error");
    } finally {
      setLensBusy(false);
    }
  };

  const resetLensSession = async () => {
    setLensCapturing(false);
    setLensState(null);
    setLensPreview(null);
    try {
      await api.lensStudioReset();
    } catch {}
  };

  // Poll live marker/ChArUco detection at ~3 Hz only on Lens & Multi-Cam ArUco tabs
  useEffect(() => {
    if (step === "refine") return;
    let alive = true;
    const mode = step === "lens" ? "charuco" : "aruco";
    const tick = async () => {
      try {
        const res = await api.calibDetectLive(mode);
        if (alive) {
          setLiveDet({ shared_ids: res.shared_ids ?? [], slots: res.slots ?? {} });
        }
      } catch {
        /* server might be restarting */
      }
    };
    void tick();
    const id = window.setInterval(() => void tick(), 350);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, [step]);

  const runMultiFrameAruco = async () => {
    setBusy(true);
    try {
      const sz = Math.max(4, Math.min(200, Number(markerSizeCm) || 16));
      const nf = Math.max(3, Math.min(40, Math.round(Number(nFrames) || 15)));
      const res = await api.calibMulticamArucoMulti({ marker_size_cm: sz, n_frames: nf });
      if (res.error) {
        toast(res.error, "error");
        return;
      }
      setLastResult({
        baseline_m: res.baseline_m,
        convergence_deg: res.convergence_deg,
        markers_used: res.markers_used ?? [],
        frames_used: res.frames_used ?? {},
      });
      toast(
        `Multi-frame ArUco OK: base ${res.baseline_m ?? "—"} m · conv ${res.convergence_deg ?? "—"}°`,
        "ok",
      );
    } catch (e) {
      toast(String(e), "error");
    } finally {
      setBusy(false);
    }
  };

  const expectedIds = [0, 1, 2, 3];

  return (
    <div className="calib-studio">
      <div className="panel">
        <div
          className="panel-title"
          style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}
        >
          <span>{t("calib.title")}</span>
          <div className="studio-stepper">
            <button
              className={`studio-step-btn ${step === "lens" ? "active" : ""}`}
              onClick={() => setStep("lens")}
            >
              {t("calib.step.lens")}
            </button>
            <button
              className={`studio-step-btn ${step === "aruco" ? "active" : ""}`}
              onClick={() => setStep("aruco")}
            >
              {t("calib.step.aruco")}
            </button>
            <button
              className={`studio-step-btn ${step === "refine" ? "active" : ""}`}
              onClick={() => setStep("refine")}
            >
              {t("calib.step.refine")}
            </button>
          </div>
        </div>

        {step === "refine" ? (
          <div className="calib-refine-grid">
            <IsoView
              trackers={pose?.trackers ?? []}
              skeleton={status?.skeleton ?? null}
              anchorM={solve?.hip_depth_m}
              anchorX={solve?.anchor_x_m}
              camHeight={solve?.camera_height_m}
              hipHeight={solve?.hip_height_m}
              camPitch={solve?.camera_pitch_deg}
              camRoll={solve?.camera_roll_deg}
              yawDeg={solve?.yaw_offset_deg}
              yawRotates={solve?.yaw_rotates_output}
              anchorRelative={solve?.anchor_relative}
              mirrorTrackers={solve?.mirror_trackers}
              overlay={status?.overlay ?? null}
              fovDeg={solve?.fov_deg ?? null}
              aspect={
                status?.camera.width && status?.camera.height
                  ? status.camera.width / status.camera.height
                  : null
              }
              secondaryCamera={status?.secondary_camera ?? null}
              cameras={status?.cameras ?? null}
              onGear={onGear}
            />
            <div className="calib-summary-box">
              <div className="hint" style={{ marginBottom: 8 }}>
                3D Pose Fusion merges metric 3D skeletons from all calibrated cameras in Cam #0 space and softly blends agreeing 2D-triangulated joints.
              </div>
              <div className="calib-metrics">
                <div className="calib-metric">
                  <span>Fused views</span>
                  <strong
                    style={{
                      color:
                        (pose?.fused_views ?? 0) >= 2
                          ? "#4ade80"
                          : pose?.fused_views === 1
                            ? "#facc15"
                            : undefined,
                    }}
                  >
                    {pose?.fused_views ?? "—"} / {slots.length}
                    {(pose?.fusion_rejected_views ?? 0) > 0
                      ? ` (-${pose?.fusion_rejected_views})`
                      : ""}
                  </strong>
                </div>
                <div className="calib-metric">
                  <span>Fused joints</span>
                  <strong>{pose?.fused_joints ?? "—"}</strong>
                </div>
                <div className="calib-metric">
                  <span>Outliers dropped</span>
                  <strong style={{ color: (pose?.fusion_outliers ?? 0) > 0 ? "#fb923c" : undefined }}>
                    {pose?.fusion_outliers ?? "—"}
                  </strong>
                </div>
                <div className="calib-metric">
                  <span>Root Δ (cam1↔0)</span>
                  <strong
                    style={{
                      color:
                        pose?.root_delta_m != null
                          ? pose.root_delta_m <= 0.25
                            ? "#4ade80"
                            : pose.root_delta_m <= 0.55
                              ? "#facc15"
                              : "#fb923c"
                          : undefined,
                    }}
                  >
                    {pose?.root_delta_m != null ? `${pose.root_delta_m.toFixed(2)} m` : "—"}
                  </strong>
                </div>
                <div className="calib-metric">
                  <span>2D Triang. / blend</span>
                  <strong>
                    {pose?.triangulated ?? "—"}
                    {pose?.tri_blended != null ? ` / ${pose.tri_blended}` : ""}
                  </strong>
                </div>
                <div className="calib-metric">
                  <span>Reproj / skew</span>
                  <strong>
                    {pose?.reproj_px != null ? `${pose.reproj_px} px` : "—"}
                    {pose?.cam_skew_ms != null ? ` · ${Math.round(pose.cam_skew_ms)} ms` : ""}
                  </strong>
                </div>
              </div>
              <div className="hint" style={{ marginTop: 10 }}>
                Use the calibration panel below to run human-pose refinement or check per-camera FOV and distortion profiles.
              </div>
            </div>
          </div>
        ) : (
          <>
            <div
              className="row"
              style={{ flexWrap: "wrap", gap: 10, marginBottom: 10, alignItems: "center" }}
            >
              {step === "lens" ? (
                <>
                  <select
                    value={lensSlot}
                    onChange={(e) => setLensSlot(Number(e.target.value))}
                    disabled={lensCapturing}
                  >
                    {slots.map((s) => (
                      <option key={s.slot} value={s.slot}>
                        Cam #{s.slot} {s.size ? `(${s.size[0]}×${s.size[1]})` : ""}
                      </option>
                    ))}
                  </select>
                  {!lensCapturing ? (
                    <button
                      className="chip"
                      style={{ borderColor: "var(--accent)" }}
                      onClick={() => void startLensCapture()}
                    >
                      <Icon name="play_arrow" size={15} /> {t("calib.startCapture")}
                    </button>
                  ) : (
                    <button className="chip" onClick={() => setLensCapturing(false)}>
                      <Icon name="pause" size={15} /> {t("calib.pause")}
                    </button>
                  )}
                  <button
                    className="chip"
                    disabled={lensBusy || (lensState?.count ?? 0) < 8}
                    onClick={() => void solveLensPreview()}
                  >
                    {lensBusy ? t("calib.solving") : t("calib.solvePreview")}
                  </button>
                  <button
                    className="chip"
                    disabled={lensBusy || !lensPreview}
                    onClick={() => void applyLensPreview()}
                    style={{
                      borderColor: lensPreview ? "#4ade80" : undefined,
                      color: lensPreview ? "#86efac" : undefined,
                    }}
                  >
                    <Icon name="check" size={15} /> {t("calib.applyConfig")}
                  </button>
                  <button className="chip" onClick={() => void resetLensSession()}>
                    {t("calib.reset")}
                  </button>
                  <span className="grow" />
                  {lensState && (
                    <span className="hint">
                      <strong>{lensState.count}/{lensState.target}</strong> · grid {lensState.covered_cells}/9 ({lensState.coverage_pct}%)
                      {lensState.locked_spec ? ` · ${lensState.locked_spec}` : ""}
                    </span>
                  )}
                </>
              ) : (
                <>
                  <span className="hint">
                    {`Shared markers across cameras: ${
                      liveDet?.shared_ids?.length
                        ? liveDet.shared_ids.map((id) => `ID ${id}`).join(", ")
                        : "none yet"
                    }`}
                  </span>
                  {slots.length >= 2 && (
                    <>
                      <span className="grow" />
                      <label className="hint" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                        size (cm)
                        <input
                          value={markerSizeCm}
                          onChange={(e) => setMarkerSizeCm(e.target.value)}
                          style={{ width: 52 }}
                        />
                      </label>
                      <label className="hint" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                        frames
                        <input
                          value={nFrames}
                          onChange={(e) => setNFrames(e.target.value)}
                          style={{ width: 46 }}
                        />
                      </label>
                      <button
                        className="chip"
                        disabled={busy || !(liveDet?.shared_ids?.length)}
                        onClick={() => void runMultiFrameAruco()}
                        style={{
                          borderColor: liveDet?.shared_ids?.length ? "var(--accent)" : undefined,
                        }}
                      >
                        {busy ? "Sampling…" : `Capture ${nFrames} frames (median ArUco)`}
                      </button>
                    </>
                  )}
                </>
              )}
            </div>

            {step === "lens" && lensState && (
              <div className="row" style={{ flexWrap: "wrap", gap: 8, marginBottom: 10 }}>
                <span className={`studio-pill ${lensState.accepted ? "ok" : "warn"}`}>
                  {lensState.reason}
                </span>
                <span className={`studio-pill ${lensState.scales.near > 0 ? "ok" : ""}`}>
                  near: {lensState.scales.near}
                </span>
                <span className={`studio-pill ${lensState.scales.mid > 0 ? "ok" : ""}`}>
                  mid: {lensState.scales.mid}
                </span>
                <span className={`studio-pill ${lensState.scales.far > 0 ? "ok" : ""}`}>
                  far: {lensState.scales.far}
                </span>
              </div>
            )}

            {step === "lens" && lensPreview && (
              <div className="calib-metrics" style={{ marginBottom: 10, gridTemplateColumns: "repeat(auto-fit, minmax(110px, 1fr))" }}>
                <div className="calib-metric">
                  <span>FOV (preview)</span>
                  <strong>{lensPreview.fov_deg}°</strong>
                </div>
                <div className="calib-metric">
                  <span>RMS error</span>
                  <strong style={{ color: lensPreview.quality === "excellent" ? "#4ade80" : lensPreview.quality === "good" ? "#38bdf8" : "#fb923c" }}>
                    {lensPreview.rms_px} px · {lensPreview.quality}
                  </strong>
                </div>
                <div className="calib-metric">
                  <span>k1 / k2</span>
                  <strong>{lensPreview.dist_coeffs[0].toFixed(3)} / {lensPreview.dist_coeffs[1].toFixed(3)}</strong>
                </div>
                <div className="calib-metric">
                  <span>Views / dropped</span>
                  <strong>{lensPreview.frames_used} / {lensPreview.outliers_dropped}</strong>
                </div>
              </div>
            )}

            {lastResult && step === "aruco" && (
              <div className="calib-metrics" style={{ marginBottom: 10 }}>
                <div className="calib-metric">
                  <span>Baseline</span>
                  <strong>{lastResult.baseline_m != null ? `${lastResult.baseline_m} m` : "—"}</strong>
                </div>
                <div className="calib-metric">
                  <span>Convergence</span>
                  <strong>{lastResult.convergence_deg != null ? `${lastResult.convergence_deg}°` : "—"}</strong>
                </div>
                <div className="calib-metric">
                  <span>Markers used</span>
                  <strong>{lastResult.markers_used.join(", ") || "—"}</strong>
                </div>
              </div>
            )}

            <div
              className="calib-cam-grid"
              style={{
                gridTemplateColumns:
                  slots.length > 1 ? "repeat(auto-fit, minmax(280px, 1fr))" : "1fr",
              }}
            >
              {slots.map((s) => {
                const det = liveDet?.slots?.[String(s.slot)];
                const seenIds = new Set(det?.ids ?? []);
                return (
                  <div key={s.slot} className="studio-cam-card">
                    <div className="studio-cam-meta">
                      <span>
                        <strong>Cam #{s.slot}</strong> · {s.size ? `${s.size[0]}×${s.size[1]}` : "—"} · {s.fps.toFixed(1)} fps
                      </span>
                      <span className={s.calibrated ? "ok" : "warn"} style={{ display: "inline-flex", alignItems: "center", gap: 3 }}>
                        {s.calibrated ? (
                          <><Icon name="check_circle" size={13} /> {t("calib.calibrated")}</>
                        ) : (
                          t("calib.uncalibrated")
                        )}
                      </span>
                    </div>

                    {s.opened ? (
                      <div style={{ position: "relative", width: "100%", borderRadius: 8, overflow: "hidden", background: "#000" }}>
                        <MjpegImg
                          src={s.slot === 0 ? "/video.mjpeg?res=480p&fps=15" : `/video_cam/${s.slot}.mjpeg?res=480p&fps=15`}
                          alt={`cam ${s.slot}`}
                          style={{ width: "100%", display: "block" }}
                        />
                        {step === "lens" && lensState && s.slot === lensSlot && (
                          <div
                            style={{
                              position: "absolute",
                              inset: 0,
                              display: "grid",
                              gridTemplateColumns: "repeat(3, 1fr)",
                              gridTemplateRows: "repeat(3, 1fr)",
                              pointerEvents: "none",
                            }}
                          >
                            {lensState.grid_3x3.map((cnt, ci) => (
                              <div
                                key={ci}
                                style={{
                                  border: cnt > 0 ? "1px solid rgba(74,222,128,0.55)" : "1px dashed rgba(255,255,255,0.28)",
                                  background: cnt > 0 ? "rgba(74,222,128,0.16)" : "transparent",
                                  display: "flex",
                                  alignItems: "flex-start",
                                  justifyContent: "flex-end",
                                  padding: 4,
                                  fontSize: 11,
                                  fontWeight: 600,
                                  color: cnt > 0 ? "#86efac" : "rgba(255,255,255,0.45)",
                                }}
                              >
                                {cnt > 0 ? `✓${cnt}` : ""}
                              </div>
                            ))}
                          </div>
                        )}
                        {det && ((det.markers && det.markers.length > 0) || (det.corners && det.corners.length > 0)) && (
                          <svg
                            viewBox="0 0 1 1"
                            preserveAspectRatio="none"
                            style={{
                              position: "absolute",
                              inset: 0,
                              width: "100%",
                              height: "100%",
                              pointerEvents: "none",
                            }}
                          >
                            {det.markers?.map((m) => {
                              const pts = m.corners.map((p) => `${p[0]},${p[1]}`).join(" ");
                              const cx = m.corners.reduce((a, p) => a + p[0], 0) / m.corners.length;
                              const cy = m.corners.reduce((a, p) => a + p[1], 0) / m.corners.length;
                              const isShared = liveDet?.shared_ids?.includes(m.id);
                              const stroke = isShared ? "#38bdf8" : "#4ade80";
                              return (
                                <g key={`${m.id}-${pts}`}>
                                  <polygon
                                    points={pts}
                                    fill={isShared ? "rgba(56,189,248,0.18)" : "rgba(74,222,128,0.15)"}
                                    stroke={stroke}
                                    strokeWidth={0.008}
                                  />
                                  <text
                                    x={cx}
                                    y={cy}
                                    fill="#fff"
                                    fontSize={0.06}
                                    fontWeight="bold"
                                    textAnchor="middle"
                                    dominantBaseline="central"
                                    style={{ paintOrder: "stroke", stroke: "#000", strokeWidth: 0.014 }}
                                  >
                                    {m.id}
                                  </text>
                                </g>
                              );
                            })}
                            {step === "lens" && det.corners?.map((pt, idx) => (
                              <circle
                                key={`cc-${idx}`}
                                cx={pt[0]}
                                cy={pt[1]}
                                r={0.011}
                                fill="#38bdf8"
                                stroke="#000"
                                strokeWidth={0.004}
                              />
                            ))}
                          </svg>
                        )}
                      </div>
                    ) : (
                      <div className="studio-cam-offline">offline</div>
                    )}

                    <div style={{ display: "flex", flexWrap: "wrap", gap: 4, marginTop: 6 }}>
                      {step === "aruco" ? (
                        expectedIds.map((id) => {
                          const ok = seenIds.has(id);
                          const shared = ok && (liveDet?.shared_ids?.includes(id) ?? false);
                          return (
                            <span
                              key={id}
                              className={`studio-pill ${shared ? "ok" : ok ? "" : "warn"}`}
                              style={ok && !shared ? { color: "#4ade80", borderColor: "rgba(74,222,128,0.45)" } : undefined}
                            >
                              <Icon name={ok ? "check" : "close"} size={12} /> ID {id}
                            </span>
                          );
                        })
                      ) : (
                        <span className={`studio-pill ${det?.ready ? "ok" : "warn"}`}>
                          {det ? `${det.count} ChArUco corners` : "scanning…"}
                        </span>
                      )}
                    </div>

                    <div className="studio-cam-meta" style={{ marginTop: 6 }}>
                      <span>FOV {s.fov_deg}°</span>
                      <span>
                        pitch {s.pitch_deg}° · roll {s.roll_deg}° · h {s.height_m}m
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          </>
        )}
      </div>

      {children}
    </div>
  );
});
