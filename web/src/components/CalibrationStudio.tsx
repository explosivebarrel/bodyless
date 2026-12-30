import { memo, useEffect, useState, type ReactNode } from "react";
import { api, type Status } from "../api";
import { toast } from "../toast";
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

  const slots = (status?.cameras ?? []).filter((s) => s.enabled !== false);
  const solve = status?.solve;
  const pose = status?.pose;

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
          <span>Calibration Studio</span>
          <div className="studio-stepper">
            <button
              className={`studio-step-btn ${step === "lens" ? "active" : ""}`}
              onClick={() => setStep("lens")}
            >
              1. Lens / ChArUco
            </button>
            <button
              className={`studio-step-btn ${step === "aruco" ? "active" : ""}`}
              onClick={() => setStep("aruco")}
            >
              2. Multi-Cam ArUco
            </button>
            <button
              className={`studio-step-btn ${step === "refine" ? "active" : ""}`}
              onClick={() => setStep("refine")}
            >
              3. Refine &amp; Check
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
                  <span>Views</span>
                  <strong>{slots.length}</strong>
                </div>
                <div className="calib-metric">
                  <span>Calibrated</span>
                  <strong>{slots.filter((s) => s.calibrated).length} / {slots.length}</strong>
                </div>
                <div className="calib-metric">
                  <span>Reproj limit</span>
                  <strong>{solve?.reproj_max_px ?? 28} px</strong>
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
              <span className="hint">
                {step === "lens"
                  ? "Show ChArUco markers at different tilts across all corners of each camera."
                  : `Shared markers across cameras: ${
                      liveDet?.shared_ids?.length
                        ? liveDet.shared_ids.map((id) => `ID ${id}`).join(", ")
                        : "none yet"
                    }`}
              </span>
              {step === "aruco" && slots.length >= 2 && (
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
            </div>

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
                      <span className={s.calibrated ? "ok" : "warn"}>
                        {s.calibrated ? "✓ calibrated" : "uncalibrated"}
                      </span>
                    </div>

                    {s.opened ? (
                      <div style={{ position: "relative", width: "100%", borderRadius: 8, overflow: "hidden", background: "#000" }}>
                        <MjpegImg
                          src={s.slot === 0 ? "/video.mjpeg?res=480p&fps=15" : `/video_cam/${s.slot}.mjpeg?res=480p&fps=15`}
                          alt={`cam ${s.slot}`}
                          style={{ width: "100%", display: "block" }}
                        />
                        {det && det.markers && det.markers.length > 0 && (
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
                            {det.markers.map((m) => {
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
                              {ok ? "✓" : "✗"} ID {id}
                            </span>
                          );
                        })
                      ) : (
                        <span className={`studio-pill ${det?.ready ? "ok" : "warn"}`}>
                          {det ? `${det.count} markers visible` : "scanning…"}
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
