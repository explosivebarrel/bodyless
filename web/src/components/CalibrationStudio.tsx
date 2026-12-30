import { memo, useState, type ReactNode } from "react";
import type { Status } from "../api";
import { MjpegImg } from "./CameraPreview";
import { IsoView } from "./IsoView";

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
  const slots = (status?.cameras ?? []).filter((s) => s.enabled !== false);
  const solve = status?.solve;
  const pose = status?.pose;

  return (
    <div className="calib-studio">
      <div className="panel">
        <div className="panel-title" style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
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
                Use the calibration panel below to run ArUco floor alignment, human-pose refinement, or reset unstable distortion profiles.
              </div>
            </div>
          </div>
        ) : (
          <>
            <div className="hint" style={{ marginBottom: 10 }}>
              {step === "lens"
                ? "Hold the ChArUco / checkerboard flat at different tilts and corners in front of each camera. Distortion fits now guard against k2/k3 explosions (CALIB_FIX_K3)."
                : "Place the ArUco marker(s) flat on the floor where all cameras can see them clearly, then run Multi-Cam ArUco below."}
            </div>
            <div
              className="calib-cam-grid"
              style={{
                gridTemplateColumns:
                  slots.length > 1 ? "repeat(auto-fit, minmax(280px, 1fr))" : "1fr",
              }}
            >
              {slots.map((s) => (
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
                    <MjpegImg
                      src={s.slot === 0 ? "/video.mjpeg?res=480p&fps=15" : `/video_cam/${s.slot}.mjpeg?res=480p&fps=15`}
                      alt={`cam ${s.slot}`}
                      style={{ width: "100%", borderRadius: 8, display: "block", background: "#000" }}
                    />
                  ) : (
                    <div className="studio-cam-offline">offline</div>
                  )}
                  <div className="studio-cam-meta" style={{ marginTop: 6 }}>
                    <span>FOV {s.fov_deg}°</span>
                    <span>
                      pitch {s.pitch_deg}° · roll {s.roll_deg}° · h {s.height_m}m
                    </span>
                  </div>
                </div>
              ))}
            </div>
          </>
        )}
      </div>

      {children}
    </div>
  );
});
