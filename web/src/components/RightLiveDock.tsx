import { memo, useState } from "react";
import type { Status } from "../api";
import { useI18n } from "../i18n";
import { Icon } from "./Icon";
import { MjpegImg } from "./CameraPreview";
import { IsoView } from "./IsoView";

export const RightLiveDock = memo(function RightLiveDock({
  open,
  onToggle,
  status,
  onOpenCameras,
  onGear,
  width,
}: {
  open: boolean;
  onToggle: () => void;
  status: Status | null;
  onOpenCameras: () => void;
  onGear: () => void;
  width?: number;
}) {
  const { t } = useI18n();
  const [dockTab, setDockTab] = useState<"cams" | "iso">("cams");
  const slots = (status?.cameras ?? []).filter((s) => s.enabled !== false);
  const solve = status?.solve;
  const pose = status?.pose;
  const privacyMode = status?.overlay?.privacy_mode ?? "hide";
  const hidePreview = !status || privacyMode === "hide";

  if (!open) {
    return (
      <div className="studio-right-collapsed">
        <button
          className="studio-icon-btn"
          onClick={onToggle}
          title={t("dock.open")}
        >
          <Icon name="chevron_left" size={18} />
        </button>
      </div>
    );
  }

  return (
    <aside className="studio-right" style={width ? { width } : undefined}>
      <div className="studio-dock-header">
        <div className="studio-dock-tabs">
          <button
            className={`studio-dock-tab ${dockTab === "cams" ? "active" : ""}`}
            onClick={() => setDockTab("cams")}
          >
            {t("dock.cameras")} ({slots.length || 1})
          </button>
          <button
            className={`studio-dock-tab ${dockTab === "iso" ? "active" : ""}`}
            onClick={() => setDockTab("iso")}
          >
            {t("dock.skeleton")}
          </button>
        </div>
        <button className="studio-icon-btn" onClick={onToggle} title={t("dock.collapse")}>
          <Icon name="chevron_right" size={18} />
        </button>
      </div>

      <div className="studio-dock-body">
        {dockTab === "cams" ? (
          <div className="studio-dock-cams">
            {(slots.length > 0 ? slots : [{ slot: 0, opened: status?.camera.opened, fps: status?.camera.fps ?? 0, size: status ? [status.camera.width, status.camera.height] : null }]).map((s) => (
              <div key={s.slot} className="studio-cam-card">
                <div className="studio-cam-meta">
                  <span>Cam #{s.slot}</span>
                  <span>
                    {s.size ? `${s.size[0]}×${s.size[1]}` : "—"} · {(s.fps ?? 0).toFixed(1)} fps
                  </span>
                </div>
                {hidePreview ? (
                  <div className="studio-cam-offline" style={{ display: "flex", alignItems: "center", justifyContent: "center", gap: 6 }}>
                    <Icon name="visibility_off" size={16} />
                    <span>{!status ? "…" : t("privacy.mode.hide")}</span>
                  </div>
                ) : s.opened ? (
                  <MjpegImg
                    src={s.slot === 0 ? "/video.mjpeg?res=360p&fps=15" : `/video_cam/${s.slot}.mjpeg?res=360p&fps=15`}
                    alt={`cam ${s.slot}`}
                    style={{ width: "100%", borderRadius: 8, display: "block", background: "#000" }}
                  />
                ) : (
                  <div className="studio-cam-offline">{t("dock.offline")}</div>
                )}
              </div>
            ))}
            <button className="chip" style={{ width: "100%" }} onClick={onOpenCameras}>
              <span>{t("dock.openCamSettings")}</span>
              <Icon name="arrow_forward" size={15} />
            </button>
          </div>
        ) : (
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
        )}
      </div>
    </aside>
  );
});
