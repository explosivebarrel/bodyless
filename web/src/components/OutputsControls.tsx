import { api, Status } from "../api";
import { useI18n } from "../i18n";
import { toast } from "../toast";
import { Icon } from "./Icon";

interface OutputsControlsProps {
  status: Status | null;
  onMirrorTrackers: (mirror: boolean) => void;
  onAnchorRelative?: (anchorRelative: boolean) => void;
  onOutputs: (osc?: boolean, slimevr?: boolean, vmt?: boolean, openvr_native?: boolean) => void;
  onGear: () => void;
}

export function OutputsControls({
  status,
  onMirrorTrackers,
  onAnchorRelative,
  onOutputs,
  onGear,
}: OutputsControlsProps) {
  const { t } = useI18n();
  return (
    <div className="row" style={{ flexWrap: "wrap", gap: 8 }}>
      <label
        className="check"
        title="Зеркалирует 3D-трекеры в пространстве (X -> -X) с автоматической сменой сторон (R <-> L)"
      >
        <input
          type="checkbox"
          checked={status?.solve?.mirror_trackers ?? false}
          onChange={(e) => onMirrorTrackers(e.target.checked)}
        />
        mirror trackers
      </label>
      <label
        className="check"
        title="Передавать координаты трекеров относительно точки якоря (P - P_anchor)"
      >
        <input
          type="checkbox"
          checked={status?.solve?.anchor_relative ?? false}
          onChange={(e) => onAnchorRelative?.(e.target.checked)}
        />
        anchor relative
      </label>
      <label className="check" title="VRChat OSC trackers directly">
        <input
          type="checkbox"
          checked={status?.outputs?.osc ?? false}
          onChange={(e) => onOutputs(e.target.checked, undefined)}
        />
        OSC
      </label>
      <label className="check" title="SlimeVR feeder">
        <input
          type="checkbox"
          checked={status?.outputs?.slimevr ?? false}
          onChange={(e) => onOutputs(undefined, e.target.checked, undefined)}
        />
        SlimeVR
      </label>
      <label className="check" title="Virtual Motion Tracker (VMT) OSC -> SteamVR / Anthro Heat (port 39570)">
        <input
          type="checkbox"
          checked={status?.outputs?.vmt ?? false}
          onChange={(e) => onOutputs(undefined, undefined, e.target.checked, undefined)}
        />
        VMT (SteamVR)
      </label>
      <label className="check" title="Свой нативный C++ OpenVR-драйвер BodyLess (порт 39571, без конфликта с контроллерами рук)">
        <input
          type="checkbox"
          checked={status?.outputs?.openvr_native ?? false}
          onChange={(e) => onOutputs(undefined, undefined, undefined, e.target.checked)}
        />
        SteamVR (Native)
      </label>
      <button
        className="chip"
        title={t("out.installDriver.hint")}
        onClick={() => {
          api.openvrDriverInstall()
            .then(() => toast(t("out.installDriver.toast"), "ok"))
            .catch((e) => toast(String(e), "error"));
        }}
      >
        <Icon name="settings" size={14} /> {t("out.installDriver")}
      </button>
      <button
        className="chip"
        title={t("out.alignHmd.hint")}
        onClick={() => {
          api.openvrAlign(1)
            .then(() => toast(t("out.alignHmd.toast"), "ok"))
            .catch((e) => toast(String(e), "error"));
        }}
      >
        <Icon name="my_location" size={14} /> {t("out.alignHmd")}
      </button>
      <button
        className={`chip${status?.pose_frozen ? " active" : ""}`}
        title={t("out.freezePose.hint")}
        onClick={() => {
          const next = !(status?.pose_frozen ?? false);
          api.freezePose(next)
            .then((r) => toast(r.pose_frozen ? t("out.frozen.toast") : t("out.unfrozen.toast"), "ok"))
            .catch((e) => toast(String(e), "error"));
        }}
      >
        <Icon name={status?.pose_frozen ? "play_arrow" : "ac_unit"} size={14} />{" "}
        {status?.pose_frozen ? t("out.unfreezePose") : t("out.freezePose")}
      </button>
      <button
        className={`chip${status?.virtual_cam?.enabled ? " active" : ""}`}
        title={t("out.virtualCam.hint")}
        onClick={() => {
          const next = !(status?.virtual_cam?.enabled ?? false);
          api.configVirtualCam(next)
            .then((r) => {
              if (r.error) toast(`Virtual Cam: ${r.error}`, "error");
              else toast(r.enabled ? t("out.virtualCamOn") : t("out.virtualCamOff"), "ok");
            })
            .catch((e) => toast(String(e), "error"));
        }}
      >
        <Icon name="videocam" size={14} />{" "}
        {status?.virtual_cam?.enabled
          ? (status.virtual_cam.active ? `${t("out.virtualCam")} (${status.virtual_cam.device ?? "ON"})` : t("out.virtualCamStarting"))
          : t("out.virtualCam")}
      </button>
      <button className="chip" title={t("out.overlay")} onClick={onGear}>
        <Icon name="tune" size={14} /> {t("out.overlay")}
      </button>
    </div>
  );
}
