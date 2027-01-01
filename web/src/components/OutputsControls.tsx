import { api, Status } from "../api";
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
        title="Установить/зарегистрировать наш C++ OpenVR-драйвер (driver_bodyless.dll) в SteamVR"
        onClick={() => {
          api.openvrDriverInstall()
            .then(() => toast("BodyLess OpenVR driver installed! Перезапустите SteamVR.", "ok"))
            .catch((e) => toast(String(e), "error"));
        }}
      >
        <Icon name="settings" size={14} /> Install SteamVR Driver
      </button>
      <button
        className="chip"
        title="Выровнять позицию и поворот трекеров по текущему положению шлема (HMD) в SteamVR"
        onClick={() => {
          api.openvrAlign(1)
            .then(() => toast("Трекеры выровнены по шлему в SteamVR!", "ok"))
            .catch((e) => toast(String(e), "error"));
        }}
      >
        <Icon name="my_location" size={14} /> Align to HMD
      </button>
      <button
        className={`chip${status?.pose_frozen ? " active" : ""}`}
        title="Заморозить текущую позу трекеров (удобно чтобы отойти или поправить настройки)"
        onClick={() => {
          const next = !(status?.pose_frozen ?? false);
          api.freezePose(next)
            .then((r) => toast(r.pose_frozen ? "Поза заморожена" : "Поза разморожена", "ok"))
            .catch((e) => toast(String(e), "error"));
        }}
      >
        <Icon name={status?.pose_frozen ? "play_arrow" : "ac_unit"} size={14} />{" "}
        {status?.pose_frozen ? "Unfreeze Pose" : "Freeze Pose"}
      </button>
      <button
        className={`chip${status?.virtual_cam?.enabled ? " active" : ""}`}
        title="Транслировать обработанное превью (с Privacy и скелетом) в виртуальную вебкамеру (OBS Virtual Camera) для Discord/OBS"
        onClick={() => {
          const next = !(status?.virtual_cam?.enabled ?? false);
          api.configVirtualCam(next)
            .then((r) => {
              if (r.error) toast(`Virtual Cam: ${r.error}`, "error");
              else toast(r.enabled ? "Virtual Webcam включена (выберите OBS Virtual Camera в Discord)" : "Virtual Webcam выключена", "ok");
            })
            .catch((e) => toast(String(e), "error"));
        }}
      >
        <Icon name="videocam" size={14} />{" "}
        {status?.virtual_cam?.enabled
          ? (status.virtual_cam.active ? `Virtual Cam (${status.virtual_cam.device ?? "ON"})` : "Virtual Cam (Starting…)")
          : "Virtual Cam"}
      </button>
      <button className="chip" title="overlay style" onClick={onGear}>
        <Icon name="tune" size={14} /> overlay
      </button>
    </div>
  );
}
