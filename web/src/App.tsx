import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { CameraPanel } from "./components/CameraPanel";
import { IsoView } from "./components/IsoView";
import { CalibrationPanel } from "./components/CalibrationPanel";
import { CalibrationStudio } from "./components/CalibrationStudio";
import { AnthroPanel } from "./components/AnthroPanel";
import { RigPanel } from "./components/RigPanel";
import { DebugPanel, TelemetryPanel } from "./components/DebugPanel";
import { TrackersPanel } from "./components/TrackersPanel";
import { FilteringPanel } from "./components/FilteringPanel";
import { ModelPanel } from "./components/ModelPanel";
import { VrMenuPanel } from "./components/VrMenuPanel";
import { OverlayModal } from "./components/OverlayModal";
import { AboutPage } from "./components/AboutPage";
import { RuntimeSetupModal } from "./components/RuntimeSetupModal";
import { StudioSidebar, type StudioRoute } from "./components/StudioSidebar";
import { RightLiveDock } from "./components/RightLiveDock";
import { Toasts } from "./components/Toasts";
import { Panel } from "./components/Panel";
import { Icon } from "./components/Icon";
import { useI18n } from "./i18n";
import { api } from "./api";
import { toast } from "./toast";
import { useStatusSocket } from "./hooks";
import type {
  Status, TelemetryRecord, TelemetryState, ResolutionState,
} from "./api";

const TEL_BUFFER_MAX = 7400;
const LEFT_MIN = 176;
const LEFT_MAX = 380;
const LEFT_DEFAULT = 224;
const RIGHT_MIN = 220;
const RIGHT_MAX = 560;
const RIGHT_DEFAULT = 310;

function readClampedWidth(key: string, fallback: number, min: number, max: number): number {
  try {
    const raw = Number(localStorage.getItem(key));
    if (Number.isFinite(raw) && raw >= min && raw <= max) return Math.round(raw);
  } catch {}
  return fallback;
}
const VALID_ROUTES: readonly StudioRoute[] = [
  "live", "cameras", "calibration", "engine", "rig", "vr", "debug", "about",
];

function parseSpaRoute(): StudioRoute {
  // Support migrating legacy hash URLs like /#/cameras seamlessly
  const hashRaw = window.location.hash.replace(/^#\/?/, "").trim().toLowerCase();
  if ((VALID_ROUTES as readonly string[]).includes(hashRaw)) {
    try {
      window.history.replaceState(null, "", `/${hashRaw}`);
    } catch {}
    return hashRaw as StudioRoute;
  }
  const pathRaw = window.location.pathname.replace(/^\/+|\/+$/g, "").trim().toLowerCase();
  if ((VALID_ROUTES as readonly string[]).includes(pathRaw)) {
    return pathRaw as StudioRoute;
  }
  try {
    const saved = localStorage.getItem("studio_route");
    if (saved && (VALID_ROUTES as readonly string[]).includes(saved)) {
      return saved as StudioRoute;
    }
  } catch {}
  return "live";
}

function useSpaRoute(): [StudioRoute, (r: StudioRoute) => void] {
  const [route, setRoute] = useState<StudioRoute>(parseSpaRoute);

  useEffect(() => {
    const onPop = () => setRoute(parseSpaRoute());
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const navigate = useCallback((r: StudioRoute) => {
    setRoute(r);
    const target = `/${r}`;
    if (window.location.pathname !== target || window.location.hash) {
      window.history.pushState(null, "", target);
    }
    try { localStorage.setItem("studio_route", r); } catch {}
  }, []);

  return [route, navigate];
}

const MemoCalibration = memo(CalibrationPanel);
const MemoRig = memo(RigPanel);
const MemoFiltering = memo(FilteringPanel);
const MemoModel = memo(ModelPanel);
const MemoAnthro = memo(AnthroPanel);

export default function App() {
  const { t } = useI18n();
  const { data: status, up } = useStatusSocket<Status>();
  const [route, navigate] = useSpaRoute();
  const [leftCollapsed, setLeftCollapsed] = useState<boolean>(() => {
    try { return localStorage.getItem("studio_left_collapsed") === "1"; } catch { return false; }
  });
  const [rightOpen, setRightOpen] = useState<boolean>(() => {
    try { return localStorage.getItem("studio_right_open") !== "0"; } catch { return true; }
  });
  const [leftWidth, setLeftWidth] = useState<number>(() =>
    readClampedWidth("studio_left_width", LEFT_DEFAULT, LEFT_MIN, LEFT_MAX),
  );
  const [rightWidth, setRightWidth] = useState<number>(() =>
    readClampedWidth("studio_right_width", RIGHT_DEFAULT, RIGHT_MIN, RIGHT_MAX),
  );
  const [draggingSide, setDraggingSide] = useState<"left" | "right" | null>(null);

  const startResize = useCallback((side: "left" | "right", startX: number) => {
    const originWidth = side === "left" ? leftWidth : rightWidth;
    setDraggingSide(side);
    document.body.classList.add("studio-resizing");

    const onMove = (ev: PointerEvent) => {
      const dx = ev.clientX - startX;
      if (side === "left") {
        const next = Math.max(LEFT_MIN, Math.min(LEFT_MAX, Math.round(originWidth + dx)));
        setLeftWidth(next);
        try { localStorage.setItem("studio_left_width", String(next)); } catch {}
      } else {
        const next = Math.max(RIGHT_MIN, Math.min(RIGHT_MAX, Math.round(originWidth - dx)));
        setRightWidth(next);
        try { localStorage.setItem("studio_right_width", String(next)); } catch {}
      }
    };

    const onUp = () => {
      setDraggingSide(null);
      document.body.classList.remove("studio-resizing");
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };

    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
  }, [leftWidth, rightWidth]);

  const resetWidth = useCallback((side: "left" | "right") => {
    if (side === "left") {
      setLeftWidth(LEFT_DEFAULT);
      try { localStorage.setItem("studio_left_width", String(LEFT_DEFAULT)); } catch {}
    } else {
      setRightWidth(RIGHT_DEFAULT);
      try { localStorage.setItem("studio_right_width", String(RIGHT_DEFAULT)); } catch {}
    }
  }, []);

  const toggleLeft = useCallback(() => {
    setLeftCollapsed((prev) => {
      const next = !prev;
      try { localStorage.setItem("studio_left_collapsed", next ? "1" : "0"); } catch {}
      return next;
    });
  }, []);
  const toggleRight = useCallback(() => {
    setRightOpen((prev) => {
      const next = !prev;
      try { localStorage.setItem("studio_right_open", next ? "1" : "0"); } catch {}
      return next;
    });
  }, []);

  const [telRecords, setTelRecords] = useState<TelemetryRecord[]>([]);
  const [showOverlayCfg, setShowOverlayCfg] = useState(false);
  const [aboutTab, setAboutTab] = useState<"about" | "changelog">("about");

  const lastSeq = useRef(0);
  const pendingTel = useRef<TelemetryRecord[]>([]);
  const flushTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const wasUp = useRef(false);

  useEffect(() => {
    if (up && !wasUp.current) {
      lastSeq.current = 0;
      pendingTel.current = [];
      if (flushTimer.current != null) {
        clearTimeout(flushTimer.current);
        flushTimer.current = null;
      }
      setTelRecords([]);
    }
    wasUp.current = up;
  }, [up]);

  useEffect(() => {
    const inc = status?.telemetry;
    if (!inc || inc.records.length === 0) return;
    const fresh = inc.records.filter((r) => (r.seq ?? 0) > lastSeq.current);
    lastSeq.current = Math.max(
      lastSeq.current, ...inc.records.map((r) => r.seq ?? 0),
    );
    if (fresh.length > 0) {
      pendingTel.current.push(...fresh);
      if (flushTimer.current == null) {
        flushTimer.current = setTimeout(() => {
          flushTimer.current = null;
          const batch = pendingTel.current;
          pendingTel.current = [];
          if (batch.length > 0) {
            setTelRecords((prev) => [...prev, ...batch].slice(-TEL_BUFFER_MAX));
          }
        }, 200);
      }
    }
  }, [status]);

  const pose = status?.pose;
  const solve = status?.solve;

  const anthroSegments = useMemo(
    () => JSON.parse(JSON.stringify(status?.anthro?.segments_m ?? {})),
    [JSON.stringify(status?.anthro?.segments_m ?? {})],
  );
  const anthroSource = useMemo(
    () => JSON.parse(JSON.stringify(status?.anthro?.source ?? {})),
    [JSON.stringify(status?.anthro?.source ?? {})],
  );
  const anthroMeasuring = status?.anthro?.measuring ?? false;
  const anthroFrames = status?.anthro?.frames ?? null;
  const anthroDone = !!status?.anthro?.result;
  const onManual = useCallback((segs: Record<string, number>) => api.anthroManual(segs), []);
  const onReset = useCallback(() => api.anthroReset(), []);

  const resolution: ResolutionState | null = useMemo(() => status
    ? {
        requested: status.camera.requested,
        actual: [status.camera.width, status.camera.height],
        aspect: status.camera.width && status.camera.height
          ? Math.round((status.camera.width / status.camera.height) * 1000) / 1000
          : null,
      }
    : null, [status?.camera.width, status?.camera.height, status?.camera.requested]);

  const telRecording = status?.telemetry.recording ?? false;
  const telemetry: TelemetryState = useMemo(
    () => ({ records: telRecords, recording: telRecording }),
    [telRecords, telRecording],
  );
  const trackers = pose?.trackers ?? [];
  const openOverlay = useCallback(() => setShowOverlayCfg(true), []);

  // Auto-hide the right dock on pages that already show full-size cameras/isometric view
  const showRightDock = route !== "live" && route !== "cameras" && route !== "calibration" && route !== "about";

  return (
    <div className="studio-shell">
      <StudioSidebar
        route={route}
        onNavigate={navigate}
        collapsed={leftCollapsed}
        onToggleCollapse={toggleLeft}
        onOpenChangelog={() => {
          setAboutTab("changelog");
          navigate("about");
        }}
        width={leftWidth}
        up={up}
        status={status}
      />

      {!leftCollapsed && (
        <div
          className={`studio-resizer ${draggingSide === "left" ? "active" : ""}`}
          role="separator"
          aria-orientation="vertical"
          title="Drag to resize · Double-click to reset"
          onPointerDown={(e) => {
            e.preventDefault();
            startResize("left", e.clientX);
          }}
          onDoubleClick={() => resetWidth("left")}
        />
      )}

      <main className="studio-main">
        <header className="studio-topbar">
          <span className="studio-page-title">
            {t(`page.${route}`)}
          </span>
          <span className="grow" />
          <span className="chip">
            {pose?.detected ? t("status.person") : t("status.noPerson")} ·{" "}
            {pose?.body_score != null ? `${t("status.score")} ${pose.body_score}` : "—"}
          </span>
          <span className="chip">{pose?.infer_ms ?? "—"} ms {t("status.infer")}</span>
          {pose?.fused_views != null && (
            <span
              className="chip"
              style={{
                borderColor: pose.fused_views >= 2 ? "var(--ok)" : "var(--warn)",
                color: pose.fused_views >= 2 ? "#a5e6ff" : "var(--warn)",
              }}
              title={`3D Pose Fusion: ${pose.fused_views} views, ${pose.fused_joints ?? 0} fused joints, ${pose.fusion_outliers ?? 0} outliers, root Δ ${pose.root_delta_m ?? "—"} m, 2D triang ${pose.triangulated ?? 0}`}
            >
              fuse {pose.fused_views}v · {pose.fused_joints ?? 0}j
              {(pose.fusion_outliers ?? 0) > 0 ? ` · -${pose.fusion_outliers}` : ""}
              {pose.root_delta_m != null ? ` · Δ${pose.root_delta_m.toFixed(2)}m` : ""}
            </span>
          )}
          {status?.slimevr?.enabled && (
            <>
              <span
                className="chip"
                style={{
                  borderColor: status?.slimevr?.connected ? "var(--ok)" : "#777",
                  color: status?.slimevr?.connected ? "#a5d6a7" : "#aaa",
                }}
              >
                SlimeVR: {status.slimevr.connected ? t("status.on") : t("status.off")}
              </span>
              <button
                className="chip"
                title={t("status.reconnectSlime")}
                onClick={() => api.slimevrReconnect().catch((e) => toast(String(e), "error"))}
              >
                <Icon name="refresh" size={14} />
              </button>
            </>
          )}
          {status?.steamvr?.enabled && (
            <>
              <span
                className="chip"
                style={{
                  borderColor: status?.steamvr?.connected ? "var(--ok)" : "#777",
                  color: status?.steamvr?.connected ? "#a5d6a7" : "#aaa",
                }}
              >
                SteamVR: {status.steamvr.connected ? t("status.on") : t("status.off")}
              </span>
              <button
                className="chip"
                title={t("status.reconnectSteam")}
                onClick={() => api.steamvrReconnect().catch((e) => toast(String(e), "error"))}
              >
                <Icon name="refresh" size={14} />
              </button>
            </>
          )}
        </header>

        <div className="studio-content">
          {route === "live" && (
            <div className="duo">
              <CameraPanel
                status={status}
                resolution={resolution}
                onMirror={(v) => api.setMirror(v).catch((e) => toast(String(e), "error"))}
                onMirrorTrackers={(v) => api.setMirrorTrackers(v).catch((e) => toast(String(e), "error"))}
                onAnchorRelative={(v) => api.setAnchorRelative(v).catch((e) => toast(String(e), "error"))}
                onOutputs={(osc, slimevr, vmt, openvr_native) =>
                  api.setOutputs(osc, slimevr, vmt, openvr_native).catch((e) => toast(String(e), "error"))
                }
                onResolution={(w, h) => api.setResolution(w, h).catch((e) => toast(String(e), "error"))}
                onGear={openOverlay}
              />
              <Panel title={t("panel.isoTitle")}>
                <IsoView
                  trackers={trackers}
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
                  aspect={status?.camera.width && status?.camera.height
                    ? status.camera.width / status.camera.height : null}
                  secondaryCamera={status?.secondary_camera ?? null}
                  cameras={status?.cameras ?? null}
                  onGear={openOverlay}
                />
              </Panel>
            </div>
          )}

          {route === "cameras" && (
            <CameraPanel
              status={status}
              resolution={resolution}
              onMirror={(v) => api.setMirror(v).catch((e) => toast(String(e), "error"))}
              onMirrorTrackers={(v) => api.setMirrorTrackers(v).catch((e) => toast(String(e), "error"))}
              onAnchorRelative={(v) => api.setAnchorRelative(v).catch((e) => toast(String(e), "error"))}
              onOutputs={(osc, slimevr, vmt, openvr_native) =>
                api.setOutputs(osc, slimevr, vmt, openvr_native).catch((e) => toast(String(e), "error"))
              }
              onResolution={(w, h) => api.setResolution(w, h).catch((e) => toast(String(e), "error"))}
              onGear={openOverlay}
            />
          )}

          {route === "calibration" && (
            <CalibrationStudio status={status} onGear={openOverlay}>
              <MemoCalibration
                height={solve?.user_height_m}
                steamvrEnabled={status?.steamvr?.enabled}
                steamvrConnected={status?.steamvr?.connected}
                steamvrCalibrated={status?.steamvr?.calibrated}
                scaleM={solve?.scale_m}
                yawDeg={solve?.yaw_offset_deg}
                depthMode={solve?.depth_mode}
                fovDeg={solve?.fov_deg}
                camHeight={solve?.camera_height_m}
                pitchDeg={solve?.camera_pitch_deg}
                rollDeg={solve?.camera_roll_deg}
                hipHeight={solve?.hip_height_m}
                hipHeightAuto={solve?.hip_height_auto}
                anchorM={solve?.hip_depth_m}
                anchorX={solve?.anchor_x_m}
                hipYOffsetM={solve?.hip_y_offset_m}
                floorClamp={solve?.floor_clamp}
                dzGain={solve?.dz_gain}
                legDzGain={solve?.leg_dz_gain}
                legDzMax={solve?.leg_dz_max_m}
                kinZPrior={solve?.kin_z_prior}
                kinFlipDeg={solve?.kin_flip_deg}
                reprojMaxPx={solve?.reproj_max_px}
                limbMaxStepM={solve?.limb_max_step_m}
                boneLenTol={solve?.bone_len_tol}
                kneeBlendM={solve?.knee_blend_m}
                cameras={status?.cameras}
              />
            </CalibrationStudio>
          )}

          {route === "engine" && (
            <>
              <MemoModel
                model={status?.model ?? null}
                timing={status?.timing ?? null}
                solve={status?.solve ?? null}
                pose={status?.pose ?? null}
                hardware={status?.hardware ?? null}
              />
              <TelemetryPanel
                telemetry={telemetry}
                timing={status?.timing ?? null}
                cameras={status?.cameras ?? null}
                pose={status?.pose ?? null}
              />
              <MemoFiltering filter={status?.filter} />
            </>
          )}

          {route === "rig" && (
            <>
              <MemoAnthro
                segments={anthroSegments}
                source={anthroSource}
                measuring={anthroMeasuring}
                frames={anthroFrames}
                measuringDone={anthroDone}
                onManual={onManual}
                onReset={onReset}
              />
              <MemoRig rig={status?.rig ?? null} defaultOpen={true} />
            </>
          )}

          {route === "vr" && (
            <VrMenuPanel vrOverlay={status?.vr_overlay} defaultOpen={true} />
          )}

          {route === "debug" && (
            <>
              <TrackersPanel
                trackers={trackers}
                scaleM={solve?.scale_m}
                yawDeg={solve?.yaw_offset_deg}
                depthMode={solve?.depth_mode}
              />
              <DebugPanel
                telemetry={telemetry}
                patternActive={status?.debug.pattern_active ?? false}
                replay={status?.replay ?? null}
                defaultOpen={true}
              />
            </>
          )}
          {route === "about" && (
            <AboutPage initialTab={aboutTab} />
          )}
        </div>
      </main>

      {showRightDock && (
        <>
          {rightOpen && (
            <div
              className={`studio-resizer ${draggingSide === "right" ? "active" : ""}`}
              role="separator"
              aria-orientation="vertical"
              title="Drag to resize · Double-click to reset"
              onPointerDown={(e) => {
                e.preventDefault();
                startResize("right", e.clientX);
              }}
              onDoubleClick={() => resetWidth("right")}
            />
          )}
          <RightLiveDock
            open={rightOpen}
            onToggle={toggleRight}
            status={status}
            onOpenCameras={() => navigate("cameras")}
            onGear={openOverlay}
            width={rightWidth}
          />
        </>
      )}

      <Toasts />
      <RuntimeSetupModal />
      {showOverlayCfg && status?.overlay && (
        <OverlayModal
          overlay={status.overlay}
          onClose={() => setShowOverlayCfg(false)}
          onApplied={() => {}}
        />
      )}
    </div>
  );
}
