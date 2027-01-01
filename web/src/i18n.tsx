import {
  createContext,
  useCallback,
  useContext,
  useMemo,
  useState,
  type ReactNode,
} from "react";

export type Lang = "en" | "ru";

const STORAGE_KEY = "studio_lang";

function detectInitialLang(): Lang {
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved === "en" || saved === "ru") return saved;
  } catch {}
  try {
    if (navigator.language?.toLowerCase().startsWith("ru")) return "ru";
  } catch {}
  return "en";
}

const en = {
  appVersion: "V0.4.0",
  // Nav routes
  "nav.live": "Live",
  "nav.live.hint": "Isometric skeleton & live status",
  "nav.cameras": "Cameras",
  "nav.cameras.hint": "Slots, MSMF/DSHOW, modes, privacy",
  "nav.calibration": "Calibration",
  "nav.calibration.hint": "Lens, ArUco multi-cam & refine",
  "nav.engine": "Engine & AI",
  "nav.engine.hint": "Model, TensorRT, filtering, telemetry",
  "nav.rig": "Rig & Body",
  "nav.rig.hint": "Proportions & tracker mounts",
  "nav.vr": "VR Menu",
  "nav.vr.hint": "SteamVR overlay plugin & presets",
  "nav.debug": "Debug",
  "nav.debug.hint": "Trackers, test pattern & replay",
  "nav.about": "About",
  "nav.about.hint": "Project info, license & changelog",

  // Page titles
  "page.live": "Live Overview",
  "page.cameras": "Cameras & Privacy",
  "page.calibration": "Calibration Studio",
  "page.engine": "Engine, AI & Telemetry",
  "page.rig": "Rig & Body Proportions",
  "page.vr": "VR Menu Plugin",
  "page.debug": "Trackers, Debug & Replay",
  "page.about": "About BodyLess",

  // Privacy modes
  "privacy.mode.off": "Privacy: OFF (RAW VIDEO)",
  "privacy.mode.hide": "Hide Video",
  "privacy.mode.skeleton": "Skeleton Only",
  "privacy.mode.contours": "Contours",
  "privacy.mode.posterize": "Posterize / Abstract",
  "privacy.mode.body_mosaic": "Body Mosaic (Failsafe)",
  "privacy.confirmOff": "WARNING: Disable Privacy?\nRaw camera video will be shown in preview (and Virtual Cam if enabled)!",
  "privacy.hiddenBanner": "Camera preview is hidden (Privacy: Hide Video) — tracking keeps running",
  "privacy.settings": "Privacy settings…",
  "privacy.modalTitle": "Privacy Settings",
  "privacy.modalHint": "For Body Mosaic, you can blur only the head/face while disabling body blur (if tracking is lost, failsafe mosaic covers the full frame).",
  "privacy.blurHead": "Blur head and face (Body Mosaic)",
  "privacy.blurBody": "Blur body and limbs (Body Mosaic)",
  "privacy.mosaicPx": "Mosaic block size",
  "privacy.posterizeLv": "Posterize levels",
  "privacy.contoursEdge": "Contours sensitivity",
  "privacy.updated": "Privacy settings updated",

  // About page
  "about.title": "About BodyLess",
  "about.tab.info": "About",
  "about.tab.changelog": "Changelog",
  "about.desc": "GPU-accelerated markerless full-body tracking for VRChat from one or more standard webcams or phone cameras — with hybrid 2D-triangulation + 3D-pose fusion, native OpenVR driver, privacy filters, and an in-VR SteamVR overlay menu.",
  "about.card.tracking": "Pose Engine",
  "about.card.trackingVal": "InstantHMR / RTMW3D (ONNX / TensorRT)",
  "about.card.outputs": "Outputs",
  "about.card.outputsVal": "OpenVR Native · OSC · SlimeVR · VMT",
  "about.card.versioning": "Versioning",
  "about.card.license": "License",
  "about.feature.1": "Multi-camera calibration studio with live ArUco / ChArUco detection and coverage-guided 3×3 lens calibration.",
  "about.feature.2": "Dedicated GPU selection (e.g. secondary GPU for tracking while gaming on the primary GPU).",
  "about.feature.3": "Privacy-first preview modes and OBS Virtual Camera streaming with anonymization.",
  "about.feature.4": "Native D3D11 + pyopenvr in-VR quick menu with OneEuro filter presets and telemetry.",

  // Outputs
  "out.installDriver": "Install SteamVR Driver",
  "out.installDriver.hint": "Install/register the C++ OpenVR driver (driver_bodyless.dll) in SteamVR",
  "out.installDriver.toast": "BodyLess OpenVR driver installed. Restart SteamVR.",
  "out.alignHmd": "Align to HMD",
  "out.alignHmd.hint": "Align tracker position and yaw to the live SteamVR HMD",
  "out.alignHmd.toast": "Trackers aligned to HMD in SteamVR.",
  "out.freezePose": "Freeze Pose",
  "out.unfreezePose": "Unfreeze Pose",
  "out.freezePose.hint": "Freeze current tracker pose while adjusting settings or stepping away",
  "out.frozen.toast": "Pose frozen",
  "out.unfrozen.toast": "Pose unfrozen",
  "out.virtualCam": "Virtual Cam",
  "out.virtualCamStarting": "Virtual Cam (Starting…)",
  "out.virtualCam.hint": "Stream processed preview (with Privacy and skeleton) to OBS Virtual Camera",
  "out.virtualCamOn": "Virtual Webcam enabled (select OBS Virtual Camera in Discord)",
  "out.virtualCamOff": "Virtual Webcam disabled",
  "out.overlay": "overlay",

  // Camera panel common
  "cam.addCamera": "+ Add Camera",
  "cam.splitView": "Split View",
  "cam.singleView": "Single View",
  "cam.triOn": "2-Cam Triangulate",
  "cam.triOff": "1-Cam Low-Latency",
  "cam.pairLatest": "Pair: Latest",
  "cam.pairSync": "Pair: Sync (90ms)",
  "cam.devices": "Devices",
  "cam.autoTilt": "Auto-tilt (CV)",
  "cam.readTilt": "Read tilt",
  "cam.remove": "Remove",
  "cam.calibrated": "calibrated",
  "cam.notCalibrated": "not calibrated",
  "cam.lockAf": "Lock AF",
  "cam.manualExp": "30fps (manual exp)",
  "cam.autoExp": "Auto exp (unlock 30fps)",
  "cam.enableManualExp": "Enable manual exp",
  "cam.calibMultiCam": "Calibrate Multi-Cam (ArUco)",
  "cam.multiCalibrated": "Multi-Cam calibrated",

  // Sidebar quick controls
  "quick.title": "Quick Controls",
  "quick.freeze": "Freeze Pose",
  "quick.unfreeze": "Unfreeze",
  "quick.freeze.hint": "Freeze / unfreeze current pose",
  "quick.frozen.toast": "Pose frozen",
  "quick.unfrozen.toast": "Pose unfrozen",
  "quick.align": "Align HMD",
  "quick.align.hint": "Align skeleton origin & yaw to live HMD",
  "quick.aligned.toast": "Aligned to HMD",
  "quick.privacy": "Privacy",
  "quick.privacy.off": "OFF",
  "quick.collapse": "Collapse sidebar",
  "quick.expand": "Expand sidebar",
  "quick.serverOnline": "server online",
  "quick.serverOffline": "server offline",

  // Topbar status
  "status.person": "person",
  "status.noPerson": "no person",
  "status.score": "score",
  "status.infer": "infer",
  "status.on": "On",
  "status.off": "Off",
  "status.reconnectSlime": "Re-handshake with SlimeVR Server",
  "status.reconnectSteam": "Re-initialize SteamVR driver trackers",
  "panel.isoTitle": "Skeleton (isometric)",

  // Right dock
  "dock.cameras": "Cameras",
  "dock.skeleton": "Skeleton",
  "dock.open": "Open live camera / skeleton dock",
  "dock.collapse": "Collapse dock",
  "dock.offline": "offline",
  "dock.openCamSettings": "Open camera settings",

  // Calibration Studio
  "calib.title": "Calibration Studio",
  "calib.step.lens": "1. Lens / ChArUco",
  "calib.step.aruco": "2. Multi-Cam ArUco",
  "calib.step.refine": "3. Refine & Check",
  "calib.fusionDesc":
    "3D Pose Fusion merges metric 3D skeletons from all calibrated cameras in Cam #0 space and softly blends agreeing 2D-triangulated joints.",
  "calib.fusedViews": "Fused views",
  "calib.fusedJoints": "Fused joints",
  "calib.outliersDropped": "Outliers dropped",
  "calib.rootDelta": "Root Δ (cam1↔0)",
  "calib.triangBlend": "2D Triang. / blend",
  "calib.reprojSkew": "Reproj / skew",
  "calib.refineHint":
    "Use the calibration panel below to run human-pose refinement or check per-camera FOV and distortion profiles.",
  "calib.startCapture": "Start Coverage Capture",
  "calib.pause": "Pause",
  "calib.solvePreview": "Solve (Preview)",
  "calib.solving": "Solving…",
  "calib.applyConfig": "Apply to Config",
  "calib.reset": "Reset",
  "calib.grid": "grid",
  "calib.sharedMarkers": "Shared markers across cameras",
  "calib.noneYet": "none yet",
  "calib.sizeCm": "size (cm)",
  "calib.frames": "frames",
  "calib.sampling": "Sampling…",
  "calib.captureFrames": "Capture",
  "calib.medianAruco": "frames (median ArUco)",
  "calib.near": "near",
  "calib.mid": "mid",
  "calib.far": "far",
  "calib.fovPreview": "FOV (preview)",
  "calib.rmsError": "RMS error",
  "calib.viewsDropped": "Views / dropped",
  "calib.baseline": "Baseline",
  "calib.convergence": "Convergence",
  "calib.markersUsed": "Markers used",
  "calib.calibrated": "calibrated",
  "calib.uncalibrated": "uncalibrated",
  "calib.charucoCorners": "ChArUco corners",
  "calib.scanning": "scanning…",
  "calib.waveHint": "show ChArUco board — wave/tilt across frame",

  // Changelog
  "changelog.title": "Changelog",
  "changelog.open": "Open changelog",
  "changelog.scheme": "Versioning scheme VH.M.L: H — major milestones, M — moderate features & fixes, L — hotfixes & polish.",
  "changelog.added": "Added",
  "changelog.perf": "Performance",
  "changelog.fixed": "Fixed",

  // Runtime setup modal
  "runtime.modalTitle": "Additional Components Required",
  "runtime.modalDesc": "Tracking requires GPU runtime libraries and pose model weights. Nothing is downloaded automatically without your confirmation — camera preview works in preview-only mode until they are installed.",
  "runtime.totalSize": "Estimated total download",
  "runtime.installRuntimeCmd": "Install GPU runtime:",
  "runtime.downloadModelsCmd": "Download pose models:",
  "runtime.continuePreview": "Continue in preview mode",
  "runtime.confirmLabel": "I confirm downloading and installing these components",
  "runtime.installBtn": "Install Now",
  "runtime.installing": "Installing…",
  "runtime.doneMsg": "Done! Restart BodyLess to activate GPU tracking.",

  // VR Menu panel & presets
  "vr.title": "VR Menu Plugin (SteamVR Overlay)",
  "vr.enable": "Enable VR Menu",
  "vr.disable": "Disable VR Menu",
  "vr.desc": "Native D3D11 + pyopenvr overlay (telemetry, Freeze Pose, Align to HMD, Scale/Yaw, FPS, OneEuro).",
  "vr.preset": "VR placement (preset)",
  "vr.attachTo": "Attach to",
  "vr.mode.dashboard": "SteamVR Dashboard",
  "vr.mode.left_hand": "Left Controller",
  "vr.mode.right_hand": "Right Controller",
  "vr.mode.hmd": "HMD (Head)",
  "vr.mode.world": "World 3D Space",
  "vr.preset.custom_1": "Custom 1",
  "vr.preset.dashboard": "SteamVR Dashboard (tab)",
  "vr.preset.left_wrist_outer": "Left wrist (outer / watch)",
  "vr.preset.left_wrist_inner": "Left wrist (inner / palm)",
  "vr.preset.right_wrist_outer": "Right wrist (outer / watch)",
  "vr.preset.right_wrist_inner": "Right wrist (inner / palm)",
  "vr.preset.hmd_hud": "HUD (attached to head)",
  "vr.preset.world_floor": "World 3D (below / within reach)",
  "vr.saveCustom1": "Save to Custom 1",
  "vr.saveCustom1.hint": "Save current attachment mode and sliders to Custom 1",
  "vr.savedCustom1": "Saved to Custom 1",
  "vr.reset": "Reset",
  "vr.width": "Panel width (m)",
  "vr.opacity": "Opacity",
  "vr.gazeFade": "Gaze fade angle (fpsVR)",
  "vr.off": "Off",
  "vr.fps": "Refresh rate (FPS)",
  "vr.posTitle": "Position relative to controller / space (meters):",
  "vr.posX": "Left/Right (X)",
  "vr.posY": "Up/Down (Y)",
  "vr.posZ": "Closer/Farther (Z)",
  "vr.rotTitle": "Panel rotation (degrees):",
  "vr.rotX": "Pitch (RX)",
  "vr.rotY": "Yaw (RY)",
  "vr.rotZ": "Roll (RZ)",
  "vr.applied": "VR Menu settings updated",

  // Calibration panel
  "calib.occlusionHint": "Limit jumps and limb stretching during camera occlusion (0 in max step disables anti-teleport).",
  "calib.lensTarget.charuco": "ChArUco Board (A4, accurate)",
  "calib.lensTarget.aruco": "Single ArUco (printed marker)",
  "calib.lensHint": "ChArUco computes accurate lens FOV and distortion for the current resolution in 12s (saved per camera and resolution).",
  "calib.lensDone": "Calibrated:",
  "calib.framesUnit": "frames",

  // Debug & Replay panel
  "debug.recordBtn": "Record 15s Clip",
  "debug.recordHint": "Record 10–15 s of movement, click Replay, and tune models, filters, or solver without standing in front of cameras again.",
  "debug.replayActive": "live cameras are temporarily replaced by the recording.",
  "debug.stop": "Stop",
  "debug.backToLive": "Back to Live",
  "debug.deleteClip": "Delete selected clip",

  // Filtering panel
  "filter.interpDesc": "Generates a steady high-rate packet stream (60–144 Hz) for VRChat/SteamVR even with 25–30 FPS cameras. Eliminates motion stutter inside the headset.",
  "filter.predictDesc": "Extrapolates tracker positions forward using velocity and acceleration to compensate camera capture, decode, and network latency (~20–60 ms).",

  // Model / GPU panel
  "gpu.tensorNone": "0 (None)",
  "gpu.pascalWarn": "Pascal: no Tensor Cores — use FP32",
  "gpu.vramFree": "free",
  "gpu.memBus": "Memory bus",
  "gpu.advicePascalTitle": "Recommendation for Pascal GPU",
  "gpu.adviceModernTitle": "Specs & recommendations",
  "gpu.advicePascalBody1": "Inference isolation: running tracking on a secondary GPU keeps the primary gaming GPU free for VRChat and SteamVR.",
  "gpu.advicePascalBody2": "Precision: Pascal (SM 6.1) has no Tensor Cores (FP16 emulation is much slower). Use FP32 for ~20–25 ms inference.",
  "gpu.adviceModernBody": "Dedicated GPU tracking keeps your primary graphics card free for rendering VR games at full speed.",

  // Camera probe
  "cam.probeBtn": "Re-probe modes",
  "cam.probeHint": "Actively test resolutions, FPS, and codecs (ignores cache — useful after installing new codecs)",
  "cam.probing": "Probing…",
  "cam.probeDone": "Camera modes updated",
  "cam.verified": "verified",
};

type DictKey = keyof typeof en;

const ru: Record<DictKey, string> = {
  appVersion: "V0.4.0",
  // Nav routes
  "nav.live": "Эфир",
  "nav.live.hint": "Изометрический скелет и статус",
  "nav.cameras": "Камеры",
  "nav.cameras.hint": "Слоты, MSMF/DSHOW, режимы, приватность",
  "nav.calibration": "Калибровка",
  "nav.calibration.hint": "Объектив, ArUco мульти-кам и уточнение",
  "nav.engine": "Движок и ИИ",
  "nav.engine.hint": "Модель, TensorRT, фильтрация, телеметрия",
  "nav.rig": "Риг и тело",
  "nav.rig.hint": "Пропорции и крепление трекеров",
  "nav.vr": "VR-меню",
  "nav.vr.hint": "Плагин оверлея SteamVR и пресеты",
  "nav.debug": "Отладка",
  "nav.debug.hint": "Трекеры, тест-паттерн и повтор",
  "nav.about": "О проекте",
  "nav.about.hint": "Информация, лицензия и история изменений",

  // Page titles
  "page.live": "Обзор в реальном времени",
  "page.cameras": "Камеры и приватность",
  "page.calibration": "Студия калибровки",
  "page.engine": "Движок, ИИ и телеметрия",
  "page.rig": "Риг и пропорции тела",
  "page.vr": "Плагин VR-меню",
  "page.debug": "Трекеры, отладка и повтор",
  "page.about": "О проекте BodyLess",

  // Privacy modes
  "privacy.mode.off": "Приватность: ВЫКЛ (СЫРОЕ ВИДЕО)",
  "privacy.mode.hide": "Скрыть видео",
  "privacy.mode.skeleton": "Только скелет",
  "privacy.mode.contours": "Контуры",
  "privacy.mode.posterize": "Постеризация",
  "privacy.mode.body_mosaic": "Мозаика тела (защита)",
  "privacy.confirmOff": "ВНИМАНИЕ: Отключить приватность?\nВ превью (и в Virtual Cam, если включена) пойдёт открытое видео с камеры!",
  "privacy.hiddenBanner": "Превью камер скрыто (Приватность: Скрыть видео) — трекинг продолжает работать",
  "privacy.settings": "Настройки приватности…",
  "privacy.modalTitle": "Настройки приватности (Privacy)",
  "privacy.modalHint": "Для Body Mosaic можно оставить блюр только на голове/лице, отключив блюр тела (если человек потеряется в кадре, защитная мозаика покроет весь кадр).",
  "privacy.blurHead": "Блюрить голову и лицо (Body Mosaic)",
  "privacy.blurBody": "Блюрить тело и конечности (Body Mosaic)",
  "privacy.mosaicPx": "Размер пикселей мозаики",
  "privacy.posterizeLv": "Уровни постеризации",
  "privacy.contoursEdge": "Чувствительность контуров",
  "privacy.updated": "Настройки приватности обновлены",

  // About page
  "about.title": "О проекте BodyLess",
  "about.tab.info": "О проекте",
  "about.tab.changelog": "История изменений",
  "about.desc": "GPU-ускоренный безмаркерный полнотелый трекинг для VRChat с одной или нескольких обычных вебкамер или смартфонов — с гибридным фьюжном 2D-триангуляции и 3D-позы, нативным OpenVR-драйвером, режимами приватности и оверлей-меню в SteamVR.",
  "about.card.tracking": "Движок позы",
  "about.card.trackingVal": "InstantHMR / RTMW3D (ONNX / TensorRT)",
  "about.card.outputs": "Выводы",
  "about.card.outputsVal": "OpenVR Native · OSC · SlimeVR · VMT",
  "about.card.versioning": "Версионирование",
  "about.card.license": "Лицензия",
  "about.feature.1": "Студия калибровки нескольких камер с живой детекцией ArUco / ChArUco и сбором покрытия линзы 3×3.",
  "about.feature.2": "Выбор выделенного GPU для инференса (например, вторая видеокарта под трекинг, основная под игры).",
  "about.feature.3": "Режимы приватности превью и трансляция в OBS Virtual Camera с анонимизацией.",
  "about.feature.4": "Нативное D3D11 + pyopenvr меню внутри VR с пресетами OneEuro и телеметрией.",

  // Outputs
  "out.installDriver": "Установить драйвер SteamVR",
  "out.installDriver.hint": "Установить/зарегистрировать C++ OpenVR-драйвер (driver_bodyless.dll) в SteamVR",
  "out.installDriver.toast": "Драйвер BodyLess OpenVR установлен. Перезапустите SteamVR.",
  "out.alignHmd": "Выровнять по HMD",
  "out.alignHmd.hint": "Выровнять позицию и поворот трекеров по текущему положению шлема в SteamVR",
  "out.alignHmd.toast": "Трекеры выровнены по шлему в SteamVR.",
  "out.freezePose": "Заморозить позу",
  "out.unfreezePose": "Разморозить позу",
  "out.freezePose.hint": "Заморозить текущую позу трекеров (удобно чтобы отойти или поправить настройки)",
  "out.frozen.toast": "Поза заморожена",
  "out.unfrozen.toast": "Поза разморожена",
  "out.virtualCam": "Виртуальная камера",
  "out.virtualCamStarting": "Виртуальная камера (запуск…)",
  "out.virtualCam.hint": "Транслировать обработанное превью (с Privacy и скелетом) в OBS Virtual Camera",
  "out.virtualCamOn": "Виртуальная камера включена (выберите OBS Virtual Camera в Discord)",
  "out.virtualCamOff": "Виртуальная камера выключена",
  "out.overlay": "оверлей",

  // Camera panel common
  "cam.addCamera": "+ Добавить камеру",
  "cam.splitView": "Все камеры",
  "cam.singleView": "Одна камера",
  "cam.triOn": "2-Cam триангуляция",
  "cam.triOff": "1-Cam мин. задержка",
  "cam.pairLatest": "Пара: Latest",
  "cam.pairSync": "Пара: Sync (90ms)",
  "cam.devices": "Устройства",
  "cam.autoTilt": "Авто-наклон (CV)",
  "cam.readTilt": "Считать наклон",
  "cam.remove": "Удалить",
  "cam.calibrated": "откалибр.",
  "cam.notCalibrated": "не калибр.",
  "cam.lockAf": "Блок AF",
  "cam.manualExp": "30fps (руч. эксп.)",
  "cam.autoExp": "Авто эксп. (30fps)",
  "cam.enableManualExp": "Включить ручную эксп.",
  "cam.calibMultiCam": "Калибровка Multi-Cam (ArUco)",
  "cam.multiCalibrated": "Multi-Cam откалиброван",

  // Sidebar quick controls
  "quick.title": "Быстрое управление",
  "quick.freeze": "Заморозить",
  "quick.unfreeze": "Разморозить",
  "quick.freeze.hint": "Заморозить / разморозить текущую позу",
  "quick.frozen.toast": "Поза заморожена",
  "quick.unfrozen.toast": "Поза разморожена",
  "quick.align": "Выровнять HMD",
  "quick.align.hint": "Выровнять позицию и поворот скелета по шлему",
  "quick.aligned.toast": "Выровнено по HMD",
  "quick.privacy": "Приватность",
  "quick.privacy.off": "ВЫКЛ",
  "quick.collapse": "Свернуть панель",
  "quick.expand": "Развернуть панель",
  "quick.serverOnline": "сервер онлайн",
  "quick.serverOffline": "сервер офлайн",

  // Topbar status
  "status.person": "человек",
  "status.noPerson": "нет человека",
  "status.score": "уверенность",
  "status.infer": "инф.",
  "status.on": "Вкл",
  "status.off": "Выкл",
  "status.reconnectSlime": "Переподключиться к SlimeVR Server",
  "status.reconnectSteam": "Переинициализировать трекеры драйвера SteamVR",
  "panel.isoTitle": "Скелет (изометрия)",

  // Right dock
  "dock.cameras": "Камеры",
  "dock.skeleton": "Скелет",
  "dock.open": "Открыть панель камер и скелета",
  "dock.collapse": "Свернуть панель",
  "dock.offline": "офлайн",
  "dock.openCamSettings": "Открыть настройки камер",

  // Calibration Studio
  "calib.title": "Студия калибровки",
  "calib.step.lens": "1. Линза / ChArUco",
  "calib.step.aruco": "2. Мульти-кам ArUco",
  "calib.step.refine": "3. Проверка и фьюжн",
  "calib.fusionDesc":
    "3D Pose Fusion объединяет метрические 3D-скелеты со всех откалиброванных камер в пространстве Cam #0 и мягко подмешивает согласованные 2D-триангулированные суставы.",
  "calib.fusedViews": "Слито камер",
  "calib.fusedJoints": "Слито суставов",
  "calib.outliersDropped": "Отброшено выбросов",
  "calib.rootDelta": "Root Δ (cam1↔0)",
  "calib.triangBlend": "2D трианг. / бленд",
  "calib.reprojSkew": "Репрож. / рассинхр.",
  "calib.refineHint":
    "Используйте панель калибровки ниже для уточнения по позе человека или проверки FOV и профилей дисторсии камер.",
  "calib.startCapture": "Начать сбор покрытия",
  "calib.pause": "Пауза",
  "calib.solvePreview": "Решить (превью)",
  "calib.solving": "Расчёт…",
  "calib.applyConfig": "Применить в конфиг",
  "calib.reset": "Сброс",
  "calib.grid": "сетка",
  "calib.sharedMarkers": "Общие маркеры между камерами",
  "calib.noneYet": "пока нет",
  "calib.sizeCm": "размер (см)",
  "calib.frames": "кадры",
  "calib.sampling": "Сбор…",
  "calib.captureFrames": "Снять",
  "calib.medianAruco": "кадров (медиана ArUco)",
  "calib.near": "близко",
  "calib.mid": "средне",
  "calib.far": "далеко",
  "calib.fovPreview": "FOV (превью)",
  "calib.rmsError": "Ошибка RMS",
  "calib.viewsDropped": "Кадры / отброшено",
  "calib.baseline": "База (расстояние)",
  "calib.convergence": "Схождение",
  "calib.markersUsed": "Использованные маркеры",
  "calib.calibrated": "откалибр.",
  "calib.uncalibrated": "не калибр.",
  "calib.charucoCorners": "углов ChArUco",
  "calib.scanning": "поиск…",
  "calib.waveHint": "покажите доску ChArUco — двигайте и наклоняйте по всему кадру",

  // Changelog
  "changelog.title": "История изменений",
  "changelog.open": "Открыть историю изменений",
  "changelog.scheme": "Схема версий VH.M.L: H — крупные изменения, M — средние фичи и фиксы, L — хотфиксы и мелкие правки.",
  "changelog.added": "Добавлено",
  "changelog.perf": "Производительность",
  "changelog.fixed": "Исправлено",

  // Runtime setup modal
  "runtime.modalTitle": "Требуются дополнительные компоненты",
  "runtime.modalDesc": "Для работы трекинга нужны GPU-библиотеки и веса нейросети. Ничего не скачивается автоматически без вашего согласия — пока они не установлены, доступен только предпросмотр камер.",
  "runtime.totalSize": "Примерный размер загрузки",
  "runtime.installRuntimeCmd": "Установить GPU-библиотеки:",
  "runtime.downloadModelsCmd": "Скачать модели:",
  "runtime.continuePreview": "Продолжить в режиме превью",
  "runtime.confirmLabel": "Подтверждаю загрузку и установку указанных компонентов",
  "runtime.installBtn": "Установить",
  "runtime.installing": "Установка…",
  "runtime.doneMsg": "Готово! Перезапустите BodyLess для запуска GPU-трекинга.",

  // VR Menu panel & presets
  "vr.title": "Плагин VR-меню (SteamVR Overlay)",
  "vr.enable": "Включить VR Menu",
  "vr.disable": "Выключить VR Menu",
  "vr.desc": "Нативный D3D11 + pyopenvr оверлей (телеметрия, Freeze Pose, Align to HMD, Scale/Yaw, FPS, OneEuro).",
  "vr.preset": "Расположение в VR (пресет)",
  "vr.attachTo": "Привязка к",
  "vr.mode.dashboard": "SteamVR Dashboard",
  "vr.mode.left_hand": "Левый контроллер",
  "vr.mode.right_hand": "Правый контроллер",
  "vr.mode.hmd": "Шлем (HMD)",
  "vr.mode.world": "3D-пространство",
  "vr.preset.custom_1": "Custom 1",
  "vr.preset.dashboard": "SteamVR Dashboard (вкладка)",
  "vr.preset.left_wrist_outer": "Левое запястье (снаружи / как часы)",
  "vr.preset.left_wrist_inner": "Левое запястье (внутри / ладонь к себе)",
  "vr.preset.right_wrist_outer": "Правое запястье (снаружи / как часы)",
  "vr.preset.right_wrist_inner": "Правое запястье (внутри / ладонь к себе)",
  "vr.preset.hmd_hud": "Перед глазами (HUD за головой)",
  "vr.preset.world_floor": "В 3D-пространстве (снизу / под рукой)",
  "vr.saveCustom1": "В Custom 1",
  "vr.saveCustom1.hint": "Сохранить текущую привязку и ползунки в Custom 1",
  "vr.savedCustom1": "Сохранено в Custom 1",
  "vr.reset": "Сброс",
  "vr.width": "Ширина панели (м)",
  "vr.opacity": "Прозрачность",
  "vr.gazeFade": "Угол взгляда (fpsVR)",
  "vr.off": "Выкл",
  "vr.fps": "Обновление (FPS)",
  "vr.posTitle": "Позиция относительно контроллера / пространства (в метрах):",
  "vr.posX": "Влево/Вправо (X)",
  "vr.posY": "Вверх/Вниз (Y)",
  "vr.posZ": "Ближе/Дальше (Z)",
  "vr.rotTitle": "Поворот панели (в градусах):",
  "vr.rotX": "Наклон (RX)",
  "vr.rotY": "Поворот (RY)",
  "vr.rotZ": "Крен (RZ)",
  "vr.applied": "Настройки VR Menu применены",

  // Calibration panel
  "calib.occlusionHint": "Ограничивают скачки и растяжения рук/ног при перекрытии в камерах (0 в max step отключает анти-телепорт).",
  "calib.lensTarget.charuco": "ChArUco Board (A4, точный)",
  "calib.lensTarget.aruco": "Single ArUco (уже распечатанный)",
  "calib.lensHint": "ChArUco за 12 сек вычисляет точный FOV и дисторсию линзы для текущего разрешения (сохраняется отдельно для каждой камеры и разрешения).",
  "calib.lensDone": "Откалибровано:",
  "calib.framesUnit": "кадров",

  // Debug & Replay panel
  "debug.recordBtn": "Записать клип (15с)",
  "debug.recordHint": "Запишите 10–15 сек движений, нажмите Replay и меняйте модели, фильтры или солвер без повторного вставания перед камерами.",
  "debug.replayActive": "живые камеры временно заменены записью.",
  "debug.stop": "Стоп",
  "debug.backToLive": "К камерам",
  "debug.deleteClip": "Удалить выбранный клип",

  // Filtering panel
  "filter.interpDesc": "Генерирует стабильный высокочастотный поток пакетов (60–144 Гц) для VRChat/SteamVR даже при съёмке камеры 25–30 FPS. Полностью устраняет стробоскопический эффект и микрофризы движений конечностей аватара в VR-шлеме.",
  "filter.predictDesc": "Экстраполирует положение трекеров вперёд по вектору скорости и ускорения, физически компенсируя задержку захвата камеры, декодирования и сети (~20–60 мс).",

  // Model / GPU panel
  "gpu.tensorNone": "0 (Отсутствуют)",
  "gpu.pascalWarn": "Pascal: нет Tensor Cores → используйте FP32",
  "gpu.vramFree": "свободно",
  "gpu.memBus": "Шина памяти",
  "gpu.advicePascalTitle": "Рекомендация для Pascal GPU",
  "gpu.adviceModernTitle": "Спецификация и рекомендации",
  "gpu.advicePascalBody1": "Изоляция инференса: запуск трекинга на второй видеокарте полностью освобождает основную карту для VRChat и SteamVR.",
  "gpu.advicePascalBody2": "Выбор точности: архитектура Pascal (SM 6.1) не имеет тензорных ядер (FP16 эмулируется медленнее). Используйте FP32 для инференса ~20–25 мс.",
  "gpu.adviceModernBody": "Выделение второй карты под трекинг сохраняет всю мощность основной видеокарты для рендеринга VR-игр.",

  // Camera probe
  "cam.probeBtn": "Перепроверить режимы",
  "cam.probeHint": "Заново проверить разрешения, FPS и кодеки (игнорирует кэш — полезно после установки новых кодеков)",
  "cam.probing": "Опрос…",
  "cam.probeDone": "Режимы камеры обновлены",
  "cam.verified": "проверено",
};

const DICTS: Record<Lang, Record<DictKey, string>> = { en, ru };

interface I18nCtxValue {
  lang: Lang;
  setLang: (l: Lang) => void;
  t: (key: DictKey) => string;
}

const I18nContext = createContext<I18nCtxValue>({
  lang: "en",
  setLang: () => {},
  t: (k) => en[k],
});

export function I18nProvider({ children }: { children: ReactNode }) {
  const [lang, setLangState] = useState<Lang>(detectInitialLang);

  const setLang = useCallback((l: Lang) => {
    setLangState(l);
    try {
      localStorage.setItem(STORAGE_KEY, l);
    } catch {}
    document.documentElement.lang = l;
  }, []);

  const t = useCallback((key: DictKey) => DICTS[lang][key] ?? en[key], [lang]);

  const value = useMemo(() => ({ lang, setLang, t }), [lang, setLang, t]);
  return <I18nContext.Provider value={value}>{children}</I18nContext.Provider>;
}

export function useI18n() {
  return useContext(I18nContext);
}
