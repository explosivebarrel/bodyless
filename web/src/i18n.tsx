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

  // Page titles
  "page.live": "Live Overview",
  "page.cameras": "Cameras & Privacy",
  "page.calibration": "Calibration Studio",
  "page.engine": "Engine, AI & Telemetry",
  "page.rig": "Rig & Body Proportions",
  "page.vr": "VR Menu Plugin",
  "page.debug": "Trackers, Debug & Replay",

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

  // Page titles
  "page.live": "Обзор в реальном времени",
  "page.cameras": "Камеры и приватность",
  "page.calibration": "Студия калибровки",
  "page.engine": "Движок, ИИ и телеметрия",
  "page.rig": "Риг и пропорции тела",
  "page.vr": "Плагин VR-меню",
  "page.debug": "Трекеры, отладка и повтор",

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
