import type { Lang } from "./i18n";

export interface ChangelogSection {
  kind: "added" | "perf" | "fixed";
  items: Record<Lang, string[]>;
}

export interface ChangelogRelease {
  version: string;
  title: Record<Lang, string>;
  sections: ChangelogSection[];
}

export const CHANGELOG_RELEASES: ChangelogRelease[] = [
  {
    version: "V0.4.0",
    title: {
      en: "Studio Shell, Hybrid Multi-Cam Fusion & Release Polish",
      ru: "Студийный интерфейс, гибридный мульти-кам фьюжн и подготовка релиза",
    },
    sections: [
      {
        kind: "added",
        items: {
          en: [
            "3-zone Studio Shell UI with hash routing (#/live, #/cameras, #/calibration, #/engine, #/rig, #/vr, #/debug), collapsible sidebar, quick controls, and right live dock.",
            "Calibration Studio with 3-step workflow: live ArUco/ChArUco overlays, multi-frame median ArUco extrinsics, and coverage-guided 3×3 ChArUco lens calibration.",
            "Hybrid 2D-Triangulation + 3D-Pose Fusion with sqrt reprojection scaling, Huber adaptive weights, EMA root anchor, and bone-length outlier guards.",
            "Central rotating logging (logs/app.log, logs/error.log), excepthooks, HTTP mutation audit middleware, and 30s health snapshot log.",
            "Live fusion metrics in top bar, sidebar, Calibration Studio, STAGE TIMINGS (fusion_ms), and Depth & Motion tab.",
            "Per-slot MSMF/DSHOW camera backend toggle, CAP_PROP_BUFFERSIZE=1, 1280×960 / 1440×1080 modes, and preview resolution presets (native..72p).",
            "Frontend EN/RU localization (i18n) and Material Symbols icon system.",
          ],
          ru: [
            "Трёхзонный Studio Shell с hash-роутингом (#/live, #/cameras, #/calibration, #/engine, #/rig, #/vr, #/debug), сворачиваемым сайдбаром, быстрыми контролами и правым лайв-доком.",
            "Calibration Studio из 3 шагов: живые оверлеи ArUco/ChArUco, медианная мульти-кадровая калибровка ArUco и сбор покрытия 3×3 для ChArUco.",
            "Гибридный фьюжн 2D-триангуляции и 3D-позы со sqrt-масштабированием репрожекции, адаптивными весами Huber, EMA-якорем корня и защитой длин костей.",
            "Централизованное ротируемое логирование (logs/app.log, logs/error.log), excepthooks, аудит HTTP-мутаций и 30с health-сводка.",
            "Живые метрики фьюжна в топбаре, сайдбаре, Calibration Studio, STAGE TIMINGS (fusion_ms) и вкладке Depth & Motion.",
            "Переключатель бэкенда MSMF/DSHOW для каждого слота камеры, CAP_PROP_BUFFERSIZE=1, режимы 1280×960 / 1440×1080 и пресеты превью (native..72p).",
            "Локализация фронта EN/RU (i18n) и переход на иконки Material Symbols.",
          ],
        },
      },
      {
        kind: "perf",
        items: {
          en: [
            "Pruned mhr-body-joints.onnx (468 vertices instead of 18,439, 12.68 MB → 1.30 MB) on CPU (2 threads): 9.17 ms → 0.88 ms (~10× faster, freeing cuda:1 GTX 1660).",
            "Passed configured ihmr_model and detector_engine on startup in main.py (removed silent fallback to medium + CUDAExecutionProvider).",
            "Removed redundant time.sleep() pauses in MJPEG stream routes.",
          ],
          ru: [
            "Урезан mhr-body-joints.onnx (468 вершин вместо 18 439, 12.68 MB → 1.30 MB) на CPU (2 потока): 9.17 ms → 0.88 ms (~10× быстрее, разгружает cuda:1 GTX 1660).",
            "В main.py теперь передаются ihmr_model и detector_engine из конфига (исправлен тихий откат на medium + CUDAExecutionProvider).",
            "Убраны лишние паузы time.sleep() в маршрутах MJPEG-стримов.",
          ],
        },
      },
      {
        kind: "fixed",
        items: {
          en: [
            "OpenVR driver gimbal lock when looking straight down/up in HMD (driver_bodyless.dll).",
            "ChArUco calibration bugs: removed cv2.flip(gray, 1) corruption, added outlier pruning, fixed A4 inner-corner area buckets, and real CharucoDetector preview corners.",
            "Distortion guards: is_sane_distortion(), CALIB_FIX_K3 / CALIB_ZERO_TANGENT_DIST / CALIB_FIX_PRINCIPAL_POINT, and dist0 undistortion for secondary ArUco floor markers.",
          ],
          ru: [
            "Gimbal lock в OpenVR-драйвере при взгляде строго вниз/вверх в шлеме (driver_bodyless.dll).",
            "Исправлена калибровка ChArUco: удалён баг cv2.flip(gray, 1), добавлена отбраковка выбросов, настроены пороги площади A4 и настоящие углы CharucoDetector в превью.",
            "Защита дисторсии: is_sane_distortion(), флаги CALIB_FIX_K3 / CALIB_ZERO_TANGENT_DIST / CALIB_FIX_PRINCIPAL_POINT и андисторсия dist0 для вторых ArUco-маркеров пола.",
          ],
        },
      },
    ],
  },
  {
    version: "V0.3.0",
    title: {
      en: "VR Menu Plugin, Virtual Camera, Privacy & Rig Fixes",
      ru: "Плагин VR-меню, виртуальная камера, приватность и фиксы рига",
    },
    sections: [
      {
        kind: "added",
        items: {
          en: [
            "In-VR SteamVR Overlay Menu (pyopenvr + Pillow + D3D11 SetOverlayTexture) with presets (dashboard, left/right hand, hmd, world, Custom 1) and gaze-angle fade.",
            "Virtual Camera output (OBS Virtual Camera) with privacy effects applied.",
            "Privacy modes (hide, blur, body_mosaic with head-only toggle, posterize, contours) and danger styling for OFF.",
            "Freeze Pose (POST /api/pose/freeze), 1-Cam Low-Latency / 2-Cam Triangulate toggle, and loss_only detector cadence.",
            "Native C++ OpenVR GenericTracker driver (driver_bodyless.dll), UDP sender, and VMT OSC output.",
            "Multi-camera Record & Replay, human-pose extrinsics refinement, and 1–4 shared ArUco calibration.",
          ],
          ru: [
            "Внутриигровой оверлей SteamVR (pyopenvr + Pillow + D3D11 SetOverlayTexture) с пресетами (dashboard, руки, hmd, world, Custom 1) и затуханием по углу взгляда.",
            "Вывод в виртуальную камеру (OBS Virtual Camera) с применёнными эффектами приватности.",
            "Режимы приватности (hide, blur, body_mosaic с переключением только на голову, posterize, contours) и красное предупреждение для OFF.",
            "Freeze Pose (POST /api/pose/freeze), переключатель 1-Cam Low-Latency / 2-Cam Triangulate и режим детектора loss_only.",
            "Нативный C++ OpenVR-драйвер (driver_bodyless.dll), UDP-сендер и вывод VMT OSC.",
            "Запись и повтор с нескольких камер, уточнение экстринсиков по человеку и калибровка по 1–4 общим ArUco.",
          ],
        },
      },
      {
        kind: "fixed",
        items: {
          en: [
            "Crossed-leg foot/knee flips, chest shoulder yaw, sole-aligned foot tracker, and foot length calculation in anthro.py.",
            "Spine/thigh/shin basis flips above 45° tilt and limb stretch/teleport guards.",
            "CUDA Graph IOBinding device-id rebinding for multi-GPU setups and InstantHMR TensorRT wiring.",
          ],
          ru: [
            "Перевороты стоп/коленей при скрещённых ногах, рысканье груди по плечам, выравнивание трекера стопы по подошве и расчёт длины стопы в anthro.py.",
            "Перевороты базиса позвоночника/бедра/голени при наклоне >45° и защита от телепортов конечностей.",
            "Привязка device-id в CUDA Graph IOBinding для multi-GPU и проброс TensorRT для InstantHMR.",
          ],
        },
      },
    ],
  },
  {
    version: "V0.2.0",
    title: {
      en: "Multi-Camera Pipeline & InstantHMR Performance",
      ru: "Мульти-камерный пайплайн и оптимизация InstantHMR",
    },
    sections: [
      {
        kind: "added",
        items: {
          en: [
            "Generalized capture, triangulation, PoseWorker, streaming, and UI for N cameras.",
            "InstantHMR variants (nano/tiny/small/medium), fit=0 fast path, YUY2/MJPG switcher, and event-driven frame wakeup.",
            "Elbow virtual trackers (r_elbow, l_elbow) and anchor XYZ axes overlay.",
          ],
          ru: [
            "Обобщение захвата, триангуляции, PoseWorker, стриминга и UI на N камер.",
            "Варианты InstantHMR (nano/tiny/small/medium), быстрый путь fit=0, переключатель YUY2/MJPG и пробуждение по событию кадра.",
            "Виртуальные трекеры локтей (r_elbow, l_elbow) и оверлей осей якоря XYZ.",
          ],
        },
      },
      {
        kind: "perf",
        items: {
          en: [
            "cv2.cvtColor BGR→RGB, skipping unused MHR mesh vertices, and reducing PoseWorker idle sleep from 5 ms to 1 ms.",
          ],
          ru: [
            "cv2.cvtColor BGR→RGB, пропуск неиспользуемых вершин MHR и снижение idle-сна PoseWorker с 5 ms до 1 ms.",
          ],
        },
      },
    ],
  },
];
