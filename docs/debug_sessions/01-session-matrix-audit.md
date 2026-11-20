# Дебаг-сессия 01: Аудит кодовой базы и E2E матрица «Детекторы × Сольверы»

**Дата:** 20.11.2026  
**Контекст:** Проведено полное сквозное тестирование всех комбинаций детекторов (`rtmw3d`, `multihmr`, `instanthmr`) и стратегий решения (`keypoint_dz`, `kinematic`, `mesh`) на кадрах с человеком и пустых кадрах. Зафиксированы и устранены баги взаимодействия и UI.

---

## Сводная матрица совместимости

| Детектор | Сольвер | Статус | Причина / Поведение |
| :--- | :--- | :---: | :--- |
| `rtmw3d` | `keypoint_dz` | **OK** | Штатная пара. На черном кадре теперь безопасно возвращает 0 трекеров благодаря фильтрации по `body_score < 0.25`. |
| `rtmw3d` | `kinematic` | **OK** | Модернизирован: динамически берет `fov_deg` из конфига, строит `Skeleton3D` и поддерживает `RigConfig`. |
| `rtmw3d` | `mesh` | **SAFE_EMPTY** | Безопасно возвращает 0 трекеров (не падает), так как `obs.world_pts is None`. |
| `multihmr` | `keypoint_dz` | **SAFE_EMPTY** | Безопасно возвращает 0 трекеров (не падает), защищено проверкой `obs.keypoints is None`. |
| `multihmr` | `kinematic` | **SAFE_EMPTY** | Безопасно возвращает 0 трекеров (не падает), защищено проверкой `obs.keypoints is None`. |
| `multihmr` | `mesh` | **OK** | Штатная пара, но инференс ~280 ms (~3.5 FPS), слишком медленно для реального времени. |
| `instanthmr` | `keypoint_dz` | **SAFE_EMPTY** | Безопасно возвращает 0 трекеров (не падает), защищено проверкой `obs.keypoints is None`. |
| `instanthmr` | `kinematic` | **SAFE_EMPTY** | Безопасно возвращает 0 трекеров (не падает), защищено проверкой `obs.keypoints is None`. |
| `instanthmr` | `mesh` | **OK** | Штатная пара, ~51 ms (~20 FPS), стабильно строит скелет и трекеры. |

---

## Реестр багов и статус исправления

### [x] BUG-01: Критически неверный маппинг слотов в VRChat OSC (`OSCTrackerSender`)
* **Приоритет:** Критический (P0)
* **Файл:** `src/mlbodytracking/output/osc.py`
* **Симптомы:** В VRChat при прямом выводе OSC невозможно выровнять таз и грудь; аватар выворачивается, левая нога привязана к колену, руки тянутся к ногам, расстояние между грудью и тазом огромное.
* **Причина:** VRChat ожидает строго фиксированные ID трекеров:
  * 1: Hip, 2: Chest, 3: Right Foot, 4: Left Foot, 5: Right Knee, 6: Left Knee, 7: Right Elbow, 8: Left Elbow.
  * В VRChat **нет** слотов для лодыжек.
  * `OSCTrackerSender.send()` перебирал трекеры по `enumerate(trackers, start=1)` из общего списка, где лодыжки шли вперемешку (`["hip", "chest", "r_foot", "r_ankle", "r_knee", "l_foot", "l_ankle", "l_knee"]`).
  * В результате VRChat получал: слот 4 = `r_ankle` (считал левой ногой), слот 6 = `l_foot` (считал левым коленом), слоты 7 и 8 = `l_ankle` и `l_knee` (считал локтями рук).
* **Исправление:** В `OSCTrackerSender` реализован точный словарь `VRCHAT_TRACKER_SLOTS` по именам (`hip: 1, chest: 2, r_foot: 3, l_foot: 4, r_knee: 5, l_knee: 6`). Лодыжки отфильтровываются от отправки в VRChat. Учитывается `swap_feet`. `send_head` по умолчанию отключен (`False`).
* **Тест:** `tests/test_osc_sender.py` (Passed).

---

### [x] BUG-02: Падение пайплайна при несовместимом входе в `SkeletonSolver`
* **Приоритет:** Высокий (P1)
* **Файл:** `src/mlbodytracking/solve/skeleton.py`
* **Симптомы:** При детекторе `instanthmr` или `multihmr` и стратегии `keypoint_dz` сервер падал с `TypeError: 'NoneType' object is not subscriptable`.
* **Причина:** `SkeletonSolver.solve_obs()` обращался к `obs.keypoints[0]` без проверки на `None`.
* **Исправление:** В `SkeletonSolver.solve_obs` добавлена проверка `if obs is None or obs.keypoints is None or obs.k2d is None: return []`.

---

### [x] BUG-03: Конфликт DLL CuDNN на Windows при переключении на MultiHMR
* **Приоритет:** Средний (P2)
* **Файл:** `src/mlbodytracking/main.py`
* **Симптомы:** При переключении на `multihmr` процесс падал с `OSError: [WinError 127] The specified procedure could not be found ... cudnn_cnn64_9.dll`.
* **Причина:** Загрузка ONNX Runtime CUDA provider до PyTorch приводила к конфликту версий динамических библиотек.
* **Исправление:** Добавлен прелоад PyTorch (`try: import torch except Exception: pass`) в самом начале `main.py`.

---

### [x] BUG-04: Рассинхронизация `undo_yaw` для SlimeVR при активном 3D-риге
* **Приоритет:** Средний (P2)
* **Файлы:** `src/mlbodytracking/solve/pipeline.py`, `src/mlbodytracking/solve/skeleton.py`, `src/mlbodytracking/solve/mesh_solver.py`, `src/mlbodytracking/solve/kinematic.py`
* **Симптомы:** В SlimeVR при калибровке yaw скелет поворачивался неправильно при включенном RigConfig.
* **Причина:** В режиме `RigConfig` `SkeletonSolver` вращал кватернионы трекеров (`R.from_euler("y", yaw) * q`), но `undo_yaw()` не снимал поворот с кватернионов при `yaw_rotates_position=False`.
* **Исправление:** В `undo_yaw()` добавлен параметр `rotates_quats`. Все сольверы (`SkeletonSolver`, `MeshSolver`, `KinematicSolver`) теперь предоставляют свойство `yaw_rotates_quats`, что гарантирует полное снятие калибровочного yaw для SlimeVR.
* **Тест:** `tests/test_slimevr.py` (15 tests passed).

---

### [x] BUG-05: Галлюцинации RTMW3D на черном/пустом кадре
* **Приоритет:** Средний (P2)
* **Файл:** `src/mlbodytracking/solve/skeleton.py`
* **Симптомы:** На черном кадре или в темноте система генерировала фантомного человека на дистанции ~2.36 м.
* **Причина:** Отсутствие порога по уверенности детекции на входе в сольвер.
* **Исправление:** В `SkeletonSolver.solve_obs` добавлена проверка: `if getattr(obs, "body_score", None) is not None and obs.body_score < 0.25: return []`.

---

### [x] BUG-06: Устаревание и захардкоженные параметры в `KinematicSolver`
* **Приоритет:** Низкий / Техдолг (P3)
* **Файл:** `src/mlbodytracking/solve/kinematic.py`, `src/mlbodytracking/solve/strategies.py`
* **Симптомы:** `KinematicSolver` не строил 3D-скелет (`last_skeleton`), не поддерживал `RigConfig`, имел захардкоженный `fov = 113.0`.
* **Исправление:**
  * Заменен хардкод `113.0` на `self.fov_deg`, динамически обновляемый из `SolveConfig`.
  * Добавлено построение `Skeleton3D` через `build_skeleton_from_world(metric)`.
  * Добавлен метод `apply_rig_config` и поддержка `RigConfig` маунтов трекеров.
  * Добавлены свойства `yaw_rotates_position = True` и `yaw_rotates_quats = True`.

---

### [x] BUG-07: Отображение `input undefined×384` в ModelPanel
* **Приоритет:** Низкий / UI (P3)
* **Файл:** `web/src/components/ModelPanel.tsx`
* **Симптомы:** В карточке модели под селектором отображалось `loaded: rtmw3d-x_384x288.fp16.onnx · input undefined×384`.
* **Причина:** Обращение к `model.input_size[2]` вместо `model.input_size[0]` (массив имеет длину 2: `[288, 384]`).
* **Исправление:** Заменено на `${model.input_size[0]}×${model.input_size[1]}`. Теперь отображается корректно: `input 288×384`.

---

### [x] BUG-08: Отображение `(null%)` в статистике motion gate при 0 кадров
* **Приоритет:** Низкий / UI (P3)
* **Файл:** `web/src/components/ModelPanel.tsx`
* **Симптомы:** При старте сервера или отсутствии кадров с камеры выводилось `motion gate on · skipped 0/0 (null%) · changed px 0`.
* **Причина:** `skipRate` вычислялся как `null` при `gate.frames === 0`, что в строковом шаблоне `${skipRate}%` приводило к `(null%)`.
* **Исправление:** При `frames === 0` возвращается `0`, отображается `skipped 0/0 (0%)`.
