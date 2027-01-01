# Changelog

Versioning scheme: **`VH.M.L`**
- **H** — major architectural milestones, breaking changes, or flagship features.
- **M** — moderate features, performance upgrades, and non-trivial bug fixes.
- **L** — hotfixes, small tweaks, UI polish, and documentation updates.

---

## V0.4.0 — Studio Shell, Hybrid Multi-Cam Fusion & Release Polish

### Added
- **3-zone Studio Shell UI** with hash routing (`#/live`, `#/cameras`, `#/calibration`, `#/engine`, `#/rig`, `#/vr`, `#/debug`), collapsible left navigation rail, persistent quick controls, and collapsible right live dock (`bccc5ca`).
- **Calibration Studio** (`CalibrationStudio`) with 3-step workflow:
  - Live ArUco/ChArUco detection overlays (`GET /api/calib/detect_live`) and per-camera visibility chips (`2048b4e`, `adec21e`).
  - Multi-frame median ArUco extrinsics calibration (`POST /api/calib/multicam_aruco_multi`, `2048b4e`).
  - Coverage-guided ChArUco lens calibration with 3×3 grid, sharpness/diversity gates, locked board geometry, and preview/apply separation (`287155f`, `136b000`).
- **Hybrid 2D-Triangulation + 3D-Pose Fusion** (`fuse_multiview_poses`) with `sqrt` reprojection scaling, Huber-like adaptive blend weights, EMA + slew-rate smoothed root anchor, root-aligned secondary views, and bone-length outlier guards (`d704b21`, `17de4de`, `8dac095`, `d8bfa74`).
- **Central structured logging** (`logs/app.log` + `logs/error.log`, rotation, excepthooks, HTTP mutation audit middleware, and 30s health snapshot log) (`81d55df`, `e5d65ad`, `b6c6a1f`).
- **Live fusion metrics** integrated into top bar, left sidebar, `Calibration Studio`, `STAGE TIMINGS` (`fusion_ms`), and `Depth & Motion` tab (`546cd3e`, `5c0bc99`, `b9e6354`).
- **Camera backend toggle** (`MSMF` vs `DSHOW`) per camera slot, `CAP_PROP_BUFFERSIZE=1` for MSMF, `1280×960` / `1440×1080` modes, and target preview resolution presets (`native`, `1080p`, `720p`, `480p`, `360p`, `144p`, `72p`) (`d704b21`).
- **i18n (`EN` / `RU`)** and **Material Symbols** icon system across the Studio Shell UI.

### Performance
- **Pruned `mhr-body-joints.onnx`** (468 vertices instead of 18,439, bit-exact `joints_3d`, 12.68 MB → 1.30 MB) running on CPU (2 threads): **9.17 ms → 0.88 ms** (`~10×` faster body stage, freeing `cuda:1` GTX 1660) (`6e87d3a`).
- Passed configured `ihmr_model` and `detector_engine` on startup in `main.py` (fixes silent fallback to `medium` + `CUDAExecutionProvider`) (`6e87d3a`).
- Cut redundant `time.sleep()` pauses in MJPEG stream routes (`d704b21`).

### Fixed
- **OpenVR driver gimbal lock** when looking straight down/up in HMD (`driver_bodyless.dll` no longer triggers false Guardian-jump re-alignment on `atan2(m[0][2], m[2][2])`) (`d704b21`).
- **ChArUco calibration bugs**: removed `cv2.flip(gray, 1)` coordinate corruption, added `CALIB_USE_INTRINSIC_GUESS` + outlier pruning, fixed inner-corner area bucket thresholds, and switched live preview to real `CharucoDetector` corners (`287155f`, `136b000`, `adec21e`).
- **Distortion guards**: added `is_sane_distortion()` and `CALIB_FIX_K3` / `CALIB_ZERO_TANGENT_DIST` / `CALIB_FIX_PRINCIPAL_POINT`; fixed missing `dist0` undistortion for secondary ArUco floor markers (`d704b21`).

---

## V0.3.0 — VR Menu Plugin, Virtual Camera, Privacy & Rig Fixes

### Added
- **In-VR SteamVR Overlay Menu** (`pyopenvr` + Pillow + pure-ctypes D3D11 `SetOverlayTexture` to eliminate flicker), presets (`dashboard`, `left_hand`, `right_hand`, `hmd`, `world`, `Custom 1`), gaze-angle fade, and `VrMenuPanel` UI tab (`cae881a`).
- **Virtual Camera output** (`pyvirtualcam` / OBS Virtual Camera) with privacy effects applied (`cae881a`).
- **Privacy modes & modal** (`hide`, `blur`, `body_mosaic` with head-only toggle, `posterize`, `contours`) + red danger guard for `OFF` (`0e8cbb7`, `cae881a`).
- **Freeze Pose** (`❄ Freeze Pose` / `POST /api/pose/freeze`) (`0e8cbb7`).
- **1-Cam Low-Latency / 2-Cam Triangulate** toggle and `loss_only` detector cadence (`cae881a`).
- **Native C++ OpenVR GenericTracker driver** (`driver_bodyless.dll`) + UDP sender (`913fd54`) and VMT OSC output (`2fdd1ec`).
- **Multi-camera Record & Replay** (`8d045dc`), human-pose extrinsics refinement (`4135261`), and `1–4` shared ArUco marker calibration (`4ecbfee`).
- **Material Design 3** visual tokens and tabbed navigation (`601038e`, `9730f56`, `e061c5f`).

### Fixed
- Foot/knee crossed-leg flips, `upper_spine` shoulder yaw for `chest`, sole-aligned foot tracker (`heel -> toe`), and `anthro.py` foot length calculation (`0e8cbb7`).
- Spine/thigh/shin basis flips above 45° tilt (`54b5ede`) and limb stretch/teleport guards (`c115ea8`).
- CUDA Graph IOBinding device-id rebinding for multi-GPU setups (`dfa7d64`).
- `InstantHMR` TensorRT wiring and real execution-provider warnings (`3c23caa`).

---

## V0.2.0 — Multi-Camera Pipeline & InstantHMR Performance

### Added
- Generalized capture, triangulation, `PoseWorker`, streaming, and UI for **N cameras** (`45d1cd2`, `44fe8fc`).
- `InstantHMR` variants (`nano`/`tiny`/`small`/`medium`), `fit=0` fast path, `YUY2`/`MJPG` switcher, and event-driven frame wakeup (`3be42ef`, `6c927b0`).
- Elbow virtual trackers (`r_elbow`, `l_elbow`) and occlusion/limb stability thresholds (`399f858`, `dd91100`).
- Anchor XYZ axes overlay on camera feeds and isometric view (`0da51cf`, `3f4683c`).

### Performance
- `cv2.cvtColor` BGR→RGB and skipping unused MHR mesh vertices (`f0dba13`).
- Reduced `PoseWorker` idle sleep from `5 ms` to `1 ms` (`92d7e34`).
