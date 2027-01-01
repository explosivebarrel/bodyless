# BodyLess

> **GPU-accelerated markerless full-body tracking for VRChat and SteamVR — no trackers, no markers, no base stations.**

![Version](https://img.shields.io/badge/version-V0.4.0-82d3f4?style=flat-square)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![React](https://img.shields.io/badge/frontend-React%2018%20%2B%20TS-61DAFB?style=flat-square&logo=react&logoColor=black)
![SteamVR](https://img.shields.io/badge/SteamVR-OpenVR%20Native-1B2838?style=flat-square)

BodyLess turns one or more standard USB webcams (or phone cameras streamed over `scrcpy`) into real-time full-body trackers for VRChat and SteamVR. It combines modern 3D pose estimation (**InstantHMR** / **RTMW3D**), hybrid **2D-triangulation + 3D-pose fusion**, a native C++ OpenVR GenericTracker driver, privacy-preserving preview modes, and an in-VR overlay menu — all managed through a Material Design 3 web studio.

---

## Key Features

- **Multi-Camera Hybrid Tracking**
  - Supports 1 to N cameras (USB webcams via `MSMF`/`DSHOW` with `CAP_PROP_BUFFERSIZE=1`, or phone cameras via in-process `scrcpy` H.264).
  - **Hybrid 2D-Triangulation + 3D-Pose Fusion** with `sqrt` reprojection scaling, adaptive Huber blend weights, EMA + slew-rate smoothed root anchor, and bone-length outlier guards.
  - Switch between **2-Cam Triangulate** (accuracy) and **1-Cam Low-Latency** without losing calibration.
- **Dedicated GPU & Fast Inference**
  - Runs on **ONNX Runtime** (CUDA / TensorRT / DirectML / OpenVINO) with explicit GPU selection — ideal for keeping tracking on a secondary GPU while gaming on your primary GPU.
  - Pruned `mhr-body-joints.onnx` (468 vertices instead of 18,439, `12.68 MB → 1.30 MB`) running on CPU (`~0.88 ms`).
  - OneEuro filtering + motion prediction (`linear_ema`, `damped_taylor`, `kalman`) and high-rate interpolation emitter.
- **Multiple VR Outputs**
  - **Native C++ OpenVR Driver** (`driver_bodyless.dll`) — direct SteamVR GenericTrackers over compact 36-byte UDP packets.
  - **VRChat OSC** (zero-install, PC + standalone Quest, optional elbow trackers `#7`/`#8`).
  - **SlimeVR Feeder** and **VMT (Virtual Motion Tracker)**.
- **Calibration Studio**
  - 3-step workflow with live SVG marker detection overlays (`GET /api/calib/detect_live`).
  - Coverage-guided 3×3 **ChArUco** lens & distortion calibration with locked board geometry and preview/apply separation.
  - Multi-frame median **ArUco** extrinsics calibration (1–4 shared markers) and optional human-pose refinement.
- **Privacy & Virtual Camera**
  - Preview anonymization modes: `Hide Video`, `Skeleton Only`, `Contours`, `Posterize`, `Body Mosaic (Failsafe)` (with head-only blur option), and guarded `OFF`.
  - Stream the processed/anonymized preview directly to **OBS Virtual Camera** (`pyvirtualcam`) for Discord/OBS.
- **In-VR Overlay Menu**
  - Native D3D11 + `pyopenvr` SteamVR overlay (zero flicker) with quick toggles (`Freeze Pose`, `Align to HMD`, `Scale`/`Yaw`, `FPS`, OneEuro presets), placement presets (`dashboard`, `left/right hand`, `hmd`, `world`, `Custom 1`), and gaze-angle fade.
- **Modern Studio Shell UI**
  - 3-zone Material Design 3 dark UI with resizable sidebars, hash routing (`#/live`, `#/cameras`, `#/calibration`, `#/engine`, `#/rig`, `#/vr`, `#/debug`, `#/about`), built-in **Changelog**, **EN / RU** localization, and **Material Symbols**.
- **Observability & Replay**
  - Central rotating logs (`logs/app.log`, `logs/error.log`) with HTTP mutation audit middleware and 30s health snapshots.
  - Multi-camera record & replay, live latency profiler (`P1`/`P50`/`P90`/`P99`), and `Depth & Motion` fusion telemetry.

---

## Architecture Overview

```text
Webcams / Phone (scrcpy)
        │
        ▼
  Capture Manager (MSMF / DSHOW / PyAV)
        │
        ▼
  Pose Worker (InstantHMR / RTMW3D · ONNX / TensorRT)
        │
        ▼
  Hybrid Multi-Cam Fusion (3D Fusion + 2D Triangulation)
        │
        ▼
  Kinematic Solver & Rig (Anthrometry + Ground + Virtual Mounts)
        │
        ▼
  OneEuro Filter + Motion Prediction + High-Rate Emitter
        │
   ┌────┴──────────┬────────────┬──────────┐
   ▼               ▼            ▼          ▼
OpenVR Native    VRChat OSC   SlimeVR     VMT
(driver_bodyless)
```

| Directory | Description |
|---|---|
| `src/mlbodytracking/capture/` | Multi-camera USB (`MSMF`/`DSHOW`) & `scrcpy` capture |
| `src/mlbodytracking/pose/` | `InstantHMR`, `RTMW3D`, detector & pruned `mhr_prune.py` |
| `src/mlbodytracking/solve/` | Rig, anthropometry, hybrid fusion, lens & ArUco calibration |
| `src/mlbodytracking/output/` | OpenVR Native UDP, VRChat OSC, SlimeVR, VMT, Virtual Cam |
| `src/mlbodytracking/server/` | FastAPI server, WebSocket status, MJPEG streams, HTTP audit |
| `src/mlbodytracking/vr/` | In-VR D3D11 + `pyopenvr` overlay menu |
| `drivers/bodyless_openvr/` | Native C++ OpenVR GenericTracker driver (`driver_bodyless.dll`) |
| `web/` | React 18 + TypeScript + Vite Studio Shell UI (M3, EN/RU) |
| `tests/` | Automated test suite (protocol, math, fusion, calib, API) |
| `docs/` | Technical notes & architecture documentation |

---

## Quick Start

### Prerequisites
- Windows 10/11 (primary target for OpenVR Native & MSMF/DSHOW)
- Python 3.10+
- NVIDIA GPU with CUDA (recommended for real-time tracking)
- Node.js 18+ (only needed to rebuild the frontend)

### 1. Install & Run

```powershell
# Clone the repository
git clone <repo-url>
cd MLBodyTracking

# Create virtual environment and install dependencies
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev,vr,vcam]"

# Install GPU pose stack (install rtmlib with --no-deps to avoid CPU onnxruntime shadowing GPU)
pip install onnxruntime-gpu
pip install rtmlib --no-deps
pip install tqdm

# Launch BodyLess
python -m mlbodytracking
```

Open the Studio UI at **`http://127.0.0.1:8100/`**.

### 2. Build Frontend (optional, after changes in `web/`)

```powershell
cd web
npm install
npm run build
```

### 3. VRChat Setup

1. Enable **OSC** in VRChat (`Action Menu → Options → OSC → Enabled`), or install the native SteamVR driver from the UI (`Install SteamVR Driver` → restart SteamVR).
2. In VRChat: **Settings → Tracking & IK → Tracker Model → Tracker: System** → **Calibrate**.
3. Use **Align to HMD** or **Freeze Pose** from the left sidebar or in-VR menu.

---

## Development & Tests

### Branch Convention
- **`main`** — release branch (stable tagged versions using **`VH.M.L`**).
- **`develop`** — active development branch.

### Versioning Scheme (`VH.M.L`)
- **H** — major architectural milestones, breaking changes, or flagship features.
- **M** — moderate features, performance upgrades, and non-trivial bug fixes.
- **L** — hotfixes, small tweaks, UI polish, and documentation updates.

### Running Tests

```powershell
pytest tests/ -q
```

Latest verified test suite: **`276 passed, 1 skipped`**.

---

## Documentation

Start with [`docs/00-START-HERE.md`](docs/00-START-HERE.md) for architecture notes, model benchmarks, and protocol details.

| Doc | Topic |
|---|---|
| [01-goals](docs/01-goals.md) | Goals, requirements, and scope |
| [02-landscape](docs/02-landscape.md) | Existing solutions survey & dependency licenses |
| [03-pose-models](docs/03-pose-models.md) | Pose model comparison & selection |
| [04-inference-runtime](docs/04-inference-runtime.md) | ONNX Runtime execution providers & benchmarks |
| [05-vrchat-osc](docs/05-vrchat-osc.md) | VRChat OSC tracker protocol details |
| [06-architecture](docs/06-architecture.md) | Module layout, API, and solver pipeline |
| [07-drift-and-fusion](docs/07-drift-and-fusion.md) | Drift handling & multi-view fusion |

---

## License

Licensed under **PolyForm Noncommercial License 1.0.0** — free to use, modify, and share for noncommercial purposes; commercial use or resale is not permitted without permission. See [`LICENSE`](LICENSE) for details.
*(Dependency licenses: ONNX Runtime, rtmlib, RTMW3D, and SlimeVR components are MIT/Apache-2.0 compatible — see [docs/02-landscape.md](docs/02-landscape.md).)*
