# MLBodyTracking

*Working title — final project name TBD.*

GPU-accelerated markerless full-body tracking for VRChat from a single webcam.
Personal project. **Implemented and running**: camera → RTMW3D on CUDA →
6-trackers solve → One Euro filter → VRChat OSC, with a React dashboard for
calibration/anthropometry/debugging.

## What this is

A from-scratch replacement for [ju1ce/Mediapipe-VR-Fullbody-Tracking](https://github.com/ju1ce/Mediapipe-VR-Fullbody-Tracking)
(which is dormant since May 2023, CPU-only, legacy-API, 3 trackers, Tkinter).
The concept was proven on this hardware first (687/746 frames with pose via
the prototype pipeline), then rebuilt on a modern stack:

- **Model**: RTMW3D — 133 whole-body 3D keypoints, one pass, Apache-2.0
- **Runtime**: ONNX Runtime CUDA EP on an NVIDIA RTX GPU (~20 ms/frame;
  TensorRT opt-in; DirectML/OpenVINO fallbacks in the same code path)
- **Output**: 6 trackers (hips, chest, 2 feet, 2 knees) over **VRChat OSC** —
  zero-install, works on PC and standalone Quest. A SteamVR-driver path
  (aprilTag-trackers pipe → deprecated; SlimeVR driver feeder — planned) is
  the phase-2 goal; the installed SteamVR-side SlimeVR driver is loaded but
  nothing feeds it yet
- **Offline testing**: recorded motion clips in `assets/test/actions_footage`
  replay through the real pipeline with `python scripts/run_footage.py`
  (stats per clip, optional `--send-osc`) — no camera or phone needed
- **Depth anchoring**: torso-length measurement + median/plausibility/slew
  stabilizers (pose changes don't throw the skeleton)
- **Anthropometry**: T-pose measurement with height normalization, manual
  segment entry; measured torso length feeds the depth prior
- **Web UI**: React 18 + TypeScript + Vite dashboard (preview, isometric
  skeleton, telemetry charts, calibration, anthro, debug tools)

## Quick start

```powershell
# camera chain first: scrcpy window -> OBS (virtual camera, active scene)
cd X:\Games\VRCHAT_TOOLS\BodyTracking\MLBodyTracking
python -m mlbodytracking
# UI at http://127.0.0.1:8100/
```

VRChat (Steam, PC): OSC enabled → Settings → Tracking & IK → Tracker Model:
**Tracker: System** → Auto-center OSC Trackers → Options → Calibrate.

Frontend rebuild (after web/ changes):
```powershell
cd web
$env:PATH = "C:\Users\BlackX\AppData\Roaming\fnm\aliases\default;$env:PATH"
npm install   # once
npm run build # -> web/dist, served by the python server
```

## Documentation

Everything lives in [`docs/`](docs/). **Start with [docs/00-START-HERE.md](docs/00-START-HERE.md)** —
project status, reading order, hardware context, decision log, roadmap.

| Doc | Topic |
|---|---|
| [01-goals](docs/01-goals.md) | v1 goals, requirements, non-goals, measured state |
| [02-landscape](docs/02-landscape.md) | existing solutions survey + license map |
| [03-pose-models](docs/03-pose-models.md) | pose model comparison, RTMW3D choice |
| [04-inference-runtime](docs/04-inference-runtime.md) | ONNX Runtime EPs, measured benchmarks |
| [05-vrchat-osc](docs/05-vrchat-osc.md) | exact OSC tracker protocol facts |
| [06-architecture](docs/06-architecture.md) | architecture as implemented (modules, API, solve details) |
| [07-drift-and-fusion](docs/07-drift-and-fusion.md) | absolute position, ZUPT gating, future sensors |
| [research/](docs/research/) | raw research reports (ju1ce internals, 2025-26 SOTA) |

## Tests

`python -m pytest tests/` — 58 passing (protocol math, skeleton/depth/
calibration/anthro round-trips on synthetic skeletons, filter behavior,
debug + server API infra incl. REST/WS status parity, camera smoke test that
skips when the camera is offline).

## Context / related setups

The reference working setup this project replaces lives one level up:
`X:\Games\VRCHAT_TOOLS\BodyTracking\` — ju1ce v0.7-beta sources, scrcpy, OBS,
`SETUP-FBT.md` (full operational runbook of the prototype chain).

## License

TBD along with the final name. The core stack (ONNX Runtime, rtmlib,
RTMW3D, SlimeVR components) is MIT/Apache-compatible; see
[02-landscape](docs/02-landscape.md) for the license map and the COCO-WholeBody
weights caveat.
