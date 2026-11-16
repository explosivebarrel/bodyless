# MLBodyTracking

*Working title — final project name TBD.*

GPU-accelerated markerless full-body tracking for VRChat from a single webcam.
Personal project. Research phase complete, design/implementation phase next.

## What this is

A from-scratch replacement for [ju1ce/Mediapipe-VR-Fullbody-Tracking](https://github.com/ju1ce/Mediapipe-VR-Fullbody-Tracking)
(which is dormant since May 2023). The prototype proved the concept on our hardware —
687/746 frames with detected pose in a 25 s headless run — but it is CPU-only, built
on the dead legacy MediaPipe API, limited to 3 trackers, and has a rough Tkinter UI.

This project targets:

- **Model**: RTMW3D (133 whole-body 3D keypoints, one pass, Apache-2.0) instead of BlazePose
- **Runtime**: ONNX Runtime with CUDA EP on an NVIDIA RTX GPU (TensorRT EP as an
  opt-in low-latency mode; DirectML/OpenVINO as fallbacks)
- **Output**: 6 trackers (hips, chest, 2 feet, 2 knees) over **VRChat OSC** in v1 —
  zero-install, works on PC and standalone Quest; OpenVR virtual-tracker driver is a phase-2 goal
- **Quality**: explicit absolute-position anchoring, One Euro filtering, foot-contact
  (ZUPT-style) gating borrowed from SlimeVR's DriftCorrection ideas

## Documentation

Everything lives in [`docs/`](docs/). **Start with [docs/00-START-HERE.md](docs/00-START-HERE.md)** —
it has the project status, reading order, hardware context and the roadmap.

| Doc | Topic |
|---|---|
| [01-goals](docs/01-goals.md) | v1 goals, requirements, non-goals |
| [02-landscape](docs/02-landscape.md) | existing solutions survey + license map |
| [03-pose-models](docs/03-pose-models.md) | pose model comparison, RTMW3D choice |
| [04-inference-runtime](docs/04-inference-runtime.md) | ONNX Runtime EPs, benchmark plan |
| [05-vrchat-osc](docs/05-vrchat-osc.md) | exact OSC tracker protocol facts |
| [06-architecture](docs/06-architecture.md) | target architecture of our tracker |
| [07-drift-and-fusion](docs/07-drift-and-fusion.md) | absolute position, ZUPT gating, future sensors |
| [research/](docs/research/) | raw research reports (2026-11-16) |

## Context / related setups

The reference working setup this project replaces lives one level up:
`X:\Games\VRCHAT_TOOLS\BodyTracking\` — ju1ce v0.7-beta sources, scrcpy, OBS,
`SETUP-FBT.md` (full operational runbook of the prototype chain).

## License

TBD along with the final name. The intended core stack (ONNX Runtime, rtmlib,
RTMW3D, SlimeVR components) is MIT/Apache-compatible; see
[02-landscape](docs/02-landscape.md) for the license map and the COCO-WholeBody
weights caveat.
