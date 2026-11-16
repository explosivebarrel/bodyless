# 04 — Inference Runtime & Acceleration

How frames hit the GPU. Decision D3: **ONNX Runtime, CUDA EP first**.

## Hard fact: MediaPipe cannot be the runtime

MediaPipe's desktop Python package is CPU-only (XNNPACK): the Tasks GPU delegate is
unsupported on Windows Python ([#4575](https://github.com/google-ai-edge/mediapipe/issues/4575)),
and users measure no GPU/CPU delta ([#6216](https://github.com/google-ai-edge/mediapipe/issues/6216)).
The legacy Solutions API our prototype uses is officially ended ([#6041](https://github.com/google-ai-edge/mediapipe/issues/6041)).
→ Any GPU ambition means ONNX (or OpenVINO). This single fact drove D2/D3.

## Execution provider matrix (onnxruntime-gpu)

| EP | Target | When | Notes |
|---|---|---|---|
| **CUDA** | NVIDIA (our RTX) | **Default** | Broadest op support, predictable |
| **TensorRT** | NVIDIA | Opt-in "turbo" mode | Lowest latency per ORT docs; engines built per-GPU/version → cache dir, slower first start, brittle across driver updates |
| **DirectML** | AMD/Intel GPU | Fallback path | Any DX12 GPU; known numerical divergences vs CUDA/CPU for some graphs → validate pose output when used |
| **CPU** | Any | Last resort | AVX2; fine for debug, not for 60 FPS RTMW3D+detector |

OpenVINO stays a documented alternative (rtmlib supports it natively) for Intel
CPU/iGPU boxes, but not our dev target.

## Runtime architecture

- Single `onnxruntime.InferenceSession` per model, created at startup with the
  best available EP from the ordered list above; EP printed to logs and web UI.
- IO binding with pre-allocated CUDA buffers for the pose graph (detector output
  → pose input can stay on GPU if graphs allow; otherwise single host roundtrip
  per frame is acceptable at our sizes).
- FP16 first (RTX), INT8 later only if needed — RTMW3D small tiers already fit budget.
- Thread pinning: capture thread (DirectShow) / inference thread / UDP sender
  thread — no Tkinter-style shared-state races (ju1ce's webui called Tkinter from
  a Flask thread; documented as a trap in research/ju1ce-internals).

## Benchmark plan (`bench/`)

Harness: recorded clip (fixed, committed metadata) or live camera; measure per
stage with `time.perf_counter()` + frame timestamps:

| Stage | Metric | Budget (goal / hard) |
|---|---|---|
| Capture (DSHOW grab → GPU-ready) | ms | 5 / 10 |
| Preprocess (letterbox, normalize, HWC→NCHW) | ms | 1 / 3 |
| Person detect | ms | 3 / 8 |
| RTMW3D pose (per person) | ms | 8 / 20 |
| Decode (SimCC bins → keypoints) | ms | 1 / 3 |
| Map+filter+OSC build+send | ms | 2 / 5 |
| **Total (sum, excl. camera exposure)** | ms | **20 / 49** (goal ≤50 total incl. exposure) |

Report FPS distribution (p50/p95), not averages. Compare model tiers
(nano/small/base) and EPs (CUDA vs TensorRT) once running.

## Camera-side latency notes

- The phone chain (scrcpy→OBS) adds real latency; for serious use a direct USB
  webcam or the Android IP-camera URL path is faster. Our own timestamps ride
  with each frame through the pipeline (OSC has none — [05](05-vrchat-osc.md)).
- Camera exposure time dominates at low light — document "bright room" guidance
  in the eventual README (prototype learned this the hard way).
