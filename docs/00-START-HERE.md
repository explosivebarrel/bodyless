# 00 — START HERE

Bootstrap document for any new work session on this project. If you are an AI
assistant (or the author after a long break): read this file first, then follow
the reading order below. Everything needed to continue is in this repo.

## Project status

**Phase: research complete; implementation scaffolded and running.**

- ✅ Concept proven on real hardware via the ju1ce prototype (see History below)
- ✅ Landscape / models / runtimes / protocols researched (2026-11-16, see `research/`)
- ✅ Key stack decisions made and recorded (see Decision log below)
- ✅ v0 scaffold: camera capture (DSHOW-first) + web preview server — `python -m mlbodytracking`
- ✅ Pipeline: RTMW3D CUDA (19–32 ms/frame) → 6-tracker solve → One Euro
  filter → OSC output. Verified end-to-end with a mock OSC receiver
- ✅ Depth stabilization: median-9 + shoulder-width plausibility gate +
  slew limit 1.2 m/s (turning/raising arms no longer throws trackers)
- ✅ Anti-lean: torso vector median-5 + pitch clamp ~24° (no Michael Jackson)
- ✅ Web UI: skeleton edges on isometric view, calibration buttons
  (scale/yaw/reset), height input, mirror checkbox, OSC test pattern,
  telemetry charts + JSONL recording
- ✅ Anthropometry: T-pose measurement (45 frames, body_score >= 0.4 gate,
  Drillis-Contini height normalization) + manual segment entry + height-based
  priors; measured torso_len drives the body_size depth prior
- ⬜ Persist calibration (scale/yaw/anthro) into config.json across restarts
- ⬜ One Euro parameter sliders in web UI
- ⬜ In-game VRChat validation: left/right identity mapping re-tested after
  flip_x revert; Tracker: System -> Auto-center -> Calibrate
- ⬜ Phase 2: OpenVR virtual-tracker driver, elbows, IMU/ToF fusion
- ⬜ Benchmarks vs prototype
- ⬜ Phase 2: OpenVR virtual-tracker driver, elbows, IMU/ToF fusion

## Reading order

1. [01-goals.md](01-goals.md) — what v1 must achieve
2. [06-architecture.md](06-architecture.md) — how we intend to build it
3. [05-vrchat-osc.md](05-vrchat-osc.md) — the output protocol, exact facts
4. [03-pose-models.md](03-pose-models.md) + [04-inference-runtime.md](04-inference-runtime.md) — the ML core
5. [02-landscape.md](02-landscape.md) — what exists, what we may borrow (license map)
6. [07-drift-and-fusion.md](07-drift-and-fusion.md) — the hard problems and future options
7. `research/*.md` — raw reports with primary-source links when details are needed

## Mission

Markerless full-body tracking (FBT) for VRChat from a single camera, replacing the
dormant ju1ce prototype: more trackers (6 vs 3), modern GPU-accelerated 3D pose
model (RTMW3D vs legacy BlazePose), better latency, maintainable codebase, web UI
instead of Tkinter. Output over VRChat OSC (PC + standalone Quest), OpenVR driver later.

## Author / hardware context

The project is personal; the target machine and play setup matter for testing:

- **HMD**: Meta Quest 3S, used in PCVR via Link / Virtual Desktop (SteamVR). User
  mostly plays standing in one spot, facing the camera.
- **GPU**: NVIDIA RTX (CUDA EP is the primary target; TensorRT EP optional).
- **Camera chain (proven working)**: Samsung Galaxy S24 (SM-S931B, Android 17) →
  scrcpy 5.0.1 over Wi-Fi ADB (`--video-source=camera --camera-id=0
  --camera-zoom=0.6` — id 0 is the logical multicam holding the ultrawide;
  `--orientation=90` for portrait) → OBS Studio (window capture, canvas matched to
  source aspect) → **OBS Virtual Camera**. Any USB webcam works too.
- **Camera capture gotcha (Windows)**: OBS Virtual Camera is a DirectShow filter.
  OpenCV must open it with `cv2.CAP_DSHOW`; the default MSMF backend returns zero
  frames from it (symptom: FPS counter ticks, frames are black). This cost us a
  full debugging session — see History.
- **Working camera index on this machine**: `4` (shifts after reboots; detect via
  enumeration script, reference: `X:\Games\VRCHAT_TOOLS\BodyTracking\find_camera.py`).
- **Python**: 3.10 global install. OpenCV 5.x, mediapipe 0.10.14 (legacy API pinned),
  scipy, python-osc, flask, matplotlib are installed globally. NOTE: user-site
  (`%APPDATA%\Python`) is on the path for normal runs but excluded under `python -I`.
- **Region quirks**: Iriun/DroidCam unavailable; that's why the scrcpy+OBS chain exists.

## History (how we got here)

1. User wanted budget FBT (torso + feet) for Quest 3S without drift-prone cheap IMU
   sets or expensive Lighthouse/Vive gear. Decision: try markerless camera tracking.
2. ju1ce v0.7-beta exe + apriltagtrackers SteamVR driver installed; driver install
   had a JSON-parsing bug in `openvrpaths.vrpath` (comma glued into the path) — fixed
   by feeding `vrpathreg.exe` path manually.
3. Black-frame debugging: exe showed black preview with ticking FPS. Root causes
   found: (a) MSMF backend vs OBS Virtual Camera (DSHOW required), (b) OBS renders
   only the *active scene* into the virtual camera. A replica test of ju1ce's exact
   capture sequence in plain Python worked perfectly → exe bundle itself is stale.
4. Headless harness of ju1ce's own pipeline (their `CameraStream` + MediaPipe Pose)
   on user's Python 3.10 with pinned `mediapipe==0.10.14`: **687/746 frames with
   detected pose over 25 s, stable brightness** — concept proven end-to-end.
5. Modern mediapipe (2026) removed the legacy `mp.solutions` API the project uses →
   staying on old deps or writing our own. User chose: **new project** with modern
   stack, better model, more trackers, GPU inference, OSC-first output.
6. Research session (2026-11-16): two deep surveys — ju1ce internals (pipe protocol,
   OSC implementation, calibration math, 13 gotchas) and the 2025-26 SOTA landscape
   (models, runtimes, projects, OSC protocol spec, fusion techniques, licenses).
   Both raw reports are in `research/`; distilled into docs 01-07.

Full operational runbook of the prototype chain: `X:\Games\VRCHAT_TOOLS\BodyTracking\SETUP-FBT.md`.

## Decision log

| # | Decision | Rationale | Date |
|---|---|---|---|
| D1 | New project, not a ju1ce fork | Legacy API dead, UI poor, 3 trackers, CPU-only; clean slate is cheaper than porting | 2026-11-16 |
| D2 | RTMW3D as the pose model | Practical SOTA one-pass 3D whole-body (133 kpts, ~56 mm MPJPE H3WB), ONNX weights available, Apache-2.0 | 2026-11-16 |
| D3 | ONNX Runtime, CUDA EP first | User has RTX; MediaPipe Python cannot use GPU on Windows at all; ORT gives TensorRT/DirectML fallbacks in one code path | 2026-11-16 |
| D4 | VRChat OSC output for v1 | Zero-install, works standalone on Quest, no driver fragility; OpenVR driver deferred to phase 2 (template: VirtualMotionTracker, MIT) | 2026-11-16 |
| D5 | 6 trackers in v1: hips, chest, feet ×2, knees ×2 | Big step over ju1ce's 3; still within VRChat's "fewer trackers track better" guidance; elbows (8) wait for accuracy | 2026-11-16 |
| D6 | Docs in English, code/comments in English | Standard repo style | 2026-11-16 |
| D7 | Research sources: open-source + publicly documented RE only | No leaked proprietary code analysis (legal) | 2026-11-16 |
| D8 | Web UI (browser) for config/calibration, Tkinter dropped | SlimeVR-style; remote-controllable from Quest browser like ju1ce's flask webui did | 2026-11-16 |
| D9 | Restart-friendly runtime: port takeover of our own stale instances + reconnecting frontend + `POST /api/config/reload` | Restarts must never require manual process cleanup; browser tab stays open across server restarts; foreign apps holding the port are never killed (server falls to a neighbor port and logs the new URL) | 2026-11-16 |

## Roadmap / next steps (for the next session)

1. ✅ Scaffold Python package: src-layout, editable install, `python -m mlbodytracking`
   serves camera preview at `http://127.0.0.1:8100/` (fastapi+uvicorn; deps pinned in pyproject).
2. ✅ Capture module: DirectShow-first camera abstraction (MSMF gotcha handled),
   auto-reconnect, grab timestamps from the start (OSC has none — latency
   compensation is ours).
3. ✅ Pose module: RTMW3D via ONNX through rtmlib (`pip install rtmlib --no-deps` —
   its normal dep pull would shadow onnxruntime-gpu with the CPU build); CUDA DLL
   registration in `ort_setup.py`; person = largest detection (single-user).
4. ✅ Skeleton mapping + OSC: `solve/skeleton.py` (pinhole unprojection of image
   2D + root-relative z with clamps), `output/osc.py` (Unity-LH passthrough +
   Euler ZXY degrees; python-osc bundles), 6 trackers to `127.0.0.1:9000`.
   **NEXT user step: in-game validation** (enable OSC in VRChat, Quick-menu FBT
   calibration; swap_feet/yaw_offset config flags exist for quick fixes).
5. Anchoring: hip-relative 3D → world via head-tracker anchor + camera mount
   assumptions (details in [07-drift-and-fusion.md](07-drift-and-fusion.md)).
6. Filter: One Euro on positions, slerp on rotations; foot-contact ZUPT gate.
7. OSC sender: exact protocol per [05-vrchat-osc.md](05-vrchat-osc.md).
8. Web UI + calibration flow; benchmark vs ju1ce prototype (FPS, latency, tracker count).

## Conventions

- Language: docs/comments/code in English; conversations with the author in Russian.
- Commit style: conventional commits (`feat:`, `docs:`, `fix:` …).
- Weights are downloaded, never committed (`.gitignore`).
- Keep this file updated — it is the cross-session handoff point.
