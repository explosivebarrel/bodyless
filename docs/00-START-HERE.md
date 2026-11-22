# 00 — START HERE

Bootstrap document for any new work session on this project. If you are an AI
assistant (or the author after a long break): read this file first, then follow
the reading order below. Everything needed to continue is in this repo.

## Project status

**Phase: full pipeline implemented and stabilized; in-game validation in progress.**
19 commits, 58/58 tests, working end-to-end: camera → CUDA pose → 6-trackers
solve → filtered OSC to VRChat, served with a React dashboard.

- ✅ Concept proven on real hardware via the ju1ce prototype (see History below)
- ✅ Landscape / models / runtimes / protocols researched (2026-11-16, see `research/`)
- ✅ Key stack decisions made and recorded (see Decision log D1–D10 below)
- ✅ Pipeline: RTMW3D CUDA (17–32 ms/frame on RTX 5060 Ti) → 6-tracker solve
  (hips, chest, feet ×2, knees ×2) → One Euro filter → VRChat OSC
  (`127.0.0.1:9000`). Verified end-to-end with a mock OSC receiver
- ✅ Depth anchoring: multi-segment depth vote — torso and leg (hip→ankle)
  are the primary voters, shoulder/hip widths only as fallback; per-segment
  trust gates (±20% from own EMA reference), boot-window consensus check,
  consensus-gated relearning; median-9 + slew limit on top. Knee-bend
  detector (view-invariant 2D collinearity direct/path, threshold 0.98 —
  walking never dips below 0.98, sitting falls to 0.6): depth holds only
  when BOTH knees bend (sit/tuck); one bent leg keeps the straight one
  voting (frozen-on-any-bend killed forward leg lifts and leans).
  `solve.dz_gain` compensates RTMW3D root-relative z measuring depth
  offsets 2–4× small. ZUPT planted foot also releases on >0.12 m drift
  from the plant anchor (slow lifts never crossed the velocity gate).
  Camera geometry (height/pitch/hip height/anchor distance/depth mode) is
  editable live in the UI; FOV calibrates from a known anchor distance
  (zoom-proof). Measured on footage (hip_z_std): held bow 1.0 → 0.175,
  sitting 0.35 → 0.033, leg lifts 0.155 → 0.041 (frontal 0.052 after the
  per-leg fix); walking/turns unchanged (real motion)
  ground mode and fixed mode also implemented (config `solve.depth_mode`)
- ✅ Anti-lean: torso vector median-5 + pitch clamp ~24°
- ✅ Anthropometry: T-pose measurement (45 frames, body_score ≥ 0.4 gate,
  Drillis-Contini height normalization) + manual segment entry + height-based
  priors; measured `torso_len` drives the body_size depth prior
- ✅ Web UI: React 18 + TypeScript + Vite dashboard (`web/`, build → `web/dist`,
  served by FastAPI): camera preview with auto-reconnect, requested vs actual
  resolution with live Apply, mirror checkbox, isometric skeleton view with
  edges, telemetry SVG charts, calibration buttons, anthropometry panel
  (measure T-pose / per-segment manual input / reset), debug panel (OSC test
  pattern, JSONL recording), live trackers table
- ✅ Restart-friendly runtime: port takeover of our own stale instances
  (`port.py`), reconnecting frontend, `POST /api/config/reload`
- ✅ Debug infrastructure: telemetry ring (240 frames) + JSONL recording,
  OSC test pattern (own thread, works without camera), body_score gate
  (14 body joints, hard floor 0.15, wired to `solve.min_mean_score`)
- ✅ Offline footage replay: recorded clips in `assets/test/actions_footage`
  run through the real pipeline via `scripts/run_footage.py` (per-clip stats,
  optional `--send-osc`) — regression testing without the phone/OBS chain
- ✅ SteamVR output via SlimeVR: `output/slimevr.py` feeds 6 trackers to
  SlimeVR Server over UDP 6969 (SlimeVR wire protocol, big-endian, u32 id +
  u64 packet number; zero MAC skips the GUI trust gate — verified live:
  SteamVR spawned human://WAIST/CHEST/FEET/KNEE). Chain: feeder → SlimeVR
  Server → \\.\pipe\SlimeVRDriver → SteamVR → VRChat. The old aprilTag
  pipe driver (ApriltagPipeIn, `output/steamvr.py`) is deprecated and
  disabled in config (`steamvr.enabled: false`)
- ⚠️ Two outputs run simultaneously (VRChat OSC + SlimeVR/SteamVR trackers):
  enable only ONE of them in VRChat at a time (OSC trackers vs SteamVR
  trackers in Tracking settings), otherwise trackers double up
- ✅ Persist calibration (scale/yaw/hip_y_offset auto-save on calibrate;
  anthro segments, height, camera settings were already persisted)
- ✅ One Euro tuning (min_cutoff/beta/rot_alpha + enable) in web UI:
  Filtering panel, sliders apply live and persist to config [filt]
- ⬜ **In-game VRChat validation** (user): Tracker: System → Auto-center →
  Calibrate; left/right identity mapping re-test after flip_x revert
- ⬜ Benchmarks vs prototype; FP16 / smaller RTMW3D tier profiling
- ⬜ Phase 2: OpenVR virtual-tracker driver (VirtualMotionTracker template),
  elbow trackers, bone-length constraints on live keypoints, IMU/ToF fusion,
  side-turn depth (extra signals)

## Reading order

1. [01-goals.md](01-goals.md) — what v1 must achieve
2. [06-architecture.md](06-architecture.md) — how it is built (pipeline, modules, config)
3. [05-vrchat-osc.md](05-vrchat-osc.md) — the output protocol, exact facts
4. [03-pose-models.md](03-pose-models.md) + [04-inference-runtime.md](04-inference-runtime.md) — the ML core (measured numbers)
5. [02-landscape.md](02-landscape.md) — what exists, what we may borrow (license map)
6. [07-drift-and-fusion.md](07-drift-and-fusion.md) — the hard problems and future options
7. `research/*.md` — raw reports with primary-source links when details are needed

## Quick start (daily operation)

1. Camera chain: scrcpy window → OBS (virtual camera running, active scene =
   window capture) → aspect must match (portrait: scrcpy `--orientation=90`,
   OBS canvas 720×1280, our Apply 720×1280).
2. Server: `cd X:\Games\VRCHAT_TOOLS\BodyTracking\MLBodyTracking && .venv\Scripts\python.exe -m mlbodytracking`
   (auto-kills our stale instance on port 8100; UI at http://127.0.0.1:8100/).
3. Stand fully in frame → check `body_score` on the chart, `trackers_sent: 6`.
4. Web UI: set height → Measure T-pose → Calibrate scale → Calibrate yaw.
5. VRChat: OSC enabled (it listens on UDP 9000), Settings → Tracking & IK →
   Tracker Model: **Tracker: System** → Auto-center OSC Trackers →
   Quick Menu → Options → Calibrate (one-pose flow).
6. Debug: **OSC test pattern** button verifies the VRChat OSC chain without
   the camera; **Record** writes `debug/telemetry.jsonl` for offline analysis.

## Mission

Markerless full-body tracking (FBT) for VRChat from a single camera, replacing the
dormant ju1ce prototype: more trackers (6 vs 3), modern GPU-accelerated 3D pose
model (RTMW3D vs legacy BlazePose), better latency, maintainable codebase, React web UI.
Output over VRChat OSC (PC + standalone Quest), OpenVR driver later.

## Author / hardware context

The project is personal; the target machine and play setup matter for testing:

- **HMD**: Meta Quest 3S, used in PCVR via Link / Virtual Desktop. User mostly
  plays standing in one spot, facing the camera. VRChat from **Steam** (PC build).
- **GPU**: NVIDIA RTX 5060 Ti, driver 621.24, CUDA toolkit 12.9 installed;
  cuDNN 9.24 / cuBLAS via pip nvidia wheels (`ort_setup.py` registers their
  DLL dirs before the first ORT session — required).
- **Camera chain (proven working)**: Samsung Galaxy S24 (SM-S931B, Android 17) →
  scrcpy 5.0.1 over Wi-Fi ADB (`--video-source=camera --camera-id=0
  --camera-zoom=0.6` — id 0 is the logical multicam holding the ultrawide;
  `--orientation=90` for portrait) → OBS Studio (window capture, canvas matched to
  source aspect) → **OBS Virtual Camera**. Any USB webcam works too.
  User's real height: 1.85 m (set via web UI, lives in `anthro.user_height_m`).
- **Camera capture gotcha (Windows)**: OBS Virtual Camera is a DirectShow filter.
  OpenCV must open it with `cv2.CAP_DSHOW`; the default MSMF backend returns zero
  frames from it (symptom: FPS counter ticks, frames are black). This cost us a
  full debugging session — see History.
- **Working camera index on this machine**: `4` (shifts after reboots; detect via
  `scripts/find_camera.py` or the reference one level up).
- **Python**: 3.10 global install, project installed editable
  (`pip install -e .`). onnxruntime-**gpu** 1.23.2 + `rtmlib --no-deps`
  (plain rtmlib install pulls CPU onnxruntime and shadows the GPU build —
  documented in pyproject extras `pose`). mediapipe 0.10.14 pinned only for
  the ju1ce prototype harness. NOTE: user-site (`%APPDATA%\Python`) is on the
  path for normal runs but excluded under `python -I`.
- **Node**: v22 via fnm, not on PATH in Git Bash — use
  `export PATH="/c/Users/BlackX/AppData/Roaming/fnm/aliases/default:$PATH"`
  then `node.exe <script>` (npm-cli.js needs node resolvable from PATH).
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
7. Implementation milestones (commits in order): scaffold → RTMW3D CUDA
   (×5.7 vs CPU) → 6-tracker solve + OSC → One Euro + calibration + port
   takeover → ground-plane depth → body_size depth mode → debug infra +
   body_score gate (fixed "frozen trackers") → chest at sternum + mirror +
   isometric view → depth stabilization (torso-length measurement after the
   "arm waves throw trackers" report; median + plausibility gate + slew;
   anti-lean torso) → anthropometry (T-pose measurement + manual profile) →
   live resolution control → **React web UI** (inline HTML page retired).
8. In-game validation started: VRChat listens on UDP 9000 (OSC enabled),
   trackers visible in-world as boxes. Known fixed issue: the old
   133-landmark mean gate froze sends (face/hands dragged it down) — replaced
   by body_score. Remaining: full in-game calibration pass with the new
   stable solve.
9. SteamVR driver migration (2026-11-17): aprilTag-trackers driver (last
   release ~4 years old) uninstalled in favor of the SlimeVR SteamVR driver;
   `steamvr.py` (ApriltagPipeIn protocol) left in the tree but disabled. The
   missing link — feeding our skeleton to SlimeVR Server over UDP 6969 — is
   not implemented yet, so SteamVR trackers do not appear; OSC output is the
   only live path. Same session: /ws/status payload fixed to match /api/status
   (the React UI used to show fake "camera CLOSED" / undefined yaw), WebSocket
   reconnection added, body_score gate re-enabled behind
   `solve.min_mean_score` (a stray config save had also wiped the calibrated
   anthropometry — restored manually; config saves are now atomic with .bak),
   recorded-footage replay harness added (`scripts/run_footage.py`).
10. SlimeVR feeder implemented (same day): SlimeVR UDP protocol client
    (handshake/sensorInfo/rotation/position, zero-MAC anonymous device
    skips the GUI trust gate — verified against SlimeVR-Server v21.1.0
    live), wired as a third output with gate-independent connection
    liveness. SteamVR spawned 6 trackers (human://WAIST/CHEST/FEET/KNEE).
    Depth reworked to a multi-segment vote (held bow 1.0 -> 0.17 m), foot
    ground constraint (ZUPT) + yaw clamp added, calibration persisted.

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
| D8 | Web UI (browser) for config/calibration, Tkinter dropped → now React+TS+Vite in web/, built to dist and served by FastAPI | SlimeVR-style; remote-controllable from Quest browser; proper frontend for a proper project | 2026-11-16 |
| D9 | Restart-friendly runtime: port takeover of our own stale instances + reconnecting frontend + `POST /api/config/reload` | Restarts must never require manual process cleanup; browser tab stays open across server restarts; foreign apps holding the port are never killed (server falls to a neighbor port and logs the new URL) | 2026-11-16 |
| D10 | Depth from torso length (body_size), not shoulder width; plausibility gate + median + slew on top | Arms/pose changes collapse apparent shoulder width and threw all trackers; torso length is pose-independent for arm motion; gates handle turn/sit | 2026-11-16 |
| D11 | Anthropometry profile (T-pose measure + manual entry) over guessed priors | User-proposed, standard mocap practice (SlimeVR body proportions): measured torso_len feeds the depth prior; segments stored with per-segment source | 2026-11-16 |
| D12 | send_head=false default | With an HMD connected, a hard-matched zero head position fights the real head tracking (docs/05) | 2026-11-16 |

## Roadmap / next steps

1. **In-game validation (user, next)**: Tracker: System → Auto-center →
   Calibrate; check left/right mapping (flip_x is `false` now — if swapped in
   game, set `solve.flip_x: true` and Reload), lean, feet placement; report
   per-symptom.
2. ~~Persist calibration state~~ DONE (2026-11-17): scale_m, yaw_offset_deg,
   hip_y_offset_m auto-save on every calibrate call and restore on startup.
3. One Euro sliders — done (Filtering panel, live apply).
4. Foot ground constraints (floor clip, ZUPT-style stance gating from
   keypoint velocity — docs/07).
5. Benchmarks vs prototype; FP16 / smaller RTMW3D tier if latency budget needs it.
6. Phase 2: OpenVR driver (VirtualMotionTracker template), elbow trackers
   (8 total; arm segments already measured by anthro), IMU/ToF fusion,
   side-turn depth handling.

## Conventions

- Language: docs/comments/code in English; conversations with the author in Russian.
- Commit style: conventional commits (`feat:`, `docs:`, `fix:` …).
- Weights are downloaded, never committed (`.gitignore`); `web/node_modules`
  and `web/dist` are not committed either.
- Tests: `python -m pytest tests/` — 45 passing; hardware smoke test skips
  when the camera is offline.
- Keep this file updated — it is the cross-session handoff point.
