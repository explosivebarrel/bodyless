# 06 — Architecture (as implemented)

Pipeline and module layout, v1 as built. Companion docs: [01](01-goals.md)
(targets), [05](05-vrchat-osc.md) (output), [07](07-drift-and-fusion.md)
(the hard parts). Status markers updated to current reality.

## Pipeline (running)

```
┌──────────┐  ┌────────────┐  ┌──────────────┐  ┌─────────────┐  ┌──────────────┐  ┌────────────┐
│ capture   │→│ pose        │→│ solve         │→│ filter       │→│ OSC sender    │  VRChat UDP
│ (thread)  │ │ RTMW3D CUDA │ │ 133 kpt →    │ │ One Euro +   │ │ /tracking/    │  9000
│ DSHOW     │ │ 17–32 ms    │ │ 6 trackers + │ │ slerp rot    │ │ trackers/{N}  │
│ auto-     │ │ (5060 Ti)   │ │ torso-depth  │ │              │ │ +head(opt)    │
│ reconnect │ │             │ │ anchoring    │ │              │ │               │
└──────────┘  └────────────┘  └──────────────┘  └──────────────┘  └──────────────┘
                    ▲ frame_hook (pose thread): solve → filter → send; telemetry record
```

Threads: `camera` (owns DirectShow capture), `pose` (owns ORT sessions +
frame_hook pipeline: solve/filter/send/telemetry), `pattern` (debug OSC test
pattern, own thread — works with camera offline), `web UI` (uvicorn/asyncapi,
read-only snapshots + control endpoints via `runtime` dict of live objects).

`runtime` = {"config", "solver", "sender", "filters", "camera", "pattern",
"telemetry", "anthro_collect", "anthro_result"} — single-writer slots;
`/api/config/reload` mutates solver/sender/filters through it without
touching the running thread.

## Module layout (actual)

```
src/mlbodytracking/
├── __main__.py              # python -m mlbodytracking → main()
├── main.py                  # wiring, frame_hook (solve/filter/send/telemetry/
│                            #   anthro collection), port takeover, uvicorn
├── config.py                # AppConfig: camera/pose/solve/osc/filt/anthro/
│                            #   debug/server sections; stale-key-tolerant load
├── ort_setup.py             # CUDA/cuDNN DLL dirs from pip nvidia wheels +
│                            #   toolkit bin, registered before first ORT session
├── port.py                  # ensure_port_available: kill only our stale
│                            #   instances (cmdline match), fall to neighbor ports
├── debug.py                 # Telemetry ring (240) + JSONL writer + TestPattern
├── capture/camera.py        # DSHOW-first thread, auto-reconnect, mirror_input,
│                            #   grab timestamps, apply_resolution (live reopen),
│                            #   actual_size (driver-negotiated truth)
├── pose/rtmw3d.py           # RTMW3D wrapper (rtmlib PoseTracker(partial(Wholebody3d)))
│                            #   + PoseWorker background thread w/ frame_hook
├── solve/skeleton.py        # TrackerPose, SkeletonSolver: torso-depth anchoring
│                            #   (median-9, plausibility gate, slew 1.2 m/s),
│                            #   torso-lean clamp, joint-triad rotations, flip_x
├── solve/anthro.py          # T-pose validation + segment measurement +
│                            #   Drillis-Contini height normalization + priors
├── solve/calib.py           # snapshot scale (leg length vs anthropometric
│                            #   prior) / yaw (shoulder axis) / reset
├── filter/one_euro.py       # OneEuroVec3 positions + RotationSmoother (adaptive
│                            #   slerp), TrackerFilterSet per tracker
├── output/osc.py            # OSCTrackerSender: bundles, Unity-LH passthrough,
│                            #   quat→Euler ZXY degrees (round-trip tested)
└── server/app.py            # FastAPI: serves web/dist (React build), API below
web/                         # React 18 + TS + Vite frontend (built to dist/,
│                            #  gitignored; `npm run build`, dev proxies /api)
├── src/api.ts               # typed API client (status/resolution/anthro/calib/debug)
├── src/hooks.ts             # useJsonPoll — restart-friendly polling
├── src/components/*.tsx     # CameraPanel, IsoView, TelemetryCharts,
│                            #   CalibrationPanel, AnthroPanel, DebugPanel, Panel
scripts/find_camera.py       # enumerate DirectShow camera indices
tests/                       # 45 passing: osc math, skeleton round-trip, flip_x,
                             #   calib, depth smoothing, chest placement, filter,
                             #   debug, anthro, capture smoke (skips w/o camera)
bench/                       # TODO: stage timing harness (04 budget table)
```

## API surface (all consumed by the React UI)

```
GET  /api/status               # camera/pose/solve/debug snapshot (poll 500 ms)
GET  /video.mjpeg              # annotated preview stream
GET  /api/camera/resolution    # requested vs actual + aspect
POST /api/camera/resolution    # ?width=&height= live capture reopen, persisted
POST /api/config/mirror        # ?enable= live flip + persist
POST /api/config/anthro        # ?height= real body height, persist
POST /api/config/reload        # apply solve/osc/filter from config.json live
POST /api/calib/{scale,yaw,reset}
GET  /api/anthro               # profile: segments_m, source, measuring progress
POST /api/anthro/measure       # start T-pose collection (45 frames, 6 s timeout)
POST /api/anthro/manual        # JSON {segment: meters} — per-segment override
POST /api/anthro/reset         # back to height-based priors
GET  /api/debug/telemetry      # last 240 records + recording flag
POST /api/debug/record         # ?enable= JSONL writer on/off
POST /api/debug/pattern        # 10 s synthetic tracker motion (no camera needed)
```

## Solve details (the parts that took debugging)

- **Depth anchoring**: RTMW3D z is root-relative; absolute hip depth measured
  per frame from the visible torso length (`torso_len` meters vs pixels,
  pinhole fx from fov_deg) — pose-independent for arm motion. Stabilizers:
  plausibility gate (measured-size jump > 40% = pose change, discard),
  median-9 history, slew limit 1.2 m/s. Modes: `body_size` (default),
  `ground` (camera height/pitch vs hip pixel row), `fixed`.
- **Torso lean clamp**: shoulder-z noise swung the chest; torso vector is
  median-5 filtered, pitch clamped to ~24°; chest rides the smoothed torso
  at 0.65 × torso_len (sternum; 0.25 was the "10 cm above hips" bug).
- **Rotations**: joint triads (hip axis × torso-up, heel→toe × ankle-up,
  knee leg-plane) as proper RH matrices → VRChat Euler ZXY degrees,
  round-trip unit-tested; optional flip_x conjugates by the reflection
  matrix M·R·M (naive quat negation swaps left/right).
- **Quality gates**: body_score = mean over 14 body joints only (the
  133-landmark mean froze sends when face/hands were unseen); hard floor
  0.15 stops sends entirely; OSC send pauses let VRChat fall back gracefully.
- **Anthropometry**: T-pose collection of metric skeletons (solver
  last_metric, body_score ≥ 0.4), median skeleton → segment lengths →
  height normalization (shoulder line at 0.818·H) → profile persisted with
  per-segment source; measured torso_len feeds the depth prior.

## Config sections (config.json, stale-key-tolerant load)

`camera` (index/width/height/dshow/mirror_input), `pose` (model_path/device/
det_frequency/kpt_thr), `solve` (fov_deg, depth_mode, camera_height/pitch,
hip_height/depth, yaw_offset, swap_feet, max_offset/depth_delta, min_mean_score,
scale_m, user_height_m, invert_z, flip_x, depth_slew_mps), `osc` (ip/port/
send_head=false), `filt` (enabled/min_cutoff/beta/rot_alpha), `anthro`
(user_height_m/segments_m/source), `debug` (enabled/jsonl/pattern_seconds),
`server` (host/port).

## Calibration flow (current)

1. Web: set height → **Measure T-pose** (hold 1.5 s) → segments table fills.
2. Web: **Calibrate scale** (standing straight) → **Calibrate yaw**.
3. VRChat: Tracker: System → Auto-center OSC Trackers → Options → Calibrate
   (one-pose flow, current VRChat behavior).

## Error handling & degradation

- Camera lost → UI "stream offline" banner + auto-retry; capture thread
  reconnects; OSC send stops (VRChat falls back gracefully).
- No pose / low body_score → `gate` shown in status/charts; sends stop below
  0.15 (hard floor).
- CUDA EP unavailable → loud log line (providers in /api/status); CPU works
  but slow (~116 ms — budget violation, visible immediately).
- Model file missing → server runs raw preview, warning logged.
- Port busy → takeover of our stale instances; foreign app → neighbor port.

## Testing strategy

- Unit (45 passing): Euler round-trip, skeleton round-trip + flip mirror,
  calib scale/yaw on synthetic persons, depth spike/approach/slew/gate,
  chest sternum placement, One Euro jitter/step, telemetry ring + pattern,
  anthro measurement round-trip + validation + persist, camera smoke
  (hardware-skip).
- TODO: golden-file integration on recorded clips; bench/ harness per
  docs/04 budget table.
- Manual: in-VRChat checklist from [01](01-goals.md) success criteria.
