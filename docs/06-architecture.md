# 06 — Target Architecture

Pipeline and module layout for v1. Companion docs: [01](01-goals.md) (targets),
[05](05-vrchat-osc.md) (output), [07](07-drift-and-fusion.md) (the hard parts).

## Pipeline (v1)

```
┌──────────┐   ┌────────────┐   ┌──────────────┐   ┌─────────────┐   ┌──────────────┐   ┌─────────────┐
│ capture   │→ │ preprocess │→ │ person det + │→ │ skeleton    │→ │ anchor +     │→ │ filter +    │→ OSC
│ (thread)  │   │ (letterbox,│   │ RTMW3D pose │   │ mapping     │   │ world solve  │   │ ZUPT gate   │  sender
│ DSHOW/URL │   │  NCHW fp16)│   │ (ONNX CUDA) │   │ 133→6 trk   │   │ (see 07)     │   │ (One Euro)  │  (thread)
└──────────┘   └────────────┘   └──────────────┘   └─────────────┘   └──────────────┘   └─────────────┘
        every frame carries: capture timestamp t0 ────────────────────────────────→ sent at tN (log tN-t0)
```

Threads: `capture` (owns camera), `inference` (owns ORT sessions), `sender`
(owns UDP socket), web UI (async, read-only snapshot + control queue). State
passes via single-writer slots (latest-frame, latest-trackers) — no shared
mutable dicts across threads (explicit anti-pattern from ju1ce, see research).

## Module layout

```
src/mlbodytracking/
├── __init__.py
├── main.py            # entry: config load, wiring, lifecycle
├── config.py          # pydantic/typed config; persisted; no magic numbers
├── capture/
│   ├── camera.py      # abstraction: index/URL, CAP_DSHOW forced on win32
│   └── phonecam.md-notes → docs only (scrcpy+OBS chain is external)
├── pose/
│   ├── detector.py    # person box (largest = user)
│   ├── rtmw3d.py      # ONNX session, SimCC decode (vendored from rtmlib math)
│   └── skeleton.py    # 133 kpt → tracker set (positions + rotation triads)
├── solve/
│   ├── anchor.py      # hip-relative → world (camera mount + head anchor)
│   ├── floor.py       # floor-plane constraint, foot contact detect (ZUPT gate)
│   └── calib.py       # tilt/scale/yaw calibration math (unit-tested)
├── filter/
│   └── one_euro.py    # position; rotation slerp with adaptive alpha
├── output/
│   ├── osc.py         # VRChat OSC trackers sender (05 conventions)
│   └── (phase 2) openvr_bridge.md design note
├── ui/
│   ├── webapp.py      # fastapi/flask: preview mjpeg, controls, calibration
│   └── static/
└── bench/
    └── pipeline.py    # stage timing harness (04 budget table)
```

## Skeleton mapping (draft, from COCO-WholeBody indices)

Tracker = {position, rotation} per frame:
- hips: pos = mid(hip_l 11, hip_r 12); rot = orthonormal(hip_axis, torso_up)
- chest: pos = lerp(mid(shoulder_l 5, shoulder_r 6), hips_pos, ~0.35); rot from shoulder_axis × torso_up
- knee_l/r: pos = joint 13/14; rot = plane(hip→knee, knee→ankle)
- foot_l/r: pos = ankle 15/16; rot = triad(heel 17/18 → toe 19/20, ankle up)
  (same triad trick as ju1ce `get_rot_mediapipe`, validated there)

All rotations built as right-handed matrices → converted ONCE to VRChat's
left-handed Euler ZXY degrees in `output/osc.py` (round-trip unit test).

## Config (v1 surface)

camera (index/URL, width/height, flip/rotate), model (tier, EP preference list,
det threshold), tracking (enabled trackers, smoothing params, zupt/floor toggles),
anchor (camera height/tilt, user height, head-channel mode), osc (ip, port),
ui (port, bind). File-based + editable from web UI; versioned schema.

## Calibration flow (v1)

1. Guided: user stands straight facing camera → auto tilt (gravity-ish fit of
   torso axis) + auto scale (pixel-height ↔ configured user height).
2. Yaw: once in VRChat, in-game OSC auto-center handles the rest; our head
   channel rotation (if enabled) helps the yaw lerp (05).
3. Manual nudge sliders in web UI mirror prototype's y/x/z (they were useful);
   persisted.

## Web UI (D8)

- Endpoints: `GET /` (preview + controls), `GET /video` (mjpeg), `POST /calib/*`,
  `POST /config`, `GET /status.json` (stage latencies, FPS, EP, model tier).
- Auth: optional token (prototype bound 0.0.0.0 with **no auth** — LAN-tuned
  anyone's tracking; we do better).
- Reachable from Quest browser — that's how standalone users calibrate.

## Error handling & degradation

- Camera lost → UI banner, retry loop, OSC send paused (VRChat falls back gracefully).
- No pose N s → pause sender (05 keep-alive note).
- EP missing → fall down EP list with loud log line.
- Model file missing → guided download command (weights never committed).

## Testing strategy

- Unit: SimCC decode on synthetic bins; quaternion↔VRChat-Euler round-trip;
  triad rotations vs known geometries; calibration math.
- Integration: recorded clip → deterministic tracker stream (golden-file on
  downsampled data).
- Manual: in-VRChat checklist from [01](01-goals.md) success criteria.
