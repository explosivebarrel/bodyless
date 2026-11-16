# 01 — Goals & Requirements

What v1 must achieve, what it explicitly does not, and the quality bar.

## v1 goals

### Functional

1. **Single-camera markerless FBT** producing **6 trackers**:
   - hips (waist)
   - chest
   - left/right foot
   - left/right knee

   Rationale: a clear step over the prototype's 3 trackers, while staying inside
   VRChat's documented guidance that fewer, accurate trackers beat many noisy ones
   (elbows = phase 2). See [05-vrchat-osc.md](05-vrchat-osc.md).

2. **Output: VRChat OSC trackers** (UDP). Zero install for the user, works with
   VRChat on PC and standalone on Quest. OpenVR virtual-tracker driver is phase 2.

3. **Calibration flow**: standing-pose based (tilt/scale), yaw alignment via the
   head-tracker channel; persisted config; repeatable with one action.

4. **Web UI** for camera preview, skeleton overlay, smoothing/calibration controls,
   reachable from the Quest browser on LAN (prototype's flask webui proved the UX).

### Non-functional

| Target | Value | Notes |
|---|---|---|
| End-to-end latency budget | ≤ 100 ms hard, ≤ 50 ms goal | camera exposure → OSC packet. VRChat applies OSC poses raw; prototype recommends camera latency ≤ 0.1 s |
| Pose inference rate | ≥ 60 FPS on RTX (CUDA EP) | headroom for 30 FPS camera chains; RTMW3D runs in-browser on CPU, so RTX has margin |
| Tracker jitter | no visible shake at rest | One Euro filter + rotation slerp; tuned at rest and in slow motion |
| Feet at rest | no floor sliding/penetration | floor-plane constraint + ZUPT gate ([07](07-drift-and-fusion.md)) |
| Startup to tracking | ≤ 30 s | including model load |
| Config persistence | all tunables in config file | no magic constants like ju1ce's `settings 50 …` |
| CPU load | inference on GPU; capture/decode minimal on CPU | user explicitly wants GPU + sensible CPU offload |

### Quality bar vs the prototype (ju1ce)

Must be strictly better on: tracker count (6 vs 3), depth plausibility (RTMW3D 3D
keypoints vs BlazePose's weak z), latency (GPU inference vs CPU XNNPACK), UI
(browser vs Tkinter), maintainability (pinned deps, tests for math/protocol parts).

Must not regress on: works with OBS Virtual Camera (DSHOW!), works with the
scrcpy→OBS phone chain, works standalone on Quest via OSC, single-user standing
scenario reliability.

## Non-goals for v1 (deliberate)

- **Multi-person tracking** — single largest-person selection only.
- **Multi-camera / depth camera input** — phase 3 candidate ([07](07-drift-and-fusion.md)).
- **OpenVR driver** — phase 2; OSC covers VRChat which is the actual use case.
- **Elbow trackers (8 total)** — wait until position accuracy justifies.
- **Walking around a large playspace** — user scenario is "standing in one spot
  facing the camera"; room-scale roaming is out of scope for anchoring v1.
- **Face/eye tracking** — different problem domain.
- **Supporting legacy MediaPipe** — dead API, do not build on it ([03](03-pose-models.md)).

## Success criteria (demo-able)

1. In VRChat (PC, PCVR avatar), 6 trackers calibrate in-game and avatar legs/chest
   follow the user standing in front of the camera: walking in place, weight shifts,
   squats — without feet skating at rest.
2. Same over Wi-Fi to standalone Quest VRChat (OSC IP set to the headset).
3. `bench/` script prints pipeline stage latencies proving the budget table above.
4. A friend-level user can follow `README` quick-start and reach tracking in ≤ 15 min.
