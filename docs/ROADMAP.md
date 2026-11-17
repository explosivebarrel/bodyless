# Roadmap

Living document — update after each milestone. Baseline: v0.1.0 +
optimization round (FP16, motion gate, TensorRT, telemetry percentiles).

## Where we are (post-optimization, 2026-11-18)

- Inference: TensorRT FP16, pose p50 ~7-11 ms (was ~20 CUDA); detector stays
  on CUDA (YOLOX TopK(8400) > TRT cap 3840).
- Motion gate: ~73-94% frames skipped on static scenes.
- e2e latency (decode -> send) p50 ~20 ms; telemetry carries
  p1/p50/p90/p99 for infer/solve/e2e.
- Transport: USB confirmed (serial RFCY51HH88J); Wi-Fi removed jitter only —
  arrival cadence was camera-bound even on Wi-Fi.
- Latency budget now dominated by the camera frame interval (33 ms @ 30 fps)
  + phone-side pipeline, NOT by our compute. Accuracy is the next big theme.

## 1. Latency: finish the theme

- [x] **60 fps mode** — BLOCKED BY DEVICE: the S24 camera streams 30 fps at
  every size (1280/720 tested) despite the 60 entry at full resolution;
  fps_clamped diagnostics + UI banner added. `max_fps=60` left in config
  (harmless). The remaining latency lever was predictive compensation.
- [ ] **Predictive compensation** — extrapolate tracker pos/rot by the
  measured e2e latency (~20 ms) before sending: classic VR trick, kills
  perceived lag. Config knob, default off.
- [ ] H.265 stream (halves Wi-Fi/USB bitrate, smaller phone encode cost) —
  only if scrcpy raw_stream supports it cleanly.
- [ ] TRT warmup at startup (first frame currently eats a compile spike).

## 2. Accuracy (the big one)

Opening symptom (2026-11-18, dz_gain=4 to exaggerate): from a side view the
legs render far off the body axis — per-joint root-relative z of the lower
body is unreliable in RTMW3D; hip anchors most of the depth, feet swing.
Not caused by the optimization round (solve math untouched).

- [ ] Diagnose: measure per-joint z noise on footage (feet/knees vs hip) at
  dz_gain=1; quantify what the model actually outputs vs what solve assumes.
- [ ] Leg depth strategy: per-leg z voting exists — evaluate tightening it
  (knee+ankle planar constraints, foot-plant windows) vs damping lower-body
  dz toward the hip plane.
- [ ] Jitter at rest: One Euro tuning per tracker class (feet tighter than
  hands), ZUPT review.
- [ ] In-game calibration loop (VRChat touch-points) instead of purely
  offline calibration.
- [ ] RTMW3D-l via our own mmpose/MMDeploy ONNX export (accuracy upside;
  blocked on public ONNX incompatibility — see memory mlbt_rtmw3d_l_blocked).

### Model research (2026-11-18)

- **Multi-HMR 2** (NAVER) — single-camera SMPL-X whole-body mesh + tracking,
  ~30 fps on V100, scene-consistent metric 3D. PyTorch only, no official
  ONNX (DETR-style head export is on us). The strongest candidate to replace
  RTMW3D when accuracy work resumes.
  https://europe.naverlabs.com/research/computer-vision/multi-hmr-2 ,
  https://github.com/naver/multi-hmr
- **MetricHMSR** (CVPR 2026) — metric shape + global position + scene from
  one image; explicitly targets the depth weakness of HMR2/4DHumans.
- **InstantHMR** (2026) — real-time SMPL/SMPL-X ~5.5 ms/person, mobile-class.
- Nature Sci Reports 2025 benchmark: ALL monocular 3D models have
  significantly larger depth errors than in-plane — our leg-z bias is a
  field-wide limitation, not an RTMW3D bug. Mitigations are post-model:
  foot-ground contact + physics (Yi et al. 2021), temporal filters
  (Savitzky-Golay instead of moving average).
- Practical conclusion: next accuracy lever is a SMPL-X mesh model +
  extracting trackers from the mesh (feet/knees become mesh-anchored, much
  more stable than per-joint z), plus foot-contact ground snapping.

### Architecture + strategy results (2026-11-18, phases 1-4 done)

- Audit top-5 fixed (config identity / save race / unified Pipeline /
  scrcpy races / monotonic clock); commit 93e508f.
- Detector/Solver split with factory (contracts.py, strategies.py);
  kinematic IK strategy (2D + anthropometry, NN z as weak prior) —
  footage PASS, commit abe1b98.
- Multi-HMR mesh detector + MeshSolver (caae14e): foot stability
  categorically better (walking 0.417->0.110 m, standing 0.003) but
  ~230 ms/frame PyTorch and sitting wobbles. Backlog for it: ONNX/TRT
  export, seated tuning. Assets: ../multi-hmr checkout + HF downloads
  (see memory mlbt_multihmr_mesh).
- Remaining audit items parked here: depth_mode "fixed" has no live path;
  calibrate_fov dead outside body_size mode; phone-tilt year/tz bug;
  MJPEG mirror toggle needs scrcpy reconnect; status payload rot
  (hardcoded enabled:true); validation style inconsistencies; magic
  numbers -> config (see audit session notes).

## 3. Product

- [ ] Stable server port (8103/8104 drifts when a stale instance lingers);
  kill-orphan-on-start already exists, make it airtight.
- [ ] Auto-start server (service/scheduled task), config profiles
  (standing / seated / tracking-off presets).
- [ ] Packaging: single-exe distribution (PyInstaller) for non-dev users.

## 4. Backlog (small)

- [ ] Telemetry coverage for every stage (user request: p1/p50/p90/p99
  everywhere).
- [ ] Status WebSocket: send deltas only when payload changed.
- [ ] adb connections: verify transport honesty (USB serial vs mDNS TLS
  name) and warn when transport label disagrees with the actual serial.
