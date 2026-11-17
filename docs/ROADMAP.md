# Roadmap

Living document — refresh after each milestone, mark done items instead of
leaving them open. Last full refresh: 2026-11-18, after strategy
architecture phases 1–4 (commit 27875fd).

## Current state (2026-11-18, post phases 1–4)

- **Compute**: pose on TensorRT FP16, p50 ~7 ms (CUDA fp16 ~20–28 ms);
  detector stays on CUDA (YOLOX TopK(8400) > TRT cap 3840). Motion gate
  skips ~73–94% of static frames (changed-pixel fraction probe).
- **Architecture**: detector and solver are separate switchable strategies
  (contracts.py + factory). Detectors: `rtmw3d` (ONNX Runtime), `multihmr`
  (PyTorch, NAVER SMPL-X mesh). Solver strategies: `keypoint_dz` (NN z +
  DepthVote), `kinematic` (2D + anthropometry IK, NN z as weak prior),
  `mesh` (SMPL-X metric joints). All hot-swappable from the ModelPanel;
  model catalog with per-model quantization + baked-decoder autodetect.
- **Accuracy**: monocular z bias is field-wide (Nature 2025) — RTMW3D legs
  sit 13–20 cm off the hip plane. Shipped mitigations: leg_dz damping,
  foot One Euro scales, predictive compensation (predict_ms), foot-ground
  constraint, kinematic strategy, mesh strategy. Mesh foot stability
  categorically better: walking foot_std 0.417 → 0.110 m (−74%), standing
  0.003; sitting worse (0.079 → 0.245) — parked tuning item.
- **Telemetry**: p1/p50/p90/p99 for infer/solve/filt/osc/steamvr/slimevr/
  e2e in the status panel.
- **Transport**: USB confirmed; arrival cadence is camera-bound
  (33 ms @ 30 fps — S24 streams 30 at every size despite the 60 entry),
  so with TRT on, compute is no longer the latency bottleneck.
- **Known limits**: Multi-HMR ~230 ms/frame PyTorch (NOW item), seated
  mesh wobble, RTMW3D-l public ONNX rejected by the footage gate
  (baked decoder).

## NOW — optimization & tuning round

- [x] **Multi-HMR ONNX/TRT export** (2026-11-18): the dynamic multi-person
  graph split into two static ONNX graphs — backbone+score-map and
  single-person head with det row/col as inputs (scripts/
  export_multihmr.py, models/multihmr/). Detection pick + SMPL-X LBS stay
  outside the graph. Results (mesh strategy, gate PASS): parity max
  2.8 mm on-frame; foot_pos_std identical to PyTorch (walking 0.109 /
  sitting 0.242 / jumping 0.029 m); end-to-end infer 226 → 116 ms (TRT
  fp16, 2x). CUDA EP facts: plain fp32 graph 766 ms, attention-fused fp16
  (opt) 294 ms — both slower than torch 222 ms, so TRT is the only fast
  engine; TRT must take the PLAIN export (the optimizer's NCHWc layout
  ops crash the TRT builder). Engine switchable live:
  pose.detector_engine pytorch|onnx|tensorrt, ModelPanel selector. TRT
  engine cache in models/multihmr/trt_cache (first build minutes; reuses
  the script-built engines).
- [ ] **Seated mesh tuning**: sitting stays the weak spot (0.242 vs
  keypoint_dz 0.079) — suspicion: FootGroundConstraint fighting bent-leg
  SMPL-X ankles. Contact detection or per-strategy ground gate.
- [ ] TRT warmup at startup (first-frame compile spike; cached engine
  loads 2.4 s but the first inference still spikes).
- [ ] Tuning pass: kin_z_prior / kin_flip_deg / foot filter scales
  exposed in UI and defaults verified on footage.

## NEXT

- [ ] In-game calibration loop (VRChat touch-points) instead of purely
  offline calibration.
- [ ] RTMW3D-l via our own mmpose/MMDeploy ONNX export (accuracy upside;
  public ONNX with baked decoder failed the gate: jumping +59%, hands 2×).
- [ ] H.265 stream (halves bitrate, phone encode cost) — only if scrcpy
  raw_stream supports it cleanly.
- [ ] 60 fps re-test on another device (current S24 blocked at 30).

## PARKED — audit leftovers (fresh-eyes pass found, not top-5)

- depth_mode "fixed" has no live path; calibrate_fov dead outside
  body_size mode.
- Phone-tilt regression stores year/tz-naive time.
- MJPEG mirror toggle needs scrcpy reconnect (currently silently wrong).
- Status payload rot: hardcoded enabled:true in places.
- Validation style inconsistencies across config fields.
- Magic numbers → config (ground snap thresholds, gate params, IK fov).

## LATER — product

- [ ] Stable server port (8103/8104 drifts when a stale instance lingers);
  kill-orphan-on-start airtight.
- [ ] Auto-start (service/scheduled task), config profiles
  (standing / seated / tracking-off presets).
- [ ] Single-exe packaging (PyInstaller) for non-dev users.
- [ ] Status WebSocket: deltas only; adb transport honesty (USB serial vs
  mDNS TLS label) warning.

## History (kept for context)

- Optimization round: FP16 conversion tooling, TRT live-switchable engine
  (build 73 s needs >10 GB free RAM, cached load 2.4 s), motion gate,
  telemetry percentiles, USB transport diagnosis.
- Leg-z crisis (dz_gain=4 screenshot): diagnosed via scripts/
  diagnose_leg_z.py → leg_dz damping (gate PASS), then kinematic +
  mesh strategies as structural fixes.
- RTMW3D-l baked-decoder export: adapter written (baked_rtmpose3d.py),
  rejected by gate — kept for future own exports.
