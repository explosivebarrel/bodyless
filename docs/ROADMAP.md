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
- **Known limits**: Multi-HMR 230 ms PyTorch / 116 ms TRT (engine
  selectable); RTMW3D-l public ONNX rejected by the footage gate
  (baked decoder); quantization below fp16 rejected on measurement
  (see NOW).

## NOW — optimization & tuning round

- [x] **Checkpoint variants (2026-11-18, the real speed win)**: official
  multiHMR_672_B / 672_S checkpoints exist alongside 896_L. On the same
  export+TRT pipeline (footage accuracy, foot_pos_std, mesh absolute):
  896_L 116 ms | **672_B 52 ms** (sitting 0.083 vs 0.052, walking 0.195
  vs 0.239, jumping 0.044 vs 0.070 — parity/better, body_score higher) |
  672_S 52.5 ms — same latency as B on this GPU (attention transients
  dominate at 2304 tokens), so B is the pick. Variant switchable live
  (pose.mhmr_variant → ModelPanel "mhmr model"; per-variant graphs +
  TRT cache in models/multihmr_672b etc.).
- [x] **Multi-HMR ONNX/TRT export** (2026-11-18): the dynamic multi-person
  graph split into two static ONNX graphs — backbone+score-map and
  single-person head with det row/col as inputs (scripts/
  export_multihmr.py, models/multihmr/). Detection pick + SMPL-X LBS stay
  outside the graph. Results (mesh strategy, gate PASS): parity max
  2.8 mm on-frame; foot_pos_std identical to PyTorch; end-to-end infer
  226 → 116 ms (TRT fp16, 2x). CUDA EP facts: plain fp32 graph 766 ms,
  attention-fused fp16 (opt) 294 ms — both slower than torch 222 ms, so
  TRT is the only fast engine; TRT must take the PLAIN export (the
  optimizer's NCHWc layout ops crash the TRT builder). Engine switchable
  live: pose.detector_engine pytorch|onnx|tensorrt. TRT engine cache per
  variant (first build minutes; reuses the script-built engines).
- [x] **Seated mesh tuning** (2026-11-18): root cause was NOT the ground
  constraint (A/B: 0.245 with it off) — the MeshSolver emitted everything
  hip-RELATIVE with the hip at (0,0,0), gluing the avatar to the VRChat
  origin and making foot metrics measure real hip motion. Fixed: mesh now
  emits absolute world positions (keypoint_dz convention, hip = SMPL-X
  pelvis). Seated foot_std 0.242 → 0.052 — mesh beats keypoint_dz (0.079)
  on sitting too; walking/jumping stds rise honestly (real locomotion
  visible instead of the relative-frame artifact). solve.ground_constraint
  knob added (default on).
- [x] **Sub-FP16 quantization — investigated, REJECTED** (2026-11-18):
  static INT8 QDQ (torch-hook absmax calibration + graph surgery on the
  96 backbone GEMMs, attention fp16) measures 120 ms in TRT vs 111 ms
  fp16 — Q/DQ breaks TRT's attention fusion and the loss exceeds the
  GEMM gain. FP8 has no automatic ONNX converter and would hit the same
  fusion issue; INT4/weight-only don't help a compute-bound attention.
  The real lever turned out to be the 672 checkpoints (see top).
  scripts/export_multihmr.py --int8 kept as the tooling artifact.
- [x] TRT warmup at startup (rtmw3d + multihmr: one dummy inference after
  session build — allocator setup off the first real frame).
- [x] Tuning pass: kin_z_prior / kin_flip_deg exposed in CalibrationPanel
  (live via camera-geometry). foot filter scales were already exposed.
- [ ] Tuning defaults verified on footage with the user's live feedback
  (mesh engine=tensorrt session).

## NEXT+ — faster mesh models (research 2026-11-18)

- [x] **InstantHMR integrated** (2026-11-18, third detector): Naturalpad
  MHR regressor, ONNX fp16 graphs from HF momolesang/InstantHMR, checkout
  ../InstantHMR (module via sys.path; rfdetr NOT needed — our YOLOX
  supplies boxes, cached det_frequency=8). world_pts contract unified:
  (133,3) COCO-WholeBody slots, camera-space Y-down metres — Multi-HMR
  now emits slots too (to_slot_layout), MeshSolver is source-agnostic.
  Measured: 17.7 ms/person CUDA / 17.3 TRT; e2e 23-27 ms with box cache
  (2x over 672_B). Gate: sitting 0.040 (best of all), jumping 0.056,
  walking 0.394 fit=1 / 0.238 fit=2 vs 672_B 0.195 — seated strongest,
  walking depth noisier; pose.ihmr_fit knob (1|2). Focal passed from
  solve.fov_deg (a wrong focal scales metric distance linearly).
- 672_B vs 672_S re-bench (runs=100): B 54.4 ms, S 47.5 ms — S ~13%
  faster (params matter less than tokens; attention dominates), B stays
  the recommended pick (accuracy-gated).
- Multi-HMR 2 (NAVER, June 2026): DETR-based mesh+tracking, successor —
  watch for lighter variants. SAT-HMR / Human3R as further alternatives.
- [ ] Frontend: CalibrationPanel stayed monolithic (functional audit
  found no bugs there; props are memo-friendly primitives) — optional
  future split into calibration/ sections if it grows further.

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
