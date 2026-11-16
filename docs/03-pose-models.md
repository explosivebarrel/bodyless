# 03 — Pose Models

Which ML model turns frames into a 3D skeleton, and why RTMW3D. Raw survey with
all source URLs: [`research/2026-11-16-sota-survey.md`](research/2026-11-16-sota-survey.md).

## Requirements

- Whole-body: body + **feet** + hands (133 kpt COCO-WholeBody topology) — feet
  orientation needs toe/heel keypoints; chest needs shoulder-center derivation.
- **3D** (monocular): world/hip-relative metric-ish coordinates per keypoint —
  our tracker positions and rotations are computed from 3D joint triads.
- Real-time on RTX with ONNX Runtime; CPU fallback path.
- Permissive license; ONNX export available or community-verified.

## Candidates (2026 state)

| Model | Keypoints | 3D? | Notes | License | Verdict |
|---|---|---|---|---|---|
| **RTMW3D** (mmpose projects/rtmpose) | 133 whole-body | ✅ SimCC z-classification | ~56 mm MPJPE on H3WB; one pass; ONNX on HF (`Soykaf/RTMW3D-x`, `rbarac/rtmpose3d`); runs in-browser on CPU ([EZ-MMLA](https://mmla.gse.harvard.edu/tools/rtmw3d)) — so RTX leaves us big headroom | Apache-2.0 (weights caveat) | **Chosen (D2)** |
| RTMW / RTMPose (2D) | 133 / 17-133 | ❌ | ~70.2 AP COCO-WholeBody; 130+ FPS at ~67 AP (RTMPose-l); fallback if 3D branch misbehaves | Apache-2.0 | Fallback |
| BlazePose (MediaPipe) | 33 | hip-relative, weak z | Legacy `mp.solutions` **officially dead** ([mediapipe#6041](https://github.com/google-ai-edge/mediapipe/issues/6041)); Tasks API has no GPU in desktop Python ([#4575](https://github.com/google-ai-edge/mediapipe/issues/4575), [#6216](https://github.com/google-ai-edge/mediapipe/issues/6216)); prototype's "depth is not the greatest" | Apache-2.0 | Rejected — the ancestor's ceiling |
| ViTPose(-H) | 17–133 | ❌ 2D | Strong accuracy; ONNX community builds; heavier | Apache-2.0 | Alt 2D |
| DWPose | 133 | ❌ 2D | Distilled RTMPose-style student; popular in ControlNet pipelines | Apache-2.0 | Alt 2D |
| YOLOv8/11/26-pose | 17 | ❌ 2D | Fast single-stage, body-only | **AGPL-3.0** | Rejected (license) |

Top-down pipeline note: whole-body models need a person detector first (YOLOX in
mmpose land). Single-user assumption lets us keep the detector cheap or even
face/torso-initialized tracking after first lock.

## Key technique: SimCC

RTM* models classify 1D coordinate bins (x, y — and z for RTMW3D) instead of
heatmap regression. This is why z-prediction is tractable and ONNX-friendly, and
why decode is cheap numpy (bin softmax → expectation). Reference implementation
without mmcv/mmpose: [rtmlib](https://github.com/Tau-J/rtmlib) (Apache-2.0) —
use it as the preprocessing/decoding reference; we vendor the decode math rather
than the mm stack.

## Keypoint budget for our 6 trackers

COCO-WholeBody 133 = body 17 (incl. hips/shoulders/knees/ankles) + feet 6
(big toe/small toe/heel ×2) + face 68 + hands 42. Mapping draft:

- **Hips**: midpoint L/R hip (11,12); rotation from hip-axis × torso-up.
- **Chest**: midpoint shoulders (5,6) lowered toward hips; rotation from
  shoulder-axis × torso-up.
- **Knee**: knee joints (13,14), position; rotation from hip→knee→ankle plane.
- **Foot**: ankle (15,16) + toe/heel triads (17-22) — rotation from
  heel→toe × foot-up, exactly the triad trick ju1ce used
  (`get_rot_mediapipe`, see research/ju1ce-internals).
- Head/neck (0, 1) for anchoring math even though no head tracker is sent beyond
  the alignment channel.

## Model files plan

- Download at setup (not committed): RTMW3D ONNX (dp < 256 tier first), plus a
  small person detector ONNX.
- Bench tiers: nano/small/base on CUDA EP; pick by the latency budget in
  [01-goals.md](01-goals.md).
- Validation: compare against prototype BlazePose output on recorded clips
  (`captures/`, gitignored) — sanity metric: knee/ankle depth plausibility in squats.
