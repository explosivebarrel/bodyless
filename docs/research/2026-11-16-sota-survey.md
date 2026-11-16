# Research: State of the Art — Webcam/ML Full-Body Tracking for VRChat/SteamVR (2025-2026)

Raw research report, 2026-11-16. All items verified against primary sources
(GitHub repos, official docs, papers) during the research session. Kept verbatim
as reference data.

---

## 1. Markerless Pose Estimation Models for Real-Time FBT

| Project | URL | What it is | Model / arch | ONNX? | License | Status |
|---|---|---|---|---|---|---|
| **MediaPipe Pose Landmarker (Tasks API)** | [developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker) | 33-landmark (BlazePose) body tracking, lite/full/heavy tiers; the current official API | BlazePose topology (detector + landmark regressor, TFLite `.task` bundles) | No official ONNX; community conversions exist | Code + models Apache-2.0 | Active |
| **Legacy MediaPipe Solutions Pose** | [google.github.io/mediapipe/solutions/pose](https://google.github.io/mediapipe/solutions/pose) | The old Python `mp.solutions.pose` used by ju1ce et al. | Same 33 landmarks | Community only | Apache-2.0 | **Dead** — Google confirmed in [issue #6041](https://github.com/google-ai-edge/mediapipe/issues/6041) that legacy pose support "has been completely ended" |
| **RTMPose / RTMW / RTMW3D (mmpose)** | [github.com/open-mmlab/mmpose](https://github.com/open-mmlab/mmpose), [projects/rtmpose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) | Top-down detector + pose pipeline; RTMW = 133-kpt whole-body (body+feet+face+hands) in one model; RTMW3D adds monocular 3D via SimCC z-axis classification | CSPNeXt backbone, SimCC coordinate classification; paper: [arXiv:2407.08634](https://arxiv.org/html/2407.08634v1) | Yes — MMDeploy export, plus ready ONNX on HF ([Tau-J/RTMPose](https://github.com/Tau-J/rtmlib) auto-downloads, [rbarac/rtmpose3d](https://huggingface.co/rbarac/rtmpose3d), [Soykaf/RTMW3D-x](https://huggingface.co/Soykaf/RTMW3D-x)) | Apache-2.0 | Active; RTMW3D = current SOTA practical 3D whole-body |
| **ViTPose** | [github.com/ViTAE-Transformer/ViTPose](https://github.com/ViTAE-Transformer/ViTPose) | ViT-based pose estimator, NeurIPS'22; whole-body variant = 133 kpts | Plain ViT backbone + simple deconv head | Yes — [easy_ViTPose](https://github.com/JunkyByte/easy_ViTPose) export; prebuilt [onnx-community/vitpose-plus-huge-ONNX](https://huggingface.co/onnx-community/vitpose-plus-huge-ONNX) | Apache-2.0 | Active |
| **DWPose** | [github.com/idea-research/dwpose](https://github.com/idea-research/dwpose) | Two-stage distillation of ViTPose-H whole-body teacher into RTMPose-style student (ICCV'23 workshop) | YOLOX detector + ViTPose-S wholebody student | Yes — ONNX branch; mirrors [SceneWorks/dwpose-onnx](https://huggingface.co/SceneWorks/dwpose-onnx) | Apache-2.0 | Active (mainly in ControlNet pipelines) |
| **YOLO-pose (YOLOv8/v11/26-pose)** | Ultralytics docs via [Supervisely comparison](https://supervisely.com/blog/human-pose-estimation) | One-stage multi-person 17-kpt (COCO body only) pose | YOLO detector + keypoint head | Yes, first-class export | **AGPL-3.0 (Ultralytics)** — contaminating for MIT/Apache project | Active |
| **rtmlib (inference glue, not a model)** | [github.com/Tau-J/rtmlib](https://github.com/Tau-J/rtmlib) | Standalone RTMPose/RTMO/RTMW/RTMW3D/ViTPose inference with **no mmcv/mmpose deps**, onnxruntime/openvino/tensorrt backends | — | Yes (its whole purpose) | Apache-2.0 | Active (703 stars, recent RFDETR/ViTPose additions) |

**Accuracy picture:**
- **Most accurate real-time 3D whole-body**: **RTMW3D** — 133 3D keypoints in one
  pass, ~56 mm MPJPE on H3WB; RTMW (2D) ~70.2 AP on COCO-WholeBody, RTMPose-l
  ~67 AP at 130+ FPS (paper + project page). Even runs in-browser via ONNX
  Runtime Web ([Harvard EZ-MMLA RTMW3D tool](https://mmla.gse.harvard.edu/tools/rtmw3d)).
- **MediaPipe BlazePose** 33 "world" landmarks are hip-relative with notoriously
  weak depth (ju1ce README: "depth detection is not the greatest").
- **YOLO-pose** variants fastest single-stage but 17 body kpts only (no
  feet/face/hands) and **AGPL** — license trap.
- Key technique regardless of model: **SimCC** (classify 1D x/y/z bins instead of
  heatmap regression) — cheap, ONNX-friendly, makes RTMW3D z-prediction tractable.

Caveat (rtmlib): weights trained on **COCO-WholeBody** carry the dataset's
non-commercial terms — fine for a personal/free tool, review before
commercializing redistributed weights.

---

## 2. Inference Runtimes & Acceleration on Windows

| Runtime | URL | Notes | License |
|---|---|---|---|
| **ONNX Runtime — CUDA EP** | [onnxruntime.ai](https://onnxruntime.ai/docs/performance/tune-performance.html), [NVIDIA blog](https://developer.nvidia.com/blog/end-to-end-ai-for-nvidia-based-pcs-cuda-and-tensorrt-execution-providers-in-onnx-runtime) | Default choice for NVIDIA; broadest op compatibility | MIT |
| **ONNX Runtime — TensorRT EP** | same | Lowest latency on NVIDIA ("TensorRT generally outperforms CUDA" per ORT docs); brittle (engine per GPU, version pinning) | MIT (+ TensorRT itself) |
| **ONNX Runtime — DirectML EP** | [AMD GPUOpen guide, Oct 2025](https://gpuopen.com/learn/onnx-directlml-execution-provider-guide-part2) | AMD/any-DX12 path (Radeon, Arc, iGPUs); official AMD tuning guide. **Numerical differences vs CUDA/CPU** for some models — validate pose output | MIT |
| **OpenVINO** | [openvino.ai](https://github.com/openvinotoolkit/openvino_notebooks/blob/latest/notebooks/3D-pose-estimation-webcam/3D-pose-estimation.ipynb) | Strong on Intel CPU/iGPU; ships a single-person 3D pose demo (`human-pose-estimation-3d-0001`); ORT-adjacent backend (rtmlib supports it) | Apache-2.0 |
| **MediaPipe Tasks GPU delegate** | [Issue #4575](https://github.com/google-ai-edge/mediapipe/issues/4575), [Issue #6216](https://github.com/google-ai-edge/mediapipe/issues/6216) | **Not supported in Python on Windows** — desktop Python is CPU-only (XNNPACK), ~15–40 FPS with `full`; no GPU/CPU delta reported. Strongest argument for an ONNX pipeline | Apache-2.0 |

**What people actually use for low-latency pose on Windows:** ONNX Runtime with
CUDA EP (NVIDIA, easiest), TensorRT EP when squeezing latency, DirectML EP (AMD),
OpenVINO (Intel CPUs without dGPU). Community BlazePose-ONNX ports exist for
escaping the MediaPipe runtime: [unity/inference-engine-blaze-pose](https://github.com/unity/inference-engine-blaze-pose)
(TFLite→ONNX via tf2onnx), Ailia-hosted `pose_landmark_full.onnx`.

---

## 3. Existing Open-Source FBT-for-VR Projects

### SlimeVR (the reference architecture)
- [SlimeVR/SlimeVR-Server](https://github.com/SlimeVR/SlimeVR-Server) — ~1.1k
  stars, ~2,750 commits, very active. Kotlin/Java server + web GUI,
  `solarxr-protocol` (protobuf over WebSocket/TCP). **Dual MIT OR Apache-2.0** —
  ideal for borrowing.
- **Pipeline**: body-worn IMU trackers (ESP32 + BNO085/ICM-20948,
  [firmware](https://github.com/SlimeVR/SlimeVR-Firmware) also permissive) stream
  absolute orientation → server builds a **virtual skeleton**, derives positions
  via forward kinematics + leg/hip solver, applies drift correction, outputs to:
  **SteamVR ([SlimeVR-OpenVR-Driver](https://github.com/SlimeVR/SlimeVR-OpenVR-Driver), C++)**,
  **VRChat OSC trackers (built-in)**, VMC send/receive, BVH recording.
- Steal-worthy: auto body-proportion calibration
  ([docs](https://docs.slimevr.dev/server/body-config.html)), skeleton joint
  limits, skating correction / floor clip, protocol/integration layering.

### Amethyst by K2VR
- [k2vr.tech](https://k2vr.tech), [KinectToVR/Amethyst-Releases](https://github.com/KinectToVR/Amethyst-Releases).
  Successor to KinectToVR. **GPL-3.0** — reference only.
- C#/.NET, **MEF plugin system** — plugins implement `ITrackingDevice` (input) or
  output endpoints; bundled: Kinect V1/V2, PSMoveService, owoTrack, plus an OSC
  output plugin ([KinectToVR/OSC-FBT-Plugin](https://github.com/KinectToVR/OSC-FBT-Plugin)).
  1.x stable; **2.0 Technical Preview shipped 2025-10-11**.

### owoTrack
- [abb128/owoTrackVRSyncMobile](https://github.com/abb128/owotrackvrsyncmobile),
  [SlimeVR docs](https://docs.slimevr.dev/tools/owoTrack). Android/iOS app
  streaming phone IMU rotations over UDP in the SlimeVR protocol; natively
  supported by SlimeVR Server and Amethyst. Speaking the SlimeVR protocol as an
  input is cheap.

### ju1ce / Mediapipe-VR-Fullbody-Tracking (direct ancestor)
- [ju1ce/Mediapipe-VR-Fullbody-Tracking](https://github.com/ju1ce/Mediapipe-VR-Fullbody-Tracking)
  — **MIT**, 605 stars. Python 3.9 + legacy MediaPipe Pose; webcam or Android IP
  camera; 3 virtual trackers via bundled SteamVR driver **and** VRChat OSC
  (standalone on Quest via WebUI calibration page).
- Copy-worthy knobs: smoothing-window presets, "Additional Smoothing",
  **camera latency compensation** (≤ 0.1 s), model complexity 0–2, HMD-to-neck
  offset. Limits: full-body visibility, lighting/clothing sensitivity, poor depth.
- **Dormant** — last release v0.7-beta, May 2023. Predecessor:
  [ju1ce/April-Tag-VR-FullBody-Tracker](https://github.com/ju1ce/April-Tag-VR-FullBody-Tracker) (MIT, AprilTag fiducials).

### Driver4VR (closed source)
- [driver4vr.com](https://www.driver4vr.com). Paid/closed. Still maintained in
  2025 (v5.15 "Big Quality Upgrade" with a **"Heavy" GPU AI pose model** for
  webcam tracking, Android app, 90 Hz support); Kinect support frozen on legacy
  MS SDKs. Commercial proof of demand for exactly this feature set.

### Sony mocopi ecosystem
- RE: [moslime/mocopi-reverse-engineering](https://github.com/moslime/mocopi-reverse-engineering)
  — BLE protocol of the 6 pucks (Renesas DA14697, BMI270 IMU, 50 Hz stream,
  MTU ≥ 36; packet breakdown files; no license file — read-only reference).
  Notable finding: drift blamed on the phone app, not the IMUs.
- Receiver: [moslime/moslime](https://github.com/moslime/moslime) — streams mocopi
  into SlimeVR runtime. Sony officially ships a
  [SlimeVR-compatible PC VR mode](https://developer.mocopi.sony.com/) and
  announced open-sourcing receiver plugins Jan 2026
  (e.g. [sony/mocopi-receiver-plugin-blender](https://github.com/sony/mocopi-receiver-plugin-blender), UDP-based).

### VTuber webcam tools (pipeline reference)
- **VSeeFace** ([vseeface.icu](https://www.vseeface.icu), proprietary freeware) —
  face-only; backend **OpenSeeFace** ([repo](https://github.com/emilianavt/OpenSeeFace),
  **BSD-2-Clause**): MobileNetV3 landmarks + RetinaFace, **ONNX on CPU 30–60 FPS**,
  four speed/accuracy presets, VMC protocol. Good ONNX-CPU app engineering example.
- **Warudo** ([docs](https://docs.warudo.app/docs/mocap/overview)) — webcam via
  **MediaPipe (Holistic)**; upper-body-ish quality; accepts VMC + Rokoko; closed.
- **3tene** ([3tene.com](https://3tene.com/en)) — webcam face + iPhone ARKit +
  Leap Motion + mocopi; closed.
- **PinoFBT** (App Store/Play) and **Driver4VR mobile** — phone **ARKit body
  tracking → OSC directly to VRChat on Quest**; validates the phone-as-camera route.
- Small OSS: [Alpyg/vrc_osc_tracker](https://github.com/Alpyg/vrc_osc_tracker) —
  MediaPipe pose → OSC hip/feet.
- No project named "Febbb/weiss" found on GitHub or the web — likely a misremembered
  name; closest matches are the OSC utilities above.

---

## 4. VRChat OSC Tracking Protocol

Primary sources: [official OSC Trackers docs](https://docs.vrchat.com/docs/osc-trackers),
[vrchat-community/vrc-oscquery-lib osc-trackers.md](https://github.com/vrchat-community/vrc-oscquery-lib/blob/main/osc-trackers.md),
[vrchat-community/osc](https://github.com/vrchat-community/osc) (MIT),
[FBT docs](https://docs.vrchat.com/docs/full-body-tracking).

**Protocol facts:**
- Addresses: `/tracking/trackers/{1..8}/position` and `/rotation`, plus
  `/tracking/trackers/head/position` and `/head/rotation`. Up to **8 trackers +
  head**; intended mapping: hip, chest, 2 feet, 2 knees, 2 elbows.
- Payload: **Vector3 (three floats)** each. Positions in meters, Unity
  left-handed space (+Y up). **Rotation = Euler angles in degrees, applied
  Z→X→Y to build the quaternion** — not a quaternion (common gotcha).
- **Head = alignment reference, not a real tracker**: head position hard-matched
  per frame (no smoothing) to avatar head bone root; head rotation drives yaw
  alignment which "slowly lerps" toward yours. A single (not repeated within
  300 ms) rotation message triggers a **one-time instant yaw snap**; streaming
  rotation resets a 10 s lerp window. Position-only, rotation-only, both, or
  neither — all valid per tracker.
- **Calibration UX**: in-game "Auto-center OSC Trackers" picks the two lowest-y
  trackers, centers under the head, guesses forward from feet (front/back
  ambiguous — repeated presses alternate). Full FBT calibration then runs in
  Quick Menu; tracker model "Tracker: System" for debugging.
- **Documented guidance**: sending *fewer* trackers (feet + hips) often tracks
  better because VRChat's IK compensates for errors; add chest/knees/elbows only
  when position/rotation is accurate and drift-free.
- **Limitations**: pure UDP/OSC — **no timestamps, no latency compensation, no
  ordering guarantees**; position applied raw per frame (your jitter goes
  straight to the avatar); yaw alignment is VRChat's, not yours; auto-center docs
  flagged out-of-date by community; max 8 body points.

**Driver route (OpenVR) vs driver-less OSC:**

| | OSC trackers | OpenVR virtual-tracker driver |
|---|---|---|
| Scope | VRChat only (PC **and standalone Quest**) | Every SteamVR app (Resonite, B&S, etc.) |
| Install | None (UDP to VRChat's OSC port) | Driver folder + `driver.vrdrivermanifest` into `SteamVR/drivers`, enable addon, "Manage Vive Trackers" roles |
| Prior art | SlimeVR built-in, ju1ce, Amethyst OSC plugin, PinoFBT | [SlimeVR-OpenVR-Driver](https://github.com/SlimeVR/SlimeVR-OpenVR-Driver) (C++), [gpsnmeajp/VirtualMotionTracker](https://github.com/gpsnmeajp/VirtualMotionTracker) (C++ driver + C# manager; **MIT**; receives poses **via OSC** and injects virtual trackers — cleanest template for a hybrid design), ju1ce's bundled driver, SteamVR `driver_null` for testing |
| Caveats | No timestamps; VRChat-space alignment via head tracker lerp | SteamVR must run; driver signing/manifest quirks; per-app tracker role setup |

---

## 5. Sensor Fusion / Drift Correction Techniques (SlimeVR internals)

- **Skeleton + FK**: tracker rotations map onto a configurable skeleton (user body
  proportions, [docs](https://docs.slimevr.dev/server/body-config.html));
  positions via forward kinematics + hip/leg solver; joint limits; recent releases
  added skating correction and floor clip ([docs](https://docs.slimevr.dev/common-issues.html)
  documents the user-facing toggles).
- **DriftCorrection (ZUPT-style)**: `server/src/main/java/dev/slimevr/automation/DriftCorrection.java`
  in [SlimeVR-Server](https://github.com/SlimeVR/SlimeVR-Server) — detects
  **foot-on-ground (zero-velocity) periods via accelerometer**, corrects
  accumulated yaw/position drift of affected trackers. Rationale
  ([issue #148](https://github.com/SlimeVR/SlimeVR-Server/issues/148)): ~99% of
  drift accrues *during movement*, so stationary detection is the correct gate.
  Community demos: "Toe Snap + Foot Plant".
- **Transfer to camera-based tracking** (analogues):
  - Stance phase from *low keypoint velocity + foot near floor* → gate slow
    correction of global yaw/hip position toward the camera frame (camera =
    drift-free but jittery; complementary).
  - Floor-plane constraint ("floor clip") against foot-slide.
  - Joint-limit clamping + body-proportion models to reject impossible poses.
- **Academic anchors** for camera+IMU/foot-contact fusion: von Marcard et al.
  (video + sparse IMU fusion, VIP line), Trumble et al. 2017 (multi-view video +
  IMU + **foot contact** for drift correction), Microsoft **IMUPoser**, open-source
  **HumanInertialPose**.

---

## 6. Multi-Camera / Depth-Camera Absolute Position

- **Kinect line dead; successor exists**: Azure Kinect DK discontinued 2023;
  **Orbbec Femto Bolt / Femto Mega** (Microsoft-licensed ToF) are API-compatible
  with the Kinect **Body Tracking SDK** — near drop-in for the Amethyst-style
  depth-skeleton approach. (LightBuzz commercial 90 FPS skeleton SDK alternative.)
- **iPhone ARKit body tracking**: strongest consumer "camera" position source —
  used by PinoFBT and Driver4VR mobile to send OSC FBT straight to Quest.
  Anchored to phone world frame; limited volume.
- **Monocular depth**: [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)
  (Apache-2.0, [site](https://depth-anything-v2.github.io)) — robust relative
  depth; **metric variants + known camera height/person height** needed for
  absolute meters. Sensible use: refine per-joint depth from RTMW3D, not primary
  position.
- **Multi-camera triangulation**: [FreeMoCap](https://github.com/freemocap/freemocap)
  ([freemocap.org](https://freemocap.org)) — open-source multi-webcam markerless
  mocap (~10.8k stars, active; pose via `skellytracker`, then triangulation,
  Blender export). **AGPL-3.0** — architecture reference only. Stanford's OpenCap
  (opencap.ai) is the research-grade equivalent.
- Single-camera RTMW3D fully in-browser ([EZ-MMLA](https://mmla.gse.harvard.edu/tools/rtmw3d))
  shows the compute budget for 3D whole-body is tiny — headroom for depth
  refinement + filtering on the same GPU frame budget.

---

## License Compatibility Summary

| Component | License | Verdict for an MIT/Apache project |
|---|---|---|
| ONNX Runtime | MIT | Safe |
| OpenVINO | Apache-2.0 | Safe |
| MediaPipe code + pose models | Apache-2.0 | Safe (runtime unusable on Windows GPU) |
| mmpose / RTMPose / RTMW3D weights, rtmlib, ViTPose, DWPose (+ONNX mirrors) | Apache-2.0 | Safe code; COCO-WholeBody-trained weights carry dataset non-commercial terms |
| Depth Anything V2 | Apache-2.0 | Safe |
| SlimeVR (server, firmware, driver) | MIT OR Apache-2.0 (dual) | Safe with attribution |
| ju1ce projects; VirtualMotionTracker; vrchat-community/osc | MIT | Safe |
| OpenSeeFace | BSD-2-Clause | Safe |
| **Amethyst / K2VR** | **GPL-3.0** | Reference only |
| **FreeMoCap** | **AGPL-3.0** | Reference only |
| **Ultralytics YOLO(-pose)** | **AGPL-3.0** | Avoid |
| Driver4VR, VSeeFace, Warudo, 3tene | Proprietary | Behavior reference only |

---

## Top 10 Takeaways for a New GPU-Accelerated Webcam FBT Project

1. **Build on RTMW3D (133 3D keypoints, Apache-2.0) via ONNX**, not MediaPipe.
   Practical SOTA one-pass 3D whole-body (≈56 mm MPJPE H3WB), ONNX on HF, runs
   in-browser — GPU headroom left. Use [rtmlib](https://github.com/Tau-J/rtmlib)
   as the reference for preprocessing/SimCC decoding.
2. **Do not rely on MediaPipe's Python runtime on Windows** — legacy Solutions
   officially dead ([#6041](https://github.com/google-ai-edge/mediapipe/issues/6041)),
   Tasks GPU delegate unsupported in desktop Python
   ([#4575](https://github.com/google-ai-edge/mediapipe/issues/4575),
   [#6216](https://github.com/google-ai-edge/mediapipe/issues/6216)). ONNX
   Runtime is the correct GPU path; BlazePose's hip-relative weak-depth landmarks
   are why ju1ce was "not the greatest".
3. **Pick execution providers per GPU vendor**: CUDA default (NVIDIA), TensorRT
   opt-in, DirectML (AMD/Intel — validate numerics), OpenVINO CPU fallback. One
   code path, all MIT/Apache.
4. **Ship both outputs eventually**: VRChat OSC (zero-install, standalone Quest)
   + OpenVR driver for all SteamVR apps. **VirtualMotionTracker (MIT)** is the
   cleanest OSC→OpenVR template; SlimeVR's driver is production-grade.
5. **Respect the OSC protocol's exact shape**: Euler degrees (Z,X,Y order), meters,
   left-handed +Y up; `/tracking/trackers/head` as alignment anchor (position
   hard-matched; yaw slow-lerps with instant snap on lone rotation). **No
   timestamps** — do your own latency compensation (≤ ~100 ms) and jitter
   filtering before sending.
6. **Send fewer trackers first** (feet + hips), then chest/knees/elbows as
   accuracy permits — VRChat's own documented guidance (IK masks error better
   than extra noisy points).
7. **Borrow SlimeVR's server-side ideas** (dual MIT/Apache): skeleton with user
   body proportions, joint limits, floor clip, **DriftCorrection foot-plant/ZUPT
   gate** — camera analog: stance = low keypoint velocity + foot-at-floor →
   re-anchor global yaw/hip to camera frame (complementary fusion).
8. **Solve absolute position explicitly**: monocular 3D is hip-relative. Anchor
   with camera intrinsics + mount height + user height; optionally refine with
   Depth-Anything-V2 metric depth, a second camera (reimplement FreeMoCap-style,
   don't copy), or depth camera (Orbbec Femto Bolt + Kinect BT SDK).
9. **Mind the licenses**: core stack MIT/Apache (ORT, rtmlib/RTMW3D/ViTPose/DWPose,
   SlimeVR, VMT, ju1ce). Hard avoid: Amethyst (GPL-3), FreeMoCap (AGPL-3),
   Ultralytics YOLO-pose (AGPL-3). Flag COCO-WholeBody non-commercial clause when
   redistributing weights.
10. **The niche is open**: beloved OSS reference dormant since May 2023 on a
    CPU-only legacy stack; community asks
    ["why were camera FBT projects abandoned?"](https://www.reddit.com/r/VRchat/comments/1vuwejl/why_were_open_source_camera_based_full_body)
    while the only active webcam option is closed and paid (Driver4VR v5.15
    "Heavy" GPU model proves demand). A modern RTMW3D-on-TensorRT/DirectML
    tracker with SlimeVR-style drift gating and dual OSC/OpenVR output has no
    open-source competitor today.
