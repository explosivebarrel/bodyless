# 02 — Landscape: Existing Solutions & License Map

Survey compiled 2026-11-16 from primary sources. Raw details + all URLs:
[`research/2026-11-16-sota-survey.md`](research/2026-11-16-sota-survey.md).

## The niche

Camera-based OSS FBT is effectively abandoned: ju1ce (the beloved reference) went
dormant May 2023 on a CPU-only legacy stack; community threads ask
["why were open source camera FBT projects abandoned?"](https://www.reddit.com/r/VRchat/comments/1vuwejl/why_were_open_source_camera_based_full_body)
The only actively developed webcam option is closed and paid (Driver4VR v5.15 ships
a "Heavy" GPU AI pose model — commercial proof of demand). **A modern open webcam
tracker has no direct competitor today.**

## Projects

### Directly relevant (webcam/camera → VR)

| Project | What it does | Stack | License | Status / borrow policy |
|---|---|---|---|---|
| [ju1ce/Mediapipe-VR-Fullbody-Tracking](https://github.com/ju1ce/Mediapipe-VR-Fullbody-Tracking) | Webcam → 3 trackers → SteamVR driver + OSC | Python, legacy MediaPipe, bundled C++ driver ("apriltagtrackers", named pipe `ApriltagPipeIn`) | MIT | Dormant (v0.7-beta, 2023-05). Our direct ancestor; full internals in [`research/…-ju1ce-internals.md`](research/2026-11-16-ju1ce-internals.md). Code/patterns may be adapted. |
| [Driver4VR](https://www.driver4vr.com) | Paid webcam FBT, Kinect, Android app | Closed | Proprietary | Active (v5.15 "Heavy" GPU model, 90 Hz). Behavior reference only. |
| [PinoFBT](https://apps.apple.com) (App/Play Store) | iPhone ARKit body → OSC direct to Quest | Closed | Proprietary | Validates phone-as-camera + OSC-to-Quest route. |

### Reference architectures

| Project | What it is | Why it matters to us | License |
|---|---|---|---|
| [SlimeVR](https://github.com/SlimeVR/SlimeVR-Server) (~1.1k★, very active) | IMU tracker ecosystem: Kotlin server, virtual skeleton + FK, drift correction, outputs SteamVR/OSC/VMC/BVH | The **server-side skeleton/IK/drift-correction architecture** is the blueprint; auto body-proportion calibration; web GUI pattern | **MIT OR Apache-2.0 (dual)** — safest to borrow from, with attribution |
| [SlimeVR-OpenVR-Driver](https://github.com/SlimeVR/SlimeVR-OpenVR-Driver) | C++ SteamVR driver for virtual trackers | Phase-2 driver reference | MIT/Apache dual |
| [gpsnmeajp/VirtualMotionTracker](https://github.com/gpsnmeajp/VirtualMotionTracker) | C++ OpenVR driver + C# manager that receives poses **via OSC** and injects virtual trackers | **Cleanest template for our phase-2 "OSC → SteamVR" bridge** | MIT |
| [Amethyst (K2VR)](https://github.com/KinectToVR/Amethyst-Releases) | C#/.NET, MEF plugin system, Kinect/PSMove/owoTrack inputs, OSC output plugin; 2.0 TP shipped 2025-10 | Plugin architecture reference | **GPL-3.0 — reference only, never copy code** |
| [FreeMoCap](https://github.com/freemocap/freemocap) (~10.8k★) | Multi-webcam markerless mocap, triangulation | Multi-camera math reference (phase-3 candidate) | **AGPL-3.0 — reference only** |
| [owoTrack](https://github.com/abb128/owotrackvrsyncmobile) | Phone IMU → UDP in SlimeVR protocol | Shows how cheap speaking SlimeVR protocol is (future IMU-hybrid input) | (permissive, per repo) |
| [moslime/mocopi-reverse-engineering](https://github.com/moslime/mocopi-reverse-engineering) | BLE protocol RE of Sony mocopi pucks (BMI270, 50 Hz) | Publicly documented RE — our policy allows this class of source; IMU-hybrid future | No license file — read-only reference |
| [Alpyg/vrc_osc_tracker](https://github.com/Alpyg/vrc_osc_tracker) | Tiny MediaPipe→OSC hip/feet | Confirms minimal OSC tracker shape | (permissive) |

### VTuber tools (pipeline references, closed)

- **VSeeFace** / [OpenSeeFace](https://github.com/emilianavt/OpenSeeFace) (BSD-2):
  ONNX-on-CPU 30–60 FPS face tracking with speed/accuracy presets — good example
  of ONNX app engineering + VMC interop. Face only.
- **Warudo** ([docs](https://docs.warudo.app/docs/mocap/overview)): MediaPipe
  Holistic webcam body — "upper-body-ish" quality bar to beat.

## License map for our stack

| Component | License | Verdict |
|---|---|---|
| ONNX Runtime, OpenCV, numpy, scipy, python-osc | MIT/BSD | Safe |
| rtmlib, RTMPose/RTMW3D, ViTPose, DWPose code | Apache-2.0 | Safe |
| RTMW3D/RTMPose **weights** (COCO-WholeBody-trained) | Apache-2.0 code; dataset terms non-commercial | Fine for a personal/free tool; **flag in README if redistributing weights** |
| MediaPipe code & models | Apache-2.0 | Safe but runtime unusable for GPU on Windows ([03](03-pose-models.md)) |
| SlimeVR (server/firmware/driver) | MIT OR Apache-2.0 | Safe to adapt with attribution |
| ju1ce projects, VirtualMotionTracker, vrchat-community/osc | MIT | Safe |
| OpenSeeFace | BSD-2-Clause | Safe |
| **Amethyst (GPL-3.0), FreeMoCap (AGPL-3.0), Ultralytics YOLO-pose (AGPL-3.0)** | GPL family | **Reference only — no code copying, no YOLO-pose dependency** |
| Driver4VR, VSeeFace, Warudo, 3tene | Proprietary | Behavior reference only |

## Policy on "closed repos gone public"

Only two classes of sources are used: (a) open-source licenses, (b) public
reverse-engineering write-ups (mocopi). Leaked proprietary source code is out of
scope regardless of availability (decision D7).
