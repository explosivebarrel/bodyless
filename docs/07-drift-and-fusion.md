# 07 — Absolute Position, Drift & Future Fusion

The genuinely hard problems, separated from plumbing. v1 ships honest
approximations; each section lists the phase-2/3 upgrade path.

## The core problem: monocular 3D is hip-relative

RTMW3D (like BlazePose before it) predicts keypoints **relative to the hip**,
in model-scaled meters-ish units. The avatar needs trackers in **world space**.
So every frame we must solve: where is the hip in the room?

Contributing signals:
1. **2D image position** of the person (pixel bbox) — absolute in camera space.
2. **Camera intrinsics + mount geometry** (height, tilt, focal from EXIF/calib).
3. **Person height prior** (configured) — scale fix.
4. **OSC head channel** (05) — VRChat hard-matches head position; but we don't
   know the user's real head position without a SteamVR round-trip…

### v1 approach (pragmatic, prototype-informed)

- Assume fixed camera mount (user scenario: standing spot, D-scenario in 00).
  Calibrate once: camera yaw/tilt/height via "stand on mark, look at camera".
- Hip world position = project 2D hip pixel + estimated depth from body-height
  scale; refine with the model's own hip-relative skeleton for *pose* (limb
  positions) — i.e., camera anchors the root, model shapes the limbs.
- The prototype anchored skeleton-neck to HMD pose via its SteamVR driver
  (`offset = pose3d[neck] − (hmd_pos + hmd_rot·neck_offset)` — see
  research/ju1ce-internals). **OSC-only has no HMD pose**; the honest v1 answer
  is the camera-anchored root above. Phase-2 OpenVR driver brings the HMD anchor
  back for room-scale.

## Jitter & filtering

- One Euro filter (position, per-keypoint low-freq baseline + adaptive) — the
  standard for pointer/mocap; negligible lag vs moving average (prototype's
  window approach added 0.3–0.7 s of mush — its own README admits it).
- Rotations: slerp with adaptive alpha; never Euler-lerp (gimbal seams).
- Filter AFTER world-solve (filtering hip-relative coords then re-anchoring
  smears the anchor correction).

## Foot contact / ZUPT gating (borrowed concept, camera edition)

SlimeVR's DriftCorrection (server, `automation/DriftCorrection.java`) corrects
accumulated drift only during detected **foot-on-ground** periods — ~99% of
IMU drift accrues during movement, so stationary phases are the correct gate
([SlimeVR#148](https://github.com/SlimeVR/SlimeVR-Server/issues/148)).

Camera analog — detect stance when: foot keypoint velocity < ε **and** foot
world height ≈ floor. During stance:
- pin foot position (kills skate/float at rest),
- optionally re-fit the floor plane (running least squares),
- update global yaw/hip anchor slowly toward the camera-frame estimate
  (camera = absolute but jittery; complementary fusion).

Floor clip: clamp foot height to the fitted floor minus foot thickness when
in stance (SlimeVR ships exactly this user-facing toggle — proof it's needed).

## Why "no drift" claims need care

Camera tracking has **no accumulating drift** (each frame is absolute in camera
space) — the enemies are **jitter, latency, and occlusion** (turn sideways/back
and keypoints degrade). Mitigations v1: keep full body in frame guidance, ultrawide
camera FOV already in the reference chain (00), phase-2 IMU hybrid below covers
rotation-away cases.

## Phase 2/3 upgrade paths

| Option | What it buys | Cost | Source/inspiration |
|---|---|---|---|
| **OpenVR driver (OSC-fed)** | HMD-anchored world solve (real fix for anchoring), all SteamVR apps | C++ driver work | VirtualMotionTracker (MIT) template; SlimeVR driver |
| **Cheap IMU on feet/hips** (DIY ESP32+BNO085, or owoTrack phones) | Robust orientation when camera occluded; true sensor-fusion project | ~$15-25/tracker DIY | SlimeVR firmware (MIT/Apache); owoTrack protocol |
| **DIY ToF on foot** (VL53L5CX, 8×8 zones, ~$10) | Hard foot-contact/height signal independent of vision | solder + firmware | earlier project discussions; ZUPT gate upgrade |
| **Depth Anything V2** metric depth | better per-joint depth than height-prior scale | extra GPU pass; metric calibration needed | Apache-2.0; use to refine, not to anchor |
| **2nd camera / stereo** | true absolute depth | calibration + matching | FreeMoCap math (AGPL — reimplement, don't copy) |
| **Depth camera** (Orbbec Femto Bolt = Kinect BT SDK successor) | turnkey skeleton+depth | $$$ — against project budget | Amethyst approach |

## Experiments backlog (ordered)

1. E1: hip world-position error vs ground truth (tape measure + recorded clips)
   for the v1 anchor — establishes the honesty baseline.
2. E2: ZUPT gate on/off A-B on skate/float at rest (recorded clips, blind pick).
3. E3: One Euro params sweep (still vs slow vs fast motion).
4. E4 (later): feed prototype's SteamVR HMD pose into our anchor offline to
   quantify what the phase-2 driver buys.
