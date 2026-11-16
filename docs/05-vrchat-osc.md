# 05 — VRChat OSC Trackers Protocol

Exact facts we must implement against. Primary sources: [VRChat OSC Trackers docs](https://docs.vrchat.com/docs/osc-trackers),
[vrchat-community/vrc-oscquery-lib `osc-trackers.md`](https://github.com/vrchat-community/vrc-oscquery-lib/blob/main/osc-trackers.md).
Raw survey notes: [`research/2026-11-16-sota-survey.md`](research/2026-11-16-sota-survey.md).

## Addresses & payload

```
/tracking/trackers/{1..8}/position   — 3 floats, meters
/tracking/trackers/{1..8}/rotation   — 3 floats, Euler DEGREES, applied Z→X→Y to build the quaternion
/tracking/trackers/head/position     — alignment reference
/tracking/trackers/head/rotation     — alignment reference
```

- Up to **8 body trackers + head**. Intended mapping: hip, chest, 2 feet, 2 knees,
  2 elbows — our 6 (hip, chest, feet×2, knees×2) fit exactly.
- Space: **Unity left-handed, +Y up** — mind chirality conversions from our
  right-handed math (ju1ce's partial `-z`-only flip is a documented trap; do a
  proper basis change once, in one place, tested).
- Rotation is **Euler angles in degrees**, NOT a quaternion, order Z then X then Y.
  The prototype shipped an empirically-derived Euler reorder — ours gets a unit
  test round-tripping quaternion→euler→quaternion against VRChat's convention.
- You may send position-only, rotation-only, both, or neither per tracker.

## Head channel semantics (the anchor)

- Head **position** is hard-matched (no smoothing) to the avatar head bone root
  every frame it arrives.
- Head **rotation** drives yaw alignment: streaming rotations → VRChat's yaw
  "slowly lerps" toward yours; a rotation message **not repeated within 300 ms**
  triggers a **one-time instant yaw snap**; the lerp window is ~10 s.
- Practical use for us: without a SteamVR round-trip we can still publish a head
  channel (position unknown / zeros is what the prototype did — but see the
  anchoring discussion in [07](07-drift-and-fusion.md); a better option is
  feeding an approximate head estimate or only using head rotation).

## Calibration UX (in-game, client-side)

- "Auto-center OSC Trackers" picks the **two lowest-y trackers**, centers them
  under the head, guesses forward from the feet (front/back ambiguous — repeated
  presses alternate). Then normal FBT calibration in Quick Menu.
- Tracker model "Tracker: System" is the debug view.

## Documented guidance & limits

- **"Fewer trackers track better"** — VRChat IK masks error better than extra
  noisy points; docs recommend feet+hips first, chest/knees/elbows only when
  accurate and drift-free. (Our 6 is a considered middle — decision D5.)
- **Pure UDP/OSC: no timestamps, no ordering guarantees, no latency compensation.**
  All jitter smoothing and latency compensation is sender-side — that's us
  (One Euro + timestamps + camera-latency offset, [04](04-inference-runtime.md)).
- Positions are applied raw per frame — our shake goes straight to the avatar.
- Docs' auto-center section flagged out-of-date by the community; verify behavior
  on current build during implementation.

## Sender implementation notes

- `python-osc` (MIT) like the prototype, or raw UDP — bundles are not required;
  messages with `IMMEDIATELY` timetag were used by ju1ce; plain messages are fine.
- Send rate = inference rate; coalesce to ≤ 1 bundle per frame.
- Target: `127.0.0.1:9000` for PC VRChat; the Quest's LAN IP for standalone
  (config in web UI; prototype's webui-from-Quest-browser pattern, D8).
- Keep-alive: none needed; consider stopping send when no pose detected for N s
  so VRChat drops to normal tracking gracefully.
