# Research: ju1ce/Mediapipe-VR-Fullbody-Tracking v0.7-beta — Full Internals

Raw research report, 2026-11-16. Source analyzed: local snapshot at
`X:\Games\VRCHAT_TOOLS\BodyTracking\mediapipe-v0.7-beta-src` (= GitHub tag v0.7-beta).
Previously analyzed in-session (mediapipepose.py, helpers.py, parameters.py,
init_gui.py); this report covers the rest. Kept verbatim as reference data.

---

## File inventory (beyond the 4 previously analyzed files)

`bin/backends.py`, `bin/inference_gui.py`, `bin/webui.py`, `bin/templates/index.html`,
`bin/templates/index – kopija.html` (dead leftover), `bin/tests/pipetest.py`,
`bin/mediapipepose.spec`, `bin/mediapipepose_linux.spec`, `bin/__init__.py` (empty),
`.github/workflows/python.yml`, `install_libraries.bat`, `mediapipepose.bat`,
`pipetest.bat`, `requirements.txt`, `bin/requirements.txt`. Runtime artifacts
`params.p` / `saved_params.json` at root (gitignored, generated). **No
`driver_files/` in source** — the SteamVR driver ships only in the release zip
(`/driver_files/install_driver.exe`, addon name "apriltagtrackers"); compiled C++
from the author's AprilTag-Trackers lineage — hence the pipe name `ApriltagPipeIn`.

---

## 1. bin/backends.py (233 lines) — FULL detail

### Common abstract base

```python
class Backend(ABC):
    @abstractmethod def onparamchanged(self, params): ...
    @abstractmethod def connect(self, params): ...
    @abstractmethod def updatepose(self, params, pose3d, rots, hand_rots): ...
    @abstractmethod def disconnect(self): ...
```

`DummyBackend`: all four methods `pass`.

### SteamVRBackend

**Transport** (from helpers.py, quoted here because backends depends on it) —
synchronous request/response over a named pipe, one open/write/read/close per message:

```python
pipe = open(r'\\.\pipe\ApriltagPipeIn', 'rb+', buffering=0)   # Windows
some_data = str.encode(text); some_data += b'\0'
pipe.write(some_data); resp = pipe.read(1024); pipe.close()
# Linux: socket.AF_UNIX, SOCK_SEQPACKET, connect("/tmp/ApriltagPipeIn"), same b'\0' terminator, recv(1024)
```

No handshake; the first write is the command. Any exception returns `["error"]`;
the wrapper `sendToSteamVR(text, num_tries=10, wait_time=0.1)` retries up to 10×
at 0.1 s and returns None on final failure. Responses are space-split token arrays.

**onparamchanged:**

```python
resp = sendToSteamVR(f"settings 50 {params.smoothing} {params.additional_smoothing}")
```

Magic constant `50` (window/ms, undocumented). Smoothing lives in the DRIVER on
this path — Python does none.

**connect:**
- `numtrackers = sendToSteamVR("numtrackers")`; parse `int(numtrackers[2])` — the
  count sits at token index 2 (reply ≥3 tokens). Avoids re-adding trackers on
  program restart while driver still has them.
- Tracker count: `totaltrackers = 23 if params.preview_skeleton else 3`; `5` if
  `params.use_hands`; `-1` if `params.ignore_hip`.
- Roles:

```python
roles = ["TrackerRole_Waist", "TrackerRole_RightFoot", "TrackerRole_LeftFoot"]
# del roles[0] if ignore_hip and not preview_skeleton
# append two "TrackerRole_Handed" if use_hands; pad with "None" up to totaltrackers
```

- Add command:

```python
resp = sendToSteamVR(f"addtracker MPTracker{i} {roles[i]}")   # for i in range(numtrackers, totaltrackers)
```

- Then the same `settings 50 …` message again.

**updatepose (per frame):**
1. HMD pose: `array = sendToSteamVR("getdevicepose 0")` (device 0 = HMD). Requires
   `len(array) >= 10`. Parse:

```python
headsetpos = [float(array[3]), float(array[4]), float(array[5])]
headsetrot = R.from_quat([float(array[7]), float(array[8]), float(array[9]), float(array[6])])
```

   tokens 3–5 = position xyz; tokens 6–9 = quaternion **w first** (reordered to
   scipy x,y,z,w).
2. `neckoffset = headsetrot.apply(params.hmd_to_neck_offset)` — comment: "the neck
   position seems to be the best point to allign to, as its well defined on the
   skeleton (unlike the eyes/nose, which jump around)".
3. If `params.recalibrate`: only prints `"INFO: frame to recalibrate"` and returns
   True — sends nothing that frame. Actual calibration happens in the GUI thread
   (autocalibrate), which then clears the flag.
4. Else:

```python
pose3d = pose3d * params.posescale
offset = pose3d[7] - (headsetpos + neckoffset)     # joint 7 = neck; align skeleton neck to HMD neck
```

5. Joint→tracker mapping as `(joint_index, tracker_index)`: `[(0,1),(5,2),(6,0)]`
   → joints 0/5 = the two feet (→ trackers 1/2 = RightFoot/LeftFoot roles),
   joint 6 = hips (→ tracker 0 = Waist). `ignore_hip` → only `[(0,1),(5,2)]`.
6. Per-tracker update:

```python
sendToSteamVR(f"updatepose {i[1]} {joint[0]} {joint[1]} {joint[2]} {rots[i[1]][3]} {rots[i[1]][0]} {rots[i[1]][1]} {rots[i[1]][2]} {params.camera_latency} 0.8")
```

   Format: `updatepose <trackerid> <x> <y> <z> <qw> <qx> <qy> <qz> <camera_latency> 0.8`
   — quaternion w-first (source rots are x,y,z,w numpy quats); trailing constant
   `0.8` (undocumented; likely confidence/extrapolation weight).
7. Hands (SteamVR only): joints 10 (left hand) / 15 (right), tracker index shifted
   by numadded (3, or 2 with ignore_hip).
8. `preview_skeleton`: all 23 joints, identity rotation, z lifted by −2 m:
   `updatepose {i} {x} {y} {z-2} 1 0 0 0 {camera_latency} 0.8`.
9. `disconnect()` is a no-op — trackers persist in the driver until SteamVR restarts.

### VRChatOSCBackend

**connect:** `self.client = udp_client.UDPClient(params.backend_ip, params.backend_port)`
(fallback `("127.0.0.1", 9000)`).

**Exact OSC addresses:**

```python
builder = osc_message_builder.OscMessageBuilder(address=f"/tracking/trackers/{name}/{position_or_rotation}")
# 3 float args (x, y, z); rotation = Euler degrees
```

Bundle: `OscBundleBuilder(osc_bundle_builder.IMMEDIATELY)`; the first tracker
entry is `{"name": "head", "position": [0,0,0]}` and gets **position only**
(`/tracking/trackers/head/position` zeros, every frame); every subsequent tracker
gets both `/tracking/trackers/<id>/position` and `/tracking/trackers/<id>/rotation`.

**updatepose:**
- Backend-side exponential smoothing (OSC path does NOT use the driver settings):

```python
pose3d = self.prev_pose3d*params.additional_smoothing + pose3d*(1-params.additional_smoothing)
self.prev_pose3d = pose3d      # prev init: np.zeros((29,3))
```

- HMD faked at origin, identity rotation; then the same neck math:
  `offset = pose3d[7] - (headsetpos+neckoffset)` — skeleton pinned to world origin
  + static neck offset; no live HMD data.
- Coordinate conversion — only Z is flipped (X/Y flips commented out):

```python
position[2] = -position[2]
#position[0] = -position[0]; position[1] = -position[1]   <- commented out
rotation = R.from_quat(rots[i[1]]).as_euler("zxy", degrees=True)
rotation = [ -rotation[1], -rotation[2], rotation[0] ]    # "mirror the rotation, as we mirrored the positions"
#rotation *= R.from_euler('ZY', [ 180, -90 ], degrees=True)  <- commented-out alternative
```

- Tracker naming: same `[(0,1),(5,2),(6,0)]` tuples → OSC ids **"1" (hips), "2",
  "3" (feet)** (name = `i[1]+1`); ignore_hip → only 2/3. In-code comment: *"left
  foot should be position 0 and rotation 1, but for osc, the rotations got switched
  at some point so its (0,2)"* — historical quirk.
- Hands: `# Sending hand trackers unsupported` → pass. Skeleton preview: pass.
- Sends only when `len(trackers) > 1`.
- `recalibrate`: prints, skips sending — OSC has no HMD, so yaw/scale autocalibration
  impossible (only tilt works, done in GUI).

---

## 2. bin/inference_gui.py

Tkinter (`tk` + `ttk`), single `InferenceWindow(tk.Frame)`; entry
`make_inference_gui(_params)` → `root.mainloop()`. Back-reference `params.gui = self`
(author: "uhh is this a good idea?").

Runtime controls:
- Rotation calibration: checkboxes `calib_rot`, `flip`; Y slider −40..400 (tick 60)
  with ±1 `<`/`>` buttons via `rot_y_var.trace_add('write')` → `params.rot_change_y`.
- Tilt: checkbox `calib_tilt`; X slider 0..180 (tick 15), Z slider 90..270 (tick 30).
- Scale: checkbox `calib_scale`; slider 0.5..2.0 res 0.01 → `params.change_scale`.
- Buttons: "Recalibrate" → `autocalibrate()`; "Pause/Unpause"; "Press to exit"
  (also `WM_DELETE_WINDOW`).
- Advanced-only: Profile 1/2 smoothing-window entries, camera latency entry,
  HMD→neck offset (3 floats + Update), additional smoothing entries + Disable
  button, image rotation radios 0/90/180/270 + Mirror checkbox, "Log frametimes".

**`autocalibrate()` math (the heart of calibration):**
- SteamVR backend (id 1): pulls HMD pose via `sendToSteamVR("getdevicepose 0")`
  (same parsing).
- Tilt (no SteamVR needed), mutating the shared current frame `params.pose3d_og`:

```python
feet_middle = (self.params.pose3d_og[0] + self.params.pose3d_og[5])/2
value = np.arctan2(feet_middle[0], -feet_middle[1]) * 57.295779513     # roll (z)
self.params.rot_change_z(-value+180)
for j in range(...): self.params.pose3d_og[j] = self.params.global_rot_z.apply(self.params.pose3d_og[j])
value = np.arctan2(feet_middle[2], -feet_middle[1]) * 57.295779513     # pitch (x)
self.params.rot_change_x(value+90)
# then global_rot_x applied the same way; prints pre/post angles
```

- Yaw (SteamVR only): align feet axis to HMD yaw:

```python
feet_rot = pose3d_og[0] - pose3d_og[5]
value = np.arctan2(feet_rot[0], feet_rot[2])
value_hmd = np.arctan2(headsetrot.as_matrix()[0][0], headsetrot.as_matrix()[2][0])
value = -(value - value_hmd)
self.params.rot_change_y(value * 57.295779513)
```

- Scale (SteamVR only): `self.params.posescale = headsetpos[1]/skelSize[1]` where
  `skelSize = np.max(pose3d_og, axis=0) - np.min(pose3d_og, axis=0)` — HMD height
  above floor ÷ skeleton bounding height (assumes SteamVR floor calibrated).
- Ends `params.recalibrate = False`. No pose → try/except prints "INFO: No pose
  detected, try to autocalibrate again."

---

## 3. bin/webui.py + templates

Flask app for calibration from the Quest browser. `start_webui(param)` stashes
params in a module global, `app.run(host="0.0.0.0")` — port 5000, all interfaces,
**no auth**.

Endpoints:
- `GET /` → `render_template('index.html', name="there", smooth=np.round(params.additional_smoothing,2))`
- `POST /smoothing` — form `action` in `{"<<": -10, "<": -1, ">": 1, ">>": 10}` →
  `newvalue = additional_smoothing + 0.1*option`, else `float(request.form["value"])`;
  clipped 0..1; `params.change_additional_smoothing(newvalue, paramid=1)`.
- `POST /roty|/rotx|/rotz` — adds the option multiplier directly to the euler.
- `POST /scale` — `change = option/100` added to posescale.
- `POST /autocalib` — `params.gui.autocalibrate()` (Tkinter object called from
  the **Flask thread**).

`templates/index.html`: plain HTML, big touch buttons (200×50 / 400×50) —
rotY/rotX/rotZ/scale sections, Autocalibrate, smoothing box. `index – kopija.html`
is an unused JS slider demo leftover.

---

## 4. bin/tests/pipetest.py

Manual driver-protocol exerciser, not a unit test (no pytest/unittest; `main()`
starts with `sendToSteamVR("settings 5 2")` + `assert 0` — everything below is
dead/reference code). Contains a duplicate `sendToSteamVR` that **omits the
`b'\0'` terminator**. Dead code demos the raw protocol: `numtrackers` + parse,
`addtracker`, `getdevicepose 0`, and a poll loop sending
`f"updatepose {0} {pos[0]} {pos[1]} {pos[2]} 1 0 0 0 0 0.8"` with a hardcoded
neck offset example. No automated tests exist in the project.

---

## 5. CI + PyInstaller specs

- `.github/workflows/python.yml`: push/PR to main; windows-latest + ubuntu-latest;
  `actions/setup-python@v4` with **Python 3.10.8 x64**; `pip install -r requirements.txt`;
  `pyinstaller bin/mediapipepose.spec` (win) / `_linux.spec`; artifact upload.
  Commented-out Nuitka alternative.
- Specs: one-directory build, `console=True`, UPX on, CI-only hardcoded data path:

```python
datas=[('C:/hostedtoolcache/windows/Python/3.10.8/x64/lib/site-packages/mediapipe/modules','mediapipe/modules')]
# linux spec: '/opt/hostedtoolcache/Python/3.10.8/x64/...'
```

  so mediapipe models are bundled manually; local builds require editing paths.

---

## 6. Batch files & requirements

- `install_libraries.bat` — expects a portable Python layout (`python\python.exe
  python\get-pip.py`) not in the repo; installs numpy, opencv-python, scipy,
  **`turtle`** (broken pip package — stdlib; this install fails), mediapipe.
- `mediapipepose.bat` — `python\python.exe bin\mediapipepose.py` + pause.
- `pipetest.bat` — points to nonexistent `bin\pipetest.py` (file is at `bin\tests\`).
- Root `requirements.txt` (CI): opencv-python, numpy, scipy, mediapipe, python-osc,
  pyinstaller, flask — **no version pins**.
- `bin/requirements.txt`: opencv-python, numpy, scipy, mediapipe, flask — stale
  (missing python-osc/pyinstaller).
- `.gitignore` root: `env\`, `*params.p`, `*saved_params.json`. bin/: pycache,
  movenet_model*, checkpoint*, params/saved files, build dirs, `*.json`, `*.zip`.

---

## 7. driver_files

Not in the source tree. The SteamVR driver (ApriltagPipeIn pipe server, tracker
device, install_driver.exe) is a compiled binary distributed only in the release
zip. A replacement project either reuses that driver (pipe protocol above) or
reimplements it.

---

## Gotchas worth documenting (13)

1. **Quaternion order differs by direction**: `getdevicepose` reply is w-first
   (token 6 = w), `updatepose` expects w-first too (`rots[i][3]` first). Wrong
   order silently mirrors rotations.
2. **OSC coordinate flip is partial**: only `position[2] = -position[2]` active;
   X/Y negations commented out. Rotation "mirrored" via Euler reorder
   `[-rot_zxy[1], -rot_zxy[2], rot_zxy[0]]` — fragile, empirical.
3. **Smoothing in different places per backend**: SteamVR → driver via
   `settings 50 <s> <as>` (magic 50); OSC → exponential lerp inside backend,
   seeded from zeros, so first frames after connect pull toward origin.
4. **`updatepose` trailing constant 0.8** after camera_latency (likely confidence/
   extrapolation weight); skeleton preview hardcodes −2 m z and identity quats.
5. **Neck-offset anchoring**: world = `pose3d[7](neck) − (HMD pos + HMD rot·offset)`;
   joint 7 must be the neck in any replacement skeleton. OSC mode pins avatar to
   world origin — cannot follow the player; yaw/scale calib are SteamVR-only.
6. **Recalibrate flag semantics**: while set, updatepose sends nothing (both
   backends); GUI autocalibrate does math on shared latest frame (mutating in
   place, cumulatively applying rotations) then clears the flag.
7. **Thread-safety holes**: webui calls Tkinter `autocalibrate()` from the Flask
   thread; inference thread reads/writes same params/pose3d_og; no locks; Tkinter
   isn't thread-safe; `params.gui = self` back-reference compounds it.
8. **Tracker mapping quirk**: `[(0,1),(5,2),(6,0)]` = hips→0 (Waist), joint0→1
   (RightFoot), joint5→2 (LeftFoot); code comment admits foot indices were
   historically switched. OSC ids = `i[1]+1` → 1/2/3. Hands SteamVR-only
   (TrackerRole_Handed ×2, joints 10/15); OSC hands/preview are no-ops.
9. **Pipe protocol fragility**: one connection per message, null-terminated ASCII,
   in-band "error" token → 10×0.1 s retries → None → callers shutdown().
   `numtrackers` count parsed from token 2; `getdevicepose` needs ≥10 tokens.
10. **`disconnect()` no-op for SteamVR** — trackers persist; `numtrackers` at
    connect prevents duplicates; removing requires SteamVR restart.
11. **Build/tooling quirks**: PyInstaller specs hardcode CI host paths; zero
    version pins; bat pip-installs `turtle` (broken); `pipetest.bat` broken path;
    `index – kopija.html` dead file.
12. **Web UI binds 0.0.0.0 with no authentication** — anyone on LAN can retune/
    autocalibrate the tracking.
13. **Scale calibration** divides HMD height by skeleton bounding-box height —
    depends on current pose spanning body height; order: roll → pitch → yaw →
    scale (tilt not divided out before yaw).
