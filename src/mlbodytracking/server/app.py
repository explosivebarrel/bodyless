"""Web UI backend: camera preview (MJPEG) + status API.

The UI is deliberately decoupled (plain HTTP for now, WebSockets when controls
arrive): a pretty frontend and a desktop WebView shell can be added later
without touching the pipeline (decision D8 in docs/00-START-HERE.md).
"""

import time

import cv2
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>MLBodyTracking</title>
<style>
 body{background:#111;color:#ddd;font:14px/1.5 system-ui,sans-serif;margin:0;display:flex;flex-direction:column;align-items:center}
 h1{font-size:16px;margin:12px}
 img{max-width:min(96vw,960px);border:1px solid #333;border-radius:6px;background:#000}
 #status{margin:8px;color:#8f8}
 #row{display:flex;gap:16px;align-items:flex-start;margin:8px}
 button{background:#2a6;color:#fff;border:0;border-radius:6px;padding:8px 12px;margin:4px;cursor:pointer;font-size:13px}
 button:hover{background:#3c8}
 #calibmsg{color:#fa0;margin-top:6px;white-space:pre-line}
 canvas{background:#181818;border:1px solid #333;border-radius:6px}
 .hint{color:#888;font-size:12px;max-width:300px}
</style></head><body>
<h1>MLBodyTracking &mdash; camera preview</h1>
<img id="cam" alt="camera">
<div id="status">connecting&hellip;</div>
<div style="margin:8px">
  Camera capture: requested <span id="resreq"></span> · actual <span id="resact"></span>
  <input id="resw" type="number" step="2" min="160" style="width:70px;background:#222;color:#ddd;border:1px solid #444;border-radius:4px;padding:3px">
  &times;
  <input id="resh" type="number" step="2" min="120" style="width:70px;background:#222;color:#ddd;border:1px solid #444;border-radius:4px;padding:3px">
  <button onclick="applyRes()">Apply</button>
  <span class="hint">live reopen; scrcpy/OBS side must match the aspect</span>
</div>
<div id="row">
 <div>
  <div style="margin-bottom:6px">Anthropometry <span class="hint">(your real height — used for depth and scale)</span></div>
  <div style="margin-bottom:8px">
   height, m: <input id="height" type="number" step="0.01" min="1.2" max="2.2"
    style="width:60px;background:#222;color:#ddd;border:1px solid #444;border-radius:4px;padding:3px">
   <button onclick="setHeight()">Set</button>
  </div>
  <div style="margin-bottom:6px">Calibration <span class="hint">(stand straight, facing camera, whole body in frame)</span></div>
  <button onclick="calib('scale')">Calibrate scale<br>(standing)</button>
  <button onclick="calib('yaw')">Calibrate yaw</button>
  <button onclick="calib('reset')">Reset</button>
  <button onclick="reloadCfg()">Reload<br>config.json</button>
  <div id="calibmsg"></div>
 </div>
 <div>
  <canvas id="top" width="360" height="330"></canvas>
  <div class="hint">Isometric view (meters). Camera icon = the real camera;
  floor grid = 0.5 m. The skeleton must sit ON your body geometry.</div>
  <label style="font-size:13px"><input type="checkbox" id="mirr" onchange="setMirror(this.checked)"> mirror video (if left/right are swapped)</label>
 </div>
</div>
<div id="row">
 <div>
  <div style="margin-bottom:6px">Anthropometry <span class="hint">(T-pose: stand facing the camera, arms horizontal, hold ~1.5 s)</span></div>
  <button onclick="fetch('/api/anthro/measure',{method:'POST'}).then(r=&gt;r.json()).then(j=&gt;msg('measuring: stand in T-pose…'))">Measure T-pose</button>
  <button onclick="fetch('/api/anthro/reset',{method:'POST'}).then(r=&gt;r.json()).then(j=&gt;msg(JSON.stringify(j)))">Reset to priors</button>
  <div id="anthrostatus" style="margin:6px;color:#8af"></div>
  <div id="anthrotable" style="font-size:13px"></div>
  <button onclick="saveAnthroManual()">Save manual values</button>
  <div id="anthromsg" style="color:#fa0"></div>
 </div>
 <div>
  <div style="margin-bottom:6px">Debug</div>
  <button onclick="fetch('/api/debug/pattern',{method:'POST'}).then(r=&gt;r.json()).then(j=&gt;msg('OSC test pattern '+j.pattern_s+'s &mdash; watch VRChat'))">OSC test pattern</button>
  <button id="recbtn" onclick="toggleRec()">Record: off</button>
  <div class="hint">Test pattern moves the trackers synthetically &mdash;
  if VRChat shows the motion, the OSC chain works and any remaining issue
  is in the solve stage.</div>
 </div>
 <div>
  <canvas id="charts" width="420" height="150"></canvas>
  <div class="hint">body_score · trackers_sent · hip_z (last ~4 min)</div>
 </div>
</div>
<script>
let down = false;
function setStream(){
  document.getElementById('cam').src = '/video.mjpeg?ts=' + Date.now();
}
document.getElementById('cam').onerror = () => {
  down = true;
  document.getElementById('status').textContent = 'server down — reconnecting…';
  setTimeout(setStream, 2000);
};
async function poll(){
  try{
    const r = await fetch('/api/status'); const s = await r.json();
    if (down){ down = false; setStream(); }
    let pose = 'pose: disabled';
    if (s.pose.enabled){
      pose = `pose: ${s.pose.detected ? 'person' : 'no person'} · ` +
             `${s.pose.infer_ms} ms · trackers ${s.pose.trackers_sent||0} · ` +
             `${s.pose.providers.pose}`;
    }
    document.getElementById('status').textContent =
      `camera ${s.camera.index}: ${s.camera.opened ? 'ok' : 'CLOSED'} · ` +
      `${s.camera.width}x${s.camera.height} · ${s.camera.fps.toFixed(1)} fps · ` +
      `${pose} · scale ${s.solve ? s.solve.scale_m : '?'} · ` +
      `yaw ${s.solve ? s.solve.yaw_offset_deg : '?'}° · uptime ${s.uptime_s.toFixed(0)}s`;
    drawTop(s.pose.trackers || [], s.camera.mirror);
    const hf = document.getElementById('height');
    if (document.activeElement !== hf && s.solve) hf.value = s.solve.user_height_m;
  }catch(e){
    if (!down){
      down = true;
      document.getElementById('status').textContent = 'server down — reconnecting…';
      setTimeout(setStream, 2000);
    }
  }
}
function drawTop(trackers, camMirror){
  const cv = document.getElementById('top'), ctx = cv.getContext('2d');
  ctx.clearRect(0,0,cv.width,cv.height);
  const scale = 55;      // px per meter
  const cx = cv.width/2;
  const floorY = cv.height - 45;
  const A = Math.PI/4, ca = Math.cos(A), sa = Math.sin(A);
  // isometric projection: x-right/y-up/z-depth -> screen
  function proj(x,y,z){
    const ex = x*ca + z*sa;
    const ez = z*ca - x*sa;
    return [cx + ex*scale, floorY - y*scale*0.85 + ez*scale*0.35];
  }
  // floor grid 0.5m
  ctx.strokeStyle = '#2c2c2c';
  for(let g=-2; g<=2; g+=0.5){
    let a = proj(g,0,-2), b = proj(g,0,2);
    ctx.beginPath(); ctx.moveTo(a[0],a[1]); ctx.lineTo(b[0],b[1]); ctx.stroke();
    a = proj(-2,0,g); b = proj(2,0,g);
    ctx.beginPath(); ctx.moveTo(a[0],a[1]); ctx.lineTo(b[0],b[1]); ctx.stroke();
  }
  // camera icon at its real world position (0, 1.2, 0)
  const cp = proj(0, 1.2, 0);
  ctx.fillStyle = '#4488ff';
  ctx.fillRect(cp[0]-12, cp[1]-5, 24, 10);
  ctx.fillText('camera', cp[0]-18, cp[1]-9);
  const colors = {hip:'#ff4444', chest:'#ffaa00', r_foot:'#44ff44', l_foot:'#44ffaa', r_knee:'#44aaff', l_knee:'#aa88ff'};
  const byName = {};
  for(const t of trackers) byName[t.name] = t;
  // skeleton edges
  ctx.lineWidth = 3;
  const edges = [['hip','chest'],['hip','r_knee'],['r_knee','r_foot'],
                 ['hip','l_knee'],['l_knee','l_foot']];
  for(const [a,b] of edges){
    if(!byName[a] || !byName[b]) continue;
    const pa = proj(byName[a].x, byName[a].y, byName[a].z);
    const pb = proj(byName[b].x, byName[b].y, byName[b].z);
    ctx.strokeStyle = '#9ad'; ctx.beginPath();
    ctx.moveTo(pa[0],pa[1]); ctx.lineTo(pb[0],pb[1]); ctx.stroke();
  }
  ctx.lineWidth = 1;
  for(const t of trackers){
    const [x,y] = proj(-t.x, t.y, t.z);  // mirrored: self-view (left = left)
    ctx.fillStyle = colors[t.name] || '#fff';
    ctx.beginPath(); ctx.arc(x, y, 6, 0, 7); ctx.fill();
    ctx.fillText(t.name, x+8, y+3);
  }
  // mirror checkbox state (skip while user interacts)
  const cb = document.getElementById('mirr');
  if (document.activeElement !== cb) cb.checked = !!camMirror;
}
async function calib(kind){
  const r = await fetch('/api/calib/' + kind, {method:'POST'});
  const s = await r.json();
  document.getElementById('calibmsg').textContent = JSON.stringify(s);
}
async function reloadCfg(){
  const r = await fetch('/api/config/reload', {method:'POST'});
  document.getElementById('calibmsg').textContent = JSON.stringify(await r.json());
}
function msg(m){ document.getElementById('calibmsg').textContent = m; }
function msg(m){ document.getElementById('calibmsg').textContent = m; }
function amsg(m){ document.getElementById('anthromsg').textContent = m; }
async function setMirror(v){
  await fetch('/api/config/mirror?enable=' + v, {method:'POST'});
  msg('mirror: ' + v);
}
const SEGMENTS = ['torso_len','shoulder_w','hip_w','thigh','shin','foot_len','upper_arm','forearm'];
async function fetchAnthro(){
  try{
    const r = await fetch('/api/anthro'); const a = await r.json();
    const st = document.getElementById('anthrostatus');
    if (a.measuring) st.textContent = `measuring… frames ${a.frames||0}/45`;
    else if (a.result) st.textContent = 'result: ' + JSON.stringify(a.result);
    else st.textContent = '';
    const tbl = document.getElementById('anthrotable');
    if (!SEGMENTS.some(s => tbl.querySelector(`[data-seg="${s}"]`))){
      tbl.innerHTML = SEGMENTS.map(s =>
        `<div>${s}: <input data-seg="${s}" type="number" step="0.005" min="0.05" max="1.0"
          style="width:70px;background:#222;color:#ddd;border:1px solid #444;border-radius:4px;padding:2px"> m
          <span data-src="${s}" class="hint"></span></div>`).join('');
    }
    for (const s of SEGMENTS){
      const inp = tbl.querySelector(`[data-seg="${s}"]`);
      const src = tbl.querySelector(`[data-src="${s}"]`);
      if (inp && document.activeElement !== inp && a.segments_m[s] != null){
        inp.value = a.segments_m[s];
      }
      if (src) src.textContent = a.source[s] || '';
    }
  }catch(e){}
}
async function saveAnthroManual(){
  const body = {};
  for (const s of SEGMENTS){
    const inp = document.querySelector(`[data-seg="${s}"]`);
    if (inp && inp.value) body[s] = parseFloat(inp.value);
  }
  const r = await fetch('/api/anthro/manual', {method:'POST',
    headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)});
  amsg(JSON.stringify(await r.json()));
}
setInterval(fetchAnthro, 1500); fetchAnthro();
async function setHeight(){
  const h = parseFloat(document.getElementById('height').value);
  if (!(h > 1.2 && h < 2.2)) { msg('height out of range'); return; }
  const r = await fetch('/api/config/anthro?height=' + h, {method:'POST'});
  msg(JSON.stringify(await r.json()));
}
async function fetchRes(){
  try{
    const r = await fetch('/api/camera/resolution'); const s = await r.json();
    document.getElementById('resreq').textContent =
      `${s.requested.width}x${s.requested.height}`;
    document.getElementById('resact').textContent =
      s.actual ? `${s.actual[0]}x${s.actual[1]}` : '?';
    const wf = document.getElementById('resw'), hf = document.getElementById('resh');
    if (document.activeElement !== wf && document.activeElement !== hf){
      wf.value = s.requested.width; hf.value = s.requested.height;
    }
  }catch(e){}
}
async function applyRes(){
  const w = parseInt(document.getElementById('resw').value);
  const h = parseInt(document.getElementById('resh').value);
  if (!(w > 0 && h > 0)) { msg('bad resolution'); return; }
  const r = await fetch(`/api/camera/resolution?width=${w}&height=${h}`, {method:'POST'});
  msg(JSON.stringify(await r.json()));
}
async function toggleRec(){
  const on = document.getElementById('recbtn').textContent.includes('off');
  const r = await fetch('/api/debug/record?enable=' + on, {method:'POST'});
  const s = await r.json();
  document.getElementById('recbtn').textContent = s.recording ? 'Record: on' : 'Record: off';
}
setInterval(poll, 500); poll(); setStream(); setInterval(fetchCharts, 1000);
setInterval(fetchRes, 2000); fetchRes();
async function fetchCharts(){
  try{
    const r = await fetch('/api/debug/telemetry'); const d = await r.json();
    drawCharts(d.records || []);
    const b = document.getElementById('recbtn');
    if (b) b.textContent = d.recording ? 'Record: on' : 'Record: off';
  }catch(e){}
}
function drawCharts(recs){
  if (recs.length < 2) return;
  const cv = document.getElementById('charts'), ctx = cv.getContext('2d');
  ctx.clearRect(0,0,cv.width,cv.height);
  const n = recs.length, W = cv.width, H = cv.height;
  function curve(key, lo, hi, color, scaleRef){
    ctx.strokeStyle = color; ctx.beginPath();
    recs.forEach((r,i)=>{
      const v = r[key]; if (v == null) return;
      const x = i/(n-1)*W, y = H - ((v-lo)/(hi-lo))*(H-10) - 5;
      i ? ctx.lineTo(x,y) : ctx.moveTo(x,y);
    });
    ctx.stroke();
  }
  curve('body_score', 0, 1, '#3c8');
  curve('trackers_sent', 0, 6, '#f80');
  curve('hip_z', -1, 3, '#48f');
  ctx.fillStyle = '#3c8'; ctx.fillText('body_score', 6, 12);
  ctx.fillStyle = '#f80'; ctx.fillText('trackers_sent', 80, 12);
  ctx.fillStyle = '#48f'; ctx.fillText('hip_z (m)', 170, 12);
}
</script></body></html>"""


def _no_solver():
    from fastapi.responses import JSONResponse
    return JSONResponse({"error": "solver not initialized (pose disabled?"},
                        status_code=400)


def create_app(camera, camera_cfg, pose_worker=None, solver=None,
               runtime=None) -> FastAPI:
    app = FastAPI(title="MLBodyTracking", version="0.0.1")
    started = time.time()

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return PAGE

    @app.post("/api/calib/scale")
    async def calib_scale():
        from mlbodytracking.solve.calib import calibrate_scale
        return calibrate_scale(solver) if solver is not None else _no_solver()

    @app.post("/api/calib/yaw")
    async def calib_yaw():
        from mlbodytracking.solve.calib import calibrate_yaw
        return calibrate_yaw(solver) if solver is not None else _no_solver()

    @app.post("/api/calib/reset")
    async def calib_reset():
        from mlbodytracking.solve.calib import reset_calibration
        return reset_calibration(solver) if solver is not None else _no_solver()

    @app.post("/api/debug/pattern")
    async def debug_pattern():
        p = (runtime or {}).get("pattern")
        if p is None:
            return _no_solver()
        return {"pattern_s": p.start()}

    @app.get("/api/debug/telemetry")
    async def debug_telemetry():
        tel = (runtime or {}).get("telemetry")
        return {"records": tel.recent(240) if tel is not None else [],
                "recording": tel.recording if tel is not None else False}

    @app.post("/api/debug/record")
    async def debug_record(enable: bool = True):
        tel = (runtime or {}).get("telemetry")
        if tel is None:
            return {"error": "no telemetry"}
        if enable:
            tel.enable_jsonl("debug/telemetry.jsonl")
        else:
            tel.disable()
        return {"recording": tel.recording}

    @app.post("/api/anthro/measure")
    async def anthro_measure():
        if runtime.get("solver") is None:
            return _no_solver()
        runtime["anthro_collect"] = {"frames": [], "frames_needed": 45,
                                     "timeout_s": 6.0, "started": time.time()}
        runtime["anthro_result"] = None
        return {"measuring": True, "frames_needed": 45,
                "hint": "stand in T-pose facing the camera, hold ~1.5 s"}

    @app.get("/api/anthro")
    async def anthro_get():
        ac = runtime["config"].anthro
        collect = runtime.get("anthro_collect")
        return {
            "user_height_m": ac.user_height_m,
            "segments_m": ac.segments_m,
            "source": ac.source,
            "measuring": collect is not None,
            "frames": (collect["frames_n"] if collect is not None else None),
            "result": runtime.get("anthro_result"),
        }

    @app.post("/api/anthro/manual")
    async def anthro_manual(request: Request):
        from mlbodytracking.solve.anthro import SEGMENT_NAMES
        body = await request.json()
        ac = runtime["config"].anthro
        saved = {}
        for k, v in (body or {}).items():
            if k in SEGMENT_NAMES:
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if 0.05 <= fv <= 1.0:
                    ac.segments_m[k] = fv
                    ac.source[k] = "manual"
                    saved[k] = fv
        if not saved:
            return JSONResponse({"error": "no valid segments in body "
                                          f"(valid: {SEGMENT_NAMES})"},
                                status_code=400)
        if saved.get("torso_len") and solver is not None:
            solver.torso_len_m = saved["torso_len"]
        runtime["config"].save()
        return {"saved": saved, "segments_m": ac.segments_m,
                "source": ac.source}

    @app.post("/api/anthro/reset")
    async def anthro_reset():
        from mlbodytracking.solve.anthro import priors, apply_to_solver
        if runtime.get("solver") is None or runtime.get("config") is None:
            return _no_solver()
        from mlbodytracking.config import AnthroConfig
        ac = runtime["config"].anthro
        ac.segments_m = priors(ac.user_height_m)
        ac.source = {k: "prior" for k in ac.segments_m}
        apply_to_solver(runtime["solver"], ac.segments_m)
        runtime["config"].save()
        return {"segments_m": ac.segments_m, "source": ac.source}

    @app.post("/api/config/reload")
    async def reload_config():
        """Re-read config.json and apply solve/osc/filter sections live
        (camera and model settings still require a restart — stateless-ish
        contract documented in docs/06)."""
        if runtime is None or runtime.get("solver") is None:
            return _no_solver()
        from mlbodytracking.config import AppConfig
        from mlbodytracking.filter.one_euro import TrackerFilterSet
        cfg = AppConfig.load()
        s, c = runtime["solver"], cfg.solve
        s.fov_deg = c.fov_deg
        s.depth_mode = c.depth_mode
        s.camera_height_m = c.camera_height_m
        s.camera_pitch_deg = c.camera_pitch_deg
        s.hip_depth_m = c.hip_depth_m
        s.hip_height_m = c.hip_height_m
        s.yaw_offset_deg = c.yaw_offset_deg
        s.swap_feet = c.swap_feet
        s.scale_m = c.scale_m
        s.user_height_m = c.user_height_m
        s.max_offset_m = c.max_offset_m
        s.max_depth_delta_m = c.max_depth_delta_m
        s.invert_z = c.invert_z
        s.flip_x = c.flip_x
        s.depth_slew_mps = c.depth_slew_mps
        applied = ["solve"]
        if runtime.get("sender") is not None:
            runtime["sender"].reconnect(cfg.osc.ip, cfg.osc.port)
            runtime["sender"].send_head = cfg.osc.send_head
            applied.append("osc")
        if runtime.get("filters") is not None:
            runtime["filters"] = TrackerFilterSet(
                min_cutoff=cfg.filt.min_cutoff, beta=cfg.filt.beta,
                rot_base_alpha=cfg.filt.rot_alpha)
            applied.append("filter")
        return {"reloaded": applied,
                "note": "camera/model changes need a server restart"}

    @app.get("/api/camera/resolution")
    async def camera_resolution_get():
        actual = camera.actual_size()
        return {
            "requested": {"width": camera_cfg.width, "height": camera_cfg.height},
            "actual": actual,
            "aspect": (round(actual[0] / actual[1], 3) if actual else None),
            "note": "POST width/height to request a new capture size",
        }

    @app.post("/api/camera/resolution")
    async def camera_resolution_set(width: int = 0, height: int = 0):
        if width > 0 and height > 0:
            camera.apply_resolution(width, height)
            cfg_app = runtime.get("config") if runtime else None
            if cfg_app is not None:
                cfg_app.camera.width = width
                cfg_app.camera.height = height
                cfg_app.save()
        actual = camera.actual_size()
        return {
            "requested": {"width": camera_cfg.width, "height": camera_cfg.height},
            "actual": actual,
            "aspect": (round(actual[0] / actual[1], 3) if actual else None),
            "note": "live reopen; the driver may negotiate a different size",
        }

    @app.post("/api/config/mirror")
    async def config_mirror(enable: bool = True):
        """Horizontal flip of the video input — applies live and persists."""
        camera.mirror_input = enable
        camera_cfg.mirror_input = enable
        camera_cfg.save()
        return {"mirror_input": enable, "saved": True}

    @app.post("/api/config/anthro")
    async def config_anthro(height: float = 1.75):
        """Your real height: feeds the shoulder-width depth prior and the
        standing scale calibration. Applied live, persisted."""
        h = float(np.clip(height, 1.2, 2.2))
        if runtime is not None and runtime.get("config") is not None:
            runtime["config"].solve.user_height_m = h
            runtime["config"].save()
        if solver is not None:
            solver.user_height_m = h
        return {"user_height_m": h, "saved": True}

    @app.get("/api/status")
    async def status():
        frame, ts = camera.latest()
        payload = {
            "version": "0.0.1",
            "uptime_s": round(time.time() - started, 1),
            "camera": {
                "index": camera.index,
                "opened": camera.opened,
                "fps": round(camera.fps, 1),
                "width": frame.shape[1] if frame is not None else camera_cfg.width,
                "height": frame.shape[0] if frame is not None else camera_cfg.height,
                "last_frame_age_s": round(time.time() - ts, 2) if ts else None,
                "mirror": camera.mirror_input,
            },
            "pose": {
                "enabled": pose_worker is not None,
                **(pose_worker.stats() if pose_worker is not None else {}),
                "providers": (pose_worker.estimator.providers
                              if pose_worker is not None else None),
            },
            "solve": ({"scale_m": round(solver.scale_m, 3),
                       "yaw_offset_deg": round(solver.yaw_offset_deg, 1),
                       "user_height_m": solver.user_height_m,
                       "depth_mode": solver.depth_mode}
                      if solver is not None else None),
            "debug": {
                "pattern_active": ((runtime or {}).get("pattern") is not None
                                   and runtime["pattern"].active()),
                "recording": ((runtime or {}).get("telemetry") is not None
                              and runtime["telemetry"].recording),
            },
        }
        return payload

    @app.get("/video.mjpeg")
    async def video_mjpeg():
        def gen():
            while True:
                if pose_worker is not None:
                    frame = pose_worker.annotated()
                else:
                    frame, _ = camera.latest()
                if frame is not None:
                    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if ok:
                        yield (b"--frame\r\n"
                               b"Content-Type: image/jpeg\r\n\r\n"
                               + buf.tobytes() + b"\r\n")
                time.sleep(0.02)
        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    return app
