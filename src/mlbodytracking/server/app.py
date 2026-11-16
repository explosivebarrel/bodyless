"""Web UI backend: camera preview (MJPEG) + status API.

The UI is deliberately decoupled (plain HTTP for now, WebSockets when controls
arrive): a pretty frontend and a desktop WebView shell can be added later
without touching the pipeline (decision D8 in docs/00-START-HERE.md).
"""

import time

import cv2
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>MLBodyTracking</title>
<style>
 body{background:#111;color:#ddd;font:14px/1.5 system-ui,sans-serif;margin:0;display:flex;flex-direction:column;align-items:center}
 h1{font-size:16px;margin:12px}
 img{max-width:min(96vw,960px);border:1px solid #333;border-radius:6px;background:#000}
 #status{margin:8px;color:#8f8}
</style></head><body>
<h1>MLBodyTracking &mdash; camera preview</h1>
<img src="/video.mjpeg" alt="camera">
<div id="status">connecting&hellip;</div>
<script>
async function poll(){
  try{
    const r = await fetch('/api/status'); const s = await r.json();
    let pose = 'pose: disabled';
    if (s.pose.enabled){
      pose = `pose: ${s.pose.detected ? 'person' : 'no person'} · ` +
             `${s.pose.infer_ms} ms · ${s.pose.providers.pose}`;
    }
    document.getElementById('status').textContent =
      `camera ${s.camera.index}: ${s.camera.opened ? 'ok' : 'CLOSED'} · ` +
      `${s.camera.width}x${s.camera.height} · ${s.camera.fps.toFixed(1)} fps · ` +
      `${pose} · uptime ${s.uptime_s.toFixed(0)}s`;
  }catch(e){ document.getElementById('status').textContent = 'server unreachable'; }
}
setInterval(poll, 1000); poll();
</script></body></html>"""


def create_app(camera, camera_cfg, pose_worker=None) -> FastAPI:
    app = FastAPI(title="MLBodyTracking", version="0.0.1")
    started = time.time()

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return PAGE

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
            },
            "pose": {
                "enabled": pose_worker is not None,
                **(pose_worker.stats() if pose_worker is not None else {}),
                "providers": (pose_worker.estimator.providers
                              if pose_worker is not None else None),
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
