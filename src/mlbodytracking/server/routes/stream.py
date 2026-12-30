"""Stream routes: REST status, WebSocket status telemetry, and MJPEG preview."""

import asyncio
import time
import cv2
from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse

from mlbodytracking.server.state import get_camera, get_solver
from mlbodytracking.server.status import build_status_payload

router = APIRouter()

_PREVIEW_HEIGHTS = {
    "native": 0,
    "full": 0,
    "0": 0,
    "1080p": 1080,
    "720p": 720,
    "480p": 480,
    "360p": 360,
    "144p": 144,
    "72p": 72,
}


def _parse_preview_height(res_param: str | None) -> int | None:
    if res_param is None:
        return None
    key = res_param.strip().lower()
    if key in _PREVIEW_HEIGHTS:
        return _PREVIEW_HEIGHTS[key]
    if key.endswith("p"):
        key = key[:-1]
    try:
        return max(0, int(key))
    except ValueError:
        return None


def _resize_preview(frame, target_h: int | None, scale: float):
    if target_h is not None:
        if target_h <= 0:
            return frame
        h, w = frame.shape[:2]
        if target_h >= h:
            return frame
        new_w = max(2, int(round(w * (target_h / h))))
        return cv2.resize(frame, (new_w, target_h), interpolation=cv2.INTER_AREA)
    if scale != 1.0:
        h, w = frame.shape[:2]
        return cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))))
    return frame


@router.get("/api/status")
async def status(request: Request):
    state = request.app.state
    camera = get_camera(state)
    camera_cfg = state.camera_cfg
    pose_worker = getattr(state, "pose_worker", None)
    solver = get_solver(state)
    runtime = getattr(state, "runtime", None)
    started = getattr(state, "started", 0.0)
    return build_status_payload(
        camera=camera,
        camera_cfg=camera_cfg,
        pose_worker=pose_worker,
        solver=solver,
        runtime=runtime,
        started=started
    )


@router.get("/video.mjpeg")
async def video_mjpeg(request: Request):
    """MJPEG preview. Query params (CameraPreview picks them per viewer):
    scale — 1 / 0.5 / 0.25 downscale of the annotated frame;
    fps — max encode rate (0 = every new frame). Frames are deduplicated:
    a stalled camera produces no re-encoded copies anymore. The client
    count gates skeleton drawing in the pose worker (draw-on-demand)."""
    res = _parse_preview_height(request.query_params.get("res"))
    scale = float(request.query_params.get("scale", "1"))
    fps = float(request.query_params.get("fps", "0"))
    min_interval = 1.0 / fps if fps > 0 else 0.0

    state = request.app.state
    camera = get_camera(state)
    pose_worker = getattr(state, "pose_worker", None)
    runtime = getattr(state, "runtime", {}) or {}
    shutdown_event = getattr(state, "shutdown_event", None)

    def gen():
        last_ts = None
        last_sent = 0.0
        runtime["preview_clients"] = runtime.get("preview_clients", 0) + 1
        try:
            while not (shutdown_event is not None and shutdown_event.is_set()):
                ts = camera.meta()[1]
                fresh = ts is not None and ts != last_ts
                if not fresh or (time.monotonic() - last_sent) < min_interval:
                    time.sleep(0.005)
                    continue
                if pose_worker is not None:
                    frame = pose_worker.annotated()
                else:
                    frame, _ = camera.latest()
                if frame is None:
                    time.sleep(0.005)
                    continue
                last_ts = ts
                last_sent = time.monotonic()
                frame = _resize_preview(frame, res, scale)
                ok, buf = cv2.imencode(".jpg", frame,
                                       [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    yield (b"--frame\r\n"
                           b"Content-Type: image/jpeg\r\n\r\n"
                           + buf.tobytes() + b"\r\n")
        finally:
            runtime["preview_clients"] = runtime.get("preview_clients", 0) - 1

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@router.get("/video_cam/{slot}.mjpeg")
async def video_cam_slot_mjpeg(slot: int, request: Request):
    """MJPEG preview for any camera slot (0 = primary raw, 1..N = secondary/extra)."""
    res = _parse_preview_height(request.query_params.get("res"))
    scale = float(request.query_params.get("scale", "0.5"))
    fps = float(request.query_params.get("fps", "10"))
    min_interval = 1.0 / fps if fps > 0 else 0.0

    state = request.app.state
    camera = get_camera(state)
    pose_worker = getattr(state, "pose_worker", None)
    runtime = getattr(state, "runtime", None)
    multi_hub = runtime.get("multi_hub") if runtime is not None else None
    shutdown_event = getattr(state, "shutdown_event", None)

    def gen():
        last_ts = None
        last_sent = 0.0
        if runtime is not None:
            runtime["preview_clients"] = runtime.get("preview_clients", 0) + 1
        try:
            while not (shutdown_event is not None and shutdown_event.is_set()):
                src = camera if slot == 0 else (multi_hub.get_slot(slot) if multi_hub is not None else None)
                if src is None:
                    time.sleep(0.1)
                    continue
                frame, ts = src.latest()
                if frame is None or ts == last_ts or (time.monotonic() - last_sent) < min_interval:
                    time.sleep(0.005)
                    continue
                if slot >= 1 and pose_worker is not None and hasattr(pose_worker, "annotated_slot"):
                    ann = pose_worker.annotated_slot(slot)
                    if ann is not None:
                        frame = ann
                last_ts = ts
                last_sent = time.monotonic()
                frame = _resize_preview(frame, res, scale)
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    yield (b"--frame\r\n"
                           b"Content-Type: image/jpeg\r\n\r\n"
                           + buf.tobytes() + b"\r\n")
        finally:
            if runtime is not None:
                runtime["preview_clients"] = max(0, runtime.get("preview_clients", 0) - 1)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@router.get("/video_secondary.mjpeg")
async def video_secondary_mjpeg(request: Request):
    """MJPEG preview for the optional secondary camera."""
    res = _parse_preview_height(request.query_params.get("res"))
    scale = float(request.query_params.get("scale", "0.5"))
    fps = float(request.query_params.get("fps", "10"))
    min_interval = 1.0 / fps if fps > 0 else 0.0

    state = request.app.state
    runtime = getattr(state, "runtime", None)
    multi_hub = runtime.get("multi_hub") if runtime is not None else None
    shutdown_event = getattr(state, "shutdown_event", None)

    def gen():
        last_ts = None
        last_sent = 0.0
        while not (shutdown_event is not None and shutdown_event.is_set()):
            sec = multi_hub.secondary if multi_hub is not None else None
            if sec is None:
                time.sleep(0.1)
                continue
            frame, ts = sec.latest()
            if frame is None or ts == last_ts or (time.monotonic() - last_sent) < min_interval:
                time.sleep(0.005)
                continue
            last_ts = ts
            last_sent = time.monotonic()
            frame = _resize_preview(frame, res, scale)
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok:
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n"
                       + buf.tobytes() + b"\r\n")

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@router.websocket("/ws/status")
async def websocket_status(websocket: WebSocket):
    await websocket.accept()
    last_seq = 0
    state = websocket.app.state
    camera = get_camera(state)
    camera_cfg = state.camera_cfg
    pose_worker = getattr(state, "pose_worker", None)
    runtime = getattr(state, "runtime", None)
    started = getattr(state, "started", 0.0)
    shutdown_event = getattr(state, "shutdown_event", None)

    try:
        while not (shutdown_event is not None and shutdown_event.is_set()):
            await asyncio.sleep(0.05)  # 20Hz update
            if shutdown_event is not None and shutdown_event.is_set():
                break
            solver = get_solver(state)
            payload = build_status_payload(
                camera=camera,
                camera_cfg=camera_cfg,
                pose_worker=pose_worker,
                solver=solver,
                runtime=runtime,
                started=started,
                include_telemetry=False,
            )
            tel = (runtime or {}).get("telemetry")
            if tel is not None:
                payload["telemetry"] = {
                    "records": tel.since(last_seq),
                    "recording": tel.recording,
                }
                last_seq = tel.last_seq
            await websocket.send_json(payload)
    except (WebSocketDisconnect, asyncio.CancelledError):
        pass
