"""RTMW3D pose estimation (133 whole-body 3D keypoints, one pass).

Wraps rtmlib's PoseTracker with a local ONNX model file (downloaded to
``models/``; fp16 tensor-core variant selectable — scripts/convert_model.py).
Reference: docs/03-pose-models.md.

Hot-loop optimizations vs the naive rtmlib usage:
- CachedYOLOX letterbox (no 640x640 alloc per detector call);
- motion gate: near-static frames reuse the last pose instead of a full
  det+pose pass (a fixed-shape transformer can't take partial pixels);
- skeleton drawing is on-demand (preview clients) and limited to 25 body
  joints via joints25.draw_body_skeleton.
"""

import logging
import os
import threading
import time
from dataclasses import replace
from functools import partial

import cv2
import numpy as np

from mlbodytracking.ort_setup import setup_cuda_dlls
from mlbodytracking.solve.contracts import Observation, PoseEstimator

from .joints25 import draw_body_skeleton
from .rtmlib_ext import CachedYOLOX

log = logging.getLogger(__name__)

# quality gate metric: only body joints the pipeline actually uses (face and
# hands are frequently unseen and drag the 133-landmark mean to useless levels)
BODY_SCORE_INDICES = [5, 6, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]

# motion-gate probe: fraction of probe pixels whose grayscale changed by
# more than this (0-255) counts as "changed"
_GATE_W, _GATE_H = 96, 72
_GATE_PIX_DIFF = 10.0

TRT_CACHE_DIR = "models/trt_cache"


def trt_provider_options(cache_dir: str = TRT_CACHE_DIR, device_id: int = 0) -> dict:
    """TensorRT EP options: fp16 kernels + engine cache. The first build of
    an engine takes minutes and needs several GB of free RAM (JIT compile for
    the GPU arch); afterwards sessions load from the cache in seconds."""
    return {"device_id": device_id,
            "trt_fp16_enable": True,
            "trt_max_workspace_size": 1024 * (1 << 20),
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": cache_dir,
            "trt_timing_cache_enable": True,
            "trt_timing_cache_path": cache_dir}


def _trt_session(onnx_path: str, cache_dir: str = TRT_CACHE_DIR, device_id: int = 0):
    """TensorRT EP session (CUDA fallback inside the session for unsupported
    subgraphs). Raises on engine build failure."""
    import onnxruntime as ort
    return ort.InferenceSession(
        onnx_path,
        providers=[("TensorrtExecutionProvider", trt_provider_options(cache_dir, device_id=device_id)),
                   ("CUDAExecutionProvider", {"device_id": device_id})])


def resolve_precision(base_path: str, precision: str) -> tuple[str, str]:
    """Map model_precision to a real file -> (path, precision_used).

    fp16 looks for <stem>.fp16.onnx next to the fp32 file and falls back to
    fp32 when the converted model is absent. fp8/fp4 are rejected here (ORT
    CUDA has no usable float8 stack for this graph; TensorRT-only)."""
    if precision == "fp32":
        return base_path, "fp32"
    if precision == "fp16":
        cand = base_path.replace(".onnx", ".fp16.onnx")
        if os.path.exists(cand):
            return cand, "fp16"
        log.warning("fp16 model %s not found — using fp32 %s", cand, base_path)
        return base_path, "fp32"
    raise ValueError(
        f"unsupported model_precision {precision!r} (fp32 | fp16; fp8/fp4 "
        "are not supported by ORT CUDA on this setup)")


class RTMW3D:
    def __init__(self, model_path: str, det_model_path: str | None = None,
                 det_frequency: int = 4, device: str = "cuda",
                 kpt_thr: float = 0.5,
                 motion_gate_enabled: bool = True,
                 motion_gate_frac: float = 0.001,
                 motion_gate_force: int = 30,
                 precision: str = "fp32",
                 engine: str = "cuda",
                 trt_model_path: str | None = None,
                 trt_cache_dir: str = TRT_CACHE_DIR,
                 baked_decoder: bool = False):
        setup_cuda_dlls()
        self.model_path = model_path
        self.det_model_path = det_model_path
        self.precision = precision
        self.engine = engine
        self.device = device
        self.device_id = int(device.split(":")[-1]) if ":" in device else 0
        # heavy imports deferred: rtmlib + onnxruntime must exist only when
        # pose is enabled
        from rtmlib import PoseTracker
        from rtmlib.tools.pose_estimation.rtmpose3d import RTMPose3d
        pose_cls = RTMPose3d
        if baked_decoder:
            # models with a baked-in decoder (e.g. RabbitDaisuke RTMW3D-l):
            # no simcc heads, session returns keypoints+scores directly
            from .baked_rtmpose3d import RTMPose3d as RTMPose3dBaked
            pose_cls = RTMPose3dBaked

        class _Wholebody3dCached:
            """rtmlib Wholebody3d with the letterbox-cached detector."""

            def __init__(self, det=None, det_input_size=(640, 640), pose=None,
                         pose_input_size=(288, 384), to_openpose=False,
                         backend="onnxruntime", device="cpu"):
                self.det_model = CachedYOLOX(
                    det, model_input_size=det_input_size,
                    backend=backend, device=device)
                self.pose_model = pose_cls(
                    pose, model_input_size=pose_input_size,
                    to_openpose=to_openpose, backend=backend, device=device)

            def __call__(self, image):
                bboxes = self.det_model(image)
                return self.pose_model(image, bboxes=bboxes)

        if det_model_path is None or not os.path.exists(det_model_path):
            if det_model_path is not None:
                log.warning("det model %s not found — using the rtmlib "
                            "reference YOLOX-m", det_model_path)
            # rtmlib downloads the reference YOLOX-m into its cache
            from rtmlib.tools.solution import wholebody3d as _wb3d
            det_model_path = _wb3d.Wholebody3d.MODE["balanced"]["det"]

        # PoseTracker forwards only mode/to_openpose/backend/device to the
        # solution constructor — partial() is the documented way to bind a
        # local model path (rtmlib pose_tracker.py docstring, Custom example).
        self.tracker = PoseTracker(
            partial(_Wholebody3dCached, pose=model_path,
                    det=det_model_path),
            det_frequency=det_frequency,  # detector every N frames, bbox reuse between
            tracking=False,               # single-user assumption (docs/01 non-goals)
            backend="onnxruntime",
            device=device,
        )
        self.kpt_thr = kpt_thr
        from mlbodytracking.hardware import ort_providers_for_device
        provs = ort_providers_for_device(device)
        is_dml = isinstance(provs[0], tuple) and provs[0][0] == "DmlExecutionProvider"
        if is_dml:
            for m in (getattr(self.tracker, "det_model", None), getattr(self.tracker, "pose_model", None)):
                sess = getattr(m, "session", None)
                if sess is not None:
                    sess.set_providers(provs)
        elif engine == "tensorrt":
            self._apply_trt(trt_model_path or model_path, trt_cache_dir)
        self.providers = self._session_providers()
        self._warmup_trt()

        # motion gate state
        self.motion_gate_enabled = motion_gate_enabled
        self.motion_gate_frac = motion_gate_frac
        self.motion_gate_force = max(1, motion_gate_force)
        self._prev_gray: np.ndarray | None = None
        self._last_raw: Observation | None = None
        self._last_kpts: tuple[np.ndarray, np.ndarray] | None = None
        self._since_infer = 0
        self._skipped_frames = 0
        self._frames = 0
        self._last_diff = 0.0
        self._active_slot = 0
        self._slot_states: dict[int, dict] = {}
        log.info("RTMW3D loaded: providers=%s motion_gate=%s frac=%.4f",
                 self.providers, motion_gate_enabled, motion_gate_frac)

    def _session_providers(self) -> dict:
        out = {}
        for name in ("pose_model", "det_model"):
            sess = getattr(getattr(self.tracker, name, None), "session", None)
            out[name] = sess.get_providers()[0] if sess is not None else None
        return out

    def _warmup_trt(self) -> None:
        """One dummy pose inference at startup: even with a cached engine the
        first TRT call pays arena/allocator setup that would otherwise land
        on the first real frame. Black input -> garbage keypoints, discarded."""
        sess = getattr(getattr(self.tracker, "pose_model", None), "session",
                       None)
        if sess is None or "TensorrtExecutionProvider" not in \
                sess.get_providers()[0]:
            return
        inp = sess.get_inputs()[0]
        shape = [d if isinstance(d, int) else 1 for d in inp.shape]
        try:
            t0 = time.perf_counter()
            sess.run(None, {inp.name: np.zeros(shape, np.float32)})
            log.info("TRT warmup done in %.1f s",
                     time.perf_counter() - t0)
        except Exception:
            log.exception("TRT warmup inference failed (non-fatal)")

    def _apply_trt(self, onnx_path: str, cache_dir: str) -> None:
        """Swap the pose model's session to the TensorRT EP. The detector is
        left on CUDA: YOLOX's exported TopK(8400) exceeds TRT's TopK cap and
        its engine cannot be built (ORT re-export would fix, not worth it for
        a model running every 8th frame). Falls back to CUDA on any build
        failure so the pipeline never goes down because of TRT."""
        try:
            dev_id = getattr(self, "device_id", 0)
            sess = _trt_session(onnx_path, cache_dir, device_id=dev_id)
        except Exception:
            log.exception("TensorRT engine build failed for %s — pose stays "
                          "on the CUDA EP", onnx_path)
            self.engine = "cuda"
            return
        self.tracker.pose_model.session = sess
        log.info("pose model session moved to TensorRT EP (fp16, engine "
                 "cache %s)", cache_dir)

    def gate_stats(self) -> dict:
        return {"skipped_frames": self._skipped_frames,
                "frames": self._frames,
                "last_changed_frac": round(self._last_diff, 5),
                "frac": self.motion_gate_frac,
                "enabled": self.motion_gate_enabled}

    def close(self) -> None:
        """Release session references and trackers."""
        self.tracker = None

    def _gate_should_skip(self, frame_bgr: np.ndarray) -> bool:
        small = self._gate_gray(frame_bgr)
        if self._prev_gray is None:
            self._prev_gray = small
            self._last_diff = 1.0
            return False  # first frame must always infer
        # diff is vs the last INFERRED frame (not the previous frame):
        # cumulative slow drift still trips the threshold. Fraction of
        # changed pixels beats the full-frame mean: a moving hand touches
        # <0.5% of the probe yet is exactly the motion we must not miss.
        self._last_diff = float(
            (np.abs(small - self._prev_gray) > _GATE_PIX_DIFF).mean())
        return self._last_diff < self.motion_gate_frac

    def _gate_gray(self, frame_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (_GATE_W, _GATE_H),
                          interpolation=cv2.INTER_AREA).astype(np.float32)

    def _draw(self, frame_bgr: np.ndarray) -> np.ndarray:
        annotated = frame_bgr.copy()
        if self._last_kpts is not None:
            kpt2d, scores = self._last_kpts
            draw_body_skeleton(annotated, kpt2d, scores, thr=self.kpt_thr)
        return annotated

    def _reuse_if_static(self, frame_bgr: np.ndarray) -> tuple[dict, dict] | None:
        """(stats, raw) of the cached pose when the motion gate allows
        skipping this frame's inference, else None."""
        if not self.motion_gate_enabled or self._last_raw is None \
                or self._since_infer >= self.motion_gate_force:
            return None
        if not self._gate_should_skip(frame_bgr):
            return None
        self._skipped_frames += 1
        self._since_infer += 1
        stats = dict(self._last_stats)
        stats["infer_ms"] = 0.0
        stats["motion_skip"] = True
        return stats, self._last_raw

    def _switch_slot(self, slot: int) -> None:
        if slot == self._active_slot:
            return
        self._slot_states[self._active_slot] = {
            "_prev_gray": self._prev_gray,
            "_last_raw": self._last_raw,
            "_last_stats": getattr(self, "_last_stats", {}),
            "_last_kpts": self._last_kpts,
            "_since_infer": self._since_infer,
            "_last_diff": self._last_diff,
            "bboxes": getattr(self.tracker, "bboxes_last_frame", None),
            "frame_cnt": getattr(self.tracker, "frame_cnt", 0),
        }
        st = self._slot_states.get(slot)
        if st is None:
            self._prev_gray = None
            self._last_raw = None
            self._last_stats = {}
            self._last_kpts = None
            self._since_infer = 0
            self._last_diff = 0.0
            if hasattr(self.tracker, "bboxes_last_frame"):
                self.tracker.bboxes_last_frame = []
            if hasattr(self.tracker, "frame_cnt"):
                self.tracker.frame_cnt = 0
        else:
            self._prev_gray = st["_prev_gray"]
            self._last_raw = st["_last_raw"]
            self._last_stats = st["_last_stats"]
            self._last_kpts = st["_last_kpts"]
            self._since_infer = st["_since_infer"]
            self._last_diff = st["_last_diff"]
            if hasattr(self.tracker, "bboxes_last_frame"):
                self.tracker.bboxes_last_frame = st["bboxes"] if st["bboxes"] is not None else []
            if hasattr(self.tracker, "frame_cnt"):
                self.tracker.frame_cnt = st["frame_cnt"]
        self._active_slot = slot

    def process(self, frame_bgr: np.ndarray, draw: bool = False, slot: int = 0
                ) -> tuple[np.ndarray | None, dict, Observation]:
        """frame (BGR) -> (annotated frame | None, stats dict, raw data dict).

        draw=False skips the annotated-frame copy entirely (nothing previews
        right now). Static-scene frames reuse the last pose: stats carry
        infer_ms=0 + motion_skip=True, raw is the cached keypoints."""
        self._switch_slot(slot)
        self._frames += 1
        reuse = self._reuse_if_static(frame_bgr)
        if reuse is not None:
            stats, raw = reuse
            return (self._draw(frame_bgr) if draw else None), stats, raw

        t0 = time.perf_counter()
        keypoints, scores, _simcc, kpt2d = self.tracker(frame_bgr)
        infer_ms = (time.perf_counter() - t0) * 1000
        self._since_infer = 0

        detected = keypoints is not None and len(keypoints) > 0
        if not detected and hasattr(self.tracker, "frame_cnt"):
            # Re-run detector immediately on next frame when person is lost
            self.tracker.frame_cnt = 0
        stats = {
            "infer_ms": round(infer_ms, 1),
            "detected": bool(detected),
            "persons": int(len(keypoints)) if detected else 0,
            "mean_score": round(float(np.mean(scores)), 3) if detected else None,
            "body_score": (round(float(np.mean(scores[0][BODY_SCORE_INDICES])), 3)
                           if detected else None),
        }
        obs = Observation(
            keypoints=keypoints[0] if detected else None,  # (133,3) mixed units
            scores=scores[0] if detected else None,        # (133,)
            k2d=kpt2d[0] if detected else None,            # (133,2) image px
            frame_w=frame_bgr.shape[1],
            frame_h=frame_bgr.shape[0],
        )
        self._last_raw = obs
        self._last_stats = stats
        self._last_kpts = (kpt2d[0], scores[0]) if detected else None
        # re-anchor the motion diff to this frame
        self._prev_gray = self._gate_gray(frame_bgr)
        t_draw = time.perf_counter()
        annotated = self._draw(frame_bgr) if draw and detected else \
            (frame_bgr.copy() if draw else None)
        stats["draw_ms"] = round((time.perf_counter() - t_draw) * 1000, 2) if draw else 0.0
        return annotated, stats, obs


class PoseWorker:
    """Runs RTMW3D on the latest camera frame in a background thread.

    frame_hook(frame, annotated, stats, raw) -> (annotated, stats) is invoked
    per fresh frame (solve/OSC stages plug in here) and may update stats.
    want_draw() -> bool gates skeleton drawing (preview client count); when
    it returns False the annotated frame is not even built.
    """

    def __init__(self, camera, estimator: PoseEstimator, frame_hook=None,
                 want_draw=None, multi_hub=None, runtime=None):
        self.camera = camera
        self.estimator = estimator
        self.frame_hook = frame_hook
        self.want_draw = want_draw
        self.multi_hub = multi_hub
        self.runtime = runtime
        self._lock = threading.Lock()
        self._est_lock = threading.Lock()
        self._stop = threading.Event()
        self._annotated = None
        self._annotated_slots: dict[int, np.ndarray] = {}
        self._stats: dict = {}
        self._last_ts = 0.0
        self._thread = threading.Thread(target=self._loop, name="pose", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            if hasattr(self.camera, "wait_frame"):
                frame, ts = self.camera.wait_frame(self._last_ts, timeout=0.02)
                if frame is None or ts == self._last_ts:
                    continue
            else:
                frame, ts = self.camera.latest()
                if frame is None or ts == self._last_ts:
                    time.sleep(0.001)
                    continue
            self._last_ts = ts
            now_t = time.time()
            queue_ms = (now_t - ts) * 1000.0 if ts > 0 else 0.0
            try:
                draw = self.want_draw() if self.want_draw else True
                synced: dict[int, tuple] = {}
                all_frames: dict[int, tuple] = {}
                skews: dict[int, float] = {}
                cfg_app = self.runtime.get("config") if self.runtime is not None else None
                solve_cfg = getattr(cfg_app, "solve", None)
                sync_mode = str(getattr(solve_cfg, "multicam_sync_mode", "sync") or "sync").lower()
                max_skew_ms = (
                    1e9 if sync_mode == "latest"
                    else float(getattr(solve_cfg, "multicam_max_skew_ms", 90.0) or 90.0)
                )
                if self.multi_hub is not None and hasattr(self.multi_hub, "latest_synced_all"):
                    synced, all_frames, skews = self.multi_hub.latest_synced_all(max_skew_ms=max_skew_ms)
                    if 0 in synced:
                        frame, ts = synced[0]
                elif self.multi_hub is not None and self.multi_hub.secondary is not None:
                    (f0, ts0), sec_pair, skew_ms = self.multi_hub.latest_synced(max_skew_ms=max_skew_ms)
                    if f0 is not None:
                        frame, ts = f0, ts0
                    synced = {0: (frame, ts)}
                    all_frames = {0: (frame, ts)}
                    if sec_pair is not None:
                        synced[1] = sec_pair
                        all_frames[1] = sec_pair
                    elif draw:
                        sp = self.multi_hub.secondary.latest()
                        if sp[0] is not None:
                            all_frames[1] = sp
                    if skew_ms is not None:
                        skews[1] = skew_ms

                ann_slots: dict[int, np.ndarray] = {}
                raw_synced: dict[int, Any] = {}
                with self._est_lock:
                    if self.estimator is None:
                        time.sleep(0.02)
                        continue
                    iter_slots = sorted(all_frames.keys()) if draw else sorted(synced.keys())
                    extra_slots = [s for s in iter_slots if s != 0]
                    if extra_slots and hasattr(self.estimator, "process_batch"):
                        frames_batch = {0: frame}
                        for s in extra_slots:
                            frames_batch[s] = all_frames[s][0]
                        batch_out = self.estimator.process_batch(frames_batch, draw=draw)
                        annotated, stats, raw = batch_out[0]
                        for s in extra_slots:
                            ann_i, st_i, raw_i = batch_out[s]
                            if ann_i is not None:
                                ann_slots[s] = ann_i
                            if s in synced and raw_i is not None:
                                raw_synced[s] = raw_i
                            if st_i:
                                for k in ("infer_ms", "pose_ms", "det_ms"):
                                    if k in st_i and st_i[k] is not None:
                                        stats[k] = round(float(stats.get(k) or 0.0) + float(st_i[k]), 1)
                    else:
                        annotated, stats, raw = self.estimator.process(frame, draw=draw, slot=0)
                        for s in extra_slots:
                            s_frame = all_frames[s][0]
                            is_synced = s in synced
                            ann_i, st_i, raw_i = self.estimator.process(s_frame, draw=draw, slot=s)
                            if ann_i is not None:
                                ann_slots[s] = ann_i
                            if is_synced and raw_i is not None:
                                raw_synced[s] = raw_i
                            if st_i:
                                for k in ("infer_ms", "pose_ms", "det_ms"):
                                    if k in st_i and st_i[k] is not None:
                                        stats[k] = round(float(stats.get(k) or 0.0) + float(st_i[k]), 1)

                stats["queue_ms"] = round(max(queue_ms, 0.0), 1)
                obs = replace(raw, frame_ts=ts) if raw is not None else raw
                k0 = obs.k2d if (obs is not None and obs.k2d is not None) else (obs.keypoints if obs is not None else None)
                ext_map: dict[int, tuple] = {}
                if self.runtime is not None:
                    em = self.runtime.get("triangulate_extrinsics_map")
                    if isinstance(em, dict) and em:
                        ext_map = em
                    elif (ext1 := self.runtime.get("triangulate_extrinsics")) is not None:
                        ext_map = {1: ext1}

                if k0 is not None and raw_synced and ext_map:
                    h0, w0 = frame.shape[:2]
                    fov0 = next(iter(ext_map.values()))[2]
                    cfg_app = self.runtime.get("config") if self.runtime is not None else None
                    dist_profs = getattr(getattr(cfg_app, "solve", None), "dist_profiles", None) or {}
                    views = [{
                        "k2": k0, "scores": obs.scores, "w": w0, "h": h0, "fov": fov0,
                        "dist": dist_profs.get(f"slot0:{w0}x{h0}"),
                        "R_to_0": np.eye(3, dtype=np.float64), "t_to_0": np.zeros(3, dtype=np.float64),
                    }]
                    for s, raw_i in sorted(raw_synced.items()):
                        if s not in ext_map:
                            continue
                        ki = raw_i.k2d if raw_i.k2d is not None else raw_i.keypoints
                        if ki is None:
                            continue
                        hi, wi = all_frames[s][0].shape[:2]
                        R_i0, t_i0, _, fovi = ext_map[s]
                        views.append({
                            "k2": ki, "scores": raw_i.scores, "w": wi, "h": hi, "fov": fovi,
                            "dist": dist_profs.get(f"slot{s}:{wi}x{hi}"),
                            "R_to_0": R_i0, "t_to_0": t_i0,
                        })
                    if len(views) >= 2:
                        hc = self.runtime.get("human_refine_collect") if self.runtime is not None else None
                        if isinstance(hc, dict) and time.time() <= hc.get("until", 0.0):
                            samples_map = hc.setdefault("samples", {})
                            for s, raw_i in sorted(raw_synced.items()):
                                if s not in ext_map:
                                    continue
                                ki = raw_i.k2d if raw_i.k2d is not None else raw_i.keypoints
                                if ki is None:
                                    continue
                                lst = samples_map.setdefault(s, [])
                                if len(lst) < 120:
                                    hi, wi = all_frames[s][0].shape[:2]
                                    hc.setdefault("sizes", {})[s] = (wi, hi)
                                    hc["sizes"][0] = (w0, h0)
                                    lst.append((
                                        k0.copy(),
                                        obs.scores.copy() if obs.scores is not None else None,
                                        ki.copy(),
                                        raw_i.scores.copy() if raw_i.scores is not None else None,
                                    ))
                        from mlbodytracking.solve.triangulate import triangulate_multiview
                        cfg_app = self.runtime.get("config") if self.runtime is not None else None
                        reproj_thr = float(getattr(getattr(cfg_app, "solve", None), "reproj_max_px", 28.0))
                        w_pts, valid, tri_stats = triangulate_multiview(views, max_reproj_px=reproj_thr)
                        if tri_stats["triangulated"] >= 8:
                            if obs.world_pts is not None and len(obs.world_pts) == len(w_pts) and valid.any():
                                delta = np.median(w_pts[valid] - obs.world_pts[valid], axis=0)
                                merged = obs.world_pts.copy() + delta
                                merged[valid] = w_pts[valid]
                                w_pts = merged
                            obs = replace(obs, world_pts=w_pts)
                        stats["triangulated"] = tri_stats["triangulated"]
                        stats["reproj_px"] = tri_stats["mean_reproj_px"]
                        if skews:
                            stats["cam_skew_ms"] = max(skews.values())

                if self.frame_hook is not None:
                    annotated, stats = self.frame_hook(frame, annotated, stats, obs)
                if draw and ann_slots and self.runtime is not None and ext_map:
                    sv = self.runtime.get("solver")
                    if sv is not None:
                        from mlbodytracking.solve.geometry import draw_slot_floor_geometry
                        cfg_app = self.runtime.get("config")
                        ov = vars(cfg_app.overlay) if cfg_app is not None else None
                        for s, ann_i in ann_slots.items():
                            if s in ext_map:
                                draw_slot_floor_geometry(ann_i, sv, ext_map[s], overlay=ov)
            except Exception:  # keep the worker alive on single-frame failures
                log.exception("pose stage failed")
                time.sleep(0.2)
                continue
            with self._lock:
                self._annotated = annotated
                for s, ann_i in ann_slots.items():
                    self._annotated_slots[s] = ann_i
                active_slots = set(all_frames.keys())
                for stale in [k for k in self._annotated_slots if k not in active_slots]:
                    del self._annotated_slots[stale]
                self._stats = stats

    def annotated(self):
        with self._lock:
            return self._annotated.copy() if self._annotated is not None else None

    def annotated_slot(self, slot: int):
        if slot == 0:
            return self.annotated()
        with self._lock:
            frm = self._annotated_slots.get(slot)
            return frm.copy() if frm is not None else None

    def stats(self) -> dict:
        with self._lock:
            return dict(self._stats)

    def swap_estimator(self, new_est: PoseEstimator) -> PoseEstimator:
        """Atomically replace estimator so any in-flight process() finishes first."""
        with self._est_lock:
            old = self.estimator
            self.estimator = new_est
            return old

    def build_and_swap(self, builder_fn) -> None:
        """Destroy old estimator and build+install new one under _est_lock
        so DirectML/CUDA sessions never overlap across threads."""
        import gc
        with self._est_lock:
            old = self.estimator
            self.estimator = None
            del old
            gc.collect()
            self.estimator = builder_fn()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3)
