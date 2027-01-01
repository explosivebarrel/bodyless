"""InstantHMR detector (Naturalpad, MHR-format real-time mesh regressor).

Single-image regressor: ONNX fp16 graphs shipped by the repo (~1 ms/person
on desktop RTX per paper; measured ~17 ms end-to-end per person on CUDA/
TRT including crop + MHR body graph — still ~3x faster than Multi-HMR
672_B). Outputs 70 metric camera-centric 3D keypoints (metres, OpenCV
Y-down camera frame — same convention as Multi-HMR); we map them into the
(133, 3) COCO-WholeBody slot layout of the world_pts contract (see
solve/contracts.py).

Person boxes come from our own YOLOX (pose/rtmlib_ext.py) — the repo's
demo uses RF-DETR, but any tight person box works. The pixel focal is
passed per frame from the project camera-fov convention (solve.fov_deg);
a wrong focal scales the estimated metric distance linearly, so this must
match the calibrated camera.

The instanthmr package is not on PyPI: it is a plain module inside the
repo checkout — point IHMR_REPO (env) at it, alongside ../InstantHMR.
Its PosePipeline path also imports rfdetr lazily; we use InstantHMR
directly and never construct the detector wrapper, so rfdetr is not
needed.
"""

import logging
import math
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from mlbodytracking.overlay import apply_overlay, hex_bgr
from mlbodytracking.solve.contracts import Observation
from mlbodytracking.solve.geometry import focal_px

log = logging.getLogger(__name__)

IHMR_REPO = os.environ.get(
    "IHMR_REPO", str(Path(__file__).resolve().parents[3] / ".." / "InstantHMR"))

# MHR joint names (instanthmr.skeleton.JOINT_NAMES, COCO-17 rooted) ->
# COCO-WholeBody slots of the world_pts contract
MHR_TO_SLOTS = {
    "nose": 0, "left_eye": 1, "right_eye": 2, "left_ear": 3, "right_ear": 4,
    "left_shoulder": 5, "right_shoulder": 6,
    "left_elbow": 7, "right_elbow": 8,
    "left_wrist": 9, "right_wrist": 10,
    "left_hip": 11, "right_hip": 12,
    "left_knee": 13, "right_knee": 14,
    "left_ankle": 15, "right_ankle": 16,
    # toes feed the anthropometry foot length + draw the feet hints
    "right_big_toe_tip": 17, "right_heel": 19,
    "left_big_toe_tip": 20, "left_heel": 22,
}

# stick figure over the slot joints (COCO-WholeBody indices of the
# world_pts contract): arms, torso, legs
_SLOT_EDGES = [(5, 6), (5, 11), (6, 12), (11, 12),
               (5, 7), (7, 9), (6, 8), (8, 10),
               (11, 13), (13, 15), (12, 14), (14, 16)]
_SLOT_JOINTS = sorted({i for e in _SLOT_EDGES for i in e})

# MHR body keypoints for keypoint-guided crop tracking (matches InstantHMR pipeline)
BODY_KEYPOINTS = list(range(21)) + [41, 62] + list(range(63, 70))
DETECTOR_TO_GT_BOX = 1 / 0.866


def keypoint_box(joints_2d: np.ndarray, w: int, h: int, pad: float = 0.15) -> np.ndarray:
    """A detector-like box from a person's 2D keypoints: their extent padded by `pad`
    of its size per side, clipped to the frame."""
    valid_indices = [i for i in BODY_KEYPOINTS if i < len(joints_2d)]
    k = joints_2d[valid_indices] if valid_indices else joints_2d
    c = (k.min(0) + k.max(0)) / 2.0
    half = (k.max(0) - k.min(0)) * (0.5 + pad) / DETECTOR_TO_GT_BOX
    half = np.maximum(half, [25.0, 25.0])
    return np.array([
        max(0.0, c[0] - half[0]),
        max(0.0, c[1] - half[1]),
        min(float(w), c[0] + half[0]),
        min(float(h), c[1] + half[1]),
    ], dtype=np.float32)


def draw_slot_skeleton(img: np.ndarray, j3d: np.ndarray,
                       focal_px: float, color=(0, 200, 0), width: int = 2,
                       joint_r: int = 3) -> np.ndarray:
    """Project the metric slot joints (OpenCV Y-down camera frame) and draw
    them — the package's joints_2d are crop-local, not frame pixels."""
    h, w = img.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    pts = {}
    for i in _SLOT_JOINTS:
        p = j3d[i]
        z = max(float(p[2]), 1e-3)
        pts[i] = (int(round(cx + p[0] * focal_px / z)),
                  int(round(cy + p[1] * focal_px / z)))
    for a, b in _SLOT_EDGES:
        cv2.line(img, pts[a], pts[b], color, width, cv2.LINE_AA)
    for i in _SLOT_JOINTS:
        cv2.circle(img, pts[i], joint_r, color, -1, cv2.LINE_AA)
    return img


class InstantHMRDetector:
    """Detector strategy wrapping the InstantHMR ONNX graphs."""
    name = "instanthmr"

    def __init__(self, repo_path: str = IHMR_REPO, model: str = "medium",
                 fit: int = 1, device: str = "cuda", engine: str = "cuda",
                 fov_deg: float = 113.0,
                 det_model_path: str = "models/yolox_m_640x640.onnx",
                 det_frequency: int = 8,
                 det_precision: str = "fp16",
                 det_cadence_mode: str = "periodic",
                 det_interval_s: float = 2.0,
                 det_score_thr: float = 0.35,
                 pose_filter: str = "off",
                 overlay: dict | None = None):
        self.repo = repo_path
        self.model = model
        self.fit = fit
        self.pose_filter_kind = (pose_filter or "off").strip().lower()
        self._slot_pose_filters: dict[int, Any] = {}
        self.device = device  # cuda:N | cpu
        self.engine = engine  # cuda | tensorrt
        self.fov_deg = fov_deg
        self.det_model_path = det_model_path
        self.det_precision = det_precision  # fp16 | fp32
        self.det_cadence_mode = det_cadence_mode  # periodic | loss_only
        self.det_interval_s = float(det_interval_s)
        self.det_score_thr = float(det_score_thr)
        self.det_frequency = max(1, det_frequency)
        self._box_cache: np.ndarray | None = None
        self._since_det = 0
        self._last_det_time = 0.0
        self._last_score: float = 0.0
        self._consecutive_misses = 0
        self._active_slot = 0
        self._slot_states: dict[int, dict[str, Any]] = {}
        self._hmr = None
        self._det = None
        self._load_lock = threading.Lock()
        self.provider = None  # status payload (main.py reads .providers)
        self.overlay: dict = apply_overlay(None, overlay)

    def update_detector_config(self, det_precision: str | None = None,
                               det_cadence_mode: str | None = None,
                               det_interval_s: float | None = None,
                               det_score_thr: float | None = None,
                               pose_filter: str | None = None) -> None:
        """Dynamically update detector parameters without reloading InstantHMR."""
        if pose_filter is not None:
            kind = pose_filter.strip().lower()
            if kind != self.pose_filter_kind:
                self.pose_filter_kind = kind
                self._slot_pose_filters.clear()
                log.info("InstantHMR pre-mesh pose_filter set to %s", kind)
        if det_cadence_mode is not None:
            self.det_cadence_mode = det_cadence_mode
        if det_interval_s is not None:
            self.det_interval_s = float(det_interval_s)
        if det_score_thr is not None:
            self.det_score_thr = float(det_score_thr)
            if self._det is not None and hasattr(self._det, "score_thr"):
                self._det.score_thr = self.det_score_thr
        if det_precision is not None and det_precision != self.det_precision:
            self.det_precision = det_precision
            if self._det is not None:
                det_path = self._resolve_det_path()
                from mlbodytracking.pose.rtmlib_ext import CachedYOLOX
                self._det = CachedYOLOX(det_path,
                                        model_input_size=(640, 640),
                                        backend="onnxruntime", device=self.device,
                                        score_thr=self.det_score_thr)
                log.info("InstantHMR YOLOX reloaded: %s (precision=%s)", det_path, self.det_precision)

    def _resolve_det_path(self) -> str:
        det_path = self.det_model_path
        if self.det_precision == "fp16":
            if det_path.endswith(".onnx") and not det_path.endswith(".fp16.onnx"):
                fp16_cand = det_path.replace(".onnx", ".fp16.onnx")
                if os.path.exists(fp16_cand):
                    det_path = fp16_cand
        elif self.det_precision == "fp32":
            if det_path.endswith(".fp16.onnx"):
                det_path = det_path.replace(".fp16.onnx", ".onnx")
        return det_path

    def apply_overlay(self, patch: dict | None) -> None:
        """Live overlay style (config overlay section)."""
        self.overlay = apply_overlay(None, patch)

    @property
    def providers(self) -> dict:
        """Status-payload compat with RTMW3D (main.py reads .providers)."""
        det_sess = getattr(self._det, "session", None) if self._det is not None else None
        det_ep = det_sess.get_providers()[0] if det_sess is not None else "loading"
        return {"pose_model": self.provider or f"loading ({self.device})",
                "det_model": det_ep}

    def _ensure_loaded(self):
        if self._hmr is not None and self._det is not None:
            return
        with self._load_lock:
            if self._hmr is not None and self._det is not None:
                return
            from mlbodytracking.ort_setup import setup_cuda_dlls
            setup_cuda_dlls()
            sys.path.insert(0, self.repo)
            from mlbodytracking.hardware import ort_providers_for_device
            provs = ort_providers_for_device(self.device)
            is_dml = isinstance(provs[0], tuple) and provs[0][0] == "DmlExecutionProvider"
            t0 = time.perf_counter()

            if self._hmr is None:
                from instanthmr import InstantHMR, resolve_model
                from instanthmr.models import resolve_body
                model_path = resolve_model(self.model, fit=self.fit)
                body_path = resolve_body(model_path)
                log.info(
                    "InstantHMR loading %s (fit=%d, engine=%s, device=%s)...",
                    self.model, self.fit, self.engine, self.device,
                )
                init_dev = "cpu" if is_dml else self.device
                hmr = InstantHMR(model_path, body_path, device=init_dev,
                                 max_batch=1 if is_dml else 4)
                if is_dml:
                    hmr.network.set_providers(provs)
                    if getattr(hmr, "body", None) is not None:
                        hmr.body.set_providers(provs)
                elif self.engine == "tensorrt":
                    import onnxruntime as ort
                    if "TensorrtExecutionProvider" not in ort.get_available_providers():
                        raise RuntimeError("TensorRT requested, but TensorrtExecutionProvider is not available")
                    dev_id = self._cuda_dev_id()
                    cache_dir = str(Path("models/trt_cache") / f"instanthmr-{self.model}-fit{self.fit}-gpu{dev_id}")
                    has_cache = Path(cache_dir).exists() and any(Path(cache_dir).glob("*.engine"))
                    Path(cache_dir).mkdir(parents=True, exist_ok=True)
                    if not has_cache:
                        log.warning(
                            "InstantHMR: compiling NEW TensorRT engine for %s (fit=%d) on gpu:%d — "
                            "this can take 2-5 min and ~4 GB RAM on first run (cache: %s)",
                            self.model, self.fit, dev_id, cache_dir,
                        )
                    else:
                        log.info("InstantHMR: loading cached TensorRT engine from %s", cache_dir)
                    img_sz = int(getattr(hmr, "input_size", 288))
                    n_c = int(getattr(hmr, "n_crops", 0))
                    if n_c == 0:
                        min_s = f"image:1x3x{img_sz}x{img_sz},cliff_cond:1x3"
                        max_s = f"image:2x3x{img_sz}x{img_sz},cliff_cond:2x3"
                    else:
                        min_s = f"image:{n_c}x{img_sz}x{img_sz}x3,cliff_cond:{n_c}x3,crop_box:{n_c}x4,cam:1x3"
                        max_s = min_s
                    trt_opts = {
                        "device_id": dev_id,
                        "trt_fp16_enable": True,
                        "trt_max_workspace_size": 1024 * (1 << 20),
                        "trt_engine_cache_enable": True,
                        "trt_engine_cache_path": cache_dir,
                        "trt_timing_cache_enable": True,
                        "trt_timing_cache_path": cache_dir,
                        "trt_profile_min_shapes": min_s,
                        "trt_profile_opt_shapes": max_s,
                        "trt_profile_max_shapes": max_s,
                    }
                    trt_provs = [
                        ("TensorrtExecutionProvider", trt_opts),
                        ("CUDAExecutionProvider", {"device_id": dev_id}),
                        "CPUExecutionProvider",
                    ]
                    hmr.network.set_providers(trt_provs)
                    if getattr(hmr, "_binding", None) is not None and dev_id != 0:
                        hmr._inputs = {
                            k: ort.OrtValue.ortvalue_from_numpy(np.zeros(*v), "cuda", dev_id)
                            for k, v in {
                                "image": ((n_c, img_sz, img_sz, 3), np.uint8),
                                "cliff_cond": ((n_c, 3), np.float32),
                                "crop_box": ((n_c, 4), np.float32),
                                "cam": ((1, 3), np.float32),
                            }.items()
                        }
                        hmr._binding = hmr.network.io_binding()
                        for k, v in hmr._inputs.items():
                            hmr._binding.bind_ortvalue_input(k, v)
                        for k in ("mhr_params", "shape_params", "cam_trans", "joints_2d"):
                            hmr._binding.bind_output(k, "cuda", dev_id)
                elif getattr(hmr, "_binding", None) is not None and self._cuda_dev_id() != 0:
                    # Upstream InstantHMR._bind_cuda_graph hardcodes CUDA device 0;
                    # rebind its IOBinding buffers to the selected GPU (e.g. cuda:1).
                    import onnxruntime as ort
                    dev_id = self._cuda_dev_id()
                    n_c, s_sz = hmr.n_crops, hmr.input_size
                    shapes = {
                        "image": ((n_c, s_sz, s_sz, 3), np.uint8),
                        "cliff_cond": ((n_c, 3), np.float32),
                        "crop_box": ((n_c, 4), np.float32),
                        "cam": ((1, 3), np.float32),
                    }
                    hmr._inputs = {
                        k: ort.OrtValue.ortvalue_from_numpy(np.zeros(*v), "cuda", dev_id)
                        for k, v in shapes.items()
                    }
                    hmr._binding = hmr.network.io_binding()
                    for k, v in hmr._inputs.items():
                        hmr._binding.bind_ortvalue_input(k, v)
                    for k in ("mhr_params", "shape_params", "cam_trans", "joints_2d"):
                        hmr._binding.bind_output(k, "cuda", dev_id)
                hmr.warmup(1)
                # Swap full 18,439-vertex MHR body graph to the pruned 468-vertex
                # joints-only model on CPU (~0.9 ms vs ~8.6 ms on GTX 1660 CUDA).
                if not is_dml and getattr(hmr, "body", None) is not None:
                    try:
                        import onnxruntime as ort
                        from mlbodytracking.pose.mhr_prune import ensure_pruned_mhr_body
                        pruned_body = ensure_pruned_mhr_body(body_path)
                        if Path(pruned_body) != Path(body_path):
                            bopts = ort.SessionOptions()
                            bopts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                            bopts.intra_op_num_threads = 2
                            bopts.log_severity_level = 3
                            hmr.body = ort.InferenceSession(
                                str(pruned_body),
                                sess_options=bopts,
                                providers=["CPUExecutionProvider"],
                            )
                            log.info("InstantHMR body swapped to pruned %s (CPUExecutionProvider, 2 threads)",
                                     pruned_body.name)
                    except Exception as exc:
                        log.warning("Could not load pruned MHR body (%s); keeping original", exc)
                self.provider = hmr.network.get_providers()[0]
                self._hmr = hmr

            if self._det is None:
                det_path = self._resolve_det_path()
                from mlbodytracking.pose.rtmlib_ext import CachedYOLOX
                det = CachedYOLOX(det_path,
                                  model_input_size=(640, 640),
                                  backend="onnxruntime", device=self.device,
                                  score_thr=self.det_score_thr)
                if is_dml and getattr(det, "session", None) is not None:
                    det.session.set_providers(provs)
                self._det = det
                log.info("InstantHMR loaded: %s (fit=%d) provider=%s, detector=%s (prec=%s, mode=%s, int=%.1fs, thr=%.2f) in %.1fs",
                         self.model, self.fit, self.provider,
                         Path(det_path).name, self.det_precision, self.det_cadence_mode,
                         self.det_interval_s, self.det_score_thr,
                         time.perf_counter() - t0)

    def _focal_px(self, w: float, h: float = 0.0) -> float:
        return focal_px(int(w), int(h) if h > 0 else int(w), self.fov_deg)

    def _person_box(
        self, frame_bgr: np.ndarray, allow_periodic: bool = True
    ) -> tuple[np.ndarray | None, float, bool]:
        """Returns (box [4], score, ran_det).
        When ran_det is False, returns tracked box from keypoints and last score.
        When tracking is lost, returns (None, 0.0, True).
        """
        now = time.monotonic()
        need_det = False
        if self._box_cache is None or self._last_score < self.det_score_thr:
            need_det = True
        elif allow_periodic and self.det_cadence_mode == "periodic":
            if (now - self._last_det_time) >= self.det_interval_s or self._since_det >= self.det_frequency:
                need_det = True

        if not need_det:
            self._since_det += 1
            return self._box_cache, self._last_score, False

        self._since_det = 1
        self._last_det_time = now

        if self._det is None:
            return None, 0.0, False
        if hasattr(self._det, "detect"):
            boxes, scores = self._det.detect(frame_bgr)
        else:
            raw = np.atleast_2d(self._det(frame_bgr))
            boxes = raw
            scores = np.ones(len(boxes), dtype=np.float32) if len(boxes) > 0 else np.zeros(0, dtype=np.float32)

        if len(boxes) == 0 or len(scores) == 0:
            self._consecutive_misses += 1
            if self._consecutive_misses >= 2 or self._box_cache is None:
                self._box_cache = None
                self._last_score = 0.0
                return None, 0.0, True
            self._last_score = max(0.0, self._last_score * 0.5)
            return self._box_cache, self._last_score, True

        self._consecutive_misses = 0
        best_idx = int(np.argmax(scores))
        raw_box = boxes[best_idx]
        self._last_score = round(float(scores[best_idx]), 4)

        h, w = frame_bgr.shape[:2]
        bw = raw_box[2] - raw_box[0]
        bh = raw_box[3] - raw_box[1]
        pad_x = bw * 0.06
        pad_y = bh * 0.06
        self._box_cache = np.array([
            max(0.0, raw_box[0] - pad_x),
            max(0.0, raw_box[1] - pad_y),
            min(float(w), raw_box[2] + pad_x),
            min(float(h), raw_box[3] + pad_y),
        ], dtype=np.float32)
        return self._box_cache, self._last_score, True

    def _switch_slot(self, slot: int) -> None:
        if slot == self._active_slot:
            return
        self._slot_states[self._active_slot] = {
            "_box_cache": self._box_cache,
            "_since_det": self._since_det,
            "_last_det_time": self._last_det_time,
            "_last_score": self._last_score,
            "_consecutive_misses": self._consecutive_misses,
        }
        st = self._slot_states.get(slot)
        if st is None:
            self._box_cache = None
            self._since_det = 0
            self._last_det_time = 0.0
            self._last_score = 0.0
            self._consecutive_misses = 0
        else:
            self._box_cache = st["_box_cache"]
            self._since_det = st["_since_det"]
            self._last_det_time = st["_last_det_time"]
            self._last_score = st["_last_score"]
            self._consecutive_misses = st["_consecutive_misses"]
        self._active_slot = slot

    def _cuda_dev_id(self) -> int:
        if ":" in self.device:
            try:
                return int(self.device.split(":")[-1])
            except ValueError:
                pass
        return 0

    def _get_slot_pose_filter(self, slot: int):
        """Return a per-slot InstantHMR PoseFilter, or None when disabled."""
        kind = getattr(self, "pose_filter_kind", "off")
        if not kind or kind == "off":
            return None
        pf = self._slot_pose_filters.get(slot)
        if pf is not None:
            return pf
        try:
            sys.path.insert(0, self.repo)
            from instanthmr.smoothing import PoseFilter
            pf = PoseFilter(kind=kind)
            self._slot_pose_filters[slot] = pf
            return pf
        except Exception as exc:
            log.warning("InstantHMR PoseFilter(%r) unavailable: %s", kind, exc)
            return None

    def _can_cuda_iobind(self) -> bool:
        if self._hmr is None or not isinstance(getattr(self._hmr, "n_crops", None), int):
            return False
        if self.provider not in ("CUDAExecutionProvider", "TensorrtExecutionProvider"):
            return False
        if getattr(self, "pose_filter_kind", "off") != "off":
            return False
        if getattr(self._hmr, "pose_filter", None) is not None:
            return False
        body = getattr(self._hmr, "body", None)
        if body is None:
            return False
        body_eps = body.get_providers()
        return bool(body_eps and body_eps[0] in ("CUDAExecutionProvider", "TensorrtExecutionProvider"))

    def _normalise_crop(self, crop: np.ndarray) -> np.ndarray:
        mod = sys.modules.get(type(self._hmr).__module__)
        if mod is not None and hasattr(mod, "_normalise"):
            return mod._normalise(crop)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        return np.ascontiguousarray(((crop.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1))

    def _run_fit0_iobind(self, crops: np.ndarray, cliffs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run network + body keeping mhr_params & shape_params in CUDA VRAM via IOBinding."""
        iob = self._hmr.network.io_binding()
        iob.bind_cpu_input("image", np.ascontiguousarray(crops, dtype=np.float32))
        iob.bind_cpu_input("cliff_cond", np.ascontiguousarray(cliffs, dtype=np.float32))
        dev_id = self._cuda_dev_id()
        iob.bind_output("mhr_params", "cuda", dev_id)
        iob.bind_output("shape_params", "cuda", dev_id)
        iob.bind_output("cam_trans", "cpu")
        iob.bind_output("joints_2d", "cpu")
        self._hmr.network.run_with_iobinding(iob)
        mhr_ov, shape_ov, cam_ov, j2d_ov = iob.get_outputs()

        body_iob = self._hmr.body.io_binding()
        body_iob.bind_ortvalue_input("mhr_params", mhr_ov)
        body_iob.bind_ortvalue_input("shape_params", shape_ov)
        body_iob.bind_output("joints_3d", "cpu")
        self._hmr.body.run_with_iobinding(body_iob)
        joints_3d = body_iob.copy_outputs_to_cpu()[0]
        return joints_3d, cam_ov.numpy(), j2d_ov.numpy()

    def _map_mhr_to_coco(self, j3d_mhr: np.ndarray, j2d_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        j3d = np.zeros((133, 3), dtype=np.float32)
        j2d = np.zeros((133, 2), dtype=np.float32)
        names = self._joint_names()
        for name, slot in MHR_TO_SLOTS.items():
            idx = names[name]
            j3d[slot] = j3d_mhr[idx]
            if idx < len(j2d_raw):
                j2d[slot] = j2d_raw[idx]
        return j3d, j2d

    def process(self, frame_bgr: np.ndarray, draw: bool = False, slot: int = 0,
                allow_periodic: bool = True
                ) -> tuple[np.ndarray | None, dict, Observation]:
        self._switch_slot(slot)
        self._ensure_loaded()
        h, w = frame_bgr.shape[:2]

        t0 = time.perf_counter()
        t_det = time.perf_counter()
        box, score, ran_det = self._person_box(frame_bgr, allow_periodic=allow_periodic)
        det_ms = (time.perf_counter() - t_det) * 1000 if ran_det else 0.0
        detected = box is not None and score >= self.det_score_thr
        j3d = None
        j2d = None
        body_score = score if detected else 0.0
        t_pose = time.perf_counter()
        if detected:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            focal = self._focal_px(w, h)
            j3d_mhr = None
            j2d_raw = None
            body_score = float(score)
            if isinstance(getattr(self._hmr, "n_crops", None), int) and hasattr(self._hmr, "body"):
                boxes_arg = [np.asarray(box, dtype=np.float32)]
                if self._hmr.n_crops == 0 and self._can_cuda_iobind() and hasattr(self._hmr, "_crop"):
                    crop, cliff, sq = self._hmr._crop(rgb, boxes_arg[0], 1.0, focal)
                    crops_arr = self._normalise_crop(crop)[None]
                    cliffs_arr = np.asarray(cliff, dtype=np.float32)[None]
                    joints_3d, cam_trans, j2d_norm = self._run_fit0_iobind(crops_arr, cliffs_arr)
                    sq_arr = np.asarray(sq, dtype=np.float32)
                    j3d_mhr = joints_3d[0] + cam_trans[0]
                    j2d_raw = np.asarray((j2d_norm[0] + 1.0) * 0.5 * sq_arr[2:] + sq_arr[:2], dtype=np.float32)
                else:
                    outs = (
                        self._hmr._estimate_fit(rgb, boxes_arg, focal)
                        if self._hmr.n_crops
                        else self._hmr._estimate(rgb, boxes_arg, focal)
                    )
                    pf = self._get_slot_pose_filter(slot)
                    if pf is not None:
                        outs["mhr_params"] = pf(boxes_arg, outs["mhr_params"], time.monotonic())
                    elif getattr(self._hmr, "pose_filter", None) is not None:
                        outs["mhr_params"] = self._hmr.pose_filter(boxes_arg, outs["mhr_params"], time.monotonic())
                    joints_3d = self._hmr.body.run(
                        ["joints_3d"],
                        {"mhr_params": outs["mhr_params"], "shape_params": outs["shape_params"]},
                    )[0]
                    j3d_mhr = joints_3d[0] + outs["cam_trans"][0]
                    j2d_raw = np.asarray(outs["joints_2d"][0], dtype=np.float32)
            else:
                preds = self._hmr.predict(rgb, [box], confidences=[score], focal=focal)
                if preds:
                    p = preds[0]
                    j3d_mhr = p.joints_3d_local + p.cam_trans
                    j2d_raw = np.asarray(p.joints_2d, dtype=np.float32)
                    body_score = float(p.confidence)
            if j3d_mhr is not None and j2d_raw is not None:
                j3d, j2d = self._map_mhr_to_coco(j3d_mhr, j2d_raw)

                # Smooth keypoint box tracking for subsequent frames
                if body_score >= self.det_score_thr and len(j2d_raw) > 0:
                    self._box_cache = keypoint_box(j2d_raw, w, h)
                    self._consecutive_misses = 0
                else:
                    self._consecutive_misses += 1
                    self._box_cache = None
            else:
                self._consecutive_misses += 1
                self._box_cache = None
                detected = False
                body_score = 0.0
        else:
            self._box_cache = None
            detected = False
            body_score = 0.0

        pose_ms = (time.perf_counter() - t_pose) * 1000 if detected else 0.0
        infer_ms = (time.perf_counter() - t0) * 1000

        t_draw = time.perf_counter()
        annotated = None
        if draw:
            annotated = frame_bgr.copy()
            if detected and j3d is not None:
                ov = self.overlay
                draw_slot_skeleton(annotated, j3d, self._focal_px(w, h),
                                   hex_bgr(ov["cam_skel_color"], (0, 200, 0)),
                                   int(ov["cam_skel_width"]),
                                   int(ov["cam_skel_width"]) + 1)
        draw_ms = (time.perf_counter() - t_draw) * 1000 if draw else 0.0

        stats = {
            "infer_ms": round(infer_ms, 1),
            "det_ms": round(det_ms, 1),
            "pose_ms": round(pose_ms, 1),
            "draw_ms": round(draw_ms, 1),
            "detected": detected,
            "persons": 1 if detected else 0,
            "mean_score": round(body_score, 2),
            "body_score": round(body_score, 2),
        }
        obs = Observation(k2d=j2d if detected else None,
                          scores=None,
                          world_pts=j3d if detected else None,
                          frame_w=w, frame_h=h)
        return annotated, stats, obs

    def process_batch(
        self, frames_by_slot: dict[int, np.ndarray], draw: bool = False
    ) -> dict[int, tuple[np.ndarray | None, dict, Observation]]:
        """Batch N camera frames into a single GPU pass when CUDA/TRT + fit=0 is active."""
        self._ensure_loaded()
        can_batch = (
            len(frames_by_slot) >= 2
            and self.provider in ("CUDAExecutionProvider", "TensorrtExecutionProvider")
            and getattr(self._hmr, "n_crops", None) == 0
            and hasattr(self._hmr, "_crop")
            and hasattr(self._hmr, "body")
        )
        if not can_batch:
            out_single: dict[int, tuple[np.ndarray | None, dict, Observation]] = {}
            periodic_det_used = False
            for s, fr in frames_by_slot.items():
                res = self.process(fr, draw=draw, slot=s, allow_periodic=not periodic_det_used)
                if res[1].get("det_ms", 0.0) > 0.0:
                    periodic_det_used = True
                out_single[s] = res
            return out_single

        t0 = time.perf_counter()
        slot_meta: dict[int, dict] = {}
        det_ms_total = 0.0
        batch_slots: list[int] = []
        crops_list: list[np.ndarray] = []
        cliffs_list: list[np.ndarray] = []
        squares_list: list[np.ndarray] = []
        periodic_det_used = False

        for s, frame_bgr in frames_by_slot.items():
            self._switch_slot(s)
            h, w = frame_bgr.shape[:2]
            t_det = time.perf_counter()
            box, score, ran_det = self._person_box(frame_bgr, allow_periodic=not periodic_det_used)
            if ran_det:
                periodic_det_used = True
            det_ms = (time.perf_counter() - t_det) * 1000 if ran_det else 0.0
            det_ms_total += det_ms
            detected = box is not None and score >= self.det_score_thr
            slot_meta[s] = {"frame": frame_bgr, "h": h, "w": w, "det_ms": det_ms,
                            "detected": detected, "score": float(score) if detected else 0.0,
                            "box": np.asarray(box, dtype=np.float32) if detected else None}
            if detected:
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                crop, cliff, sq = self._hmr._crop(rgb, np.asarray(box, dtype=np.float32), 1.0, self._focal_px(w, h))
                batch_slots.append(s)
                crops_list.append(self._normalise_crop(crop))
                cliffs_list.append(np.asarray(cliff, dtype=np.float32))
                squares_list.append(np.asarray(sq, dtype=np.float32))

        t_pose = time.perf_counter()
        j3d_map: dict[int, np.ndarray] = {}
        j2d_map: dict[int, np.ndarray] = {}
        if batch_slots:
            crops_arr = np.stack(crops_list)
            cliffs_arr = np.stack(cliffs_list)
            mb = max(1, int(getattr(self._hmr, "max_batch", 4)))
            use_iob = self._can_cuda_iobind()
            j3d_chunks, cam_chunks, j2d_chunks = [], [], []
            for start in range(0, len(batch_slots), mb):
                c_sub = crops_arr[start:start + mb]
                cl_sub = cliffs_arr[start:start + mb]
                if use_iob:
                    j3_b, cam_b, j2_b = self._run_fit0_iobind(c_sub, cl_sub)
                else:
                    names = ["mhr_params", "shape_params", "cam_trans", "joints_2d"]
                    mhr_p, shp_p, cam_b, j2_b = self._hmr.network.run(
                        names, {"image": c_sub, "cliff_cond": cl_sub}
                    )
                    if getattr(self, "pose_filter_kind", "off") != "off":
                        now_pf = time.monotonic()
                        mhr_p = mhr_p.copy()
                        for bi, sl in enumerate(batch_slots[start:start + mb]):
                            pf = self._get_slot_pose_filter(sl)
                            if pf is not None and slot_meta[sl]["box"] is not None:
                                b_arr = [slot_meta[sl]["box"]]
                                mhr_p[bi:bi + 1] = pf(b_arr, mhr_p[bi:bi + 1], now_pf)
                    j3_b = self._hmr.body.run(["joints_3d"], {"mhr_params": mhr_p, "shape_params": shp_p})[0]
                j3d_chunks.append(j3_b)
                cam_chunks.append(cam_b)
                j2d_chunks.append(j2_b)

            j3d_all = np.concatenate(j3d_chunks, axis=0)
            cam_all = np.concatenate(cam_chunks, axis=0)
            j2d_all = np.concatenate(j2d_chunks, axis=0)
            sq_all = np.stack(squares_list)
            j2d_px = (j2d_all + 1.0) * 0.5 * sq_all[:, None, 2:] + sq_all[:, None, :2]

            for idx_b, s in enumerate(batch_slots):
                m = slot_meta[s]
                self._switch_slot(s)
                j3d_mhr = j3d_all[idx_b] + cam_all[idx_b]
                j2d_raw = np.asarray(j2d_px[idx_b], dtype=np.float32)
                j3d_c, j2d_c = self._map_mhr_to_coco(j3d_mhr, j2d_raw)
                j3d_map[s] = j3d_c
                j2d_map[s] = j2d_c
                if m["score"] >= self.det_score_thr and len(j2d_raw) > 0:
                    self._box_cache = keypoint_box(j2d_raw, m["w"], m["h"])
                    self._consecutive_misses = 0
                else:
                    self._consecutive_misses += 1
                    self._box_cache = None

        pose_ms_total = (time.perf_counter() - t_pose) * 1000 if batch_slots else 0.0
        pose_ms_each = pose_ms_total / max(1, len(batch_slots))
        infer_ms_total = (time.perf_counter() - t0) * 1000
        infer_ms_each = infer_ms_total / max(1, len(frames_by_slot))

        out: dict[int, tuple[np.ndarray | None, dict, Observation]] = {}
        for s, m in slot_meta.items():
            t_draw = time.perf_counter()
            annotated = None
            j3d_c = j3d_map.get(s)
            j2d_c = j2d_map.get(s)
            det_ok = m["detected"] and j3d_c is not None
            if draw:
                annotated = m["frame"].copy()
                if det_ok and j3d_c is not None:
                    ov = self.overlay
                    draw_slot_skeleton(annotated, j3d_c, self._focal_px(m["w"], m["h"]),
                                       hex_bgr(ov["cam_skel_color"], (0, 200, 0)),
                                       int(ov["cam_skel_width"]),
                                       int(ov["cam_skel_width"]) + 1)
            draw_ms = (time.perf_counter() - t_draw) * 1000 if draw else 0.0
            st = {
                "infer_ms": round(infer_ms_each, 1),
                "det_ms": round(m["det_ms"], 1),
                "pose_ms": round(pose_ms_each if det_ok else 0.0, 1),
                "draw_ms": round(draw_ms, 1),
                "detected": det_ok,
                "persons": 1 if det_ok else 0,
                "mean_score": round(m["score"], 2),
                "body_score": round(m["score"], 2),
            }
            obs = Observation(k2d=j2d_c if det_ok else None,
                              scores=None,
                              world_pts=j3d_c if det_ok else None,
                              frame_w=m["w"], frame_h=m["h"])
            out[s] = (annotated, st, obs)
        return out

    def _joint_names(self) -> dict:
        if not hasattr(self, "_names_cache"):
            sys.path.insert(0, self.repo)
            from instanthmr.skeleton import JOINT_NAMES
            self._names_cache = {str(n): i for i, n in
                                 enumerate(JOINT_NAMES)}
        return self._names_cache

    def close(self) -> None:
        self._hmr = None
        self._det = None
        self._load_lock = threading.Lock()
