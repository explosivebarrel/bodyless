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
                 fit: int = 1, device: str = "cuda", fov_deg: float = 113.0,
                 det_model_path: str = "models/yolox_m_640x640.onnx",
                 det_frequency: int = 8,
                 det_precision: str = "fp16",
                 det_cadence_mode: str = "periodic",
                 det_interval_s: float = 2.0,
                 det_score_thr: float = 0.35,
                 overlay: dict | None = None):
        self.repo = repo_path
        self.model = model
        self.fit = fit
        self.device = device  # cuda | tensorrt | cpu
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
        self.provider = None  # status payload (main.py reads .providers)
        self.overlay: dict = apply_overlay(None, overlay)

    def update_detector_config(self, det_precision: str | None = None,
                               det_cadence_mode: str | None = None,
                               det_interval_s: float | None = None,
                               det_score_thr: float | None = None) -> None:
        """Dynamically update detector parameters without reloading InstantHMR."""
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
        if self._hmr is not None:
            return
        from mlbodytracking.ort_setup import setup_cuda_dlls
        setup_cuda_dlls()
        sys.path.insert(0, self.repo)
        from instanthmr import InstantHMR, resolve_model
        from instanthmr.models import resolve_body
        model_path = resolve_model(self.model, fit=self.fit)
        body_path = resolve_body(model_path)
        t0 = time.perf_counter()
        from mlbodytracking.hardware import ort_providers_for_device
        provs = ort_providers_for_device(self.device)
        is_dml = isinstance(provs[0], tuple) and provs[0][0] == "DmlExecutionProvider"
        init_dev = "cpu" if is_dml else self.device
        self._hmr = InstantHMR(model_path, body_path, device=init_dev,
                               max_batch=1)
        if is_dml:
            self._hmr.network.set_providers(provs)
            if getattr(self._hmr, "body", None) is not None:
                self._hmr.body.set_providers(provs)
        self._hmr.warmup(1)
        self.provider = self._hmr.network.get_providers()[0]
        det_path = self._resolve_det_path()
        from mlbodytracking.pose.rtmlib_ext import CachedYOLOX
        self._det = CachedYOLOX(det_path,
                                model_input_size=(640, 640),
                                backend="onnxruntime", device=self.device,
                                score_thr=self.det_score_thr)
        if is_dml and getattr(self._det, "session", None) is not None:
            self._det.session.set_providers(provs)
        log.info("InstantHMR loaded: %s (fit=%d) provider=%s, detector=%s (prec=%s, mode=%s, int=%.1fs, thr=%.2f) in %.1fs",
                 model_path.name, self.fit, self.provider,
                 Path(det_path).name, self.det_precision, self.det_cadence_mode,
                 self.det_interval_s, self.det_score_thr,
                 time.perf_counter() - t0)

    def _focal_px(self, w: float, h: float = 0.0) -> float:
        return focal_px(int(w), int(h) if h > 0 else int(w), self.fov_deg)

    def _person_box(self, frame_bgr: np.ndarray) -> tuple[np.ndarray | None, float, bool]:
        """Returns (box [4], score, ran_det).
        When ran_det is False, returns tracked box from keypoints and last score.
        When tracking is lost, returns (None, 0.0, True).
        """
        now = time.monotonic()
        need_det = False
        if self._box_cache is None or self._last_score < self.det_score_thr:
            need_det = True
        elif self.det_cadence_mode == "periodic":
            if (now - self._last_det_time) >= self.det_interval_s or self._since_det >= self.det_frequency:
                need_det = True

        if not need_det:
            self._since_det += 1
            return self._box_cache, self._last_score, False

        self._since_det = 1
        self._last_det_time = now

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

    def process(self, frame_bgr: np.ndarray, draw: bool = False, slot: int = 0
                ) -> tuple[np.ndarray | None, dict, Observation]:
        self._switch_slot(slot)
        self._ensure_loaded()
        h, w = frame_bgr.shape[:2]

        t0 = time.perf_counter()
        t_det = time.perf_counter()
        box, score, ran_det = self._person_box(frame_bgr)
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
                outs = (
                    self._hmr._estimate_fit(rgb, boxes_arg, focal)
                    if getattr(self._hmr, "n_crops", 0)
                    else self._hmr._estimate(rgb, boxes_arg, focal)
                )
                if getattr(self._hmr, "pose_filter", None) is not None:
                    outs["mhr_params"] = self._hmr.pose_filter(boxes_arg, outs["mhr_params"], None)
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
                # names -> COCO slots; pelvis slot stays zero (MeshSolver
                # derives the hip from the hips midpoint)
                j3d = np.zeros((133, 3), dtype=np.float32)
                j2d = np.zeros((133, 2), dtype=np.float32)
                names = self._joint_names()
                for name, slot in MHR_TO_SLOTS.items():
                    idx = names[name]
                    j3d[slot] = j3d_mhr[idx]
                    if idx < len(j2d_raw):
                        j2d[slot] = j2d_raw[idx]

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
