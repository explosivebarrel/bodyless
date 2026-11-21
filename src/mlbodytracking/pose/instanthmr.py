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
                 det_frequency: int = 8, overlay: dict | None = None):
        self.repo = repo_path
        self.model = model
        self.fit = fit
        self.device = device  # cuda | tensorrt | cpu
        self.fov_deg = fov_deg
        self.det_model_path = det_model_path
        # person re-detection cadence: the HMR graph itself localizes fine
        # within a slightly stale crop, and YOLOX per frame would eat the
        # speed advantage over Multi-HMR (whose detection is free inside
        # its score map)
        self.det_frequency = max(1, det_frequency)
        self._box_cache: np.ndarray | None = None
        self._since_det = 0
        self._consecutive_misses = 0
        self._hmr = None
        self._det = None
        self.provider = None  # status payload (main.py reads .providers)
        self.overlay: dict = apply_overlay(None, overlay)

    def apply_overlay(self, patch: dict | None) -> None:
        """Live overlay style (config overlay section)."""
        self.overlay = apply_overlay(None, patch)

    @property
    def providers(self) -> dict:
        """Status-payload compat with RTMW3D (main.py reads .providers)."""
        return {"pose_model": self.provider or f"loading ({self.device})",
                "det_model": "CUDAExecutionProvider"}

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
        self._hmr = InstantHMR(model_path, body_path, device=self.device,
                               max_batch=1)
        self._hmr.warmup(1)
        self.provider = self._hmr.provider
        from mlbodytracking.pose.rtmlib_ext import CachedYOLOX
        self._det = CachedYOLOX(self.det_model_path,
                                model_input_size=(640, 640),
                                backend="onnxruntime", device="cuda",
                                score_thr=0.3)
        log.info("InstantHMR loaded: %s (fit=%d) provider=%s in %.1fs",
                 model_path.name, self.fit, self.provider,
                 time.perf_counter() - t0)

    def _focal_px(self, w: float, h: float = 0.0) -> float:
        return focal_px(int(w), int(h) if h > 0 else int(w), self.fov_deg)

    def _person_box(self, frame_bgr: np.ndarray) -> tuple[np.ndarray | None, bool]:
        # reuse keypoint-tracked / cached box between re-detections (det_frequency)
        if self._box_cache is not None and self._since_det < self.det_frequency:
            self._since_det += 1
            return self._box_cache, False

        boxes = np.atleast_2d(self._det(frame_bgr))
        # Always reset cadence counter so missed detections don't hammer the detector on every frame
        self._since_det = 1
        if boxes.size == 0 or boxes.shape[1] < 4:
            return self._box_cache, True  # keep tracked box over a missed det

        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        raw_box = boxes[int(np.argmax(areas))]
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
        return self._box_cache, True

    def process(self, frame_bgr: np.ndarray, draw: bool = False
                ) -> tuple[np.ndarray | None, dict, Observation]:
        self._ensure_loaded()
        h, w = frame_bgr.shape[:2]

        t0 = time.perf_counter()
        t_det = time.perf_counter()
        box, ran_det = self._person_box(frame_bgr)
        det_ms = (time.perf_counter() - t_det) * 1000 if ran_det else 0.0
        detected = box is not None
        j3d = None
        j2d = None
        body_score = None
        t_pose = time.perf_counter()
        if detected:
            preds = self._hmr.predict(frame_bgr[:, :, ::-1], [box],
                                      focal=self._focal_px(w, h))
            if preds:
                p = preds[0]
                # camera-centric metric joints (joints_3d_local + cam_trans)
                j3d_mhr = p.joints_3d_local + p.cam_trans      # (70, 3)
                j2d = np.asarray(p.joints_2d, dtype=np.float32)
                # names -> COCO slots; pelvis slot stays zero (MeshSolver
                # derives the hip from the hips midpoint)
                j3d = np.zeros((133, 3), dtype=np.float32)
                names = self._joint_names()
                for name, slot in MHR_TO_SLOTS.items():
                    j3d[slot] = j3d_mhr[names[name]]
                body_score = float(p.confidence)

                # Smooth keypoint box tracking for subsequent frames
                if body_score > 0.3 and j2d is not None and len(j2d) > 0:
                    self._box_cache = keypoint_box(j2d, w, h)
                    self._consecutive_misses = 0
            else:
                self._consecutive_misses += 1
                if self._consecutive_misses >= 3:
                    self._box_cache = None  # Lost tracking -> trigger full re-detect
        else:
            self._consecutive_misses += 1
            if self._consecutive_misses >= 3:
                self._box_cache = None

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
            "mean_score": body_score,
            "body_score": body_score,
        }
        obs = Observation(k2d=j2d, scores=None, world_pts=j3d,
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
