"""RTMW3D pose estimation (133 whole-body 3D keypoints, one pass).

Wraps rtmlib's PoseTracker(Wholebody3d) with a local ONNX model file
(downloaded to ``models/``). Reference: docs/03-pose-models.md.
"""

import logging
import threading
import time
from functools import partial

import numpy as np

from mlbodytracking.ort_setup import setup_cuda_dlls

log = logging.getLogger(__name__)

# quality gate metric: only body joints the pipeline actually uses (face and
# hands are frequently unseen and drag the 133-landmark mean to useless levels)
BODY_SCORE_INDICES = [5, 6, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]


class RTMW3D:
    def __init__(self, model_path: str, det_frequency: int = 4,
                 device: str = "cuda", kpt_thr: float = 0.5):
        setup_cuda_dlls()
        # heavy imports deferred: rtmlib + onnxruntime must exist only when pose is enabled
        from rtmlib import PoseTracker, Wholebody3d

        # PoseTracker forwards only mode/to_openpose/backend/device to the
        # solution constructor — partial() is the documented way to bind a
        # local model path (rtmlib pose_tracker.py docstring, Custom example).
        self.tracker = PoseTracker(
            partial(Wholebody3d, pose=model_path),
            det_frequency=det_frequency,  # detector every N frames, bbox reuse between
            tracking=False,               # single-user assumption (docs/01 non-goals)
            backend="onnxruntime",
            device=device,
        )
        self.kpt_thr = kpt_thr
        self.providers = self._session_providers()
        log.info("RTMW3D loaded: providers=%s", self.providers)

    def _session_providers(self) -> dict:
        out = {}
        for name in ("pose_model", "det_model"):
            sess = getattr(getattr(self.tracker, name, None), "session", None)
            out[name] = sess.get_providers()[0] if sess is not None else None
        return out

    def process(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, dict, dict]:
        """frame (BGR) -> (annotated frame, stats dict, raw data dict)."""
        t0 = time.perf_counter()
        keypoints, scores, _simcc, kpt2d = self.tracker(frame_bgr)
        infer_ms = (time.perf_counter() - t0) * 1000

        detected = keypoints is not None and len(keypoints) > 0
        annotated = frame_bgr.copy()
        if detected:
            from rtmlib import draw_skeleton
            annotated = draw_skeleton(annotated, kpt2d, scores, kpt_thr=self.kpt_thr)

        stats = {
            "infer_ms": round(infer_ms, 1),
            "detected": bool(detected),
            "persons": int(len(keypoints)) if detected else 0,
            "mean_score": round(float(np.mean(scores)), 3) if detected else None,
            "body_score": (round(float(np.mean(scores[0][BODY_SCORE_INDICES])), 3)
                           if detected else None),
        }
        raw = {
            "keypoints": keypoints[0] if detected else None,  # (133,3) mixed units
            "scores": scores[0] if detected else None,        # (133,)
            "kpt2d": kpt2d[0] if detected else None,          # (133,2) image px
            "frame_w": frame_bgr.shape[1],
            "frame_h": frame_bgr.shape[0],
        }
        return annotated, stats, raw


class PoseWorker:
    """Runs RTMW3D on the latest camera frame in a background thread.

    frame_hook(frame, annotated, stats, raw) -> (annotated, stats) is invoked
    per fresh frame (solve/OSC stages plug in here) and may update stats.
    """

    def __init__(self, camera, estimator: RTMW3D, frame_hook=None):
        self.camera = camera
        self.estimator = estimator
        self.frame_hook = frame_hook
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._annotated = None
        self._stats: dict = {}
        self._last_ts = 0.0
        self._thread = threading.Thread(target=self._loop, name="pose", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            frame, ts = self.camera.latest()
            if frame is None or ts == self._last_ts:
                time.sleep(0.005)
                continue
            self._last_ts = ts
            try:
                annotated, stats, raw = self.estimator.process(frame)
                if self.frame_hook is not None:
                    annotated, stats = self.frame_hook(frame, annotated, stats, raw)
            except Exception:  # keep the worker alive on single-frame failures
                log.exception("pose stage failed")
                time.sleep(0.2)
                continue
            with self._lock:
                self._annotated = annotated
                self._stats = stats

    def annotated(self):
        with self._lock:
            return self._annotated.copy() if self._annotated is not None else None

    def stats(self) -> dict:
        with self._lock:
            return dict(self._stats)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3)
