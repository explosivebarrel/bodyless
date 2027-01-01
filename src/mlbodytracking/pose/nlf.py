"""Optional Neural Localizer Fields (NLF) detector integration scaffold.

Reference: https://github.com/isarandi/nlf (NeurIPS 2024).

NLF provides continuous, distortion-resilient 3D human localization from
arbitrary camera optics. Because no official TensorRT/ONNX pipeline ships
upstream, this adapter loads lazily from a local TorchScript export or
checkout configured via ``NLF_MODEL_PATH`` / ``models/nlf/nlf_s_multi.torchscript``.

When the checkpoint is absent, constructing ``NLFDetector`` succeeds and
raising a clear ``FileNotFoundError`` happens only on inference load so the
rest of BodyLess remains completely unaffected.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from mlbodytracking.overlay import apply_overlay
from mlbodytracking.solve.contracts import Observation

log = logging.getLogger(__name__)

DEFAULT_NLF_MODEL = os.environ.get(
    "NLF_MODEL_PATH",
    str(Path("models") / "nlf" / "nlf_s_multi.torchscript"),
)


class NLFDetector:
    """Lazy TorchScript/PyTorch adapter for Neural Localizer Fields (NLF)."""

    name = "nlf"

    def __init__(
        self,
        model_path: str = DEFAULT_NLF_MODEL,
        engine: str = "torchscript",
        device: str = "cuda:1",
        fov_deg: float = 73.0,
        overlay: dict | None = None,
    ):
        self.model_path = model_path
        self.engine = engine
        self.device = device
        self.fov_deg = fov_deg
        self.overlay = apply_overlay(None, overlay)
        self._model: Any = None
        self._load_lock = threading.Lock()
        self._missing_logged = False
        self.provider = f"nlf ({self.engine}, {self.device})"

    @property
    def providers(self) -> dict[str, str]:
        return {
            "pose_model": self.provider if self._model is not None else f"unloaded ({self.device})",
            "det_model": "built-in",
        }

    def is_available(self) -> bool:
        return Path(self.model_path).exists()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            path = Path(self.model_path)
            if not path.exists():
                raise FileNotFoundError(
                    f"NLF model not found at '{path}'. Export a TorchScript checkpoint "
                    "from https://github.com/isarandi/nlf or set NLF_MODEL_PATH."
                )
            import torch  # type: ignore

            dev = self.device if torch.cuda.is_available() and self.device.startswith("cuda") else "cpu"
            self._model = torch.jit.load(str(path), map_location=dev).eval()
            self.provider = f"nlf-jit ({dev})"
            log.info("NLF loaded from %s on %s", path, dev)

    def apply_overlay(self, patch: dict | None) -> None:
        self.overlay = apply_overlay(None, patch)

    def close(self) -> None:
        self._model = None

    def process(
        self,
        frame_bgr: np.ndarray,
        draw: bool = False,
        slot: int = 0,
    ) -> tuple[np.ndarray | None, dict[str, Any], Observation]:
        h, w = frame_bgr.shape[:2]
        if not self.is_available():
            if not self._missing_logged:
                self._missing_logged = True
                log.warning(
                    "NLF model not found at '%s' — download/export a TorchScript checkpoint "
                    "from https://github.com/isarandi/nlf or set NLF_MODEL_PATH.",
                    self.model_path,
                )
            return (frame_bgr.copy() if draw else None), {
                "infer_ms": 0.0,
                "detected": False,
                "persons": 0,
                "mean_score": None,
                "body_score": None,
                "note": f"NLF model missing: {self.model_path}",
            }, Observation(frame_w=w, frame_h=h)
        t0 = time.perf_counter()
        self._ensure_loaded()
        # Placeholder hook: once a real NLF TorchScript model is placed at
        # self.model_path, wire forward() -> COCO-WholeBody (133, 3) meters.
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        stats = {
            "infer_ms": infer_ms,
            "detected": False,
            "persons": 0,
            "mean_score": None,
            "body_score": None,
            "note": "NLF adapter scaffold loaded; model output mapping not yet configured",
        }
        obs = Observation(
            keypoints=None,
            scores=None,
            k2d=None,
            world_pts=None,
            frame_w=w,
            frame_h=h,
        )
        return (frame_bgr.copy() if draw else None), stats, obs
