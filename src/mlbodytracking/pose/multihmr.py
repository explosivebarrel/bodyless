"""Multi-HMR detector (NAVER, SMPL-X whole-body mesh from one frame).

Produces metric camera-centric 3D joints (j3d, 127 SMPL-X joints in meters)
— no root-relative z, no depth voting needed downstream. Heavy: PyTorch +
DINOv2 backbone, ~1.3 GB checkpoint, 224 ms first call / ~100 ms steady on
an RTX 5060 Ti. Import is deferred to first construction; requires the
multi-hmr repo checkout (MHMR_REPO) with models/ populated per its demo
(multiHMR.pt, SMPLX_NEUTRAL.npz, smpl_mean_params.npz).
"""

import logging
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from mlbodytracking.solve.contracts import Observation

log = logging.getLogger(__name__)

MHMR_REPO = os.environ.get(
    "MHMR_REPO",
    str(Path(__file__).resolve().parents[3] / ".." / "multi-hmr"))
MHMR_CKPT = os.path.join(MHMR_REPO, "models", "multiHMR", "multiHMR.pt")

# SMPL-X joint indices (127-joint layout used by Multi-HMR output)
SMPLX_JOINTS = {
    "pelvis": 0, "l_hip": 1, "r_hip": 2, "l_knee": 4, "r_knee": 5,
    "l_ankle": 7, "r_ankle": 8, "spine3": 9,
    "l_shoulder": 16, "r_shoulder": 17,
}


class MultiHMRDetector:
    """Detector strategy wrapping the Multi-HMR model."""
    name = "multihmr"

    def __init__(self, repo_path: str = MHMR_REPO, img_size: int = 800,
                 fov_deg: float = 97.8, det_thresh: float = 0.3):
        self.repo = repo_path
        self.img_size = img_size
        self.fov_deg = fov_deg
        self.det_thresh = det_thresh
        self._model = None
        self._device = None

    def _ensure_loaded(self):
        if self._model is not None:
            return
        os.environ.setdefault("PYOPENGL_PLATFORM", "")  # no EGL on Windows
        sys.path.insert(0, self.repo)
        os.chdir_default = None
        cwd = os.getcwd()
        try:
            os.chdir(self.repo)  # SMPLX_DIR/MEAN_PARAMS are repo-relative
            from utils import normalize_rgb, get_focalLength_from_fieldOfView
            from model import Model
            import torch as _torch
            ckpt = _torch.load(MHMR_CKPT, map_location="cuda",
                               weights_only=False)
            kwargs = {}
            for k, v in vars(ckpt["args"]).items():
                kwargs[k] = v
            kwargs["type"] = ckpt["args"].train_return_type
            kwargs["img_size"] = ckpt["args"].img_size[0]
            device = _torch.device("cuda")
            model = Model(**kwargs).to(device)
            model.load_state_dict(ckpt["model_state_dict"], strict=False)
            model.eval()
            self._model = model
            self._device = device
            self._normalize_rgb = normalize_rgb
            self._focal_fn = get_focalLength_from_fieldOfView
            self._img_size = ckpt["args"].img_size[0]
        finally:
            os.chdir(cwd)
        log.info("Multi-HMR loaded from %s", MHMR_CKPT)

    def process(self, frame_bgr: np.ndarray, draw: bool = False
                ) -> tuple[np.ndarray | None, dict, Observation]:
        self._ensure_loaded()
        import torch
        from PIL import Image, ImageOps

        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        img_pil = Image.fromarray(
            cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        img_pil = ImageOps.contain(img_pil, (self._img_size,) * 2)
        img_pil = ImageOps.pad(img_pil, size=(self._img_size,) * 2)
        x = torch.from_numpy(
            self._normalize_rgb(np.asarray(img_pil))).unsqueeze(0).to(
            self._device)

        K = torch.eye(3)
        focal = self._focal_fn(fov=self.fov_deg, img_size=self._img_size)
        K[0, 0], K[1, 1] = focal, focal
        K[0, -1], K[1, -1] = self._img_size // 2, self._img_size // 2
        K = K.unsqueeze(0).to(self._device)

        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=True):
                humans = self._model(x, is_training=False,
                                     nms_kernel_size=1,
                                     det_thresh=self.det_thresh, K=K)
        infer_ms = (time.perf_counter() - t0) * 1000

        detected = len(humans) > 0
        j3d = None
        j2d = None
        body_score = None
        if detected:
            # best-scoring human; j3d is camera-centric meters (X right,
            # Y down, Z forward) — flip Y into Unity-LH at the solver side
            best = max(humans, key=lambda d: float(d["scores"]))
            j3d = best["j3d"].float().cpu().numpy()      # (127,3)
            j2d = best["j2d"].float().cpu().numpy()      # (127,2)
            body_score = float(best["scores"])

        stats = {
            "infer_ms": round(infer_ms, 1),
            "detected": detected,
            "persons": len(humans),
            "mean_score": body_score,
            "body_score": body_score,
        }
        obs = Observation(k2d=j2d, scores=None, world_pts=j3d,
                          frame_w=w, frame_h=h)
        return (frame_bgr.copy() if draw else None), stats, obs

    def close(self) -> None:
        self._model = None

