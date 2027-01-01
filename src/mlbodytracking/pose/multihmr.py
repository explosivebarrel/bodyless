"""Multi-HMR detector (NAVER, SMPL-X whole-body mesh from one frame).

Produces metric camera-centric 3D joints (j3d, 127 SMPL-X joints in meters)
— no root-relative z, no depth voting needed downstream. Engines:

- pytorch: the reference path (~230 ms/frame, ViT-L + SDPA math backend).
- onnx / tensorrt: two static graphs exported by scripts/export_multihmr.py
  (models/multihmr/backbone+head, fused fp16 *.opt.onnx preferred for the
  CUDA EP; TRT builds engines into models/multihmr/trt_cache and must take
  the plain fp32 export — the optimizer's NCHWc layout ops crash the TRT
  builder). Detection (threshold + argmax on the 64x64 score map) runs in
  Python; the SMPL-X LBS layer stays in PyTorch (sparse skinning). After
  the ORT sessions are up, the torch backbone/head weights are released
  (~1.2 GB VRAM back).

Import is deferred to first construction; requires the multi-hmr repo
checkout (MHMR_REPO) with models/ populated per its demo (multiHMR.pt,
SMPLX_NEUTRAL.npz, smpl_mean_params.npz).
"""

import gc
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

log = logging.getLogger(__name__)

MHMR_REPO = os.environ.get(
    "MHMR_REPO",
    str(Path(__file__).resolve().parents[3] / ".." / "multi-hmr"))

# SMPL-X joint indices (127-joint layout used by Multi-HMR output)
SMPLX_JOINTS = {
    "pelvis": 0, "l_hip": 1, "r_hip": 2, "l_knee": 4, "r_knee": 5,
    "l_ankle": 7, "r_ankle": 8, "spine3": 9,
    "l_shoulder": 16, "r_shoulder": 17,
}

# COCO-WholeBody slot -> SMPL-X index. world_pts contract (solve/contracts):
# metric camera-space (133, 3) in these slots, so MeshSolver is source-agnostic
# arms + toe slots feed the anthropometry T-pose measure (forearm/
# upper_arm/foot_len read elbows/wrists/toes) and the preview arm drawing
_SLOT_FROM_SMPLX = {
    5: 16, 6: 17,            # shoulders
    7: 18, 8: 19,            # elbows
    9: 20, 10: 21,           # wrists
    11: 1, 12: 2,            # hips
    13: 4, 14: 5,            # knees
    15: 7, 16: 8,            # ankles
    17: 11, 20: 10,          # big toes (SMPL-X foot tip)
}


def to_slot_layout(j3d127: np.ndarray) -> np.ndarray:
    m = np.zeros((133, 3), dtype=np.float32)
    for slot, si in _SLOT_FROM_SMPLX.items():
        m[slot] = j3d127[si]
    return m


# preview skeleton over the SMPL-X body joints (torso, head, arms, legs)
_SMPLX_EDGES = [(16, 17), (16, 12), (17, 12), (12, 15), (12, 0),
                (0, 1), (0, 2), (1, 4), (4, 7), (2, 5), (5, 8),
                (16, 18), (18, 20), (17, 19), (19, 21)]
_SMPLX_DRAW_JOINTS = sorted({i for e in _SMPLX_EDGES for i in e})


def draw_smplx_skeleton(img: np.ndarray, k2d: np.ndarray,
                        color=(0, 200, 0), width: int = 2,
                        joint_r: int = 3) -> np.ndarray:
    """k2d (127, 2) frame pixels — draws the body skeleton onto img."""
    pts = np.round(k2d).astype(int)
    for a, b in _SMPLX_EDGES:
        cv2.line(img, tuple(pts[a]), tuple(pts[b]), color, width, cv2.LINE_AA)
    for i in _SMPLX_DRAW_JOINTS:
        cv2.circle(img, tuple(pts[i]), joint_r, color, -1, cv2.LINE_AA)
    return img

# released checkpoints: variant -> (ckpt file under the repo's
# models/multiHMR/, exported-graphs dir under the project's models/)
MHMR_VARIANTS = {
    "896_L": ("multiHMR.pt", "multihmr"),
    "672_B": ("multiHMR_672_B.pt", "multihmr_672b"),
    "672_S": ("multiHMR_672_S.pt", "multihmr_672s"),
}


class MultiHMRDetector:
    """Detector strategy wrapping the Multi-HMR model."""
    name = "multihmr"

    def __init__(self, repo_path: str = MHMR_REPO, img_size: int = 800,
                 fov_deg: float = 97.8, det_thresh: float = 0.3,
                 engine: str = "pytorch", variant: str = "896_L",
                 device: str = "cuda:0",
                 overlay: dict | None = None):
        self.repo = repo_path
        self.img_size = img_size
        self.fov_deg = fov_deg
        self.det_thresh = det_thresh
        self.engine = engine  # pytorch | onnx | tensorrt
        self.device = device
        self.device_id = int(device.split(":")[-1]) if ":" in device else 0
        self.overlay: dict = apply_overlay(None, overlay)
        ckpt_rel, graphs_sub = MHMR_VARIANTS.get(
            variant, ("multiHMR.pt", "multihmr"))
        self.variant = variant
        # env overrides stay for scripts/footage runs; live config passes
        # the variant explicitly
        self.ckpt_path = os.environ.get("MHMR_CKPT",
                                        os.path.join(repo_path, "models",
                                                     "multiHMR", ckpt_rel))
        self.graphs_dir = Path(os.environ.get(
            "MHMR_GRAPHS",
            str(Path(__file__).resolve().parents[3] / "models" / graphs_sub)))
        self._model = None
        self._device = None
        self._num_betas = 10
        self._sess_a = None   # backbone graph
        self._sess_b = None   # single-person head graph
        self._weights_released = False

    @property
    def providers(self) -> dict:
        """Status-payload compat with RTMW3D (main.py reads .providers)."""
        pose = "PyTorch CUDA"
        if self._sess_a is not None:
            pose = self._sess_a.get_providers()[0]
        return {"pose_model": pose, "det_model": "CUDAExecutionProvider"}

    def _ensure_loaded(self):
        if self._model is not None:
            return
        os.environ.setdefault("PYOPENGL_PLATFORM", "")  # no EGL on Windows
        sys.path.insert(0, self.repo)
        cwd = os.getcwd()
        try:
            os.chdir(self.repo)  # SMPLX_DIR/MEAN_PARAMS are repo-relative
            # multi-hmr's utils/__init__.py eagerly imports utils/render.py -> pyrender,
            # which isn't needed for headless inference; stub it when pyrender is absent.
            try:
                import pyrender  # noqa: F401
            except ImportError:
                import types
                if "utils.render" not in sys.modules:
                    stub = types.ModuleType("utils.render")
                    for _attr in (
                        "render_meshes",
                        "print_distance_on_image",
                        "render_side_views",
                        "create_scene",
                        "OPENCV_TO_OPENGL_CAMERA_CONVENTION",
                    ):
                        setattr(stub, _attr, None)
                    sys.modules["utils.render"] = stub
            from utils import normalize_rgb, get_focalLength_from_fieldOfView
            from model import Model
            import torch as _torch
            ckpt = _torch.load(self.ckpt_path, map_location="cuda",
                               weights_only=False)
            kwargs = {}
            for k, v in vars(ckpt["args"]).items():
                kwargs[k] = v
            kwargs["type"] = ckpt["args"].train_return_type
            kwargs["img_size"] = ckpt["args"].img_size[0]
            device = _torch.device(self.device)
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
        self._num_betas = model.num_betas
        log.info("Multi-HMR loaded from %s (variant %s)",
                 self.ckpt_path, self.variant)

    # -- ONNX engine ----------------------------------------------------------

    def _ensure_ort(self):
        if self._sess_a is not None:
            return
        import onnxruntime as ort
        from mlbodytracking.ort_setup import setup_cuda_dlls
        setup_cuda_dlls()
        sess_opts = []
        dev_id = self.device_id
        providers = [("CUDAExecutionProvider", {"device_id": dev_id})]
        if self.engine == "tensorrt":
            cache = self.graphs_dir / "trt_cache"
            cache.mkdir(parents=True, exist_ok=True)
            sess_opts.append(ort.SessionOptions())
            providers = [("TensorrtExecutionProvider", {
                "device_id": dev_id,
                "trt_fp16_enable": True,
                "trt_engine_cache_enable": True,
                "trt_engine_cache_path": str(cache),
                "trt_timing_cache_enable": True,
                "trt_timing_cache_path": str(cache),
            }), ("CUDAExecutionProvider", {"device_id": dev_id})]
            log.info("Multi-HMR TRT engines build on first use (minutes, "
                     "needs free RAM); cached in %s", cache)
        names = ("backbone.onnx", "head.onnx") \
            if self.engine == "tensorrt" \
            else ("backbone.opt.onnx", "head.opt.onnx")
        missing = [n for n in names
                   if not (self.graphs_dir / n).exists()]
        if missing:
            raise FileNotFoundError(
                f"missing {missing} in {self.graphs_dir} — run "
                f"scripts/export_multihmr.py (--optimize for the fused "
                f"fp16 variant)")
        if not sess_opts:
            sess_opts = [ort.SessionOptions()]
        self._sess_a = ort.InferenceSession(
            str(self.graphs_dir / names[0]), sess_opts[0],
            providers=providers)
        self._sess_b = ort.InferenceSession(
            str(self.graphs_dir / names[1]),
            ort.SessionOptions() if self.engine != "tensorrt" else sess_opts[0],
            providers=providers)
        log.info("Multi-HMR ORT engine=%s provider=%s", self.engine,
                 self._sess_a.get_providers()[0])
        self._warmup()
        if not self._weights_released:
            # the graphs carry the backbone/head weights now — drop the
            # torch copies (~1.2 GB VRAM); smpl_layer stays (LBS runs in it)
            self._model.backbone = None
            self._model.x_attention_head = None
            gc.collect()
            import torch
            torch.cuda.empty_cache()
            self._weights_released = True

    def _warmup(self):
        """One dummy forward through both graphs (black frame): TRT engines
        pay arena/allocator setup on their first call — keep it off the
        first real frame."""
        try:
            import torch
            x = np.zeros((1, 3, self._img_size, self._img_size), np.float32)
            z, scores = self._sess_a.run(None, {"image": x})
            g = scores.shape[-1]
            row = np.array([g // 2], np.int64)
            col = np.array([g // 2], np.int64)
            rotvec, betas, expression, dist, loc = self._sess_b.run(
                None, {"z_tokens": z, "det_row": row, "det_col": col})
            self._smpl_forward(rotvec, betas, expression, dist, loc)
            torch.cuda.empty_cache()
        except Exception:
            log.exception("Multi-HMR engine warmup failed (non-fatal)")

    def _make_K(self, device):
        import torch
        S = self._img_size
        K = torch.eye(3, device=device)
        K[0, 0] = K[1, 1] = S / (2 * math.tan(math.radians(self.fov_deg) / 2))
        K[0, 2] = K[1, 2] = S // 2
        return K.unsqueeze(0)

    def _smpl_forward(self, rotvec, betas, expression, dist, loc):
        """SMPL-X LBS in torch (sparse skinning doesn't export) -> j3d/j2d."""
        import torch
        with torch.no_grad():
            out = self._model.smpl_layer[f"neutral_{self._num_betas}"](
                torch.from_numpy(rotvec).cuda(),
                torch.from_numpy(betas).cuda(),
                torch.from_numpy(loc).cuda(),
                torch.from_numpy(dist).cuda(),
                None, K=self._make_K("cuda"),
                expression=torch.from_numpy(expression).cuda())
        return out["j3d"][0].cpu().numpy(), out["j2d"][0].cpu().numpy()

    def _process_ort(self, frame_bgr: np.ndarray, draw: bool):
        self._ensure_loaded()
        self._ensure_ort()
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        x_np = self._preprocess(frame_bgr)
        z, scores = self._sess_a.run(None, {"image": x_np})
        g = scores.shape[-1]
        flat = scores.reshape(-1)
        i = int(np.argmax(flat))
        score = float(flat[i])
        detected = score >= self.det_thresh
        j3d = j2d = None
        if detected:
            row = np.array([i // g], dtype=np.int64)
            col = np.array([i % g], dtype=np.int64)
            (rotvec, betas, expression, dist,
             loc) = self._sess_b.run(None, {"z_tokens": z,
                                            "det_row": row, "det_col": col})
            j3d, j2d = self._smpl_forward(rotvec, betas, expression, dist,
                                          loc)
            j3d = to_slot_layout(j3d)
        infer_ms = (time.perf_counter() - t0) * 1000
        stats = {
            "infer_ms": round(infer_ms, 1),
            "detected": detected,
            "persons": 1 if detected else 0,
            "mean_score": score if detected else None,
            "body_score": score if detected else None,
        }
        k2d = self._remap_k2d(j2d, w, h) if j2d is not None else None
        obs = Observation(k2d=k2d, scores=None, world_pts=j3d,
                          frame_w=w, frame_h=h)
        return (self._annotate(frame_bgr, k2d, detected) if draw else None), \
            stats, obs

    def _preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        from PIL import Image, ImageOps
        img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        img = ImageOps.contain(img, (self._img_size,) * 2)
        img = ImageOps.pad(img, size=(self._img_size,) * 2)
        return self._normalize_rgb(np.asarray(img))[None]

    def _remap_k2d(self, j2d: np.ndarray, frame_w: int,
                   frame_h: int) -> np.ndarray:
        """Model j2d lives in the padded square input (contain + centered
        pad); map it back to original frame pixels for preview/calibration."""
        s = min(self._img_size / frame_w, self._img_size / frame_h)
        ox = (self._img_size - frame_w * s) / 2.0
        oy = (self._img_size - frame_h * s) / 2.0
        return (j2d - np.array([ox, oy])) / s

    def _annotate(self, frame_bgr: np.ndarray, k2d: np.ndarray | None,
                  detected: bool) -> np.ndarray:
        annotated = frame_bgr.copy()
        if detected and k2d is not None:
            ov = self.overlay
            draw_smplx_skeleton(annotated, k2d,
                                hex_bgr(ov["cam_skel_color"], (0, 200, 0)),
                                int(ov["cam_skel_width"]),
                                int(ov["cam_skel_width"]) + 1)
        return annotated

    def apply_overlay(self, patch: dict | None) -> None:
        """Live overlay style (config overlay section): skeleton color/
        width are read per annotated frame."""
        self.overlay = apply_overlay(None, patch)

    def process(self, frame_bgr: np.ndarray, draw: bool = False, slot: int = 0
                ) -> tuple[np.ndarray | None, dict, Observation]:
        self._ensure_loaded()
        if self.engine != "pytorch":
            try:
                return self._process_ort(frame_bgr, draw)
            except FileNotFoundError as e:
                log.warning("Multi-HMR engine=%s unavailable (%s) — using "
                            "pytorch", self.engine, e)
        return self._process_torch(frame_bgr, draw)

    def _process_torch(self, frame_bgr: np.ndarray, draw: bool):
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
            j3d = to_slot_layout(best["j3d"].float().cpu().numpy())
            j2d = best["j2d"].float().cpu().numpy()      # (127,2)
            body_score = float(best["scores"])

        stats = {
            "infer_ms": round(infer_ms, 1),
            "detected": detected,
            "persons": len(humans),
            "mean_score": body_score,
            "body_score": body_score,
        }
        k2d = self._remap_k2d(j2d, w, h) if j2d is not None else None
        obs = Observation(k2d=k2d, scores=None, world_pts=j3d,
                          frame_w=w, frame_h=h)
        return (self._annotate(frame_bgr, k2d, detected) if draw else None), \
            stats, obs

    def close(self) -> None:
        self._model = None

