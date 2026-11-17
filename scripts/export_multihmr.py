"""Export Multi-HMR (NAVER) to static ONNX graphs.

The PyTorch model is ~230 ms/frame on Windows (SDPA math backend, no
xformers) and its graph is full of data-dependent detection machinery
(torch.where threshold, per-person indexing, pad_to_max) that cannot
export. Our use-case is a single tracked user, so the export splits the
model into two static graphs:

  A (backbone): image [1,3,S,S] -> z tokens [1,T,D] + detection score map
                [1,1,G,G] (sigmoid + easy-NMS baked).
  B (head):     z tokens + (row, col) of the picked detection ->
                SMPL-X params (rotvec 53x3, betas, expression), camera
                dist and pelvis loc. Detection pick (threshold + argmax
                on the G x G score map) runs in Python — equivalent to
                the PyTorch path's single best human.

The SMPL-X LBS layer stays in PyTorch (sparse skinning does not export;
it costs a few ms). Graph B bakes the camera fourier embedding
(parameter-free, fixed intrinsics: fov 97.8 deg, img_size from the
checkpoint) and the distance post-processing (focal normalization undo,
log-depth undo, clamp).

Outputs go to models/multihmr/ so the pose-model catalog (models/*.onnx,
non-recursive) is not polluted.

Usage:
  python scripts/export_multihmr.py             # export fp32 graphs
  python scripts/export_multihmr.py --check     # j3d parity vs PyTorch
  python scripts/export_multihmr.py --bench     # torch vs ORT CUDA timing
  python scripts/export_multihmr.py --fp16      # also write .fp16 variants
"""

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

MHMR_REPO = os.environ.get("MHMR_REPO", str(ROOT.parent / "multi-hmr"))
sys.path.insert(0, MHMR_REPO)

import torch  # noqa: E402
import roma  # noqa: E402
from utils import inverse_perspective_projection, normalize_rgb  # noqa: E402
from utils.humans import rot6d_to_rotmat  # noqa: E402

OUT_DIR = ROOT / "models" / "multihmr"
FOV_DEG = 97.8  # detector default; graph B bakes it
DET_THRESH = 0.3


def load_torch_model():
    """Load the Multi-HMR checkpoint exactly like MultiHMRDetector."""
    os.environ.setdefault("PYOPENGL_PLATFORM", "")
    cwd = os.getcwd()
    os.chdir(MHMR_REPO)  # SMPLX_DIR/MEAN_PARAMS are repo-relative
    try:
        from model import Model

        ckpt = torch.load(os.path.join(MHMR_REPO, "models", "multiHMR",
                                       "multiHMR.pt"), map_location="cpu",
                          weights_only=False)
        kwargs = dict(vars(ckpt["args"]))
        kwargs["type"] = ckpt["args"].train_return_type
        kwargs["img_size"] = ckpt["args"].img_size[0]
        model = Model(**kwargs)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        model.eval()
    finally:
        os.chdir(cwd)
    return model, kwargs


class BackboneGraph(torch.nn.Module):
    """Graph A: backbone tokens + detection score map (sigmoid + NMS)."""

    def __init__(self, model, nms_kernel_size: int):
        super().__init__()
        self.backbone = model.backbone
        self.mlp_classif = model.mlp_classif
        self.nms_kernel_size = nms_kernel_size

    def forward(self, x):
        z = self.backbone(x)                                  # [1,T,D]
        s = torch.clamp(torch.sigmoid(self.mlp_classif(z)),
                        1e-4, 1.0 - 1e-4)                     # [1,T,1]
        g = int(round(float(z.shape[1]) ** 0.5))
        s = s.permute(0, 2, 1).reshape(1, 1, g, g)
        if self.nms_kernel_size > 1:
            k = self.nms_kernel_size
            pad = (k - 1) // 2 if k not in (2, 4) else (1 if k == 2 else 2)
            hmax = torch.nn.functional.max_pool2d(s, (k, k), stride=1,
                                                  padding=pad)
            if hmax.shape[2] > s.shape[2]:
                hmax = hmax[:, :, :s.shape[2], :s.shape[3]]
            s = s * (hmax == s).float()
        return z, s


class HeadGraph(torch.nn.Module):
    """Graph B: single-person HPH head with (row, col) as inputs.

    Bakes: camera fourier embedding for the fixed token grid, the SMPL
    init tokens (HPH buffers) and the distance post-processing. Learned
    cross-queries/values are gathered at (row, col) — the same injection
    the PyTorch path performs at detected positions.
    """

    def __init__(self, model, img_size: int, fov_deg: float):
        super().__init__()
        hph = model.x_attention_head
        self.transformer = hph.transformer
        self.decpose = hph.decpose
        self.decshape = hph.decshape
        self.deccam = hph.deccam
        self.decexpression = hph.decexpression
        self.mlp_offset = model.mlp_offset
        self.patch_size = model.patch_size
        self.grid = hph.res  # tokens per side

        for name in ("init_body_pose", "init_betas", "init_cam",
                     "init_expression", "cross_queries_x",
                     "cross_queries_y", "cross_values_x", "cross_values_y"):
            self.register_buffer(name, getattr(hph, name).data.clone())

        # camera fourier embedding — parameter-free, fixed K
        dev = next(hph.parameters()).device
        focal = img_size / (2 * math.tan(math.radians(fov_deg) / 2))
        with torch.no_grad():
            h = w = self.grid
            pts = torch.stack([
                torch.arange(h, device=dev).reshape(-1, 1).repeat(1, w),
                torch.arange(w, device=dev).reshape(1, -1).repeat(h, 1),
            ], -1).float()                                    # [g,g,2]
            pts = (pts * model.patch_size + model.patch_size // 2) \
                .reshape(1, -1, 2)                            # [1,T,2]
            K = torch.eye(3, device=dev).unsqueeze(0)
            K[0, 0, 0] = K[0, 1, 1] = focal
            K[0, 0, 2] = K[0, 1, 2] = img_size // 2
            dist = torch.ones(1, pts.shape[1], 1, device=dev)
            rays = inverse_perspective_projection(pts, K, dist)
            z_K = model.camera(pos=rays)                      # [1,T,C]
            self.register_buffer("z_K", z_K.reshape(-1, z_K.shape[-1]))
            # dist post-processing: undo focal-length normalization
            # (y * f/fn) then log-depth (exp - eps); clamp in forward
            fn = img_size / (2 * math.tan(math.radians(model.fovn) / 2))
            self.register_buffer("f_ratio",
                                 torch.tensor(focal / fn, device=dev))

    def forward(self, z, row, col):
        T, D = int(z.shape[1]), int(z.shape[2])
        g = self.grid
        idx = (row * g + col).reshape(1)                      # [1] int64
        z_flat = z.reshape(T, D)
        z_central = z_flat.index_select(0, idx)               # [1,D]
        z_K_central = self.z_K.index_select(0, idx)           # [1,C]
        qxy = self.cross_queries_x.index_select(0, row.reshape(1)) \
            + self.cross_queries_y.index_select(0, col.reshape(1))
        x_central = torch.cat([z_central, z_K_central], -1) + qxy

        kv = torch.cat([z_flat, self.z_K], -1).unsqueeze(0)   # [1,T,D+C]
        vxy = self.cross_values_x.index_select(0, row.reshape(1)) \
            + self.cross_values_y.index_select(0, col.reshape(1))
        onehot = (torch.arange(T, device=z.device)
                  == idx[0]).float()
        kv = kv + onehot[:, None] * vxy                       # inject at det

        init_pose = self.init_body_pose.expand(1, 1, -1)
        init_betas = self.init_betas.expand(1, 1, -1)
        init_cam = self.init_cam.expand(1, 1, -1)
        init_expr = self.init_expression.expand(1, 1, -1)
        token = torch.cat([x_central.unsqueeze(1), init_pose, init_betas,
                           init_cam], -1)                     # [1,1,C']
        token_out = self.transformer(token, context=kv)       # [1,1,dim]
        t0 = token_out[:, 0]                                  # [1,dim]

        body_pose6d = self.decpose(t0) + init_pose[:, 0]
        betas = self.decshape(t0) + init_betas[:, 0]
        cam = self.deccam(t0) + init_cam[:, 0]
        expression = self.decexpression(t0) + init_expr[:, 0]

        rotmat = rot6d_to_rotmat(body_pose6d).view(1, -1, 3, 3)
        rotvec = roma.rotmat_to_rotvec(rotmat)

        dist = cam[:, :1] * self.f_ratio
        dist = (torch.exp(dist) - 1e-10).clamp(0.0, 50.0)

        offset = self.mlp_offset(z_central)                   # [1,2]
        grid = torch.stack([col, row]).float().reshape(1, 2)  # [1,2] x,y
        loc = (grid + 0.5 + offset) * self.patch_size
        return rotvec, betas, expression, dist, loc


def grab_frame(video_path: str):
    import cv2
    cap = cv2.VideoCapture(video_path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2)
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read {video_path}")
    return bgr


def make_K(img_size, device):
    K = torch.eye(3, device=device)
    focal = img_size / (2 * math.tan(math.radians(FOV_DEG) / 2))
    K[0, 0] = K[1, 1] = focal
    K[0, 2] = K[1, 2] = img_size // 2
    return K.unsqueeze(0)


def preprocess(frame_bgr, img_size):
    import cv2
    from PIL import Image, ImageOps
    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    img = ImageOps.contain(img, (img_size,) * 2)
    img = ImageOps.pad(img, size=(img_size,) * 2)
    return normalize_rgb(np.asarray(img))


def torch_j3d(model, frame_bgr, img_size, num_betas):
    """Full PyTorch forward -> (j3d, j2d, score) of the best human."""
    x = torch.from_numpy(preprocess(frame_bgr, img_size)).unsqueeze(0) \
        .cuda()
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=True):
        humans = model(x, is_training=False, nms_kernel_size=1,
                       det_thresh=DET_THRESH, K=make_K(img_size, x.device))
    if not humans:
        return None, None, None
    best = max(humans, key=lambda d: float(d["scores"]))
    return (best["j3d"].float().cpu().numpy(),
            best["j2d"].float().cpu().numpy(),
            float(best["scores"]))


def onnx_j3d(model, sess_a, sess_b, frame_bgr, img_size, num_betas):
    """ONNX path (the recipe the detector will use) -> (j3d, j2d, score)."""
    x_np = preprocess(frame_bgr, img_size)
    z, scores = sess_a.run(None, {"image": x_np[None]})
    g = scores.shape[-1]
    flat = scores.reshape(-1)
    i = int(np.argmax(flat))
    score = float(flat[i])
    if score < DET_THRESH:
        return None, None, None
    row, col = np.array([i // g], dtype=np.int64), \
        np.array([i % g], dtype=np.int64)
    rotvec, betas, expression, dist, loc = sess_b.run(
        None, {"z_tokens": z, "det_row": row, "det_col": col})
    K_det = make_K(img_size, "cuda")
    with torch.no_grad():
        out = model.smpl_layer[f"neutral_{num_betas}"](
            torch.from_numpy(rotvec).cuda(),
            torch.from_numpy(betas).cuda(),
            torch.from_numpy(loc).cuda(),
            torch.from_numpy(dist).cuda(),
            None, K=K_det,
            expression=torch.from_numpy(expression).cuda())
    return out["j3d"].cpu().numpy(), out["j2d"].cpu().numpy(), score


def do_check(model, kwargs, sess_a, sess_b):
    import cv2
    img_size = kwargs["img_size"]
    num_betas = kwargs.get("num_betas", 10)
    video = ROOT / "assets/test/actions_footage/jumping_on_place.mkv"
    bgr = grab_frame(str(video))
    j3d_t, _, sc_t = torch_j3d(model, bgr, img_size, num_betas)
    j3d_o, _, sc_o = onnx_j3d(model, sess_a, sess_b, bgr, img_size,
                              num_betas)
    if j3d_t is None or j3d_o is None:
        print(f"parity inconclusive: torch={j3d_t is not None} "
              f"onnx={j3d_o is not None}")
        return 1
    dev = np.abs(j3d_t - j3d_o)
    print(f"frame: {video.name} (mid)   scores torch={sc_t:.4f} "
          f"onnx={sc_o:.4f}")
    print(f"j3d |torch-onnx|: mean {dev.mean()*1000:.2f} mm, "
          f"p99 {np.quantile(dev, 0.99)*1000:.2f} mm, "
          f"max {dev.max()*1000:.2f} mm")
    leg = dev[0][[4, 5, 7, 8]]  # knees + ankles (SMPL-X idx)
    print(f"legs: mean {leg.mean()*1000:.2f} mm, max {leg.max()*1000:.2f} mm")
    ok = dev.max() < 0.01 and leg.max() < 0.01
    print("VERDICT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def do_bench(model, kwargs, sess_a, sess_b, engine="cuda", runs=20):
    import cv2  # noqa: F401 (grab_frame uses it)
    img_size = kwargs["img_size"]
    num_betas = kwargs.get("num_betas", 10)
    video = ROOT / "assets/test/actions_footage/jumping_on_place.mkv"
    bgr = grab_frame(str(video))

    def torch_ms():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        torch_j3d(model, bgr, img_size, num_betas)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000

    def onnx_ms():
        t0 = time.perf_counter()
        onnx_j3d(model, sess_a, sess_b, bgr, img_size, num_betas)
        return (time.perf_counter() - t0) * 1000

    for fn, n in ((torch_ms, 3), (onnx_ms, 5)):  # warmup
        for _ in range(n):
            fn()
    t = sorted(torch_ms() for _ in range(runs))
    o = sorted(onnx_ms() for _ in range(runs))
    print(f"torch p50 {t[len(t)//2]:.1f} ms | onnx-{engine} p50 "
          f"{o[len(o)//2]:.1f} ms (p1 {o[0]:.1f} / p99 {o[-1]:.1f})")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp16", action="store_true",
                    help="also write .fp16.onnx variants (plain cast)")
    ap.add_argument("--optimize", action="store_true",
                    help="fuse attention kernels + fp16 via "
                         "onnxruntime.transformers -> *.opt.onnx")
    ap.add_argument("--engine", default="cuda",
                    choices=["cuda", "tensorrt"],
                    help="ORT provider for --check/--bench")
    ap.add_argument("--force", action="store_true",
                    help="re-export even when the .onnx files exist")
    ap.add_argument("--check", action="store_true",
                    help="j3d parity ONNX vs PyTorch on a footage frame")
    ap.add_argument("--bench", action="store_true",
                    help="time PyTorch vs ONNX CUDA")
    args = ap.parse_args()

    from mlbodytracking.ort_setup import setup_cuda_dlls
    setup_cuda_dlls()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model, kwargs = load_torch_model()
    img_size = kwargs["img_size"]
    model = model.cuda()
    g = img_size // model.patch_size
    print(f"img_size={img_size} patch={model.patch_size} grid={g}x{g} "
          f"num_betas={kwargs.get('num_betas')}")

    if not args.force and (OUT_DIR / "backbone.onnx").exists() \
            and (OUT_DIR / "head.onnx").exists():
        print("graphs exist — skipping export (use --force to re-export)")
    else:
        bb = BackboneGraph(model, nms_kernel_size=1).eval()
        hd = HeadGraph(model, img_size, FOV_DEG).eval()
        x = torch.randn(1, 3, img_size, img_size).cuda()
        z = torch.randn(1, g * g, model.backbone.embed_dim).cuda()
        row = torch.tensor([g // 2], dtype=torch.int64).cuda()
        col = torch.tensor([g // 2], dtype=torch.int64).cuda()
        with torch.no_grad():
            torch.onnx.export(bb, (x,), str(OUT_DIR / "backbone.onnx"),
                              opset_version=17, do_constant_folding=True,
                              dynamo=False,
                              input_names=["image"],
                              output_names=["z_tokens", "det_scores"])
            torch.onnx.export(hd, (z, row, col), str(OUT_DIR / "head.onnx"),
                              opset_version=17, do_constant_folding=True,
                              dynamo=False,
                              input_names=["z_tokens", "det_row", "det_col"],
                              output_names=["rotvec", "betas", "expression",
                                            "dist", "loc"])
        for stem in ("backbone", "head"):
            p = OUT_DIR / f"{stem}.onnx"
            print(f"exported {p.name} ({p.stat().st_size / 1e6:.0f} MB)")

    if args.optimize:
        from onnxruntime.transformers.optimizer import optimize_model
        # fuses decomposed SDPA into ORT's fused MultiHeadAttention +
        # GELU/LayerNorm kernels; fp16 halves the 4096^2 attention
        # traffic (the fp32 graph measured ~3x slower than PyTorch)
        for stem in ("backbone", "head"):
            dst = OUT_DIR / f"{stem}.opt.onnx"
            if dst.exists():
                print(f"skip (exists): {dst}")
                continue
            opt = optimize_model(str(OUT_DIR / f"{stem}.onnx"),
                                 use_gpu=True, opt_level=99)
            opt.convert_float_to_float16(keep_io_types=True)
            dst = OUT_DIR / f"{stem}.opt.onnx"
            opt.save_model_to_file(str(dst))
            print(f"optimized: {dst.name} "
                  f"({dst.stat().st_size / 1e6:.0f} MB)")

    if args.fp16:
        import onnx
        from onnxconverter_common import float16
        for stem in ("backbone", "head"):
            m = onnx.load(str(OUT_DIR / f"{stem}.onnx"))
            conv = float16.convert_float_to_float16(
                m, keep_io_types=True,
                op_block_list=["LayerNormalization",
                               "SimplifiedLayerNormalization", "Softmax"])
            dst = OUT_DIR / f"{stem}.fp16.onnx"
            onnx.save(conv, str(dst))
            print(f"fp16: {dst.name} ({dst.stat().st_size / 1e6:.0f} MB)")

    if args.check or args.bench:
        import onnxruntime as ort
        trt_cache = OUT_DIR / "trt_cache"
        trt_cache.mkdir(exist_ok=True)

        def mk(stem):
            # cuda prefers the fused/fp16 variant; TRT must take the PLAIN
            # export — the transformers-optimizer bakes NCHWc layout ops
            # that crash the TRT builder
            order = ((f"{stem}.opt.onnx", f"{stem}.onnx") if
                     args.engine == "cuda" else (f"{stem}.onnx",))
            for name in order:
                if not (OUT_DIR / name).exists():
                    continue
                path = OUT_DIR / name
                if args.engine == "cuda":
                    return ort.InferenceSession(
                        str(path), providers=["CUDAExecutionProvider"])
                so = ort.SessionOptions()
                ep = ("TensorrtExecutionProvider", {
                    "trt_fp16_enable": True,
                    "trt_engine_cache_enable": True,
                    "trt_engine_cache_path": str(trt_cache),
                    "trt_timing_cache_enable": True,
                    "trt_timing_cache_path": str(trt_cache),
                })
                return ort.InferenceSession(
                    str(path), so,
                    providers=[ep, "CUDAExecutionProvider"])
            raise FileNotFoundError(stem)
        sess_a, sess_b = mk("backbone"), mk("head")
        print("providers:", sess_a.get_providers()[0],
              sess_b.get_providers()[0])
        if args.check:
            sys.exit(do_check(model, kwargs, sess_a, sess_b))
        if args.bench:
            sys.exit(do_bench(model, kwargs, sess_a, sess_b, args.engine))


if __name__ == "__main__":
    main()
