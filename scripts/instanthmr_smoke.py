"""InstantHMR smoke test: is the ~1 ms/person claim real on our footage,
and are the joints usable for our solver?

Runs the medium fit-1 ONNX graph (auto-downloaded from HF momolesang/
InstantHMR) on mid-frames of three footage clips with a full-frame person
box (our single-user case), measures ms/person on CUDA and TensorRT, maps
the MHR joint names we need (hips/knees/ankles/shoulders), and compares
joints against Multi-HMR 672_B on the same frames.

Usage: python scripts/instanthmr_smoke.py [--device cuda|tensorrt]
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "InstantHMR"))

CLIPS = ("sitting_down_up", "hands_wide__walking_towards_backwards",
         "jumping_on_place")

# our tracker-relevant joints; resolved against instanthmr.JOINT_NAMES
WANT = ("pelvis", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle",
        "r_ankle", "l_shoulder", "r_shoulder")
# SMPL-X indices for the same joints (Multi-HMR 127 layout)
SMPLX_IDX = {"pelvis": 0, "l_hip": 1, "r_hip": 2, "l_knee": 4, "r_knee": 5,
             "l_ankle": 7, "r_ankle": 8, "l_shoulder": 16, "r_shoulder": 17}
NAME_ALIASES = {  # MHR name -> our canonical name
    "pelvis": "pelvis", "l_hip": "l_hip", "r_hip": "r_hip",
    "l_knee": "l_knee", "r_knee": "r_knee", "l_ankle": "l_ankle",
    "r_ankle": "r_ankle", "l_shoulder": "l_shoulder",
    "r_shoulder": "r_shoulder", "left_hip": "l_hip", "right_hip": "r_hip",
    "left_knee": "l_knee", "right_knee": "r_knee", "left_ankle": "l_ankle",
    "right_ankle": "r_ankle", "left_shoulder": "l_shoulder",
    "right_shoulder": "r_shoulder",
}


def grab_frame(clip_substring: str) -> np.ndarray:
    import cv2
    import glob
    hits = [v for v in sorted(glob.glob(
        str(ROOT / "assets/test/actions_footage/*.mkv")))
        if clip_substring in v]
    cap = cv2.VideoCapture(hits[0])
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2)
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(hits[0])
    return bgr


def joint_index_map(names):
    """our canonical joint -> MHR index (None when missing)."""
    out = {}
    for want in WANT:
        for i, n in enumerate(names):
            if NAME_ALIASES.get(str(n).lower()) == want:
                out[want] = i
                break
        else:
            out[want] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda",
                    choices=["cuda", "tensorrt"])
    ap.add_argument("--fit", type=int, default=1)
    ap.add_argument("--model", default="medium")
    ap.add_argument("--runs", type=int, default=30)
    args = ap.parse_args()

    from mlbodytracking.ort_setup import setup_cuda_dlls
    setup_cuda_dlls()

    from instanthmr import JOINT_NAMES, InstantHMR, resolve_model
    from instanthmr.models import resolve_body
    model_path = resolve_model(args.model, fit=args.fit)
    body_path = resolve_body(model_path)
    print(f"model: {model_path.name}  body: {body_path.name}  "
          f"device: {args.device}")

    t0 = time.perf_counter()
    hmr = InstantHMR(model_path, body_path, device=args.device,
                     max_batch=1)
    print(f"sessions built in {time.perf_counter() - t0:.1f}s "
          f"provider: {hmr.provider}, input {hmr.input_size}px, "
          f"crops/fit: {hmr.n_crops}")

    idx = joint_index_map(JOINT_NAMES)
    print("joint map:", {k: (v if v is None else
                             f"{v}:{JOINT_NAMES[v]}") for k, v in idx.items()})
    missing = [k for k, v in idx.items()
               if v is None and k != "pelvis"]  # pelvis = hips midpoint
    if missing:
        print(f"WARNING missing joints: {missing}")
        print("all names:", list(JOINT_NAMES))
        return 1

    frames = [(c, grab_frame(c)) for c in CLIPS]

    # tight person boxes from our own YOLOX — InstantHMR depth is estimated
    # from the crop appearance; a full-frame box is out-of-distribution
    from mlbodytracking.pose.rtmlib_ext import CachedYOLOX
    det = CachedYOLOX(str(ROOT / "models/yolox_m_640x640.onnx"),
                      model_input_size=(640, 640), backend="onnxruntime",
                      device="cuda", score_thr=0.3)

    def person_box(bgr) -> list:
        boxes = np.atleast_2d(det(bgr))
        if boxes.size == 0:
            return []
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        return [boxes[int(np.argmax(areas))].tolist()]

    # our camera convention: horizontal fov 97.8 deg (same as the Multi-HMR
    # graphs) -> pixel focal per frame width
    import math
    def focal_px(w: float) -> float:
        return (w / 2.0) / math.tan(math.radians(97.8) / 2.0)

    # warmup + timing: person box from our YOLOX, the single-user case
    for _, bgr in frames:
        hmr.warmup(1)
        box = person_box(bgr)
        if box:
            hmr.predict(bgr[:, :, ::-1], box, focal=focal_px(bgr.shape[1]))
    times = []
    for i in range(args.runs):
        _, bgr = frames[i % len(frames)]
        box = person_box(bgr)
        if not box:
            continue
        t0 = time.perf_counter()
        out = hmr.predict(bgr[:, :, ::-1], box, focal=focal_px(bgr.shape[1]))
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    print(f"predict p50 {times[len(times)//2]:.2f} ms "
          f"(p1 {times[0]:.2f} / p99 {times[-1]:.2f}) over {args.runs} runs")

    # sanity: per-clip joints vs Multi-HMR 672_B (torch reference)
    print("\nvs Multi-HMR 672_B (common joints, mm):")
    os.environ["MHMR_CKPT"] = str(
        ROOT.parent / "multi-hmr" / "models" / "multiHMR" / "multiHMR_672_B.pt")
    sys.path.insert(0, str(ROOT))
    import scripts.export_multihmr as E
    mhmr, kwargs = E.load_torch_model()
    mhmr = mhmr.cuda()
    for clip, bgr in frames:
        box = person_box(bgr)
        if not box:
            print(f"  {clip}: YOLOX found no person")
            continue
        preds = hmr.predict(bgr[:, :, ::-1], box,
                            focal=focal_px(bgr.shape[1]))
        if not preds:
            print(f"  {clip}: no person")
            continue
        p = preds[0]
        j3d_mhr = p.joints_3d_local + p.cam_trans      # camera-centric m
        j3d_smplx, _, _ = E.torch_j3d(mhmr, bgr, kwargs["img_size"],
                                      kwargs.get("num_betas", 10))
        devs = []
        for name, mi in idx.items():
            xi = SMPLX_IDX[name]
            m = j3d_mhr[mi]
            if name == "pelvis":
                m = (j3d_mhr[idx["l_hip"]] + j3d_mhr[idx["r_hip"]]) / 2.0
            d = float(np.linalg.norm(m - j3d_smplx[xi]))
            devs.append((name, d * 1000))
        devs.sort(key=lambda t: -t[1])
        line = "  ".join(f"{n}:{d:.0f}" for n, d in devs[:6])
        print(f"  {clip}: worst 6 — {line} mm  "
              f"(median {np.median([d for _, d in devs]):.0f} mm)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
