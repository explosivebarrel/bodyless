"""Convert ONNX models to FP16 for tensor-core inference (~2-3x on RTX).

Usage:
  python scripts/convert_model.py                    # convert all defaults
  python scripts/convert_model.py <src.onnx> [dst.onnx]

Numerically sensitive ops stay FP32 (block list) so accuracy survives the
half-precision cast; keep_io_types keeps session I/O in FP32 so rtmlib's
pre/post-processing code works unchanged.
"""

import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
RTMLIB_CACHE = Path.home() / ".cache/rtmlib/hub/checkpoints"

# fp32-kept ops: normalization/softmax accumulate in reduced precision and
# have historically poisoned pose regression when cast
FP32_OPS = [
    "LayerNormalization", "SimplifiedLayerNormalization",
    "Softmax", "BatchNormalization", "LpNormalization",
    "InstanceNormalization",
    # Resize rejects fp16 scale/size constants in ORT (live: INVALID_GRAPH);
    # NMS scores must stay fp32 too (live: same error on NonMaxSuppression)
    "Resize", "NonMaxSuppression",
]

DEFAULTS = [
    # (source, dest) — pose model lives in models/, detector in rtmlib cache
    (MODELS / "rtmw3d-x_384x288.onnx", MODELS / "rtmw3d-x_384x288.fp16.onnx"),
    (RTMLIB_CACHE / "yolox_m_8xb8-300e_humanart-c2c7a14a.onnx",
     MODELS / "yolox_m_640x640.fp16.onnx"),
]


def convert(src: Path, dst: Path) -> None:
    import onnx
    from onnxconverter_common import float16

    if dst.exists():
        print(f"skip (exists): {dst}")
        return
    print(f"loading {src} ...")
    model = onnx.load(str(src))
    # rtmw3d-l's compact_decoder subgraph breaks under a blind fp16 cast
    # (nested-graph output type constraints) — keep its nodes in fp32
    node_block = [n.name for n in model.graph.node
                  if "compact_decoder" in n.name]
    t0 = time.perf_counter()
    fp16 = float16.convert_float_to_float16(
        model, keep_io_types=True, op_block_list=FP32_OPS,
        node_block_list=node_block)
    onnx.save(fp16, str(dst))
    mb = dst.stat().st_size / 1e6
    print(f"wrote {dst} ({mb:.0f} MB) in {time.perf_counter() - t0:.0f}s")


def benchmark(path: Path, input_shape=None, runs: int = 30) -> None:
    import onnxruntime as ort

    # CUDA DLLs live in pip nvidia-* wheel dirs — same registration the
    # runtime does before session creation (without it ORT silently falls
    # back to CPU and the numbers are meaningless)
    sys.path.insert(0, str(ROOT / "src"))
    from mlbodytracking.ort_setup import setup_cuda_dlls
    setup_cuda_dlls()
    sess = ort.InferenceSession(str(path), providers=["CUDAExecutionProvider"])
    print("provider:", sess.get_providers()[0])
    if input_shape is None:  # fixed-shape models carry their real dims
        input_shape = [d if isinstance(d, int) else 1
                       for d in sess.get_inputs()[0].shape]
    inp = np.random.rand(*input_shape).astype(np.float32)
    feed = {sess.get_inputs()[0].name: inp}
    outs = [o.name for o in sess.get_outputs()]
    for _ in range(5):  # warmup
        sess.run(outs, feed)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        res = sess.run(outs, feed)
        times.append((time.perf_counter() - t0) * 1000)
    finite = all(np.isfinite(r).all() for r in res)
    times = sorted(times)
    p = lambda q: times[int(len(times) * q)]
    print(f"{path.name}: p50 {p(.5):.1f} ms  p90 {p(.9):.1f} ms  "
          f"finite={finite}")


def main() -> None:
    args = [Path(a) for a in sys.argv[1:]]
    if args:
        src = args[0]
        dst = args[1] if len(args) > 1 else \
            src.with_name(src.stem + ".fp16" + src.suffix)
        convert(src, dst)
        benchmark(dst)
        return
    for src, dst in DEFAULTS:
        if not src.exists():
            print(f"missing source, skip: {src}")
            continue
        convert(src, dst)
    # fresh-copy the detector into models/ as the fp32 fallback too
    det_src = DEFAULTS[1][0]
    det_fallback = MODELS / "yolox_m_640x640.onnx"
    if det_src.exists() and not det_fallback.exists():
        shutil.copy2(det_src, det_fallback)
        print(f"copied detector fallback: {det_fallback}")
    for dst in DEFAULTS:
        if dst[1].exists():
            benchmark(dst[1])


if __name__ == "__main__":
    main()
