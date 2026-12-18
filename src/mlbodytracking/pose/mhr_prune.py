"""Prune MHR body ONNX graph to the 468-vertex subset needed for joints_3d.

The upstream ``mhr-body.onnx`` computes all 18,439 mesh vertices (including
the 45x55,317 shape blendshape matrix) and then gathers only 468 vertices to
regress the 70 ``joints_3d`` outputs. Slicing those constants offline shrinks
the file from ~12.7 MB to ~1.3 MB with bit-exact ``joints_3d`` output
(max abs diff = 0.0) and reduces CPU inference from ~8.8 ms to ~0.9 ms.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_PRUNED_BODY_PATH = Path("models/mhr-body-joints.onnx")


def prune_mhr_body_to_joints(src_path: str | Path, dst_path: str | Path) -> Path:
    """Create a joints-only, 468-vertex MHR body ONNX model at ``dst_path``."""
    import onnx
    from onnx import numpy_helper, utils

    src = Path(src_path)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.onnx")

    utils.extract_model(
        str(src), str(tmp),
        ["mhr_params", "shape_params"], ["joints_3d"],
        check_model=False,
    )
    model = onnx.load(str(tmp))
    try:
        tmp.unlink(missing_ok=True)
    except OSError:
        pass

    # Drop large unused mesh_faces metadata
    keep_meta = [p for p in model.metadata_props if p.key != "mesh_faces"]
    del model.metadata_props[:]
    model.metadata_props.extend(keep_meta)

    by_out = {n.output[0]: n for n in model.graph.node}

    # Find the Gather(vertices, indices) node that feeds the joint regressor
    gather_node = None
    for n in model.graph.node:
        if n.op_type == "Gather" and n.input and n.input[0] == "vertices":
            gather_node = n
            break
    if gather_node is None:
        raise ValueError(f"Could not find Gather(vertices, ...) in {src}")

    idx_node = by_out.get(gather_node.input[1])
    if idx_node is None or idx_node.op_type != "Constant":
        raise ValueError(f"Vertex index input {gather_node.input[1]} is not a Constant")
    vidx = numpy_helper.to_array(idx_node.attribute[0].t).astype(np.int64)
    k = int(vidx.shape[0])

    # Determine original vertex count from rest_pose constant (18439, 3)
    n_verts = None
    for n in model.graph.node:
        if n.op_type == "Constant":
            a = numpy_helper.to_array(n.attribute[0].t)
            if a.ndim == 2 and a.shape[1] == 3 and a.shape[0] > k and a.dtype == np.float32:
                n_verts = int(a.shape[0])
                break
    if n_verts is None:
        raise ValueError(f"Could not detect original vertex count in {src}")

    def _set_const(node, arr: np.ndarray) -> None:
        t = numpy_helper.from_array(np.ascontiguousarray(arr), name=node.attribute[0].t.name)
        node.attribute[0].t.CopyFrom(t)

    # Slice all vertex-dimensioned constants and update hardcoded Reshape sizes
    for n in model.graph.node:
        if n.op_type != "Constant" or n is idx_node:
            continue
        a = numpy_helper.to_array(n.attribute[0].t)
        if a.dtype == np.float32:
            if a.ndim == 2 and a.shape[1] == n_verts * 3:
                _set_const(n, a.reshape(a.shape[0], n_verts, 3)[:, vidx, :].reshape(a.shape[0], k * 3))
            elif a.ndim == 2 and a.shape[0] == n_verts and a.shape[1] == 3:
                _set_const(n, a[vidx])
            elif a.ndim == 3 and a.shape[0] == n_verts:
                _set_const(n, a[vidx])
        elif a.dtype == np.int64:
            if a.ndim == 1 and a.shape[0] > n_verts and a.shape[0] % n_verts == 0:
                stride = a.shape[0] // n_verts
                _set_const(n, a.reshape(n_verts, stride)[vidx, :].reshape(k * stride))
            elif a.ndim == 1 and a.size <= 4 and int(a[0]) == n_verts:
                patched = a.copy()
                patched[0] = k
                _set_const(n, patched)

    # Bypass the now-redundant Gather(vertices, vidx) node
    g_out = gather_node.output[0]
    replaced = 0
    for n in model.graph.node:
        for i, inp in enumerate(n.input):
            if inp == g_out:
                n.input[i] = "vertices"
                replaced += 1
    if replaced == 0:
        raise ValueError(f"No consumer found for {g_out} in {src}")

    model.graph.node.remove(gather_node)
    model.graph.node.remove(idx_node)
    del model.graph.value_info[:]
    onnx.save(model, str(dst))
    log.info("Pruned MHR body: %s (%.2f MB) -> %s (%.2f MB), vertices %d -> %d",
             src.name, src.stat().st_size / 1e6,
             dst.name, dst.stat().st_size / 1e6,
             n_verts, k)
    return dst


def ensure_pruned_mhr_body(orig_body_path: str | Path,
                           dst_path: str | Path = DEFAULT_PRUNED_BODY_PATH) -> Path:
    """Return the pruned joints-only MHR body ONNX, building it once if missing."""
    dst = Path(dst_path)
    if dst.exists() and dst.stat().st_size > 100_000:
        return dst
    try:
        return prune_mhr_body_to_joints(orig_body_path, dst)
    except Exception as exc:
        log.warning("Could not prune MHR body (%s); falling back to %s", exc, orig_body_path)
        return Path(orig_body_path)
