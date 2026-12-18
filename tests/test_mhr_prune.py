"""Tests for MHR body pruning (18,439 -> 468 vertices, joints_3d only)."""

from pathlib import Path
import sys
import numpy as np
import pytest

from mlbodytracking.pose.mhr_prune import (
    DEFAULT_PRUNED_BODY_PATH,
    ensure_pruned_mhr_body,
)


def test_ensure_pruned_mhr_body_uses_existing(tmp_path):
    fake_orig = tmp_path / "mhr-body.onnx"
    fake_orig.write_bytes(b"orig")
    fake_pruned = tmp_path / "mhr-body-joints.onnx"
    fake_pruned.write_bytes(b"x" * 120_000)
    assert ensure_pruned_mhr_body(fake_orig, fake_pruned) == fake_pruned


def test_ensure_pruned_mhr_body_falls_back_on_error(tmp_path):
    fake_orig = tmp_path / "missing-body.onnx"
    fake_dst = tmp_path / "out.onnx"
    assert ensure_pruned_mhr_body(fake_orig, fake_dst) == fake_orig


def test_pruned_mhr_body_matches_original():
    pruned = Path(DEFAULT_PRUNED_BODY_PATH)
    if not pruned.exists():
        pytest.skip("models/mhr-body-joints.onnx not generated")

    ihmr_repo = Path(__file__).resolve().parents[1] / ".." / "InstantHMR"
    if not ihmr_repo.exists():
        pytest.skip("InstantHMR repo not available")

    sys.path.insert(0, str(ihmr_repo))
    try:
        from instanthmr.models import resolve_body, resolve_model
        orig = resolve_body(resolve_model("small", fit=0))
    except Exception:
        pytest.skip("Original mhr-body.onnx not in cache")

    import onnxruntime as ort
    s_orig = ort.InferenceSession(str(orig), providers=["CPUExecutionProvider"])
    s_pruned = ort.InferenceSession(str(pruned), providers=["CPUExecutionProvider"])
    assert [o.name for o in s_pruned.get_outputs()] == ["joints_3d"]

    rng = np.random.default_rng(7)
    for bs in (1, 2):
        mhr = rng.standard_normal((bs, 204), dtype=np.float32) * 0.3
        shp = rng.standard_normal((bs, 45), dtype=np.float32) * 0.3
        j_orig = s_orig.run(["joints_3d"], {"mhr_params": mhr, "shape_params": shp})[0]
        j_pruned = s_pruned.run(["joints_3d"], {"mhr_params": mhr, "shape_params": shp})[0]
        assert j_pruned.shape == (bs, 70, 3)
        np.testing.assert_allclose(j_pruned, j_orig, atol=1e-6, rtol=1e-6)
