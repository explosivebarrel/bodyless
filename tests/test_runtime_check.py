"""Tests for non-intrusive optional runtime/model detection."""

from mlbodytracking.runtime_check import inspect_runtime


def test_inspect_runtime_structure_and_missing_model(tmp_path):
    missing_model = str(tmp_path / "nonexistent.onnx")
    existing_model = tmp_path / "present.onnx"
    existing_model.write_bytes(b"ok")

    report = inspect_runtime(model_paths=[missing_model, str(existing_model)])

    assert set(report.keys()) == {
        "components",
        "missing_runtime",
        "missing_models",
        "approx_download_mb",
        "ready",
    }
    assert any(m["label"] == "nonexistent.onnx" and not m["installed"] for m in report["missing_models"])
    assert not any(m["label"] == "present.onnx" for m in report["missing_models"])
    assert report["approx_download_mb"] >= 120
    assert report["ready"] is False
