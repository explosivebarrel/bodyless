"""Detect optional heavy runtimes and pose models without auto-downloading.

Used by the desktop launcher and UI to ask explicit user consent before
fetching large GPU libraries (onnxruntime-gpu / CUDA) or model weights.
"""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class OptionalComponent:
    id: str
    kind: str  # "runtime" | "model"
    label: str
    installed: bool
    approx_mb: int
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _onnx_runtime_status() -> OptionalComponent:
    if not _has_module("onnxruntime"):
        return OptionalComponent(
            id="onnxruntime-gpu",
            kind="runtime",
            label="ONNX Runtime GPU (CUDA)",
            installed=False,
            approx_mb=950,
            detail="Not installed",
        )
    try:
        import onnxruntime as ort  # type: ignore

        providers = list(ort.get_available_providers())
        has_cuda = "CUDAExecutionProvider" in providers
        return OptionalComponent(
            id="onnxruntime-gpu",
            kind="runtime",
            label="ONNX Runtime GPU (CUDA)",
            installed=has_cuda,
            approx_mb=0 if has_cuda else 950,
            detail="CUDA available" if has_cuda else f"CPU/other only ({', '.join(providers)})",
        )
    except Exception as exc:
        return OptionalComponent(
            id="onnxruntime-gpu",
            kind="runtime",
            label="ONNX Runtime GPU (CUDA)",
            installed=False,
            approx_mb=950,
            detail=f"Import failed: {exc}",
        )


def inspect_runtime(model_paths: list[str] | None = None) -> dict[str, Any]:
    """Return installed/missing optional runtimes and models (no network access)."""
    components: list[OptionalComponent] = [
        _onnx_runtime_status(),
        OptionalComponent(
            id="rtmlib",
            kind="runtime",
            label="rtmlib (Pose helpers)",
            installed=_has_module("rtmlib"),
            approx_mb=0 if _has_module("rtmlib") else 15,
            detail="Installed" if _has_module("rtmlib") else "Not installed",
        ),
        OptionalComponent(
            id="openvr",
            kind="runtime",
            label="pyopenvr (SteamVR Overlay)",
            installed=_has_module("openvr"),
            approx_mb=0 if _has_module("openvr") else 5,
            detail="Installed" if _has_module("openvr") else "Optional — VR menu only",
        ),
        OptionalComponent(
            id="pyvirtualcam",
            kind="runtime",
            label="pyvirtualcam (OBS Virtual Camera)",
            installed=_has_module("pyvirtualcam"),
            approx_mb=0 if _has_module("pyvirtualcam") else 2,
            detail="Installed" if _has_module("pyvirtualcam") else "Optional — Virtual Cam only",
        ),
    ]

    for raw in model_paths or []:
        p = Path(raw)
        exists = p.exists() and os.path.getsize(p) > 0
        components.append(
            OptionalComponent(
                id=f"model:{p.name}",
                kind="model",
                label=p.name,
                installed=exists,
                approx_mb=0 if exists else 120,
                detail=str(p) if exists else "Download required before tracking",
            )
        )

    missing_required = [c for c in components if not c.installed and c.id in ("onnxruntime-gpu", "rtmlib")]
    missing_models = [c for c in components if not c.installed and c.kind == "model"]
    return {
        "components": [c.to_dict() for c in components],
        "missing_runtime": [c.to_dict() for c in missing_required],
        "missing_models": [c.to_dict() for c in missing_models],
        "approx_download_mb": sum(c.approx_mb for c in missing_required + missing_models),
        "ready": not missing_required and not missing_models,
    }
