"""Pose estimator factory: builds a PoseEstimator from AppConfig by detector name.

Matches the pattern used by solve/strategies.py:build_solver() and
capture/source.py:build_source(), keeping main.py as a clean composition root.
"""

from __future__ import annotations

import logging
from typing import Any

from mlbodytracking.solve.contracts import PoseEstimator

log = logging.getLogger(__name__)


def known_detectors() -> list[str]:
    """Return all supported pose detector identifiers."""
    return ["rtmw3d", "instanthmr", "multihmr", "nlf"]


def build_estimator(config: Any, baked_decoder: bool | None = None) -> PoseEstimator:
    """Build the configured pose estimator (RTMW3D, InstantHMR, or MultiHMR)."""
    detector = str(getattr(config.pose, "detector", "rtmw3d") or "rtmw3d").strip().lower()

    if detector == "multihmr":
        from mlbodytracking.pose.multihmr import MultiHMRDetector

        return MultiHMRDetector(
            engine=config.pose.detector_engine,
            variant=config.pose.mhmr_variant,
            fov_deg=config.solve.fov_deg,
            device=config.pose.device,
            overlay=vars(config.overlay),
        )

    if detector == "instanthmr":
        from mlbodytracking.pose.instanthmr import InstantHMRDetector

        device = config.pose.device if config.pose.device.startswith("cuda") else "cuda:0"
        return InstantHMRDetector(
            model=getattr(config.pose, "ihmr_model", "medium"),
            engine=config.pose.detector_engine,
            device=device,
            fov_deg=config.solve.fov_deg,
            fit=config.pose.ihmr_fit,
            det_model_path=config.pose.det_model_path,
            det_frequency=max(150, int(config.pose.det_interval_s * 30)),
            det_precision=config.pose.det_precision,
            det_cadence_mode=config.pose.det_cadence_mode,
            det_interval_s=config.pose.det_interval_s,
            det_score_thr=config.pose.det_score_thr,
            pose_filter=getattr(config.pose, "ihmr_pose_filter", "off"),
            overlay=vars(config.overlay),
        )

    if detector == "nlf":
        from mlbodytracking.pose.nlf import NLFDetector

        return NLFDetector(
            engine=config.pose.detector_engine,
            device=config.pose.device,
            fov_deg=config.solve.fov_deg,
            overlay=vars(config.overlay),
        )

    if detector == "rtmw3d":
        import os

        from mlbodytracking.pose.rtmw3d import RTMW3D, resolve_precision

        pose_path, precision = resolve_precision(
            config.pose.model_path, config.pose.model_precision
        )
        trt_path = config.pose.model_path if os.path.exists(config.pose.model_path) else pose_path
        return RTMW3D(
            model_path=pose_path,
            det_model_path=config.pose.det_model_path or None,
            det_frequency=config.pose.det_frequency,
            device=config.pose.device,
            kpt_thr=config.pose.kpt_thr,
            motion_gate_enabled=config.pose.motion_gate_enabled,
            motion_gate_frac=config.pose.motion_gate_frac,
            motion_gate_force=config.pose.motion_gate_force,
            precision=precision,
            engine=config.pose.engine,
            trt_model_path=trt_path,
            baked_decoder=config.pose.baked_decoder if baked_decoder is None else baked_decoder,
        )

    raise ValueError(
        f"unknown pose detector {detector!r} (known: {known_detectors()})"
    )
