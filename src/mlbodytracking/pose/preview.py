"""Privacy and skeleton overlay rendering helpers extracted from PoseWorker."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _focal_px_for_frame(estimator: Any, cfg_app: Any, frame: np.ndarray) -> float:
    fh, fw = frame.shape[:2]
    if estimator is not None and hasattr(estimator, "_focal_px"):
        return float(estimator._focal_px(fw, fh))
    fov = float(getattr(getattr(cfg_app, "solve", None), "fov_deg", 80.0))
    return (fw * 0.5) / max(math.tan(math.radians(fov * 0.5)), 1e-4)


def _privacy_kwargs(cfg_app: Any) -> dict[str, Any]:
    ov_cfg = getattr(cfg_app, "overlay", None)
    return {
        "blur_body": bool(getattr(ov_cfg, "privacy_blur_body", True)),
        "blur_head": bool(getattr(ov_cfg, "privacy_blur_head", True)),
        "mosaic_px": int(getattr(ov_cfg, "privacy_mosaic_px", 16) or 16),
        "posterize_levels": int(getattr(ov_cfg, "privacy_posterize_levels", 4) or 4),
        "contours_edge": int(getattr(ov_cfg, "privacy_contours_edge", 45) or 45),
    }


def render_privacy_previews(
    *,
    privacy: Any,
    privacy_mode: str,
    cfg_app: Any,
    estimator: Any,
    frame0: np.ndarray,
    raw0: Any,
    extra_slots: list[int],
    all_frames: dict[int, tuple[np.ndarray, Any]],
    raw_all: dict[int, Any],
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Apply privacy anonymization and optional skeleton overlay for all active slots."""
    from mlbodytracking.pose.instanthmr import draw_slot_skeleton
    from mlbodytracking.pose.joints25 import draw_body_skeleton

    priv_kw = _privacy_kwargs(cfg_app)

    def _render_one(frm: np.ndarray, raw_obs: Any, slot: int) -> np.ndarray:
        k_raw = (
            raw_obs.k2d
            if (raw_obs is not None and raw_obs.k2d is not None)
            else (raw_obs.keypoints if raw_obs is not None else None)
        )
        sc_raw = raw_obs.scores if raw_obs is not None else None
        w_raw = raw_obs.world_pts if raw_obs is not None else None
        f_px = _focal_px_for_frame(estimator, cfg_app, frm)
        out = privacy.apply(
            frm,
            privacy_mode,
            k2d=k_raw,
            scores=sc_raw,
            world_pts=w_raw,
            focal_px=f_px,
            slot=slot,
            **priv_kw,
        )
        if privacy_mode != "hide":
            if k_raw is not None and sc_raw is not None:
                draw_body_skeleton(out, k_raw, sc_raw, thr=0.3)
            elif w_raw is not None:
                draw_slot_skeleton(out, w_raw, f_px)
        return out

    annotated0 = _render_one(frame0, raw0, 0)
    ann_slots = {
        s: _render_one(all_frames[s][0], raw_all.get(s), s)
        for s in extra_slots
    }
    return annotated0, ann_slots
