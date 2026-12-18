"""Privacy / anonymization filters for demo camera previews.

Applied strictly to the MJPEG preview canvas after pose inference so tracking
accuracy is completely unaffected.
"""

from __future__ import annotations

import cv2
import numpy as np

from mlbodytracking.pose.joints25 import EDGES

PRIVACY_MODES = ("off", "hide", "skeleton", "contours", "posterize", "body_mosaic")


def _pixelate(frame: np.ndarray, block_px: int = 18) -> np.ndarray:
    h, w = frame.shape[:2]
    bw = max(8, w // max(1, block_px))
    bh = max(6, h // max(1, block_px))
    small = cv2.resize(frame, (bw, bh), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def _posterize_mosaic(frame: np.ndarray, block_px: int = 16, levels: int = 4) -> np.ndarray:
    pix = _pixelate(frame, block_px=block_px)
    lv = max(2, min(8, int(levels)))
    step = max(1, 256 // lv)
    quant = (pix // step) * step + step // 2
    return np.clip(quant.astype(np.float32) * 0.85, 0, 255).astype(np.uint8)


def _skeleton_bg(h: int, w: int) -> np.ndarray:
    canvas = np.full((h, w, 3), (24, 20, 18), dtype=np.uint8)
    step = max(32, w // 12)
    for x in range(0, w, step):
        cv2.line(canvas, (x, 0), (x, h), (38, 34, 30), 1)
    for y in range(0, h, step):
        cv2.line(canvas, (0, y), (w, y), (38, 34, 30), 1)
    return canvas


def _contours_bg(frame: np.ndarray, low_thresh: int = 45) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    lo = max(10, min(150, int(low_thresh)))
    edges = cv2.Canny(blur, lo, min(255, lo * 3))
    edges = cv2.dilate(edges, np.ones((2, 2), dtype=np.uint8), iterations=1)
    out = np.full((frame.shape[0], frame.shape[1], 3), (22, 18, 14), dtype=np.uint8)
    out[edges > 0] = (220, 195, 95)
    return out


class PrivacyProcessor:
    """Applies preview privacy modes with per-slot failsafe state for body_mosaic."""

    def __init__(self) -> None:
        self._stable_streak: dict[int, int] = {}

    def apply(
        self,
        frame: np.ndarray,
        mode: str,
        k2d: np.ndarray | None = None,
        scores: np.ndarray | None = None,
        world_pts: np.ndarray | None = None,
        focal_px: float | None = None,
        slot: int = 0,
        blur_body: bool = True,
        blur_head: bool = True,
        mosaic_px: int = 16,
        posterize_levels: int = 4,
        contours_edge: int = 45,
    ) -> np.ndarray:
        if frame is None or frame.size == 0 or mode == "off":
            return frame

        h, w = frame.shape[:2]
        if mode == "hide":
            out = np.full((h, w, 3), (22, 18, 16), dtype=np.uint8)
            cv2.putText(
                out,
                "PREVIEW HIDDEN (PRIVACY)",
                (max(12, w // 2 - 140), h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (140, 150, 165),
                1,
                cv2.LINE_AA,
            )
            return out

        if mode == "skeleton":
            return _skeleton_bg(h, w)

        if mode == "contours":
            return _contours_bg(frame, low_thresh=contours_edge)

        if mode == "posterize":
            return _posterize_mosaic(frame, block_px=mosaic_px, levels=posterize_levels)

        if mode == "body_mosaic":
            return self._apply_body_mosaic_failsafe(
                frame, k2d=k2d, scores=scores, world_pts=world_pts, focal_px=focal_px, slot=slot,
                blur_body=blur_body, blur_head=blur_head, mosaic_px=mosaic_px,
            )

        return frame

    def _apply_body_mosaic_failsafe(
        self,
        frame: np.ndarray,
        k2d: np.ndarray | None,
        scores: np.ndarray | None,
        world_pts: np.ndarray | None = None,
        focal_px: float | None = None,
        slot: int = 0,
        blur_body: bool = True,
        blur_head: bool = True,
        mosaic_px: int = 16,
    ) -> np.ndarray:
        """Pixelate body and/or head when tracking is solid; fall back to full-frame mosaic otherwise."""
        if not blur_body and not blur_head:
            return frame
        h, w = frame.shape[:2]
        pts: np.ndarray | None = None
        body_scores: np.ndarray | None = None

        if k2d is not None and scores is not None and len(k2d) >= 17 and len(scores) >= 17:
            pts = np.asarray(k2d[:17], dtype=np.float32)
            body_scores = np.asarray(scores[:17], dtype=np.float32)
        elif world_pts is not None and len(world_pts) >= 17 and focal_px is not None and focal_px > 1.0:
            # InstantHMR / MultiHMR set scores=None and output metric 3D joints in world_pts (slots 5..16).
            w17 = np.asarray(world_pts[:17], dtype=np.float32)
            pts = np.zeros((17, 2), dtype=np.float32)
            body_scores = np.zeros(17, dtype=np.float32)
            cx, cy = w * 0.5, h * 0.5
            for idx in range(17):
                p = w17[idx]
                z = float(p[2])
                if z > 0.1 and np.any(p != 0) and np.all(np.isfinite(p)):
                    px = cx + float(p[0]) * float(focal_px) / z
                    py = cy + float(p[1]) * float(focal_px) / z
                    pts[idx] = (px, py)
                    if -0.15 * w <= px <= 1.15 * w and -0.15 * h <= py <= 1.15 * h:
                        body_scores[idx] = 1.0

        if pts is None or body_scores is None:
            self._stable_streak[slot] = 0
            return _posterize_mosaic(frame)

        vis = body_scores >= 0.25
        vis_count = int(vis.sum())
        mean_score = float(body_scores[vis].mean()) if vis_count > 0 else 0.0

        # Immediate failsafe if too few keypoints or weak confidence: never leak an unmasked body/face
        if vis_count < 5 or mean_score < 0.35:
            self._stable_streak[slot] = 0
            return _posterize_mosaic(frame)

        streak = self._stable_streak.get(slot, 0) + 1
        self._stable_streak[slot] = streak
        if streak < 3:
            return _posterize_mosaic(frame)

        mask = np.zeros((h, w), dtype=np.uint8)

        # Estimate scale from shoulder width (or visible bbox)
        if vis[5] and vis[6]:
            sh_w = float(np.linalg.norm(pts[5] - pts[6]))
        else:
            vis_pts = pts[vis]
            sh_w = float(max(40.0, (vis_pts[:, 0].max() - vis_pts[:, 0].min()) * 0.45))
        limb_thick = max(38, int(round(0.45 * max(sh_w, 40.0))))

        if blur_body:
            # 1. Thick limb capsules along all visible edges
            for a, b in EDGES:
                if a < 17 and b < 17 and vis[a] and vis[b]:
                    pa = (int(round(pts[a, 0])), int(round(pts[a, 1])))
                    pb = (int(round(pts[b, 0])), int(round(pts[b, 1])))
                    cv2.line(mask, pa, pb, 255, limb_thick, cv2.LINE_AA)

            # 2. Filled torso polygon
            if vis[5] and vis[6] and vis[11] and vis[12]:
                poly = np.array([pts[5], pts[6], pts[12], pts[11]], dtype=np.int32)
                cv2.fillConvexPoly(mask, poly, 255)

        if blur_head:
            # 3. Generous head/hair coverage along actual spine/neck direction (invariant to sideways turn & lean)
            has_hips = bool(vis[11] and vis[12])
            if vis[5] and vis[6]:
                mid_sh = 0.5 * (pts[5] + pts[6])
            else:
                vis_pts = pts[vis]
                mid_sh = np.array([vis_pts[:, 0].mean(), vis_pts[:, 1].min()], dtype=np.float32)

            if vis[5] and vis[6] and has_hips:
                mid_hip = 0.5 * (pts[11] + pts[12])
                spine_vec = mid_sh - mid_hip
                torso_len = float(np.linalg.norm(spine_vec))
                spine_dir = spine_vec / max(torso_len, 1e-4)
            else:
                torso_len = max(sh_w * 1.8, 90.0)
                spine_dir = np.array([0.0, -1.0], dtype=np.float32)

            hr = max(60, int(round(max(0.42 * torso_len, 1.15 * sh_w))))
            head_pts = [pts[i] for i in range(5) if vis[i]]
            if head_pts:
                hc = np.mean(head_pts, axis=0)
                cv2.circle(mask, (int(round(hc[0])), int(round(hc[1]))), hr, 255, -1)
            # Always cover neck + head along spine_dir (handles InstantHMR where head_pts are 0, and sideways turns)
            for frac in (0.25, 0.50):
                hc_est = mid_sh + frac * torso_len * spine_dir
                cv2.circle(mask, (int(round(hc_est[0])), int(round(hc_est[1]))), hr, 255, -1)

        # 4. Dilate mask generously so edges of clothing/head are covered
        ksize = max(19, limb_thick // 2) | 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        mask = cv2.dilate(mask, kernel, iterations=1)

        mosaic = _pixelate(frame, block_px=max(6, min(48, int(mosaic_px))))
        out = frame.copy()
        sel = mask > 0
        out[sel] = mosaic[sel]
        return out
