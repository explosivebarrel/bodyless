"""Coverage-guided, quality-gated ChArUco lens calibration session.

Collects sharp, diverse board views spanning a 3x3 image grid and multiple
distances (near / mid / far), locks to a single physical board geometry for the
entire session, logs detailed diagnostics to ``logs/calib.log``, and separates
``solve()`` (preview) from ``apply()`` so bad attempts never overwrite config.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from mlbodytracking.solve.cam_calib import _has_valid_homography, is_sane_distortion
from mlbodytracking.solve.geometry import fov_from_focal

DEFAULT_BOARD_SPECS: tuple[tuple[int, int, float, float], ...] = (
    (4, 5, 45.0, 34.0),  # current A4 ChArUco
    (5, 7, 35.0, 26.0),  # legacy A4 ChArUco
)

_CALIB_LOG_PATH = Path("logs/calib.log")
_calib_logger = logging.getLogger("mlbodytracking.calib_file")
if not _calib_logger.handlers:
    _CALIB_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    _fh = logging.FileHandler(str(_CALIB_LOG_PATH), encoding="utf-8")
    _fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    _calib_logger.addHandler(_fh)
    _calib_logger.setLevel(logging.INFO)
    _calib_logger.propagate = False


def log_calib(msg: str, *args: Any) -> None:
    """Write a structured calibration diagnostic entry to logs/calib.log."""
    try:
        _calib_logger.info(msg, *args)
    except Exception:
        pass


def _laplacian_sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _board_signature(img_pts: np.ndarray, w: int, h: int) -> tuple[float, float, float, int, str]:
    pts = img_pts.reshape(-1, 2)
    x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
    x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
    cx = float(pts[:, 0].mean()) / max(1.0, float(w))
    cy = float(pts[:, 1].mean()) / max(1.0, float(h))
    area = ((x1 - x0) * (y1 - y0)) / max(1.0, float(w * h))

    gx = min(2, max(0, int(cx * 3.0)))
    gy = min(2, max(0, int(cy * 3.0)))
    cell = gy * 3 + gx

    # Realistic thresholds for inner corners of an A4 ChArUco board on a webcam:
    # ~13.5x18 cm inner corners cover ~0.5%-10% of the frame at typical distances.
    if area >= 0.06:
        scale_bucket = "near"
    elif area >= 0.018:
        scale_bucket = "mid"
    else:
        scale_bucket = "far"
    return cx, cy, area, cell, scale_bucket


def _detect_board_with_spec(
    gray: np.ndarray,
    spec: tuple[int, int, float, float],
    min_corners: int = 8,
) -> tuple[np.ndarray, np.ndarray] | None:
    b_cols, b_rows, b_sq, b_mk = spec
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.minMarkerPerimeterRate = 0.01
    params.adaptiveThreshWinSizeMin = 5
    params.adaptiveThreshWinSizeMax = 35
    params.adaptiveThreshWinSizeStep = 6

    cp = cv2.aruco.CharucoParameters()
    cp.minMarkers = 1
    cp.tryRefineMarkers = True

    board = cv2.aruco.CharucoBoard(
        (int(b_cols), int(b_rows)),
        float(b_sq) / 1000.0,
        float(b_mk) / 1000.0,
        dictionary,
    )
    detector = cv2.aruco.CharucoDetector(board, charucoParams=cp, detectorParams=params)

    for img in (
        gray,
        cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray),
    ):
        cc, ci, _, _ = detector.detectBoard(img)
        if cc is not None and ci is not None and len(cc) >= min_corners:
            obj_pts, img_pts = board.matchImagePoints(cc, ci)
            if obj_pts is not None and img_pts is not None and len(obj_pts) >= min_corners:
                o = np.asarray(obj_pts, dtype=np.float32)
                i = np.asarray(img_pts, dtype=np.float32)
                if _has_valid_homography(o, i):
                    return o, i
    return None


@dataclass
class LensCalibrationSession:
    slot: int
    target_frames: int = 60
    min_sharpness: float = 30.0
    min_diversity_dist: float = 0.065
    min_corners: int = 8
    frame_w: int = 0
    frame_h: int = 0
    locked_spec: tuple[int, int, float, float] | None = None
    obj_pts_list: list[np.ndarray] = field(default_factory=list)
    img_pts_list: list[np.ndarray] = field(default_factory=list)
    signatures: list[tuple[float, float, float]] = field(default_factory=list)
    grid_3x3: list[int] = field(default_factory=lambda: [0] * 9)
    scales: dict[str, int] = field(default_factory=lambda: {"near": 0, "mid": 0, "far": 0})
    pending_result: dict[str, Any] | None = None

    def add_frame(self, frame_bgr: np.ndarray) -> dict[str, Any]:
        """Evaluate one frame and accept it only if sharp, consistent, and diverse."""
        if frame_bgr is None or frame_bgr.size == 0 or not hasattr(cv2, "aruco"):
            return self._status(accepted=False, reason="empty frame")

        h, w = frame_bgr.shape[:2]
        if self.frame_w == 0:
            self.frame_w, self.frame_h = w, h
        elif (w, h) != (self.frame_w, self.frame_h):
            return self._status(accepted=False, reason="resolution changed")

        if len(self.obj_pts_list) >= self.target_frames:
            return self._status(accepted=False, reason=f"reached cap ({self.target_frames}) — solve or reset")

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        sharp = _laplacian_sharpness(gray)
        if sharp < self.min_sharpness:
            return self._status(accepted=False, reason=f"too blurry ({sharp:.0f} < {self.min_sharpness:.0f})", sharpness=sharp)

        matched = None
        matched_spec = None
        specs = (self.locked_spec,) if self.locked_spec is not None else DEFAULT_BOARD_SPECS
        for sp in specs:
            res = _detect_board_with_spec(gray, sp, min_corners=self.min_corners)
            if res is not None:
                matched = res
                matched_spec = sp
                break

        if matched is None or matched_spec is None:
            return self._status(
                accepted=False,
                reason=f"board not visible (<{self.min_corners} corners)",
                sharpness=sharp,
            )

        obj_pts, img_pts = matched
        cx, cy, area, cell, scale_bucket = _board_signature(img_pts, w, h)

        new_cell = self.grid_3x3[cell] == 0
        new_scale = self.scales[scale_bucket] == 0
        if not new_cell and not new_scale and self.signatures:
            for scx, scy, sa in self.signatures:
                dist = math.sqrt((cx - scx) ** 2 + (cy - scy) ** 2 + ((area - sa) * 4.0) ** 2)
                if dist < self.min_diversity_dist:
                    return self._status(
                        accepted=False,
                        reason=f"duplicate pose (area {area*100:.1f}%) — move/tilt board",
                        sharpness=sharp,
                        last_area_pct=round(area * 100.0, 1),
                    )

        if self.locked_spec is None:
            self.locked_spec = matched_spec
            log_calib("LENS START slot=%d %dx%d locked_spec=%s", self.slot, w, h, matched_spec)

        self.obj_pts_list.append(obj_pts)
        self.img_pts_list.append(img_pts)
        self.signatures.append((cx, cy, area))
        self.grid_3x3[cell] += 1
        self.scales[scale_bucket] += 1
        return self._status(
            accepted=True,
            reason=f"accepted ({scale_bucket}, {area*100:.1f}%)",
            sharpness=sharp,
            cell=cell,
            last_area_pct=round(area * 100.0, 1),
        )

    def solve(self, min_frames: int = 8) -> dict[str, Any]:
        """Run full Brown-Conrady (fx, k1, k2) calibration with outlier pruning (no auto-save)."""
        if len(self.obj_pts_list) < min_frames:
            return {"error": f"too few diverse frames ({len(self.obj_pts_list)} < {min_frames})"}

        w, h = self.frame_w, self.frame_h
        v_obj = list(self.obj_pts_list)
        v_img = list(self.img_pts_list)

        flags = (
            cv2.CALIB_FIX_ASPECT_RATIO
            | cv2.CALIB_FIX_PRINCIPAL_POINT
            | cv2.CALIB_ZERO_TANGENT_DIST
            | cv2.CALIB_FIX_K3
            | cv2.CALIB_USE_INTRINSIC_GUESS
        )
        f_guess = float(max(w, h)) * 0.78
        K_init = np.array([[f_guess, 0.0, w / 2.0], [0.0, f_guess, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
            v_obj, v_img, (w, h), K_init.copy(), None, flags=flags
        )

        # Iterative outlier pruning (> 3x median or > 2.5 px)
        outliers_dropped = 0
        per_view = []
        for vo, vi, rv, tv in zip(v_obj, v_img, rvecs, tvecs):
            proj, _ = cv2.projectPoints(vo, rv, tv, K, dist)
            err = float(np.sqrt(np.mean(np.sum((vi.reshape(-1, 2) - proj.reshape(-1, 2)) ** 2, axis=1))))
            per_view.append(err)
        med = float(np.median(per_view))
        thr = max(2.5, med * 3.0)
        keep_idx = [i for i, e in enumerate(per_view) if e <= thr]
        if len(keep_idx) >= min_frames and len(keep_idx) < len(v_obj):
            outliers_dropped = len(v_obj) - len(keep_idx)
            v_obj = [v_obj[i] for i in keep_idx]
            v_img = [v_img[i] for i in keep_idx]
            rms, K, dist, _, _ = cv2.calibrateCamera(
                v_obj, v_img, (w, h), K_init.copy(), None, flags=flags
            )

        fx = float(K[0, 0])
        fov_deg = round(float(fov_from_focal(w, h, fx)), 1)
        dist_list = [round(float(v), 6) for v in dist.ravel()[:5]]
        rms_r = round(float(rms), 3)
        areas = [s[2] * 100.0 for s in self.signatures]
        area_min = round(min(areas), 1) if areas else 0.0
        area_max = round(max(areas), 1) if areas else 0.0

        log_calib(
            "LENS SOLVE slot=%d %dx%d spec=%s n=%d dropped=%d fov=%.1f dist=%s rms=%.3f view_err=[%.2f/%.2f/%.2f] area=[%.1f%%..%.1f%%] grid=%s scales=%s",
            self.slot, w, h, self.locked_spec, len(v_obj), outliers_dropped, fov_deg, dist_list,
            rms_r, min(per_view), med, max(per_view), area_min, area_max, self.grid_3x3, self.scales,
        )

        if not (30.0 <= fov_deg <= 140.0):
            return {"error": f"implausible FOV ({fov_deg}°); cover more corners with tilted views"}
        if not is_sane_distortion(dist_list):
            return {"error": f"unstable distortion {dist_list}; add more tilted views across corners"}

        quality = "excellent" if rms_r < 0.5 else ("good" if rms_r < 1.0 else "poor")
        result = {
            "slot": self.slot,
            "width": w,
            "height": h,
            "fov_deg": fov_deg,
            "dist_coeffs": dist_list,
            "rms_px": rms_r,
            "quality": quality,
            "frames_used": len(v_obj),
            "outliers_dropped": outliers_dropped,
            "area_min_pct": area_min,
            "area_max_pct": area_max,
            "grid_3x3": list(self.grid_3x3),
            "coverage_pct": round(100.0 * sum(1 for c in self.grid_3x3 if c > 0) / 9.0, 0),
            "locked_spec": (
                f"{self.locked_spec[0]}x{self.locked_spec[1]} ({self.locked_spec[2]:.0f}mm)"
                if self.locked_spec
                else None
            ),
        }
        self.pending_result = result
        return result

    def _status(
        self,
        accepted: bool,
        reason: str,
        sharpness: float | None = None,
        cell: int | None = None,
        last_area_pct: float | None = None,
    ) -> dict[str, Any]:
        covered = sum(1 for c in self.grid_3x3 if c > 0)
        return {
            "slot": self.slot,
            "accepted": accepted,
            "reason": reason,
            "count": len(self.obj_pts_list),
            "target": self.target_frames,
            "grid_3x3": list(self.grid_3x3),
            "covered_cells": covered,
            "coverage_pct": round(100.0 * covered / 9.0, 0),
            "scales": dict(self.scales),
            "sharpness": round(sharpness, 1) if sharpness is not None else None,
            "cell": cell,
            "last_area_pct": last_area_pct,
            "locked_spec": (
                f"{self.locked_spec[0]}x{self.locked_spec[1]} ({self.locked_spec[2]:.0f}mm)"
                if self.locked_spec
                else None
            ),
            "has_pending": self.pending_result is not None,
        }
