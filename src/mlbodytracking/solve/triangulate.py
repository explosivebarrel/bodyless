"""Multi-view 3D ray triangulation in Camera-0 OpenCV space.

Computes relative extrinsics (R_1to0, t_1to0) from two cameras observing a shared
ArUco floor marker, then intersects per-joint 2D rays into metric 3D coordinates
in Camera 0's OpenCV frame (X right, Y down, Z forward) so all downstream solvers
(MeshSolver, SkeletonSolver, KinematicSolver) consume them seamlessly.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from mlbodytracking.solve.geometry import focal_px


def relative_extrinsics(
    rvec0: list[float] | np.ndarray,
    tvec0: list[float] | np.ndarray,
    rvec1: list[float] | np.ndarray,
    tvec1: list[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute transform from Camera 1 space to Camera 0 space: P0 = R_1to0 @ P1 + t_1to0.

    Returns (R_1to0 (3x3), t_1to0 (3,), baseline_m, convergence_deg).
    """
    R0, _ = cv2.Rodrigues(np.asarray(rvec0, dtype=np.float64).reshape(3, 1))
    t0 = np.asarray(tvec0, dtype=np.float64).reshape(3)
    R1, _ = cv2.Rodrigues(np.asarray(rvec1, dtype=np.float64).reshape(3, 1))
    t1 = np.asarray(tvec1, dtype=np.float64).reshape(3)

    R_1to0 = R0 @ R1.T
    t_1to0 = t0 - R_1to0 @ t1
    baseline_m = float(np.linalg.norm(t_1to0))

    # Angle between optical axes (+Z of cam0 and +Z of cam1 expressed in cam0 space)
    z0 = np.array([0.0, 0.0, 1.0])
    z1_in_0 = R_1to0[:, 2]
    cos_ang = float(np.clip(np.dot(z0, z1_in_0), -1.0, 1.0))
    convergence_deg = math.degrees(math.acos(cos_ang))
    return R_1to0, t_1to0, round(baseline_m, 3), round(convergence_deg, 1)


def _intersect_rays_midpoint(
    o0: np.ndarray,
    d0: np.ndarray,
    o1: np.ndarray,
    d1: np.ndarray,
    w0: float = 1.0,
    w1: float = 1.0,
) -> tuple[np.ndarray | None, float]:
    """Weighted closest point between two 3D rays (o0 + s*d0) and (o1 + t*d1).

    Returns (point_3d, ray_gap_m). Returns None if rays are parallel or point is behind a camera.
    """
    a = float(np.dot(d0, d0))
    b = float(np.dot(d0, d1))
    c = float(np.dot(d1, d1))
    w = o0 - o1
    d = float(np.dot(d0, w))
    e = float(np.dot(d1, w))
    denom = a * c - b * b
    if abs(denom) < 1e-6:
        return None, 999.0

    s = (b * e - c * d) / denom
    t = (a * e - b * d) / denom
    if s < 0.25 or t < 0.25 or s > 12.0 or t > 12.0:
        return None, 999.0

    p0 = o0 + s * d0
    p1 = o1 + t * d1
    gap = float(np.linalg.norm(p0 - p1))

    wt_sum = max(1e-6, w0 + w1)
    pt = (w0 * p0 + w1 * p1) / wt_sum
    return pt, gap


def triangulate_keypoints(
    k2_0: np.ndarray,
    scores_0: np.ndarray | None,
    w0: int,
    h0: int,
    fov0_deg: float,
    k2_1: np.ndarray,
    scores_1: np.ndarray | None,
    w1: int,
    h1: int,
    fov1_deg: float,
    R_1to0: np.ndarray,
    t_1to0: np.ndarray,
    score_thr: float = 0.25,
    max_reproj_px: float = 45.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Triangulate N 2D keypoints from two views into Camera 0 OpenCV 3D space.

    Returns (world_pts (N, 3), valid_mask (N,), stats_dict).
    Unobserved/rejected joints remain [0, 0, 0] with valid_mask[i] = False.
    """
    n = min(len(k2_0), len(k2_1))
    world_pts = np.zeros((len(k2_0), 3), dtype=np.float64)
    valid = np.zeros(len(k2_0), dtype=bool)

    f0 = focal_px(w0, h0, fov0_deg)
    f1 = focal_px(w1, h1, fov1_deg)
    cx0, cy0 = w0 / 2.0, h0 / 2.0
    cx1, cy1 = w1 / 2.0, h1 / 2.0

    o0 = np.zeros(3, dtype=np.float64)
    o1 = np.asarray(t_1to0, dtype=np.float64).reshape(3)
    R10 = np.asarray(R_1to0, dtype=np.float64).reshape(3, 3)
    R01 = R10.T

    reproj_errs: list[float] = []
    for i in range(n):
        sc0 = float(scores_0[i]) if scores_0 is not None else 1.0
        sc1 = float(scores_1[i]) if scores_1 is not None else 1.0
        if sc0 < score_thr or sc1 < score_thr:
            continue

        u0, v0 = float(k2_0[i][0]), float(k2_0[i][1])
        u1, v1 = float(k2_1[i][0]), float(k2_1[i][1])
        if (abs(u0) < 1.0 and abs(v0) < 1.0) or (abs(u1) < 1.0 and abs(v1) < 1.0):
            continue

        d0 = np.array([(u0 - cx0) / f0, (v0 - cy0) / f0, 1.0], dtype=np.float64)
        d0 /= np.linalg.norm(d0)
        d1_local = np.array([(u1 - cx1) / f1, (v1 - cy1) / f1, 1.0], dtype=np.float64)
        d1_local /= np.linalg.norm(d1_local)
        d1 = R10 @ d1_local

        pt, _ = _intersect_rays_midpoint(o0, d0, o1, d1, w0=sc0, w1=sc1)
        if pt is None or pt[2] <= 0.2:
            continue

        # Reprojection error check in both views
        p0_u = cx0 + f0 * pt[0] / pt[2]
        p0_v = cy0 + f0 * pt[1] / pt[2]
        err0 = math.hypot(p0_u - u0, p0_v - v0)

        pt_in_1 = R01 @ (pt - o1)
        if pt_in_1[2] <= 0.2:
            continue
        p1_u = cx1 + f1 * pt_in_1[0] / pt_in_1[2]
        p1_v = cy1 + f1 * pt_in_1[1] / pt_in_1[2]
        err1 = math.hypot(p1_u - u1, p1_v - v1)

        err = 0.5 * (err0 + err1)
        if err > max_reproj_px:
            continue

        world_pts[i] = pt
        valid[i] = True
        reproj_errs.append(err)

    stats = {
        "triangulated": int(valid.sum()),
        "mean_reproj_px": round(float(np.mean(reproj_errs)), 2) if reproj_errs else None,
        "baseline_m": round(float(np.linalg.norm(o1)), 3),
    }
    return world_pts, valid, stats
