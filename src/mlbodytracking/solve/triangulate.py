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

from mlbodytracking.solve.cam_calib import is_sane_distortion
from mlbodytracking.solve.geometry import focal_px


def scale_reproj_px(base_px: float, w: int, h: int, ref_height: float = 480.0) -> float:
    """Scale a pixel reprojection threshold gently with frame height (sqrt scaling)."""
    scale = max(0.75, min(2.0, math.sqrt(float(h) / max(1.0, ref_height))))
    return float(base_px) * scale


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


def _undistort_k2(
    k2: np.ndarray, w: int, h: int, fov_deg: float, dist: list[float] | np.ndarray | None
) -> np.ndarray:
    if not is_sane_distortion(dist):
        return k2
    d = np.asarray(dist, dtype=np.float64).reshape(-1)
    if not np.any(d):
        return k2
    f = focal_px(w, h, fov_deg)
    K = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pts = np.asarray(k2, dtype=np.float64).reshape(-1, 1, 2)
    und = cv2.undistortPoints(pts, K, d, P=K).reshape(-1, 2)
    zero_mask = (np.abs(k2[:, 0]) < 1.0) & (np.abs(k2[:, 1]) < 1.0)
    und[zero_mask] = k2[zero_mask]
    return und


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
    dist_0: list[float] | np.ndarray | None = None,
    dist_1: list[float] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Triangulate N 2D keypoints from two views into Camera 0 OpenCV 3D space.

    Returns (world_pts (N, 3), valid_mask (N,), stats_dict).
    Unobserved/rejected joints remain [0, 0, 0] with valid_mask[i] = False.
    """
    k2_0 = _undistort_k2(k2_0, w0, h0, fov0_deg, dist_0)
    k2_1 = _undistort_k2(k2_1, w1, h1, fov1_deg, dist_1)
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
    joint_reproj = np.full(len(k2_0), np.nan, dtype=np.float64)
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
        joint_reproj[i] = err
        reproj_errs.append(err)

    stats = {
        "triangulated": int(valid.sum()),
        "mean_reproj_px": round(float(np.mean(reproj_errs)), 2) if reproj_errs else None,
        "baseline_m": round(float(np.linalg.norm(o1)), 3),
        "joint_reproj_px": joint_reproj,
    }
    return world_pts, valid, stats


def _solve_n_rays(origins: list[np.ndarray], dirs: list[np.ndarray], weights: list[float]) -> np.ndarray | None:
    """Weighted least-squares closest point to N 3D rays."""
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    I3 = np.eye(3, dtype=np.float64)
    for o, d, w in zip(origins, dirs, weights):
        P = I3 - np.outer(d, d)
        A += w * P
        b += w * (P @ o)
    if np.linalg.cond(A) > 1e6:
        return None
    return np.linalg.solve(A, b)


def triangulate_multiview(
    views: list[dict[str, Any]],
    score_thr: float = 0.25,
    max_reproj_px: float = 28.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Triangulate N 2D keypoints from M >= 2 calibrated views into Camera 0 OpenCV 3D space.

    Each view dict contains: k2, scores, w, h, fov, R_to_0, t_to_0.
    """
    if len(views) < 2:
        n_k = len(views[0]["k2"]) if views else 0
        return np.zeros((n_k, 3), dtype=np.float64), np.zeros(n_k, dtype=bool), {"triangulated": 0, "mean_reproj_px": None}

    if len(views) == 2:
        v0, v1 = views[0], views[1]
        # Compute relative transform from v1 to v0: if v0 is slot 0 (I, 0), use v1's R_to_0, t_to_0 directly
        R0 = np.asarray(v0["R_to_0"], dtype=np.float64).reshape(3, 3)
        t0 = np.asarray(v0["t_to_0"], dtype=np.float64).reshape(3)
        R1 = np.asarray(v1["R_to_0"], dtype=np.float64).reshape(3, 3)
        t1 = np.asarray(v1["t_to_0"], dtype=np.float64).reshape(3)
        if np.allclose(R0, np.eye(3)) and np.allclose(t0, 0.0):
            return triangulate_keypoints(
                v0["k2"], v0.get("scores"), v0["w"], v0["h"], v0["fov"],
                v1["k2"], v1.get("scores"), v1["w"], v1["h"], v1["fov"],
                R1, t1, score_thr=score_thr, max_reproj_px=max_reproj_px,
                dist_0=v0.get("dist"), dist_1=v1.get("dist"),
            )

    n = min(len(v["k2"]) for v in views)
    n_out = len(views[0]["k2"])
    world_pts = np.zeros((n_out, 3), dtype=np.float64)
    valid = np.zeros(n_out, dtype=bool)

    prepped = []
    for v in views:
        f = focal_px(v["w"], v["h"], v["fov"])
        R = np.asarray(v["R_to_0"], dtype=np.float64).reshape(3, 3)
        t = np.asarray(v["t_to_0"], dtype=np.float64).reshape(3)
        k2_und = _undistort_k2(v["k2"], v["w"], v["h"], v["fov"], v.get("dist"))
        prepped.append({
            "k2": k2_und,
            "scores": v.get("scores"),
            "f": f,
            "cx": v["w"] / 2.0,
            "cy": v["h"] / 2.0,
            "R": R,
            "RT": R.T,
            "o": t,
        })

    reproj_errs: list[float] = []
    joint_reproj = np.full(n_out, np.nan, dtype=np.float64)
    for i in range(n):
        obs_idx: list[int] = []
        origins: list[np.ndarray] = []
        dirs: list[np.ndarray] = []
        weights: list[float] = []
        uvs: list[tuple[float, float]] = []

        for vi, pv in enumerate(prepped):
            sc = float(pv["scores"][i]) if pv["scores"] is not None else 1.0
            if sc < score_thr:
                continue
            u, v_px = float(pv["k2"][i][0]), float(pv["k2"][i][1])
            if abs(u) < 1.0 and abs(v_px) < 1.0:
                continue
            d_loc = np.array([(u - pv["cx"]) / pv["f"], (v_px - pv["cy"]) / pv["f"], 1.0], dtype=np.float64)
            d_loc /= np.linalg.norm(d_loc)
            obs_idx.append(vi)
            origins.append(pv["o"])
            dirs.append(pv["R"] @ d_loc)
            weights.append(sc)
            uvs.append((u, v_px))

        if len(obs_idx) < 2:
            continue

        pt = _solve_n_rays(origins, dirs, weights)
        if pt is None:
            continue

        def _errs(p3: np.ndarray, indices: list[int], uv_list: list[tuple[float, float]]) -> list[float] | None:
            errs = []
            for vi, (u, v_px) in zip(indices, uv_list):
                pv = prepped[vi]
                p_loc = pv["RT"] @ (p3 - pv["o"])
                if p_loc[2] <= 0.2:
                    return None
                pu = pv["cx"] + pv["f"] * p_loc[0] / p_loc[2]
                pv_y = pv["cy"] + pv["f"] * p_loc[1] / p_loc[2]
                errs.append(math.hypot(pu - u, pv_y - v_px))
            return errs

        errs = _errs(pt, obs_idx, uvs)
        if (errs is None or max(errs) > max_reproj_px) and len(obs_idx) >= 3:
            # Leave-one-out: pick the subset with the lowest mean reprojection error
            best_pt, best_errs, best_mean = None, None, float("inf")
            for drop_k in range(len(obs_idx)):
                keep = [k for k in range(len(obs_idx)) if k != drop_k]
                cand_pt = _solve_n_rays([origins[k] for k in keep], [dirs[k] for k in keep], [weights[k] for k in keep])
                if cand_pt is None or cand_pt[2] <= 0.2:
                    continue
                cand_errs = _errs(cand_pt, [obs_idx[k] for k in keep], [uvs[k] for k in keep])
                if cand_errs is None:
                    continue
                cand_mean = float(np.mean(cand_errs))
                if cand_mean < best_mean:
                    best_pt, best_errs, best_mean = cand_pt, cand_errs, cand_mean
            if best_pt is None:
                continue
            pt, errs = best_pt, best_errs

        if errs is None or pt[2] <= 0.2:
            continue
        mean_err = float(np.mean(errs))
        if mean_err > max_reproj_px:
            continue

        world_pts[i] = pt
        valid[i] = True
        joint_reproj[i] = mean_err
        reproj_errs.append(mean_err)

    return world_pts, valid, {
        "triangulated": int(valid.sum()),
        "mean_reproj_px": round(float(np.mean(reproj_errs)), 2) if reproj_errs else None,
        "views": len(views),
        "joint_reproj_px": joint_reproj,
    }


def refine_extrinsics_bundle(
    samples: list[tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray | None]],
    R_init: np.ndarray,
    t_init: np.ndarray,
    w0: int,
    h0: int,
    fov0: float,
    wi: int,
    hi: int,
    fovi: float,
    min_score: float = 0.35,
) -> dict[str, Any]:
    """Refine 6-DoF relative extrinsics (R_ito0, t_ito0) using synchronized human 2D keypoints.

    Keeps the ArUco metric baseline ||t|| softly anchored so scale does not drift.
    """
    from scipy.optimize import least_squares

    uv0_list: list[np.ndarray] = []
    uvi_list: list[np.ndarray] = []
    for k0, s0, ki, si in samples:
        n_j = min(17, len(k0), len(ki))
        for j in range(n_j):
            u0, v0 = float(k0[j][0]), float(k0[j][1])
            ui, vi = float(ki[j][0]), float(ki[j][1])
            if not (1.0 < u0 < w0 - 1.0 and 1.0 < v0 < h0 - 1.0):
                continue
            if not (1.0 < ui < wi - 1.0 and 1.0 < vi < hi - 1.0):
                continue
            if s0 is not None and j < len(s0) and float(s0[j]) < min_score:
                continue
            if si is not None and j < len(si) and float(si[j]) < min_score:
                continue
            uv0_list.append([u0, v0])
            uvi_list.append([ui, vi])

    if len(uv0_list) < 20:
        return {"error": f"too few valid joint pairs ({len(uv0_list)} < 20); stand in view of both cameras"}

    uv0 = np.asarray(uv0_list, dtype=np.float64)
    uvi = np.asarray(uvi_list, dtype=np.float64)
    f0 = float(focal_px(w0, h0, fov0))
    fi = float(focal_px(wi, hi, fovi))
    cx0, cy0 = w0 / 2.0, h0 / 2.0
    cxi, cyi = wi / 2.0, hi / 2.0

    d0 = np.column_stack([(uv0[:, 0] - cx0) / f0, (uv0[:, 1] - cy0) / f0, np.ones(len(uv0))])
    d0 /= np.linalg.norm(d0, axis=1, keepdims=True)
    di_local = np.column_stack([(uvi[:, 0] - cxi) / fi, (uvi[:, 1] - cyi) / fi, np.ones(len(uvi))])
    di_local /= np.linalg.norm(di_local, axis=1, keepdims=True)

    R0_mat = np.asarray(R_init, dtype=np.float64).reshape(3, 3)
    t0_vec = np.asarray(t_init, dtype=np.float64).reshape(3)
    base_len = float(np.linalg.norm(t0_vec))

    def _residuals(params: np.ndarray) -> np.ndarray:
        dr = params[:3].reshape(3, 1)
        dt = params[3:6]
        dR, _ = cv2.Rodrigues(dr)
        R = dR @ R0_mat
        t = t0_vec + dt

        di = di_local @ R.T  # (N, 3)
        a = 1.0  # ||d0||^2 = 1
        c = 1.0  # ||di||^2 = 1
        b = np.sum(d0 * di, axis=1)
        # w = o0 - oi = -t
        d = np.sum(d0 * (-t), axis=1)
        e = np.sum(di * (-t), axis=1)
        denom = np.maximum(1e-6, a * c - b * b)
        s = (b * e - c * d) / denom
        t_param = (a * e - b * d) / denom
        p0 = d0 * s[:, None]
        pi = t[None, :] + di * t_param[:, None]
        pt = 0.5 * (p0 + pi)

        z0 = np.where(np.abs(pt[:, 2]) > 0.1, pt[:, 2], 0.1)
        u0_hat = f0 * (pt[:, 0] / z0) + cx0
        v0_hat = f0 * (pt[:, 1] / z0) + cy0

        pt_i = (pt - t[None, :]) @ R  # R^T (pt - t)
        zi = np.where(np.abs(pt_i[:, 2]) > 0.1, pt_i[:, 2], 0.1)
        ui_hat = fi * (pt_i[:, 0] / zi) + cxi
        vi_hat = fi * (pt_i[:, 1] / zi) + cyi

        res = np.concatenate([
            u0_hat - uv0[:, 0],
            v0_hat - uv0[:, 1],
            ui_hat - uvi[:, 0],
            vi_hat - uvi[:, 1],
            np.array([(float(np.linalg.norm(t)) - base_len) * 200.0]),
        ])
        return res

    r_init_res = _residuals(np.zeros(6))[:-1]
    before_px = float(np.sqrt(np.mean(r_init_res ** 2)))

    sol = least_squares(
        _residuals,
        np.zeros(6, dtype=np.float64),
        loss="huber",
        f_scale=4.0,
        max_nfev=60,
    )
    dR_opt, _ = cv2.Rodrigues(sol.x[:3].reshape(3, 1))
    R_opt = dR_opt @ R0_mat
    t_opt = t0_vec + sol.x[3:6]

    r_after_res = _residuals(sol.x)[:-1]
    after_px = float(np.sqrt(np.mean(r_after_res ** 2)))

    return {
        "R": R_opt,
        "t": t_opt,
        "before_px": round(before_px, 2),
        "after_px": round(after_px, 2),
        "pairs_used": len(uv0_list),
    }


_LIMB_BONES: tuple[tuple[int, int], ...] = (
    (5, 7), (7, 9),    # left arm
    (6, 8), (8, 10),   # right arm
    (11, 13), (13, 15),  # left leg
    (12, 14), (14, 16),  # right leg
)


def _reproj_weight(err_px: float | None, max_weight: float, full_px: float = 4.0, zero_px: float = 20.0) -> float:
    """Smooth Huber-like blend weight: full at <=4px, linear fade to 0 at >=20px."""
    if err_px is None or not math.isfinite(err_px):
        return max_weight * 0.5
    if err_px <= full_px:
        return max_weight
    if err_px >= zero_px:
        return 0.0
    t = (err_px - full_px) / max(1e-6, zero_px - full_px)
    return max_weight * (1.0 - t)


def fuse_multiview_poses(
    primary_w3d: np.ndarray,
    extra_views: list[dict[str, Any]],
    tri_pts: np.ndarray | None = None,
    tri_valid: np.ndarray | None = None,
    tri_reproj_px: np.ndarray | None = None,
    prev_anchor_shift: np.ndarray | None = None,
    anchor_ema: float = 0.25,
    anchor_max_step_m: float = 0.12,
    max_root_delta_m: float = 0.85,
    max_joint_spread_m: float = 0.45,
    tri_blend: float = 0.55,
    tri_max_delta_m: float = 0.40,
    bone_len_tol: float = 0.35,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Best-practice hybrid 2D-Triangulation + 3D-Pose-Fusion in Camera 0 space.

    1. Estimates global root shift from 2D ray triangulation (hips 11 & 12 or
       median of torso/limb joints), filtered with EMA + slew-rate clamp so the
       body never jumps frame-to-frame when squatting or under frame skew.
    2. Root-aligns every camera's metric 3D skeleton to that smooth anchor and
       fuses local joint positions with outlier rejection.
    3. Adaptively blends confirmed 2D-triangulated joints weighted by per-joint
       reprojection error (full at <=4 px, fading to 0 at >=20 px).
    4. Enforces anatomical bone-length bounds against Cam 0 so bad rays can
       never stretch or shrink limbs.
    """
    p0 = np.asarray(primary_w3d, dtype=np.float64)
    n_j = len(p0)

    def _valid_pt(pt: np.ndarray) -> bool:
        return bool(np.all(np.isfinite(pt)) and np.linalg.norm(pt) > 1e-4)

    def _hip_center(pts: np.ndarray) -> np.ndarray | None:
        if len(pts) > 12 and _valid_pt(pts[11]) and _valid_pt(pts[12]):
            return 0.5 * (pts[11] + pts[12])
        return None

    # 1. Raw triangulated global anchor shift
    raw_shift: np.ndarray | None = None
    tp_arr: np.ndarray | None = None
    tv_arr: np.ndarray | None = None
    te_arr: np.ndarray | None = None
    hip0_raw = _hip_center(p0)

    if tri_pts is not None and tri_valid is not None:
        tp_arr = np.asarray(tri_pts, dtype=np.float64)
        tv_arr = np.asarray(tri_valid, dtype=bool)
        if tri_reproj_px is not None:
            te_arr = np.asarray(tri_reproj_px, dtype=np.float64)
        n_t = min(n_j, len(tp_arr), len(tv_arr))
        if (
            n_t > 12
            and tv_arr[11]
            and tv_arr[12]
            and _valid_pt(tp_arr[11])
            and _valid_pt(tp_arr[12])
            and hip0_raw is not None
        ):
            e11 = float(te_arr[11]) if (te_arr is not None and len(te_arr) > 11 and np.isfinite(te_arr[11])) else 0.0
            e12 = float(te_arr[12]) if (te_arr is not None and len(te_arr) > 12 and np.isfinite(te_arr[12])) else 0.0
            if max(e11, e12) <= 22.0:
                hip_tri = 0.5 * (tp_arr[11] + tp_arr[12])
                shift = hip_tri - hip0_raw
                if np.all(np.isfinite(shift)) and float(np.linalg.norm(shift)) < 2.5:
                    raw_shift = shift
        if raw_shift is None:
            deltas = []
            for j in range(5, min(17, n_t)):
                if tv_arr[j] and _valid_pt(tp_arr[j]) and _valid_pt(p0[j]):
                    ej = float(te_arr[j]) if (te_arr is not None and len(te_arr) > j and np.isfinite(te_arr[j])) else 0.0
                    if ej <= 22.0:
                        deltas.append(tp_arr[j] - p0[j])
            if len(deltas) >= 4:
                shift = np.median(np.stack(deltas, axis=0), axis=0)
                if np.all(np.isfinite(shift)) and float(np.linalg.norm(shift)) < 2.5:
                    raw_shift = shift

    # Temporal EMA + slew-rate clamp on anchor shift
    tri_anchor_shift: np.ndarray | None = None
    if raw_shift is not None:
        if prev_anchor_shift is not None and np.all(np.isfinite(prev_anchor_shift)):
            prev_s = np.asarray(prev_anchor_shift, dtype=np.float64)
            step = (raw_shift - prev_s) * float(np.clip(anchor_ema, 0.05, 1.0))
            step_n = float(np.linalg.norm(step))
            if step_n > anchor_max_step_m:
                step *= anchor_max_step_m / step_n
            tri_anchor_shift = prev_s + step
        else:
            tri_anchor_shift = raw_shift.copy()
    elif prev_anchor_shift is not None and np.all(np.isfinite(prev_anchor_shift)):
        tri_anchor_shift = np.asarray(prev_anchor_shift, dtype=np.float64) * 0.95

    p0_aligned = p0.copy()
    p0_nz = np.linalg.norm(p0_aligned, axis=1) > 1e-4
    if tri_anchor_shift is not None and p0_nz.any():
        p0_aligned[p0_nz] += tri_anchor_shift

    fused = p0_aligned.copy()
    hip0 = _hip_center(p0_aligned)
    accepted: list[tuple[np.ndarray, float]] = [(p0_aligned, 1.0)]
    root_deltas: list[float] = []
    rejected_views = 0

    for v in extra_views:
        w_i = v.get("w3d")
        if w_i is None:
            continue
        w_arr = np.asarray(w_i, dtype=np.float64)
        if w_arr.shape != p0.shape:
            continue
        R = np.asarray(v["R_to_0"], dtype=np.float64).reshape(3, 3)
        t = np.asarray(v["t_to_0"], dtype=np.float64).reshape(3)
        wt = max(0.05, float(v.get("weight", 1.0)))

        nonzero = np.linalg.norm(w_arr, axis=1) > 1e-4
        w_in_0 = np.zeros_like(w_arr)
        if nonzero.any():
            w_in_0[nonzero] = (w_arr[nonzero] @ R.T) + t

        hip_i = _hip_center(w_in_0)
        if hip0 is not None and hip_i is not None:
            raw_delta = float(np.linalg.norm(hip_i - (hip0_raw if hip0_raw is not None else hip0)))
            if not np.isfinite(raw_delta):
                rejected_views += 1
                continue
            root_deltas.append(raw_delta)
            if tri_anchor_shift is not None or raw_delta > max_root_delta_m:
                w_in_0[nonzero] += (hip0 - hip_i)
                if raw_delta > max_root_delta_m:
                    rejected_views += 1

        accepted.append((w_in_0, wt))

    fused_joints = 0
    rejected_outliers = 0
    tri_blended = 0

    if len(accepted) >= 2:
        for j in range(n_j):
            cands: list[tuple[np.ndarray, float]] = []
            for pts, wt in accepted:
                pt = pts[j]
                if _valid_pt(pt):
                    cands.append((pt, wt))
            if len(cands) < 2:
                continue

            coords = np.stack([c[0] for c in cands], axis=0)
            if len(cands) == 2:
                spread = float(np.linalg.norm(coords[0] - coords[1]))
                if spread > max_joint_spread_m:
                    rejected_outliers += 1
                    continue
                ws = np.array([cands[0][1], cands[1][1]], dtype=np.float64)
                fused[j] = (coords * ws[:, None]).sum(axis=0) / ws.sum()
                fused_joints += 1
            else:
                med = np.median(coords, axis=0)
                dists = np.linalg.norm(coords - med, axis=1)
                keep = dists <= max_joint_spread_m
                if not keep.any():
                    rejected_outliers += 1
                    continue
                rejected_outliers += int((~keep).sum())
                ws = np.array([c[1] for c in cands], dtype=np.float64)[keep]
                fused[j] = (coords[keep] * ws[:, None]).sum(axis=0) / ws.sum()
                fused_joints += 1

    # 3. Adaptive reprojection-weighted blend of 2D-triangulated joints
    pre_tri_fused = fused.copy()
    if tp_arr is not None and tv_arr is not None and tri_blend > 0.0:
        n_t = min(n_j, len(tp_arr), len(tv_arr))
        for j in range(n_t):
            if not tv_arr[j] or not _valid_pt(tp_arr[j]):
                continue
            err_j = float(te_arr[j]) if (te_arr is not None and len(te_arr) > j and np.isfinite(te_arr[j])) else None
            alpha = _reproj_weight(err_j, tri_blend)
            if alpha <= 0.0:
                continue
            if _valid_pt(fused[j]):
                if float(np.linalg.norm(tp_arr[j] - fused[j])) <= tri_max_delta_m:
                    fused[j] = (1.0 - alpha) * fused[j] + alpha * tp_arr[j]
                    tri_blended += 1
            else:
                fused[j] = tp_arr[j]
                tri_blended += 1

    # 4. Anatomical bone-length guard against Cam 0 reference lengths
    bone_clamped = 0
    if bone_len_tol > 0.0 and n_j > 16:
        for a, b in _LIMB_BONES:
            if not (_valid_pt(p0_aligned[a]) and _valid_pt(p0_aligned[b])):
                continue
            if not (_valid_pt(fused[a]) and _valid_pt(fused[b])):
                continue
            ref_len = float(np.linalg.norm(p0_aligned[b] - p0_aligned[a]))
            cur_len = float(np.linalg.norm(fused[b] - fused[a]))
            if ref_len < 0.08:
                continue
            ratio = cur_len / ref_len
            if ratio < (1.0 - bone_len_tol) or ratio > (1.0 + bone_len_tol):
                fused[b] = pre_tri_fused[b]
                bone_clamped += 1

    return fused, {
        "fused_views": len(accepted),
        "rejected_views": rejected_views,
        "fused_joints": fused_joints,
        "rejected_outliers": rejected_outliers,
        "tri_blended": tri_blended,
        "bone_clamped": bone_clamped,
        "tri_anchored": tri_anchor_shift is not None,
        "anchor_shift": tri_anchor_shift,
        "root_delta_m": round(float(np.mean(root_deltas)), 3) if root_deltas else None,
    }
