"""Anthropometry tests: T-pose measurement round-trip, normalization,
manual override, solver wiring."""

import numpy as np
import pytest

from mlbodytracking.solve.anthro import (
    measure_from_frames, priors, validate_tpose)
from mlbodytracking.solve.skeleton import SkeletonSolver

USER_H = 1.85


def _tpose_skeleton(hip_depth=2.5, user_h=USER_H, arms_down=False):
    """Synthetic T-pose person in world space (camera at 1.2 m, level)."""
    fx = fy = (1280 / 2.0) / np.tan(np.radians(113.0 / 2.0))
    cx, cy = 1280 / 2.0, 720 / 2.0
    leg = 0.48 * user_h
    torso = 0.288 * user_h
    shoulder_w = 0.259 * user_h
    hip_w = 0.155 * user_h
    upper_arm = 0.186 * user_h
    forearm = 0.146 * user_h

    p = {}
    hip_y = 0.530 * user_h
    p[0] = np.array([0.0, hip_y + torso + 0.095 * user_h, hip_depth])  # nose
    p[5], p[6] = np.array([-shoulder_w / 2, hip_y + torso, hip_depth]), \
                 np.array([shoulder_w / 2, hip_y + torso, hip_depth])
    p[11], p[12] = np.array([-hip_w / 2, hip_y, hip_depth]), \
                   np.array([hip_w / 2, hip_y, hip_depth])
    p[13], p[14] = np.array([-hip_w / 2, hip_y - 0.245 * user_h, hip_depth]), \
                   np.array([hip_w / 2, hip_y - 0.245 * user_h, hip_depth])
    p[15], p[16] = np.array([-hip_w / 2, hip_y - 0.491 * user_h, hip_depth]), \
                   np.array([hip_w / 2, hip_y - 0.491 * user_h, hip_depth])
    for sh_i, el_i, wr_i in ((5, 7, 9), (6, 8, 10)):
        sh = p[sh_i]
        sgn = 1.0 if sh[0] >= 0 else -1.0   # arms extend outward from the body
        if arms_down:
            p[el_i] = np.array([sh[0] + sgn * 0.05, sh[1] - upper_arm, sh[2]])
            p[wr_i] = np.array([sh[0] + sgn * 0.08, sh[1] - upper_arm - forearm,
                                sh[2]])
        else:  # horizontal T
            p[el_i] = np.array([sh[0] + sgn * upper_arm, sh[1], sh[2]])
            p[wr_i] = np.array([sh[0] + sgn * (upper_arm + forearm), sh[1],
                                sh[2]])
    # feet (right = -x for front-facing, left = +x)
    p[17], p[18], p[19] = (np.array([-hip_w / 2 - 0.02, hip_y - 0.491 * user_h - 0.03,
                                     hip_depth - 0.09]),
                           np.array([-hip_w / 2 - 0.09, hip_y - 0.491 * user_h - 0.03,
                                     hip_depth - 0.09]),
                           np.array([-hip_w / 2, hip_y - 0.491 * user_h - 0.03,
                                     hip_depth + 0.04]))
    p[20], p[21], p[22] = (np.array([hip_w / 2 + 0.02, hip_y - 0.491 * user_h - 0.03,
                                     hip_depth - 0.09]),
                           np.array([hip_w / 2 + 0.09, hip_y - 0.491 * user_h - 0.03,
                                     hip_depth - 0.09]),
                           np.array([hip_w / 2, hip_y - 0.491 * user_h - 0.03,
                                     hip_depth + 0.04]))

    k2 = np.zeros((133, 2))
    for i in range(23):
        if i in p:
            k2[i] = (cx + p[i][0] / p[i][2] * fx,
                     cy - (p[i][1] - 1.2) / p[i][2] * fy)
    k3 = np.zeros((133, 3))
    for i, q in p.items():
        k3[i] = (288 / 2 + q[0] * 2, 384 / 2 + q[1] * 2, q[2] - hip_depth)

    # world metric skeleton (what solver.last_metric contains): the world
    # points themselves are the ground-truth "measurement"
    truth = np.zeros((133, 3))
    for i, q in p.items():
        truth[i] = q
    return k3, k2, truth


def _norm(v):
    return float(np.linalg.norm(v))


def test_tpose_measure_segments():
    k3, k2, truth = _tpose_skeleton()
    res = measure_from_frames([truth], USER_H)
    assert "error" not in res, res
    seg = res["segments"]
    # raw measured segments match the synthetic truth within 2 cm
    truth = {
        "torso_len": 0.288 * USER_H,
        "shoulder_w": 0.259 * USER_H,
        "hip_w": 0.155 * USER_H,
        "thigh": 0.245 * USER_H,
        "shin": 0.246 * USER_H,
        "upper_arm": 0.186 * USER_H,
        "forearm": 0.146 * USER_H,
    }
    for k, v in truth.items():
        assert abs(seg[k] - v) < 0.02, (k, seg[k], v)
    # normalization: h_implied close to the synthetic implied height
    assert res["scale"] > 0.5 and res["scale"] < 2.0


def test_not_a_tpose_rejected():
    k3, k2, _ = _tpose_skeleton(arms_down=True)
    res = measure_from_frames([k3], USER_H)
    assert "error" in res and "T-pose" in res["error"]


def test_manual_persist(tmp_path, monkeypatch):
    from mlbodytracking.config import AppConfig
    cfg_path = str(tmp_path / "config.json")
    monkeypatch.setattr("mlbodytracking.config.CONFIG_FILE", cfg_path)
    cfg = AppConfig.load(cfg_path)
    cfg.anthro.user_height_m = 1.85
    cfg.anthro.segments_m = {"torso_len": 0.55}
    cfg.anthro.source = {"torso_len": "manual"}
    cfg.save(cfg_path)

    cfg2 = AppConfig.load(cfg_path)
    assert cfg2.anthro.segments_m["torso_len"] == 0.55
    assert cfg2.anthro.source["torso_len"] == "manual"


def test_solver_uses_measured_torso_len():
    """body_size depth prior must come from the measured torso length."""
    solver = SkeletonSolver(user_height_m=USER_H, torso_len_m=0.55)
    assert solver.torso_len_m == 0.55


def test_foot_len_without_small_toe_slots_and_clamped():
    """Mesh models (e.g. InstantHMR) leave slots 18/21 at (0,0,0); foot_len must
    use heel->big_toe without averaging with origin, and clamp extreme outliers."""
    _, _, truth = _tpose_skeleton()
    truth[18] = np.zeros(3)
    truth[21] = np.zeros(3)
    res = measure_from_frames([truth], USER_H)
    assert "error" not in res
    foot_len = res["segments"]["foot_len"]
    assert round(0.10 * USER_H, 4) <= foot_len <= round(0.22 * USER_H, 4)

    # Extreme outlier toe must be clamped to max_foot (0.22 * USER_H)
    truth[17] = truth[19] + np.array([0.0, 0.0, -2.0])
    truth[20] = truth[22] + np.array([0.0, 0.0, -2.0])
    res_outlier = measure_from_frames([truth], USER_H)
    assert res_outlier["segments"]["foot_len"] == pytest.approx(round(0.22 * USER_H, 4))
