"""Kinematic solver strategy tests: synthetic standing person — in-plane
accuracy must match keypoint_dz, legs must stay under the body (bone-length
constraint), bend-side hysteresis must hold under a weak prior."""

import numpy as np
import pytest

from mlbodytracking.solve.kinematic import KinematicSolver
from mlbodytracking.solve.contracts import Observation

USER_H = 1.75
CAMERA_H = 1.2
HIP_H = 1.0
FOV = 113.0


def synthetic_standing(hip_depth=2.5, frame_w=1280, frame_h=720,
                       knee_dz=0.0, ankle_dz=0.0):
    """Frontal standing person at hip_depth; NN z hints injectable."""
    fx = (frame_w / 2.0) / np.tan(np.radians(FOV / 2.0))
    pri_leg = 0.485 * USER_H
    torso = 0.288 * USER_H
    hip_w = 0.155 * USER_H
    cx, cy = frame_w / 2, frame_h / 2
    k2 = np.zeros((133, 2))
    k2[11] = (cx - hip_w / 2 * fx / hip_depth, cy)   # L hip
    k2[12] = (cx + hip_w / 2 * fx / hip_depth, cy)   # R hip
    k2[5] = (cx - hip_w / 2 * fx / hip_depth, cy - torso * fx / hip_depth)
    k2[6] = (cx + hip_w / 2 * fx / hip_depth, cy - torso * fx / hip_depth)
    k2[15] = (k2[11][0], cy + pri_leg * fx / hip_depth)
    k2[16] = (k2[12][0], cy + pri_leg * fx / hip_depth)
    k2[13] = ((k2[11][0] + k2[15][0]) / 2, (k2[11][1] + k2[15][1]) / 2)
    k2[14] = ((k2[12][0] + k2[16][0]) / 2, (k2[12][1] + k2[16][1]) / 2)
    k3 = np.zeros((133, 3))
    k3[13][2] = knee_dz
    k3[14][2] = knee_dz
    k3[15][2] = ankle_dz
    k3[16][2] = ankle_dz
    return Observation(keypoints=k3, k2d=k2, scores=np.ones(133),
                       frame_w=frame_w, frame_h=frame_h)


@pytest.fixture
def solver():
    s = KinematicSolver({}, user_height_m=USER_H,
                        fallback_depth_m=2.5, kin_z_prior=0.0)
    # warm the depth vote at the true distance
    for _ in range(40):
        s.solve_obs(synthetic_standing())
    return s


def test_feet_stay_under_hips_with_no_z_prior(solver):
    """The motivating bug: with NN z ignored, legs cannot drift along the
    view ray — ankle distance from hip stays within the leg length."""
    obs = synthetic_standing(knee_dz=0.15, ankle_dz=0.2)  # lying NN hints
    for _ in range(5):
        trs = {t.name: t for t in solver.solve_obs(obs)}
    ankle = trs["r_foot"].position
    # the ankle hangs off the HIP JOINT (metric[12]), not the pelvis center:
    # bone-length constraint must hold exactly, NN z hints may not stretch it
    hip_joint = solver.last_metric[12]
    leg_len = 0.485 * USER_H
    assert abs(np.linalg.norm(ankle - hip_joint) - leg_len) < 0.05


def test_hip_depth_tracks_true_distance(solver):
    obs = synthetic_standing()
    trs = {t.name: t for t in solver.solve_obs(obs)}
    hip = trs["hip"].position
    assert abs(hip[2] - 2.5) < 0.3


def test_bend_hysteresis_holds_with_zero_prior(solver):
    """kin_z_prior=0: the bend side may not flip even if NN z says so."""
    obs_a = synthetic_standing(knee_dz=0.1)
    obs_b = synthetic_standing(knee_dz=-0.1)
    solver.solve_obs(obs_a)
    t1 = {t.name: t for t in solver.solve_obs(obs_a)}
    solver.solve_obs(obs_b)
    t2 = {t.name: t for t in solver.solve_obs(obs_b)}
    # knee y stays close to the straight-leg midpoint (no violent flip)
    assert abs(t1["r_knee"].position[1] - t2["r_knee"].position[1]) < 0.3


def test_metric_skeleton_and_tracker_names(solver):
    obs = synthetic_standing()
    trs = solver.solve_obs(obs)
    names = [t.name for t in trs]
    assert set(names) == {"hip", "chest", "r_foot", "l_foot",
                          "r_ankle", "l_ankle", "r_knee", "l_knee"}
    assert solver.last_metric is not None
    assert solver.last_metric[12] is not None


def test_apply_config_invalidates_depth(solver):
    solver.apply_config(type("C", (), {
        "user_height_m": 1.75, "hip_depth_m": 3.0, "depth_slew_mps": 1.2,
        "kin_z_prior": 0.5, "kin_flip_deg": 30.0, "scale_m": 1.0,
        "yaw_offset_deg": 0.0})())
    assert solver.kin_z_prior == 0.5
    assert solver._dv.fallback_depth_m == 3.0
