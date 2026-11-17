"""Round-trip test for SkeletonSolver with a floor-anchored camera.

Synthetic standing person in a room: camera at 1.2 m height, level; person
hip at 1.0 m, facing the camera at two different distances. Verify that
(a) the hip tracker lands at the true world position, (b) approaching the
camera slides the skeleton along Z (ground anchoring works), (c) metric leg
spacing stays constant, (d) feet are below hips, sides not mirrored.
"""

import numpy as np
import pytest

from mlbodytracking.solve.skeleton import SkeletonSolver

CAMERA_H = 1.2
HIP_H = 1.0
USER_H = 1.75


def synthetic_standing_person(hip_depth=2.5, fov_deg=113.0, frame_w=1280,
                              frame_h=720):
    """Metric standing person facing the camera; returns (k3, k2, truth)."""
    fx = fy = (frame_w / 2.0) / np.tan(np.radians(fov_deg / 2.0))
    cx, cy = frame_w / 2.0, frame_h / 2.0

    leg = 0.48 * USER_H
    torso = 0.28 * USER_H
    shoulder_w = 0.20 * USER_H
    hip_w = 0.15 * USER_H
    foot = 0.15 * USER_HEIGHT_CORRECTION

    def mirror(dx, dy, dz):
        # person FACES the camera: anatomical right at -x
        return np.array([dx, dy, dz]), np.array([-dx, dy, dz])

    pts = {}
    pts[5], pts[6] = mirror(shoulder_w / 2, HIP_H + torso, hip_depth)
    pts[11], pts[12] = mirror(hip_w / 2, HIP_H, hip_depth)
    pts[13], pts[14] = mirror(hip_w / 2, HIP_H - leg / 2, hip_depth)
    pts[15], pts[16] = mirror(hip_w / 2, HIP_H - leg, hip_depth)
    pts[17], pts[18] = mirror(hip_w / 2 - 0.02, HIP_H - leg - 0.03,
                              hip_depth - foot * 0.6)   # right toes closer
    pts[20], pts[21] = mirror(hip_w / 2 + 0.02, HIP_H - leg - 0.03,
                              hip_depth - foot * 0.6)
    pts[19], pts[22] = mirror(hip_w / 2, HIP_H - leg - 0.03, hip_depth + foot * 0.3)

    truth = np.zeros((133, 3))
    for i, p in pts.items():
        truth[i] = p

    # project into image pixels (level camera at CAMERA_H)
    k2 = np.zeros((133, 2))
    for i, p in pts.items():
        k2[i] = (frame_w / 2 + p[0] / p[2] * fx,
                 frame_h / 2 - (p[1] - CAMERA_H) / p[2] * fy)

    # RTMW3D mixed units: crop-px xy (values irrelevant to solver) + z rel hip
    k3 = np.zeros((133, 3))
    for i, p in pts.items():
        k3[i] = (288 / 2 + p[0] * 2, 384 / 2 + p[1] * 2, p[2] - hip_depth)

    return k3, k2, frame_w, frame_h, {"leg_m": leg, "hip_depth": hip_depth}


USER_HEIGHT_CORRECTION = 1.0


@pytest.mark.parametrize("hip_depth", [2.5, 1.5])
def test_hip_lands_at_true_world_position(hip_depth):
    k3, k2, w, h, _ = synthetic_standing_person(hip_depth=hip_depth)
    solver = SkeletonSolver(camera_height_m=CAMERA_H, hip_height_m=HIP_H,
                            user_height_m=USER_H)
    trackers = {t.name: t for t in solver.solve(k3, k2, w, h)}
    hip = trackers["hip"].position
    assert abs(hip[0]) < 0.05
    assert abs(hip[1] - HIP_H) < 0.08
    assert abs(hip[2] - hip_depth) < 0.35, (hip, hip_depth)


def test_approach_moves_skeleton_along_z():
    zs = []
    for hip_depth in (2.5, 1.5):
        k3, k2, w, h, _ = synthetic_standing_person(hip_depth=hip_depth)
        solver = SkeletonSolver(camera_height_m=CAMERA_H, hip_height_m=HIP_H,
                                user_height_m=USER_H)
        trackers = {t.name: t for t in solver.solve(k3, k2, w, h)}
        zs.append(trackers["hip"].position[2])
    assert zs[0] > zs[1]                      # closer -> smaller Z
    assert (zs[0] - zs[1]) > 0.5              # ~1 m of approach detected


def test_flip_x_mirrors_left_right():
    """flip_x = mirror view: anatomical left lands on canvas left, rotations
    stay proper (the classic bug is a naive quaternion negation)."""
    k3, k2, w, h, _ = synthetic_standing_person(hip_depth=2.5)
    plain = {t.name: t for t in SkeletonSolver(
        camera_height_m=1.2, hip_height_m=1.0, user_height_m=1.75
    ).solve(k3, k2, w, h)}
    flipped = {t.name: t for t in SkeletonSolver(
        camera_height_m=1.2, hip_height_m=1.0, user_height_m=1.75,
        flip_x=True
    ).solve(k3, k2, w, h)}

    for name in plain:
        assert abs(flipped[name].position[0] + plain[name].position[0]) < 1e-9
        assert np.allclose(flipped[name].position[1:], plain[name].position[1:], atol=1e-9)
        q = flipped[name].quat_xyzw
        assert abs(np.linalg.norm(q) - 1.0) < 1e-6          # still proper
    # mirrored: anatomical left now on canvas left
    assert flipped["l_foot"].position[0] < flipped["r_foot"].position[0]


def test_metric_spacing_preserved():
    k3, k2, w, h, truth = synthetic_standing_person(hip_depth=2.5)
    solver = SkeletonSolver(camera_height_m=CAMERA_H, hip_height_m=HIP_H,
                            user_height_m=USER_H)
    t = {x.name: x for x in solver.solve(k3, k2, w, h)}
    hip_to_knee = np.linalg.norm(t["r_knee"].position - t["hip"].position)
    knee_to_ankle = np.linalg.norm(t["r_foot"].position - t["r_knee"].position)
    assert abs(hip_to_knee - truth["leg_m"] / 2) < 0.06, hip_to_knee
    assert abs(knee_to_ankle - truth["leg_m"] / 2) < 0.06, knee_to_ankle
    assert t["r_foot"].position[1] < t["hip"].position[1]
    assert t["r_foot"].position[0] < t["l_foot"].position[0] - 0.05


# -- lower-body dz damping ---------------------------------------------------


def test_leg_dz_gain_damps_ankle_offset():
    """RTMW3D measures ankles 13-20 cm off the hip plane standing still
    (diagnose_leg_z.py); leg_dz_gain < 1 must shrink the foot displacement
    while hips stay exact."""
    k3, k2, w, h, _ = synthetic_standing_person(hip_depth=2.5)
    # simulate the bias: ankles/heels read 0.2 m closer to the camera
    for i in (15, 16, 17, 18, 19, 20, 21, 22):
        k3[i][2] += 0.2
    base = SkeletonSolver(camera_height_m=CAMERA_H, hip_height_m=HIP_H,
                          user_height_m=USER_H)
    damped = SkeletonSolver(camera_height_m=CAMERA_H, hip_height_m=HIP_H,
                            user_height_m=USER_H,
                            leg_dz_gain=0.0, leg_dz_max_m=0.4)
    tb = {t.name: t for t in base.solve(k3, k2, w, h)}
    td = {t.name: t for t in damped.solve(k3, k2, w, h)}
    # ankle z offset vs hip with the bias, full gain vs damped
    off_base = abs(tb["r_foot"].position[2] - tb["hip"].position[2])
    off_damped = abs(td["r_foot"].position[2] - td["hip"].position[2])
    assert off_damped < off_base * 0.5


def test_leg_dz_cap_bounds_extreme_bias():
    k3, k2, w, h, _ = synthetic_standing_person(hip_depth=2.5)
    for i in (13, 14, 15, 16, 17, 18, 19, 20, 21, 22):
        k3[i][2] += 0.9  # wild outlier far beyond the cap
    solver = SkeletonSolver(camera_height_m=CAMERA_H, hip_height_m=HIP_H,
                            user_height_m=USER_H,
                            leg_dz_gain=1.0, leg_dz_max_m=0.3)
    tr = {t.name: t for t in solver.solve(k3, k2, w, h)}
    # knee depth offset from hip must stay bounded (~cap, projected)
    assert abs(tr["r_knee"].position[2] - tr["hip"].position[2]) < 0.6


def test_leg_dz_disabled_by_default():
    k3, k2, w, h, _ = synthetic_standing_person(hip_depth=2.5)
    for i in (15, 16):
        k3[i][2] += 0.2
    a = SkeletonSolver(camera_height_m=CAMERA_H, hip_height_m=HIP_H,
                       user_height_m=USER_H)
    b = SkeletonSolver(camera_height_m=CAMERA_H, hip_height_m=HIP_H,
                       user_height_m=USER_H,
                       leg_dz_gain=1.0, leg_dz_max_m=0.4)
    ta = {t.name: t for t in a.solve(k3, k2, w, h)}
    tb = {t.name: t for t in b.solve(k3, k2, w, h)}
    # gain 1.0 + cap 0.4 == legacy behavior: identical feet
    assert np.allclose(ta["r_foot"].position, tb["r_foot"].position, atol=1e-9)
