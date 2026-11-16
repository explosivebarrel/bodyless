"""Round-trip test for SkeletonSolver: synthetic standing person.

Build a metric standing person facing the camera, project it into RTMW3D's
mixed units (crop-pixel xy + root-relative meters z), run the solver, and
check the trackers reproduce the known geometry.
"""

import numpy as np
import pytest

from mlbodytracking.solve.skeleton import SkeletonSolver

# keypoint indices (same constants as the solver)
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16
R_BIGTOE, R_SMALLTOE, R_HEEL = 17, 18, 19
L_BIGTOE, L_SMALLTOE, L_HEEL = 20, 21, 22


def synthetic_standing_person(hip_depth=2.5, fov_deg=113.0, frame_w=1280,
                              frame_h=720, user_height=1.75):
    """Metric standing person facing the camera; returns (k3, k2, truth)."""
    fx = (frame_w / 2.0) / np.tan(np.radians(fov_deg / 2.0))
    cx, cy = frame_w / 2.0, frame_h / 2.0

    # metric layout (camera space: x right, y up, z away), hip-rooted
    leg = 0.48 * user_height           # hip height above floor ≈ 0.48 * h
    torso = 0.28 * user_height
    shoulder_w = 0.20 * user_height
    hip_w = 0.15 * user_height
    foot = 0.15 * user_height

    hip = np.array([0.0, hip_depth * 0, 0.0])  # relative (root at origin)
    pts = {}

    def mirror(dx, dy, dz):
        # person FACES the camera: their anatomical right is at -x
        # (right = up × forward = (0,1,0)×(0,0,-1) = (-1,0,0))
        return np.array([dx, dy, dz]), np.array([-dx, dy, dz])

    pts[L_SHOULDER], pts[R_SHOULDER] = mirror(shoulder_w / 2, torso, 0)
    pts[L_HIP], pts[R_HIP] = mirror(hip_w / 2, 0, 0)
    pts[L_KNEE], pts[R_KNEE] = mirror(hip_w / 2, -leg / 2, 0)
    pts[L_ANKLE], pts[R_ANKLE] = mirror(hip_w / 2, -leg, 0)
    # feet: toe forward (toward camera = -z), heel back, slightly below ankle
    pts[L_BIGTOE], pts[R_BIGTOE] = mirror(hip_w / 2, -leg - 0.03, -foot * 0.6)
    pts[L_SMALLTOE], pts[R_SMALLTOE] = mirror(hip_w / 2 - 0.05, -leg - 0.03,
                                              -foot * 0.6)
    pts[L_HEEL], pts[R_HEEL] = mirror(hip_w / 2, -leg - 0.03, foot * 0.3)

    truth = np.zeros((133, 3))
    for i, p in pts.items():
        truth[i] = p

    # project metric -> image pixels, then split into RTMW3D mixed units
    depth = truth[:, 2] + hip_depth
    u = cx + truth[:, 0] / depth * fx
    v = cy - truth[:, 1] / depth * fx
    k2 = np.stack([u, v], axis=1)
    k3 = np.zeros((133, 3))
    k3[:, 0] = truth[:, 0] / depth * fx + 288 / 2  # arbitrary crop-space x
    k3[:, 1] = truth[:, 1] / depth * fx + 384 / 2
    k3[:, 2] = truth[:, 2]  # z relative to root, meters

    return k3, k2, frame_w, frame_h, {"leg_m": leg, "hip_depth": hip_depth}


def test_skeleton_round_trip():
    k3, k2, w, h, truth = synthetic_standing_person()
    solver = SkeletonSolver(fov_deg=113.0, hip_depth_m=truth["hip_depth"],
                            hip_height_m=1.0, yaw_offset_deg=0.0)
    trackers = {t.name: t for t in solver.solve(k3, k2, w, h)}

    assert set(trackers) == {"hip", "chest", "r_foot", "l_foot", "r_knee",
                             "l_knee"}
    for t in trackers.values():
        assert np.isfinite(t.position).all()
        q = t.quat_xyzw
        assert np.isfinite(q).all()
        assert abs(np.linalg.norm(q) - 1.0) < 1e-6

    # feet must be below the hips in world Y (standing person)
    assert trackers["r_foot"].position[1] < trackers["hip"].position[1]
    assert trackers["l_foot"].position[1] < trackers["hip"].position[1]
    # knees between hips and feet
    assert (trackers["r_knee"].position[1] < trackers["hip"].position[1])
    assert (trackers["r_knee"].position[1] > trackers["r_foot"].position[1])

    # metric plausibility: hip->knee ≈ half a leg, knee->ankle ≈ half a leg
    hip_to_knee = np.linalg.norm(trackers["r_knee"].position
                                 - trackers["hip"].position)
    knee_to_ankle = np.linalg.norm(trackers["r_foot"].position
                                   - trackers["r_knee"].position)
    assert abs(hip_to_knee - truth["leg_m"] / 2) < 0.05, hip_to_knee
    assert abs(knee_to_ankle - truth["leg_m"] / 2) < 0.05, knee_to_ankle

    # left/right separation: feet at ±hip_w/2 horizontally
    assert trackers["r_foot"].position[0] < trackers["l_foot"].position[0] - 0.05
