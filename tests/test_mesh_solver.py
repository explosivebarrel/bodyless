"""MeshSolver on the world_pts slot contract (no GPU, no detector).

world_pts is a (133, 3) metric camera-space array in COCO-WholeBody slots
(5/6 shoulders, 11/12 hips, 13/14 knees, 15/16 ankles), OpenCV Y-down —
both mesh detectors (Multi-HMR SMPL-X, InstantHMR MHR) emit this layout,
so one synthetic fixture covers both integrations.
"""

import numpy as np

from mlbodytracking.solve.contracts import Observation
from mlbodytracking.solve.mesh_solver import MeshSolver
from mlbodytracking.solve.skeleton import (
    L_ANKLE, L_HIP, L_KNEE, L_SHOULDER, R_ANKLE, R_HIP, R_KNEE, R_SHOULDER)


def _standing_obs() -> Observation:
    """Person facing the camera (+z), 2.5 m away, OpenCV Y-down."""
    z = 2.5
    down = 1.2  # camera height above the joints, metres (Y-down positive)
    def pt(x, h):
        return np.array([x, down - h, z])
    wp = np.zeros((133, 3))
    wp[L_SHOULDER] = pt(-0.18, 1.45)
    wp[R_SHOULDER] = pt(0.18, 1.45)
    wp[L_HIP] = pt(-0.10, 0.95)
    wp[R_HIP] = pt(0.10, 0.95)
    wp[L_KNEE] = pt(-0.11, 0.50)
    wp[R_KNEE] = pt(0.11, 0.50)
    wp[L_ANKLE] = pt(-0.11, 0.07)
    wp[R_ANKLE] = pt(0.11, 0.07)
    return Observation(world_pts=wp, frame_w=1280, frame_h=720)


def test_mesh_slots_to_trackers():
    s = MeshSolver()
    out = s.solve_obs(_standing_obs())
    names = [t.name for t in out]
    assert names == ["hip", "chest", "r_foot", "r_ankle", "r_knee",
                     "l_foot", "l_ankle", "l_knee"]
    hip = out[0].position
    # absolute placement: hip is a real world point, not (0,0,0)
    assert abs(hip[2] - 2.5) < 0.1
    # Y flipped to Unity-LH (up positive)
    foot = next(t for t in out if t.name == "r_foot").position
    assert foot[1] > hip[1] - 1.0  # foot below hip in Unity coords
    assert (foot[1] - hip[1]) < 0.0  # strictly below
    # feet stay under the body axis (the historical leg-drift failure)
    assert abs(foot[0] - hip[0]) < 0.15


def test_mesh_empty_and_none():
    s = MeshSolver()
    assert s.solve_obs(Observation()) == []
    assert s.solve_obs(Observation(world_pts=np.zeros((0, 3)))) == []


def test_mesh_last_metric_slots():
    s = MeshSolver()
    s.solve_obs(_standing_obs())
    m = s.last_metric
    assert m is not None and m.shape == (133, 3)
    # last_metric keeps the RAW OpenCV Y-down coordinates (the flip happens
    # inside the solver only)
    assert np.allclose(m[L_HIP], [-0.10, 1.2 - 0.95, 2.5], atol=1e-6)


def test_mesh_calibrate_fov_recovers_true_focal():
    """The regressor's pelvis depth scales with the focal it was given:
    at a known distance the depth error pins the true focal. With the
    depth matching the distance the fov must stay as-is; a model built
    with a focal 20% too large (overestimating depth) must be pulled
    down by the same factor."""
    import math
    s = MeshSolver(fov_deg=90.0)
    for _ in range(12):  # fill the z history past the spread threshold
        s.solve_obs(_standing_obs())          # pelvis z = 2.5
    res = s.calibrate_fov(2.5)
    assert "error" not in res
    assert res["fov_deg"] == 90.0             # consistent: nothing to fix
    assert res["depth_m"] == 2.5
    assert res["samples"] == 12

    # simulate a wrong focal: model reports depth 3.0 for a person at 2.5
    s2 = MeshSolver(fov_deg=90.0)
    for _ in range(12):
        s2.solve_obs(_standing_obs())
    s2._z_hist.clear()
    s2._z_hist.extend([3.0] * 12)
    res2 = s2.calibrate_fov(2.5)
    assert "error" not in res2
    # f_true = f_assumed * D / Z -> fov widens by the same ratio
    w, f = 1280, 640.0                        # f_assumed at fov 90 = 640
    f_true = f * 2.5 / 3.0
    expect = 2 * math.degrees(math.atan((w / 2) / f_true))
    assert abs(res2["fov_deg"] - expect) < 0.1


def test_mesh_calibrate_fov_without_person():
    s = MeshSolver()
    res = s.calibrate_fov(2.5)
    assert "error" in res


def test_floor_overlay_projection():
    """draw_floor_geometry: with a level camera the anchor floor point must
    project BELOW the image center (v > cy), the dashed line must be drawn,
    and a missing camera setup must leave the frame untouched."""
    import cv2
    import numpy as np
    from mlbodytracking.main import draw_floor_geometry

    class FakeSolver:
        camera_height_m = 1.2
        hip_depth_m = 2.5
        camera_pitch_deg = 0.0
        fov_deg = 100.0

    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    out = draw_floor_geometry(img, FakeSolver())
    # 1280x100deg -> fx ~534; anchor v = 360 + 534*1.2/2.5 ~ 616: on-frame
    col = out[:, 638:643, :].reshape(-1, 3)
    assert (col > 0).any()          # something was drawn (dashes/circle)
    # drawing is in place; the anchor mark must be orange (BGR)
    b, g, r = out[:, :, 0], out[:, :, 1], out[:, :, 2]
    orange = (r > 200) & (g > 100) & (g < 220) & (b < 80)
    assert orange.any()
    ys = np.where(orange.any(axis=1))[0]
    assert (ys > 360).all()         # strictly below the horizon line

    class NoGeom:
        camera_height_m = None
        hip_depth_m = None
        camera_pitch_deg = None
        fov_deg = 100.0

    img2 = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert draw_floor_geometry(img2, NoGeom()) is img2
    assert not (img2 > 0).any()     # nothing drawn without geometry
