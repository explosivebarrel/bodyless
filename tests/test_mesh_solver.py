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
    """last_metric is floor-anchored Unity-LH (Y up) like SkeletonSolver's:
    the camera-centric mesh frame is lifted by camera_height_m so hip/ankle
    heights read above the floor (calib/anthro/SteamVR expect that)."""
    s = MeshSolver()
    s.camera_height_m = 0.8
    s.solve_obs(_standing_obs())
    m = s.last_metric
    assert m is not None and m.shape == (133, 3)
    # hip is 0.25 below the camera -> 0.55 above the configured floor
    assert np.allclose(m[L_HIP], [-0.10, 0.55, 2.5], atol=1e-6)


def test_mesh_calibrations_work():
    """The snapshot calibrations (calib.py) were SkeletonSolver-only:
    MeshSolver lacked hip_y_offset/hip_height_eff -> 500s on reset/scale/
    yaw. The full flow must run: scale aligns the standing hip to the
    anthropometric height, yaw zeroes the shoulder axis, reset wipes all."""
    from mlbodytracking.solve.calib import (calibrate_scale, calibrate_yaw,
                                            reset_calibration)
    s = MeshSolver(user_height_m=1.75)
    s.camera_height_m = 0.8               # data hip height: 0.8 - 0.25 = 0.55
    s.solve_obs(_standing_obs())
    res = calibrate_scale(s)
    assert "error" not in res
    assert res["hip_y_offset"] > 0.0      # 0.55 -> expected ~0.917: shifted up
    s.solve_obs(_standing_obs())          # next frame carries the offset
    assert abs(s.last_metric[L_HIP][1] - 0.917) < 0.02
    assert "error" not in calibrate_yaw(s)
    reset_calibration(s)
    assert s.scale_m == 1.0 and s.yaw_offset_deg == 0.0
    assert s.hip_y_offset == 0.0


def test_mesh_calibrate_scale_rejects_bad_leg():
    from mlbodytracking.solve.calib import calibrate_scale
    s = MeshSolver(user_height_m=1.75)
    obs = _standing_obs()
    obs.world_pts = np.zeros((133, 3))    # legs collapsed: leg < 0.15
    obs.world_pts[L_HIP] = (0, 0, 2.5)
    obs.world_pts[R_HIP] = (0, 0, 2.5)
    s.solve_obs(obs)
    assert "error" in calibrate_scale(s)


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


def test_multihmr_slot_layout_arms_and_toes():
    """to_slot_layout must fill the arm/toe slots the anthropometry T-pose
    measure reads (elbows 7/8, wrists 9/10, big toes 17/20) — with the
    8-slot mapping they were zeros and forearm/upper_arm measured 0/2.33."""
    from mlbodytracking.pose.multihmr import to_slot_layout, SMPLX_JOINTS
    j127 = np.zeros((127, 3))
    j127[18] = (0.1, 0.2, 2.5)   # SMPL-X l_elbow
    j127[21] = (0.3, 0.4, 2.4)   # SMPL-X r_wrist
    j127[11] = (0.5, 0.6, 2.3)   # SMPL-X r_foot (toe)
    m = to_slot_layout(j127)
    assert np.allclose(m[7], [0.1, 0.2, 2.5])    # slot 7 = l_elbow
    assert np.allclose(m[10], [0.3, 0.4, 2.4])   # slot 10 = r_wrist
    assert np.allclose(m[17], [0.5, 0.6, 2.3])   # slot 17 = r_bigtoe


def test_anthro_tpose_zero_slots_fall_back_to_priors():
    """A mesh skeleton with zero arm/toe slots must not poison the profile:
    upper_arm/forearm/foot_len fall back to priors (the 2.33 m upper arm
    bug was shoulder->origin distance through a zero elbow slot)."""
    from mlbodytracking.solve.anthro import measure_from_tpose
    wp = np.zeros((133, 3))
    # standing T-pose from the body slots only (arms/toes unmapped = 0)
    z = 2.5
    def pt(x, h):
        return np.array([x, 1.2 - h, z])
    wp[5] = pt(-0.25, 1.45); wp[6] = pt(0.25, 1.45)
    wp[11] = pt(-0.10, 0.95); wp[12] = pt(0.10, 0.95)
    wp[13] = pt(-0.11, 0.50); wp[14] = pt(0.11, 0.50)
    wp[15] = pt(-0.11, 0.07); wp[16] = pt(0.11, 0.07)
    res = measure_from_tpose(wp, user_height_m=1.80)
    assert "error" not in res
    seg = res["segments"]
    # prior fallbacks ride the same uniform body scale as measured segments
    scale = res["scale"]
    assert seg["forearm"] == round(round(0.146 * 1.80, 4) * scale, 4)
    assert seg["foot_len"] == round(round(0.152 * 1.80, 4) * scale, 4)
    assert seg["upper_arm"] == round(round(0.186 * 1.80, 4) * scale, 4)
    assert 0.3 < seg["torso_len"] < 0.7


def test_yaw_offset_rotates_quats_in_degrees():
    """Regression: R.from_euler('y', yaw_offset_deg) must use degrees=True, not radians."""
    from scipy.spatial.transform import Rotation as R
    from mlbodytracking.solve.contracts import Observation
    from mlbodytracking.solve.mesh_solver import MeshSolver
    from mlbodytracking.solve.pipeline import undo_yaw

    wp = np.zeros((133, 3), dtype=float)
    wp[5] = [0.2, -0.4, 2.5]; wp[6] = [-0.2, -0.4, 2.5]
    wp[11] = [0.1, 0.1, 2.5]; wp[12] = [-0.1, 0.1, 2.5]
    wp[13] = [0.1, 0.5, 2.5]; wp[14] = [-0.1, 0.5, 2.5]
    wp[15] = [0.1, 0.9, 2.5]; wp[16] = [-0.1, 0.9, 2.5]
    obs = Observation(world_pts=wp, frame_w=1280, frame_h=720)

    s0 = MeshSolver(yaw_offset_deg=0.0, ground_constraint=False)
    s45 = MeshSolver(yaw_offset_deg=45.0, ground_constraint=False)
    t0 = {t.name: t for t in s0.solve_obs(obs)}
    t45 = {t.name: t for t in s45.solve_obs(obs)}

    rel = R.from_quat(t45["hip"].quat_xyzw) * R.from_quat(t0["hip"].quat_xyzw).inv()
    ang_deg = float(np.degrees(np.linalg.norm(rel.as_rotvec())))
    assert abs(ang_deg - 45.0) < 1e-3, ang_deg

    # undo_yaw must invert the 45 deg rotation back to t0
    restored = {t.name: t for t in undo_yaw(list(t45.values()), 45.0, True, True)}
    diff = R.from_quat(restored["hip"].quat_xyzw) * R.from_quat(t0["hip"].quat_xyzw).inv()
    assert np.linalg.norm(diff.as_rotvec()) < 1e-5


def test_mesh_solver_clamps_bone_stretch_and_limb_teleport():
    from mlbodytracking.solve.contracts import Observation
    from mlbodytracking.solve.mesh_solver import MeshSolver

    wp = np.zeros((133, 3), dtype=float)
    wp[5] = [0.2, -0.4, 2.5]; wp[6] = [-0.2, -0.4, 2.5]
    wp[11] = [0.1, 0.1, 2.5]; wp[12] = [-0.1, 0.1, 2.5]
    wp[13] = [0.1, 0.52, 2.5]; wp[14] = [-0.1, 0.52, 2.5]
    wp[15] = [0.1, 0.94, 2.5]; wp[16] = [-0.1, 0.94, 2.5]

    solver = MeshSolver(user_height_m=1.75, ground_constraint=False)
    solver.solve_obs(Observation(world_pts=wp.copy(), frame_w=1280, frame_h=720))

    # Next frame: occlude right knee/ankle -> 1.5 m stretch + teleport
    wp2 = wp.copy()
    wp2[14] = [-0.1, 1.80, 3.8]
    wp2[16] = [-0.1, 2.30, 3.8]
    solver.solve_obs(Observation(world_pts=wp2, frame_w=1280, frame_h=720))

    thigh_len = float(np.linalg.norm(solver.last_metric[14] - solver.last_metric[12]))
    # Nominal thigh = 0.245 * 1.75 = 0.429m; clamped <= 1.45x (~0.622m) and step <= 0.28m
    assert thigh_len <= 0.65, thigh_len
    assert float(np.linalg.norm(solver.last_metric[14] - wp[14] * np.array([1, -1, 1]))) < 0.35
