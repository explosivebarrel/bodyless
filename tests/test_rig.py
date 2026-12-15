"""Tests for Biomechanical Rig, Cylindrical Tracker Mounting, and Geometric FOV Calibration."""

import numpy as np
import pytest

from mlbodytracking.config import AppConfig
from mlbodytracking.solve.calib import calibrate_fov_geom
from mlbodytracking.solve.contracts import Observation
from mlbodytracking.solve.mesh_solver import MeshSolver
from mlbodytracking.solve.rig import (
    Bone, MountSlot, RigConfig, Skeleton3D, TrackerMounter, build_skeleton_from_world)
from mlbodytracking.solve.skeleton import (
    L_ANKLE, L_HIP, L_KNEE, L_SHOULDER, R_ANKLE, R_HIP, R_KNEE, R_SHOULDER,
    TrackerPose)


def test_bone_orthonormal_basis():
    start = np.array([0.0, 0.0, 0.0])
    end = np.array([0.0, 1.0, 0.0])
    fwd = np.array([0.0, 0.0, 1.0])
    bone = Bone.from_endpoints("test_bone", start, end, preferred_forward=fwd)

    assert abs(bone.length - 1.0) < 1e-6
    # Y is longitudinal axis
    assert np.allclose(bone.axis_y, [0.0, 1.0, 0.0])
    # Z is anterior (forward)
    assert np.allclose(bone.axis_z, [0.0, 0.0, 1.0])
    # X is lateral (right)
    assert np.allclose(bone.axis_x, [1.0, 0.0, 0.0])
    # Basis vectors must be orthogonal
    assert abs(bone.axis_x @ bone.axis_y) < 1e-6
    assert abs(bone.axis_y @ bone.axis_z) < 1e-6
    assert abs(bone.axis_x @ bone.axis_z) < 1e-6


def test_mount_slot_cylindrical_coordinates():
    bone = Bone.from_endpoints("thigh",
                               start=np.array([0.0, 1.0, 0.0]),
                               end=np.array([0.0, 0.5, 0.0]),
                               preferred_forward=np.array([0.0, 0.0, 1.0]),
                               lateral_hint=np.array([1.0, 0.0, 0.0]))

    # Midpoint, 5cm front (azimuth 0)
    slot_front = MountSlot(bone="thigh", t=0.5, radius_cm=5.0, azimuth_deg=0.0)
    pos_f, quat_f = slot_front.compute_pose(bone)
    # y at midpoint: 1.0 + 0.5*(0.5 - 1.0) = 0.75
    # z pushed forward by 0.05m
    assert np.allclose(pos_f, [0.0, 0.75, 0.05], atol=1e-4)

    # Midpoint, 5cm lateral right (azimuth 90)
    slot_right = MountSlot(bone="thigh", t=0.5, radius_cm=5.0, azimuth_deg=90.0)
    pos_r, quat_r = slot_right.compute_pose(bone)
    assert np.allclose(pos_r, [0.05, 0.75, 0.0], atol=1e-4)


def test_rig_presets():
    cfg = RigConfig.default()
    assert cfg.preset == "vrchat"
    assert "chest" in cfg.slots
    assert "hip" in cfg.slots
    assert "r_foot" in cfg.slots
    # In VRChat preset, chest is at ~42% of spine (sternum / lower ribcage)
    assert cfg.slots["chest"].t == pytest.approx(0.42)

    cfg.apply_preset("slimevr")
    assert cfg.preset == "slimevr"
    assert cfg.slots["chest"].t == pytest.approx(0.50)

    cfg.apply_preset("joints")
    assert cfg.preset == "joints"
    assert cfg.slots["chest"].t == pytest.approx(0.65)
    assert cfg.slots["hip"].radius_cm == pytest.approx(0.0)


def test_build_skeleton_and_mount():
    world = np.zeros((133, 3))
    world[5] = [-0.2, 1.4, 2.5]   # l_shoulder
    world[6] = [0.2, 1.4, 2.5]    # r_shoulder
    world[11] = [-0.1, 0.9, 2.5]  # l_hip
    world[12] = [0.1, 0.9, 2.5]   # r_hip
    world[13] = [-0.1, 0.5, 2.5]  # l_knee
    world[14] = [0.1, 0.5, 2.5]   # r_knee
    world[15] = [-0.1, 0.08, 2.5] # l_ankle
    world[16] = [0.1, 0.08, 2.5]  # r_ankle

    skel = build_skeleton_from_world(world)
    assert "spine" in skel.bones
    assert "r_thigh" in skel.bones
    assert "l_thigh" in skel.bones
    assert "r_shin" in skel.bones
    assert "l_shin" in skel.bones
    assert "r_foot" in skel.bones
    assert "l_foot" in skel.bones

    cfg = RigConfig.default()
    trackers = TrackerMounter.mount(skel, cfg)
    names = [t.name for t in trackers]
    assert names == ["hip", "chest", "r_foot", "r_ankle", "r_knee",
                     "l_foot", "l_ankle", "l_knee"]
    # All tracker positions should be finite and close to 2.5m depth
    for t in trackers:
        assert np.isfinite(t.position).all()
        assert abs(t.position[2] - 2.5) < 0.25


def test_geometric_fov_calibration_exact():
    """Verify closed-form pinhole geometric FOV calibration."""
    w, h = 1280, 720
    user_h = 1.75
    cam_h = 1.2
    pitch = 0.0
    dist = 2.35
    true_fov = 85.0

    fx = (w / 2.0) / np.tan(np.radians(true_fov / 2.0))
    fy = fx
    cy = h / 2.0

    # Theoretical pixel rows for shoulders and ankles
    y_sh = 0.80 * user_h   # 1.40 m -> relative to cam 1.2: +0.20 m -> yc = -0.20
    y_ank = 0.04 * user_h  # 0.07 m -> relative to cam 1.2: -1.13 m -> yc = +1.13
    v_sh = cy + fy * (-0.20 / dist)
    v_ank = cy + fy * (1.13 / dist)

    k2d = np.zeros((133, 2))
    k2d[5] = (600, v_sh)
    k2d[6] = (680, v_sh)
    k2d[15] = (620, v_ank)
    k2d[16] = (660, v_ank)
    # Hips midpoint
    y_hip = 0.52 * user_h
    v_hip = cy + fy * (-(y_hip - cam_h) / dist)
    k2d[11] = (620, v_hip)
    k2d[12] = (660, v_hip)

    res = calibrate_fov_geom(k2d, w, h, anchor_dist_m=dist, user_height_m=user_h,
                             cam_height_m=cam_h, cam_pitch_deg=pitch)
    assert "error" not in res
    assert abs(res["fov_deg"] - true_fov) < 0.2
    assert res["method"] == "geometric"

    # Multi-click stability: repeat 5 times, result MUST NOT change
    for _ in range(5):
        r = calibrate_fov_geom(k2d, w, h, anchor_dist_m=dist, user_height_m=user_h,
                               cam_height_m=cam_h, cam_pitch_deg=pitch)
        assert abs(r["fov_deg"] - true_fov) < 0.2


def test_rig_api_endpoints(tmp_path):
    from starlette.testclient import TestClient
    from mlbodytracking.server.app import create_app
    from mlbodytracking.solve.strategies import build_solver
    from tests.test_server import MockCamera

    cfg_file = str(tmp_path / "config.json")
    cfg = AppConfig.load(cfg_file)
    cfg.save()

    from mlbodytracking.capture.source import SourceHub
    solver = build_solver(cfg.solve, cfg.anthro, "mesh")
    cam = SourceHub(MockCamera())
    runtime = {
        "config": cfg,
        "solver": solver,
        "camera": cam,
        "filters": None,
        "sender": None,
        "telemetry": None,
        "pattern": None,
    }
    app = create_app(cam, cfg.camera, pose_worker=None, solver=solver, runtime=runtime)
    client = TestClient(app)

    # 1. GET /api/config/rig
    res = client.get("/api/config/rig")
    assert res.status_code == 200
    data = res.json()
    assert data["preset"] == "vrchat"
    assert "chest" in data["slots"]

    # 2. POST /api/config/rig/preset
    res = client.post("/api/config/rig/preset", json={"preset": "slimevr"})
    assert res.status_code == 200
    assert res.json()["preset"] == "slimevr"
    assert res.json()["slots"]["chest"]["t"] == 0.5

    # 3. POST /api/config/rig/slot
    res = client.post("/api/config/rig/slot", json={
        "slot": "chest", "bone": "spine", "t": 0.45, "radius_cm": 6.5, "azimuth_deg": 10.0
    })
    assert res.status_code == 200
    assert res.json()["preset"] == "custom"
    assert res.json()["slots"]["chest"]["t"] == 0.45
    assert res.json()["slots"]["chest"]["radius_cm"] == 6.5

    # 4. Status contains skeleton and rig
    status_res = client.get("/api/status")
    assert status_res.status_code == 200
    st = status_res.json()
    assert "rig" in st
    assert st["rig"]["preset"] == "custom"


def test_standing_tpose_trackers_mounted_on_front_side():
    from scipy.spatial.transform import Rotation as Rot

    # Standing person facing camera at z = 2.50
    # Left side on image-right (+X), Right side on image-left (-X)
    world = np.zeros((133, 3))
    world[5] = [0.2, 1.4, 2.5]    # l_shoulder (+X)
    world[6] = [-0.2, 1.4, 2.5]   # r_shoulder (-X)
    world[11] = [0.1, 0.9, 2.5]   # l_hip (+X)
    world[12] = [-0.1, 0.9, 2.5]  # r_hip (-X)
    world[13] = [0.1, 0.5, 2.5]   # l_knee (+X)
    world[14] = [-0.1, 0.5, 2.5]  # r_knee (-X)
    world[15] = [0.1, 0.08, 2.5]  # l_ankle (+X)
    world[16] = [-0.1, 0.08, 2.5] # r_ankle (-X)

    skel = build_skeleton_from_world(world)
    cfg = RigConfig.default()  # vrchat preset
    trackers = {t.name: t for t in TrackerMounter.mount(skel, cfg)}

    # 1. Front-side placement: all anterior trackers must be at Z < 2.50 (closer to camera than skeleton)
    assert trackers["chest"].position[2] < 2.48
    assert trackers["hip"].position[2] < 2.48
    assert trackers["r_knee"].position[2] < 2.48
    assert trackers["l_knee"].position[2] < 2.48
    assert trackers["r_ankle"].position[2] < 2.48
    assert trackers["l_ankle"].position[2] < 2.48
    assert trackers["r_foot"].position[2] < 2.48

    # 2. Foot tracker must sit above the ankle height on the shoe instep
    assert trackers["r_foot"].position[1] > 0.08
    assert trackers["l_foot"].position[1] > 0.08

    # 3. Orientations: forward column (col 2) must point towards camera ([0, 0, -1])
    # and up column (col 1) must point cranial ([0, 1, 0])
    for name, t in trackers.items():
        mat = Rot.from_quat(t.quat_xyzw).as_matrix()
        assert abs(np.linalg.det(mat) - 1.0) < 1e-4
        if not name.endswith("_foot"):
            assert mat[2, 2] < -0.8, f"{name} forward should face -Z"
            assert mat[1, 1] > 0.8, f"{name} up should point +Y"
        else:
            assert mat[2, 2] < -0.8, f"{name} forward should face towards toes"
            assert mat[1, 1] > 0.7, f"{name} up should point out of laces"


def test_kinematic_solver_with_rig_mounts():
    """Regression: apply_rig_config imported a non-existent RigModel —
    constructing the IK strategy with a rig crashed the pose init. The
    rig path must mount trackers on the synthesized skeleton instead."""
    from mlbodytracking.solve.kinematic import KinematicSolver
    from tests.test_kinematic import synthetic_standing

    rig = RigConfig.default()          # vrchat preset: 8 slots
    s = KinematicSolver({}, user_height_m=1.75, fallback_depth_m=2.5,
                        kin_z_prior=0.0, rig_config=rig)
    for _ in range(40):
        s.solve_obs(synthetic_standing())
    trs = {t.name: t for t in s.solve_obs(synthetic_standing())}
    assert {"hip", "chest", "r_foot", "l_foot", "r_knee", "l_knee",
            "r_ankle", "l_ankle"} <= set(trs)
    # hip is absolute; the chest mount (spine t=0.42) sits between the
    # pelvis and the neck
    assert trs["chest"].position[1] > trs["hip"].position[1]

    s.apply_rig_config(rig)
    assert s.rig_config is rig
    s.apply_rig_config(None)
    assert s.rig_config is None


def test_skeleton_yaw_rotates_quats_flag():
    """Regression: the property read self._rig which never existed, so
    getattr(..., True) silently rotated quats that the skeleton solver
    never rotated — wrong yaw on the SlimeVR feed whenever the yaw
    calibration was non-zero."""
    from mlbodytracking.solve.skeleton import SkeletonSolver
    from mlbodytracking.solve.pipeline import undo_yaw

    s = SkeletonSolver(user_height_m=1.75)
    assert s.yaw_rotates_quats is False
    s.apply_rig_config(RigConfig.default())
    assert s.yaw_rotates_quats is True
    s.apply_rig_config(None)
    assert s.yaw_rotates_quats is False

    # and undo_yaw must be a no-op without a rig (quats were never rotated)
    t = TrackerPose("hip", np.array([0.0, 1.0, 2.0]),
                    np.array([0.0, 0.0, 0.0, 1.0]))
    back = undo_yaw([t], 178.0, s.yaw_rotates_position,
                    s.yaw_rotates_quats)
    assert np.allclose(back[0].quat_xyzw, t.quat_xyzw)


def test_foot_bone_no_90deg_flip_when_lifted():
    """Lifting/pointing the foot >45 deg must not switch Bone to vertical basis."""
    world = np.zeros((133, 3))
    world[5] = [-0.2, 1.4, 2.5]
    world[6] = [0.2, 1.4, 2.5]
    world[11] = [-0.1, 0.9, 2.5]
    world[12] = [0.1, 0.9, 2.5]
    world[13] = [-0.1, 0.5, 2.5]
    world[14] = [0.1, 0.5, 2.5]
    world[15] = [-0.1, 0.4, 2.5]
    world[16] = [0.1, 0.4, 2.5]
    world[19] = [0.1, 0.4, 2.44]
    # Person faces +Z (l_hip=-0.1, r_hip=+0.1): toe lifted steeply forward+up (~63 deg, dy=0.16 > dz=0.08)
    world[17] = [0.1, 0.56, 2.58]

    skel = build_skeleton_from_world(world)
    foot = skel.bones["r_foot"]
    expected_y = (world[17] - world[16]) / np.linalg.norm(world[17] - world[16])
    assert float(np.dot(foot.axis_y, expected_y)) > 0.99
    assert foot.axis_z[1] > 0.0  # instep normal stays facing upward, not flipped 90/180 deg


def test_spine_no_180deg_flip_when_lying_or_all_fours():
    """Lying on back or on all fours with neck slightly below pelvis must not flip spine 180 deg."""
    # Supine (on back, head at +Z, feet at -Z, chest facing +Y up -> left is +X, right is -X)
    world_back = np.zeros((133, 3))
    world_back[5] = [0.2, 0.18, 2.8]    # l_shoulder
    world_back[6] = [-0.2, 0.18, 2.8]   # r_shoulder
    world_back[11] = [0.1, 0.22, 2.3]   # l_hip
    world_back[12] = [-0.1, 0.22, 2.3]  # r_hip
    world_back[13] = [0.1, 0.3, 1.9]
    world_back[14] = [-0.1, 0.3, 1.9]
    world_back[15] = [0.1, 0.1, 1.5]
    world_back[16] = [-0.1, 0.1, 1.5]

    skel_back = build_skeleton_from_world(world_back)
    spine_back = skel_back.bones["spine"]
    # Chest anterior (+axis_z) must face UP (+Y), not -Y
    assert spine_back.axis_z[1] > 0.8

    # All fours (head at +Z, chest facing -Y down -> left is -X, right is +X)
    world_fours = np.zeros((133, 3))
    world_fours[5] = [-0.2, 0.55, 2.8]   # l_shoulder
    world_fours[6] = [0.2, 0.55, 2.8]    # r_shoulder
    world_fours[11] = [-0.1, 0.60, 2.3]  # l_hip
    world_fours[12] = [0.1, 0.60, 2.3]   # r_hip
    world_fours[13] = [-0.1, 0.25, 2.3]
    world_fours[14] = [0.1, 0.25, 2.3]
    world_fours[15] = [-0.1, 0.08, 2.1]
    world_fours[16] = [0.1, 0.08, 2.1]

    skel_fours = build_skeleton_from_world(world_fours)
    spine_fours = skel_fours.bones["spine"]
    # Chest anterior (+axis_z) must face DOWN (-Y), not +Y
    assert spine_fours.axis_z[1] < -0.8


def test_thigh_basis_no_flip_when_raised_above_hip():
    """Raising the knee above the hip (high kick) must keep axis_y pointing knee -> hip."""
    world = np.zeros((133, 3))
    world[5] = [0.2, 1.45, 2.5]; world[6] = [-0.2, 1.45, 2.5]
    world[11] = [0.1, 0.95, 2.5]; world[12] = [-0.1, 0.95, 2.5]
    # Right knee raised above hip (+0.20m) and forward (-0.35m)
    world[13] = [0.1, 0.55, 2.5]; world[14] = [-0.1, 1.15, 2.15]
    world[15] = [0.1, 0.15, 2.5]; world[16] = [-0.1, 0.90, 2.00]

    skel = build_skeleton_from_world(world)
    r_thigh = skel.bones["r_thigh"]
    # Expected cranial up is (hip - knee); dot with axis_y must be positive (no 180 flip)
    expected_up = world[12] - world[14]
    assert float(np.dot(r_thigh.axis_y, expected_up)) > 0.0


def test_rig_elbows_disabled_by_default_and_mounted_when_enabled():
    world = np.zeros((133, 3))
    world[5] = [0.2, 1.45, 2.5]; world[6] = [-0.2, 1.45, 2.5]
    world[7] = [0.45, 1.15, 2.5]; world[8] = [-0.45, 1.15, 2.5]
    world[9] = [0.55, 0.85, 2.4]; world[10] = [-0.55, 0.85, 2.4]
    world[11] = [0.1, 0.95, 2.5]; world[12] = [-0.1, 0.95, 2.5]
    world[13] = [0.1, 0.55, 2.5]; world[14] = [-0.1, 0.55, 2.5]
    world[15] = [0.1, 0.15, 2.5]; world[16] = [-0.1, 0.15, 2.5]

    skel = build_skeleton_from_world(world)
    cfg = RigConfig.default()
    names_off = [t.name for t in TrackerMounter.mount(skel, cfg)]
    assert "r_elbow" not in names_off and "l_elbow" not in names_off

    cfg.slots["r_elbow"].enabled = True
    cfg.slots["l_elbow"].enabled = True
    names_on = [t.name for t in TrackerMounter.mount(skel, cfg)]
    assert "r_elbow" in names_on and "l_elbow" in names_on


def test_crossed_leg_foot_and_knee_no_flip():
    """Sitting with right leg crossed (toes pointing sideways/back) must not flip foot or knee 180 deg."""
    world = np.zeros((133, 3))
    world[5] = [0.2, 1.0, 2.9]    # l_shoulder (+X)
    world[6] = [-0.2, 1.0, 2.9]   # r_shoulder (-X)
    world[11] = [0.1, 0.5, 2.9]   # l_hip (+X)
    world[12] = [-0.1, 0.5, 2.9]  # r_hip (-X)
    # Left leg normal sitting
    world[13] = [0.15, 0.52, 2.55]
    world[15] = [0.15, 0.08, 2.55]
    world[20] = [0.15, 0.04, 2.38]
    # Right leg crossed over left thigh: knee forward, ankle across to +X, toe pointing +X/+Z
    world[14] = [-0.08, 0.62, 2.45]
    world[16] = [0.22, 0.59, 2.68]
    for dz in (-0.05, 0.0, 0.05, 0.10):
        world[17] = [0.40, 0.57, 2.68 + dz]
        skel = build_skeleton_from_world(world)
        r_foot = skel.bones["r_foot"]
        r_thigh = skel.bones["r_thigh"]
        assert r_foot.axis_z[1] > 0.7, f"r_foot flipped at dz={dz}: axis_z={r_foot.axis_z}"
        # Thigh anterior axis_z must point forward/outward toward camera (-Z or -X), not flip backward (+Z/+X)
        assert r_thigh.axis_z[2] < 0.3, f"r_thigh flipped at dz={dz}: axis_z={r_thigh.axis_z}"


def test_chest_follows_shoulder_yaw_when_torso_twisted():
    """Chest tracker must track shoulder yaw independently of flat/occluded hips."""
    from scipy.spatial.transform import Rotation as Rot

    world = np.zeros((133, 3))
    # Hips facing straight -Z (flat in X)
    world[11] = [0.1, 0.9, 2.5]
    world[12] = [-0.1, 0.9, 2.5]
    # Shoulders twisted ~35 deg
    world[5] = [0.16, 1.4, 2.61]
    world[6] = [-0.16, 1.4, 2.39]
    world[13] = [0.1, 0.5, 2.5]; world[14] = [-0.1, 0.5, 2.5]
    world[15] = [0.1, 0.1, 2.5]; world[16] = [-0.1, 0.1, 2.5]

    skel = build_skeleton_from_world(world)
    trackers = {t.name: t for t in TrackerMounter.mount(skel, RigConfig.default())}
    hip_fwd = Rot.from_quat(trackers["hip"].quat_xyzw).as_matrix()[:, 2]
    chest_fwd = Rot.from_quat(trackers["chest"].quat_xyzw).as_matrix()[:, 2]
    # Hip faces ~[0, 0, -1], chest turns noticeably toward +X
    assert abs(hip_fwd[0]) < 0.1
    assert chest_fwd[0] > 0.45


def test_flat_foot_tracker_is_level_not_pitched_into_floor():
    """A foot resting flat on the floor (heel and toe at floor height, ankle 7cm above)
    must emit a level foot tracker (~0 deg pitch), not pitched ~22 deg into the floor."""
    from scipy.spatial.transform import Rotation as Rot

    world = np.zeros((133, 3))
    world[5] = [0.2, 1.4, 2.5]; world[6] = [-0.2, 1.4, 2.5]
    world[11] = [0.1, 0.9, 2.5]; world[12] = [-0.1, 0.9, 2.5]
    world[13] = [0.1, 0.5, 2.5]; world[14] = [-0.1, 0.5, 2.5]
    world[15] = [0.1, 0.08, 2.5]; world[16] = [-0.1, 0.08, 2.5]
    world[17] = [-0.1, 0.02, 2.34]; world[19] = [-0.1, 0.02, 2.54]
    world[20] = [0.1, 0.02, 2.34]; world[22] = [0.1, 0.02, 2.54]

    skel = build_skeleton_from_world(world)
    trackers = {t.name: t for t in TrackerMounter.mount(skel, RigConfig.default())}
    for side in ("r_foot", "l_foot"):
        fwd = Rot.from_quat(trackers[side].quat_xyzw).as_matrix()[:, 2]
        assert abs(fwd[1]) < 0.05, f"{side} pitched into floor: fwd={fwd}"
