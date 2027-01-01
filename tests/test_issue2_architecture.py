"""Comprehensive tests for Issue #2 refactoring:
- pose/factory.py dispatch for all detectors
- concrete classes conforming to unified @runtime_checkable Protocols
- pose/preview.py rendering paths (hide, k2d skeleton, world_pts skeleton, focal fallback)
- Pipeline.iter_senders()
- AppContext typed accessors & atomic swaps
"""

from types import SimpleNamespace
import numpy as np
import pytest

from mlbodytracking.context import AppContext
from mlbodytracking.pose.factory import build_estimator, known_detectors
from mlbodytracking.pose.preview import _focal_px_for_frame, _privacy_kwargs, render_privacy_previews
from mlbodytracking.solve.contracts import (
    BatchPoseEstimator,
    Observation,
    PoseEstimator,
    SolverStrategy,
    TrackerSender,
)
from mlbodytracking.solve.pipeline import Pipeline


def _fake_config(detector: str = "rtmw3d"):
    return SimpleNamespace(
        pose=SimpleNamespace(
            detector=detector,
            detector_engine="tensorrt",
            mhmr_variant="large",
            ihmr_model="small",
            ihmr_fit=0,
            device="cuda:1",
            model_path="models/rtmw3d-x_384x288.onnx",
            model_precision="fp32",
            det_model_path="models/yolox_m_640x640.onnx",
            det_frequency=3,
            det_interval_s=5.0,
            det_precision="fp32",
            det_cadence_mode="periodic",
            det_score_thr=0.35,
            kpt_thr=0.3,
            motion_gate_enabled=True,
            motion_gate_frac=0.02,
            motion_gate_force=5,
            engine="cuda",
            baked_decoder=False,
        ),
        solve=SimpleNamespace(fov_deg=73.0),
        overlay=SimpleNamespace(
            privacy_mode="body_mosaic",
            privacy_blur_body=False,
            privacy_blur_head=True,
            privacy_mosaic_px=24,
            privacy_posterize_levels=5,
            privacy_contours_edge=60,
        ),
    )


def test_build_estimator_dispatches_rtmw3d(monkeypatch):
    import mlbodytracking.pose.rtmw3d as mod

    captured = {}

    class _FakeRTMW:
        def __init__(self, **kw):
            captured.update(kw)

    monkeypatch.setattr(mod, "RTMW3D", _FakeRTMW)
    monkeypatch.setattr(mod, "resolve_precision", lambda p, pr: ("resolved.onnx", "fp16"))

    est = build_estimator(_fake_config("rtmw3d"))
    assert isinstance(est, _FakeRTMW)
    assert captured["model_path"] == "resolved.onnx"
    assert captured["precision"] == "fp16"
    assert captured["device"] == "cuda:1"


def test_build_estimator_dispatches_instanthmr(monkeypatch):
    import mlbodytracking.pose.instanthmr as mod

    captured = {}

    class _FakeIHMR:
        def __init__(self, **kw):
            captured.update(kw)

    monkeypatch.setattr(mod, "InstantHMRDetector", _FakeIHMR)

    cfg = _fake_config("InstantHMR")  # case-insensitive
    est = build_estimator(cfg)
    assert isinstance(est, _FakeIHMR)
    assert captured["model"] == "small"
    assert captured["engine"] == "tensorrt"
    assert captured["device"] == "cuda:1"
    assert captured["fov_deg"] == 73.0
    assert captured["det_interval_s"] == 5.0


def test_build_estimator_dispatches_multihmr(monkeypatch):
    import mlbodytracking.pose.multihmr as mod

    captured = {}

    class _FakeMHMR:
        def __init__(self, **kw):
            captured.update(kw)

    monkeypatch.setattr(mod, "MultiHMRDetector", _FakeMHMR)

    est = build_estimator(_fake_config("multihmr"))
    assert isinstance(est, _FakeMHMR)
    assert captured["variant"] == "large"
    assert captured["device"] == "cuda:1"


def test_build_estimator_falls_back_cuda0_for_cpu_device(monkeypatch):
    import mlbodytracking.pose.instanthmr as mod

    captured = {}

    class _FakeIHMR:
        def __init__(self, **kw):
            captured.update(kw)

    monkeypatch.setattr(mod, "InstantHMRDetector", _FakeIHMR)
    cfg = _fake_config("instanthmr")
    cfg.pose.device = "cpu"
    build_estimator(cfg)
    assert captured["device"] == "cuda:0"


def test_build_estimator_rejects_unknown():
    with pytest.raises(ValueError, match="unknown pose detector"):
        build_estimator(_fake_config("bogus"))
    assert set(known_detectors()) == {"rtmw3d", "instanthmr", "multihmr"}


def test_concrete_classes_match_protocol_contracts():
    from mlbodytracking.solve.skeleton import SkeletonSolver
    from mlbodytracking.solve.kinematic import KinematicSolver
    from mlbodytracking.solve.mesh_solver import MeshSolver
    from mlbodytracking.pose.rtmw3d import RTMW3D
    from mlbodytracking.pose.instanthmr import InstantHMRDetector
    from mlbodytracking.pose.multihmr import MultiHMRDetector
    from mlbodytracking.output.osc import OSCTrackerSender
    from mlbodytracking.output.slimevr import SlimeVRFeeder
    from mlbodytracking.output.steamvr import SteamVRDriver
    from mlbodytracking.output.vmt import VMTTrackerSender
    from mlbodytracking.output.openvr_native import OpenVRNativeSender

    for cls in (SkeletonSolver, KinematicSolver, MeshSolver):
        for attr in ("solve_obs", "reset", "apply_config"):
            assert callable(getattr(cls, attr, None)), f"{cls.__name__} missing {attr}"
    assert isinstance(SkeletonSolver(), SolverStrategy)

    for cls in (RTMW3D, InstantHMRDetector, MultiHMRDetector):
        inst = cls.__new__(cls)
        assert isinstance(inst, PoseEstimator), f"{cls.__name__} failed PoseEstimator protocol"

    assert isinstance(InstantHMRDetector.__new__(InstantHMRDetector), BatchPoseEstimator)

    for cls in (OSCTrackerSender, VMTTrackerSender, OpenVRNativeSender):
        inst = cls.__new__(cls)
        assert isinstance(inst, TrackerSender), f"{cls.__name__} failed TrackerSender protocol"

    # SlimeVRFeeder and SteamVRDriver currently use update() / update_trackers()
    assert callable(getattr(SlimeVRFeeder, "update", None))
    assert callable(getattr(SteamVRDriver, "update_trackers", None))


def test_privacy_kwargs_and_focal_fallback():
    cfg = _fake_config()
    kw = _privacy_kwargs(cfg)
    assert kw == {
        "blur_body": False,
        "blur_head": True,
        "mosaic_px": 24,
        "posterize_levels": 5,
        "contours_edge": 60,
    }

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    est_with_focal = SimpleNamespace(_focal_px=lambda w, h: 555.0)
    assert _focal_px_for_frame(est_with_focal, cfg, frame) == 555.0
    fallback = _focal_px_for_frame(None, cfg, frame)
    assert 400.0 < fallback < 500.0  # 640x480 @ 73 deg ~433 px


def test_render_privacy_previews_draws_k2d_and_world_pts(monkeypatch):
    import mlbodytracking.pose.joints25 as j25
    import mlbodytracking.pose.instanthmr as ihmr

    body_calls = []
    slot_calls = []
    privacy_calls = []

    monkeypatch.setattr(j25, "draw_body_skeleton", lambda img, k, s, thr=0.3: body_calls.append((img.shape, thr)))
    monkeypatch.setattr(ihmr, "draw_slot_skeleton", lambda img, w, f: slot_calls.append((img.shape, f)))

    class _FakePrivacy:
        def apply(self, frm, mode, **kw):
            privacy_calls.append((kw["slot"], mode, kw["mosaic_px"]))
            return np.zeros_like(frm)

    f0 = np.full((32, 32, 3), 255, dtype=np.uint8)
    f1 = np.full((24, 24, 3), 200, dtype=np.uint8)
    obs0 = Observation(k2d=np.zeros((133, 2)), scores=np.ones(133))
    obs1 = Observation(world_pts=np.zeros((133, 3)))

    ann0, extras = render_privacy_previews(
        privacy=_FakePrivacy(),
        privacy_mode="body_mosaic",
        cfg_app=_fake_config(),
        estimator=SimpleNamespace(_focal_px=lambda w, h: 300.0),
        frame0=f0,
        raw0=obs0,
        extra_slots=[1],
        all_frames={0: (f0, 0.0), 1: (f1, 0.0)},
        raw_all={1: obs1},
    )

    assert ann0.shape == (32, 32, 3)
    assert extras[1].shape == (24, 24, 3)
    assert privacy_calls == [(0, "body_mosaic", 24), (1, "body_mosaic", 24)]
    assert len(body_calls) == 1
    assert slot_calls == [((24, 24, 3), 300.0)]


def test_render_privacy_previews_hide_never_draws_skeleton(monkeypatch):
    import mlbodytracking.pose.joints25 as j25
    import mlbodytracking.pose.instanthmr as ihmr

    monkeypatch.setattr(j25, "draw_body_skeleton", lambda *a, **kw: pytest.fail("must not draw in hide mode"))
    monkeypatch.setattr(ihmr, "draw_slot_skeleton", lambda *a, **kw: pytest.fail("must not draw in hide mode"))

    class _FakePrivacy:
        def apply(self, frm, mode, **kw):
            return np.zeros_like(frm)

    f0 = np.full((16, 16, 3), 255, dtype=np.uint8)
    obs0 = Observation(k2d=np.zeros((133, 2)), scores=np.ones(133), world_pts=np.zeros((133, 3)))
    ann0, _ = render_privacy_previews(
        privacy=_FakePrivacy(),
        privacy_mode="hide",
        cfg_app=_fake_config(),
        estimator=None,
        frame0=f0,
        raw0=obs0,
        extra_slots=[],
        all_frames={0: (f0, 0.0)},
        raw_all={},
    )
    assert int(ann0.sum()) == 0


def test_pipeline_iter_senders_and_context_swaps():
    s_osc = object()
    s_vmt = object()
    s_slime = object()
    pipe = Pipeline(
        solver=None,
        filters=None,
        predictor=None,
        sender=s_osc,
        vmt=s_vmt,
        openvr_native=None,
        slimevr=s_slime,
        steamvr=None,
    )
    assert pipe.iter_senders() == [("osc", s_osc), ("vmt", s_vmt), ("slimevr", s_slime)]

    ctx = AppContext({"pipeline": pipe, "config": _fake_config()})
    new_solver = object()
    new_filters = object()
    ctx.swap_solver(new_solver)
    ctx.swap_filters(new_filters)
    assert ctx.solver is new_solver
    assert pipe.solver is new_solver
    assert ctx.filters is new_filters
    assert pipe.filters is new_filters
    assert ctx.pipeline is pipe
    assert ctx.config is not None
    assert ctx.multi_hub is None
    assert ctx.vr_overlay is None
    assert ctx.virtual_cam is None
