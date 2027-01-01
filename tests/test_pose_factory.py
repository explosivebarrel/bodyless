"""Unit tests for pose estimator factory, unified Protocol contracts, and AppContext accessors."""

from types import SimpleNamespace
import pytest

from mlbodytracking.context import AppContext
from mlbodytracking.pose.factory import build_estimator, known_detectors
from mlbodytracking.solve.contracts import (
    BatchPoseEstimator,
    PoseEstimator,
    SolverStrategy,
    TrackerSender,
)


def test_known_detectors_includes_all_supported():
    detectors = known_detectors()
    assert detectors == ["rtmw3d", "instanthmr", "multihmr", "nlf"]


def test_build_estimator_rejects_unknown_detector():
    cfg = SimpleNamespace(pose=SimpleNamespace(detector="does_not_exist"))
    with pytest.raises(ValueError, match="unknown pose detector"):
        build_estimator(cfg)


def test_protocols_are_runtime_checkable():
    class _FakeSolver:
        name = "fake"
        last_metric = None

        def solve_obs(self, obs):
            return []

        def reset(self):
            pass

        def apply_config(self, cfg):
            pass

    class _FakeEstimator:
        def process(self, frame, draw=True, slot=0):
            return None, {}, None

    class _FakeBatchEstimator(_FakeEstimator):
        def process_batch(self, frames, draw=True):
            return {}

    class _FakeSender:
        def send(self, trackers):
            pass

    assert isinstance(_FakeSolver(), SolverStrategy)
    assert isinstance(_FakeEstimator(), PoseEstimator)
    assert not isinstance(_FakeEstimator(), BatchPoseEstimator)
    assert isinstance(_FakeBatchEstimator(), BatchPoseEstimator)
    assert isinstance(_FakeSender(), TrackerSender)


def test_app_context_typed_accessors():
    ctx = AppContext({"triangulate_extrinsics_map": {1: ("R", "t", 70.0, 70.0)}})
    assert ctx.config is None
    assert ctx.solver is None
    assert ctx.triangulate_extrinsics_map == {1: ("R", "t", 70.0, 70.0)}

    # Invalid value falls back safely to empty dict
    ctx["triangulate_extrinsics_map"] = None
    assert ctx.triangulate_extrinsics_map == {}


def test_render_privacy_previews_handles_hide_and_extra_slots():
    import numpy as np
    from mlbodytracking.pose.preview import render_privacy_previews

    calls: list[tuple[int, str]] = []

    class _FakePrivacy:
        def apply(self, frm, mode, **kw):
            calls.append((kw["slot"], mode))
            return np.zeros_like(frm)

    f0 = np.full((16, 16, 3), 255, dtype=np.uint8)
    f1 = np.full((16, 16, 3), 200, dtype=np.uint8)
    cfg = SimpleNamespace(
        solve=SimpleNamespace(fov_deg=70.0),
        overlay=SimpleNamespace(privacy_blur_body=True, privacy_blur_head=True),
    )
    ann0, extras = render_privacy_previews(
        privacy=_FakePrivacy(),
        privacy_mode="hide",
        cfg_app=cfg,
        estimator=None,
        frame0=f0,
        raw0=None,
        extra_slots=[1],
        all_frames={0: (f0, 0.0), 1: (f1, 0.0)},
        raw_all={},
    )
    assert calls == [(0, "hide"), (1, "hide")]
    assert int(ann0.sum()) == 0
    assert int(extras[1].sum()) == 0
