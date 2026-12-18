"""Inference optimization pieces: precision resolution, motion gate
skip/reuse (real RTMW3D methods on a bare instance), on-demand drawing,
CachedYOLOX letterbox reuse."""

import numpy as np
import pytest

from mlbodytracking.config import PoseConfig
from mlbodytracking.solve.contracts import Observation
from mlbodytracking.pose.joints25 import draw_body_skeleton
from mlbodytracking.pose.rtmw3d import RTMW3D, resolve_precision


def _bare_estimator(**kw) -> RTMW3D:
    """RTMW3D without model loading — gate/draw helpers only."""
    est = RTMW3D.__new__(RTMW3D)
    est.device = kw.get("device", "cuda:0")
    est.device_id = kw.get("device_id", 0)
    est.engine = kw.get("engine", "cuda")
    est.motion_gate_enabled = kw.get("motion_gate_enabled", True)
    est.motion_gate_frac = kw.get("motion_gate_frac", 0.001)
    est.motion_gate_force = max(1, kw.get("motion_gate_force", 30))
    est._prev_gray = None
    est._last_raw = None
    est._last_stats = {}
    est._last_kpts = None
    est._since_infer = 0
    est._skipped_frames = 0
    est._frames = 0
    est._last_diff = 0.0
    est.kpt_thr = 0.5
    return est


def _frame(seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (720, 960, 3), dtype=np.uint8)


def _infer(est, frame):
    """Mimic one full inference: anchors the diff and stores a fresh pose."""
    est._since_infer = 0
    est._prev_gray = est._gate_gray(frame)
    est._last_raw = Observation(
        keypoints=np.zeros((133, 3)), scores=np.ones(133), k2d=None,
        frame_w=frame.shape[1], frame_h=frame.shape[0])
    est._last_stats = {"infer_ms": 5.0, "detected": True, "body_score": 0.8}


# -- precision resolution ----------------------------------------------------


def test_resolve_fp32_returns_base(tmp_path):
    p = str(tmp_path / "model.onnx")
    open(p, "w").close()
    assert resolve_precision(p, "fp32") == (p, "fp32")


def test_resolve_fp16_uses_converted_file(tmp_path):
    p = str(tmp_path / "model.onnx")
    fp16 = str(tmp_path / "model.fp16.onnx")
    for f in (p, fp16):
        open(f, "w").close()
    assert resolve_precision(p, "fp16") == (fp16, "fp16")


def test_resolve_fp16_falls_back_without_file(tmp_path):
    p = str(tmp_path / "model.onnx")
    open(p, "w").close()
    assert resolve_precision(p, "fp16") == (p, "fp32")


def test_resolve_rejects_fp8():
    with pytest.raises(ValueError, match="not supported"):
        resolve_precision("x.onnx", "fp8")


def test_pose_config_defaults():
    cfg = PoseConfig()
    assert cfg.model_precision == "fp32"
    assert cfg.motion_gate_enabled
    assert cfg.motion_gate_frac == 0.001
    assert cfg.motion_gate_force == 30


# -- motion gate -------------------------------------------------------------


def test_motion_gate_skips_static_frames():
    est = _bare_estimator()
    static = np.full((720, 960, 3), 128, dtype=np.uint8)
    _infer(est, static)
    skipped = 0
    for _ in range(10):
        reuse = est._reuse_if_static(static)
        if reuse is not None:
            assert reuse[0]["motion_skip"] is True
            assert reuse[0]["infer_ms"] == 0.0
            assert reuse[1] is est._last_raw
            skipped += 1
    assert skipped == 10
    assert est.gate_stats()["skipped_frames"] == 10


def test_motion_gate_infers_on_motion():
    est = _bare_estimator()
    _infer(est, _frame())
    moved = _frame(1)  # different noise -> most probe pixels change
    assert est._reuse_if_static(moved) is None


def test_motion_gate_force_period():
    est = _bare_estimator(motion_gate_force=3)
    static = np.full((720, 960, 3), 128, dtype=np.uint8)
    _infer(est, static)
    outcomes = []
    for _ in range(7):
        reused = est._reuse_if_static(static) is not None
        outcomes.append(reused)
        if not reused:
            _infer(est, static)  # the forced inference resets the counter
    # three skips, forced infer, three skips, forced infer
    assert outcomes == [True, True, True, False, True, True, True]


def test_gate_disabled_or_no_pose_never_skips():
    est = _bare_estimator(motion_gate_enabled=False)
    static = np.full((720, 960, 3), 128, dtype=np.uint8)
    _infer(est, static)
    assert est._reuse_if_static(static) is None
    est2 = _bare_estimator()
    assert est2._reuse_if_static(static) is None  # no pose yet


# -- on-demand drawing -------------------------------------------------------


def test_draw_body_skeleton_marks_high_score_joints():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    kpt2d = np.full((133, 2), 50.0)
    scores = np.zeros(133)
    scores[5] = scores[6] = 0.9  # shoulders visible
    out = draw_body_skeleton(img, kpt2d, scores, thr=0.5)
    assert (out[:, :, 1] > 100).sum() > 0


# -- CachedYOLOX letterbox ---------------------------------------------------


def test_cached_yolox_preprocess_reuses_buffer():
    from mlbodytracking.pose.rtmlib_ext import CachedYOLOX

    det = CachedYOLOX.__new__(CachedYOLOX)
    det.model_input_size = (640, 640)
    det._pad_buf = None
    frame = np.full((480, 640, 3), 30, dtype=np.uint8)
    padded, ratio = CachedYOLOX.preprocess(det, frame)
    assert padded.shape == (640, 640, 3)
    assert abs(ratio - 1.0) < 1e-6
    buf = det._pad_buf
    padded2, ratio2 = CachedYOLOX.preprocess(
        det, np.full((720, 960, 3), 40, dtype=np.uint8))
    assert padded2 is buf  # same buffer across calls
    assert abs(ratio2 - 640 / 960) < 1e-3
    # padding region stays 114, the top-left holds resized content
    assert (padded2[-1, -1] == 114).all()
    assert (padded2[0, 0] != 114).any()


# -- TensorRT engine option ---------------------------------------------------


def test_engine_config_default():
    assert PoseConfig().engine == "cuda"


def test_trt_provider_options():
    from mlbodytracking.pose.rtmw3d import trt_provider_options
    o = trt_provider_options("cache/dir")
    assert o["trt_fp16_enable"] is True
    assert o["trt_engine_cache_path"] == "cache/dir"
    assert o["trt_timing_cache_enable"] is True


class _FakeSession:
    def __init__(self, providers=("CUDAExecutionProvider",)):
        self._providers = providers

    def get_providers(self):
        return self._providers


class _FakeTool:
    def __init__(self):
        self.session = _FakeSession()


def test_apply_trt_success_swaps_session():
    est = _bare_estimator(engine="tensorrt")  # __init__ sets it before calling
    est.tracker = type("T", (), {})()
    est.tracker.pose_model = _FakeTool()
    import mlbodytracking.pose.rtmw3d as mod
    orig = mod._trt_session
    mod._trt_session = lambda *a, **k: _FakeSession(("TensorrtExecutionProvider",))
    try:
        est._apply_trt("x.onnx", "cache")
    finally:
        mod._trt_session = orig
    assert est.engine == "tensorrt"
    assert est.tracker.pose_model.session.get_providers()[0] == \
        "TensorrtExecutionProvider"


def test_apply_trt_failure_falls_back_to_cuda():
    est = _bare_estimator()
    est.tracker = type("T", (), {})()
    est.tracker.pose_model = _FakeTool()
    original = est.tracker.pose_model.session
    import mlbodytracking.pose.rtmw3d as mod
    def boom(*a, **k):
        raise RuntimeError("bad allocation")
    orig = mod._trt_session
    mod._trt_session = boom
    try:
        est._apply_trt("x.onnx", "cache")
    finally:
        mod._trt_session = orig
    assert est.engine == "cuda"
    assert est.tracker.pose_model.session is original


def test_pose_worker_loop_runs_frames():
    """Regression: PoseWorker._loop must run cleanly with Observation/replace/Any."""
    import time
    from mlbodytracking.pose.worker import PoseWorker
    from mlbodytracking.solve.contracts import Observation

    class DummyCam:
        def latest(self):
            return np.zeros((120, 160, 3), dtype=np.uint8), time.time()

    class DummyEst:
        def process(self, frame, draw=False, slot=0):
            return (frame if draw else None), {"pose_ms": 1.0}, Observation(world_pts=np.zeros((133, 3)))

    calls = []
    worker = PoseWorker(DummyCam(), DummyEst(),
                        frame_hook=lambda f, a, s, o: (calls.append(o) or a, s),
                        want_draw=lambda: False)
    try:
        deadline = time.time() + 1.0
        while len(calls) < 2 and time.time() < deadline:
            time.sleep(0.01)
    finally:
        worker.close()
    assert len(calls) >= 2


def test_pose_worker_skips_extra_cams_when_multicam_triangulate_false():
    """When solve.multicam_triangulate is False, PoseWorker must only run
    single-camera inference (skipping process_batch and multi_hub sync)."""
    import time
    from types import SimpleNamespace
    from mlbodytracking.pose.worker import PoseWorker
    from mlbodytracking.solve.contracts import Observation

    class DummyCam:
        def latest(self):
            return np.zeros((120, 160, 3), dtype=np.uint8), time.time()

    class DummyMultiHub:
        secondary = object()
        def latest_synced(self, max_skew_ms=90.0):
            raise AssertionError("latest_synced must not be called in 1-cam low-latency mode")

    class DummyEst:
        def __init__(self):
            self.batch_called = False
            self.single_calls = 0
        def process(self, frame, draw=False, slot=0):
            self.single_calls += 1
            return None, {"pose_ms": 1.0}, Observation(world_pts=np.zeros((133, 3)))
        def process_batch(self, frames, draw=False):
            self.batch_called = True
            raise AssertionError("process_batch must not be called in 1-cam low-latency mode")

    cfg = SimpleNamespace(
        solve=SimpleNamespace(multicam_triangulate=False, multicam_sync_mode="sync", multicam_max_skew_ms=90.0),
        overlay=SimpleNamespace(privacy_mode="off"),
    )
    est = DummyEst()
    worker = PoseWorker(DummyCam(), est, multi_hub=DummyMultiHub(),
                        runtime={"config": cfg}, want_draw=lambda: False)
    try:
        deadline = time.time() + 1.0
        while est.single_calls < 2 and time.time() < deadline:
            time.sleep(0.01)
    finally:
        worker.close()
    assert est.single_calls >= 2
    assert est.batch_called is False
