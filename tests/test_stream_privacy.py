"""Tests ensuring MJPEG preview streams fail closed under privacy modes."""

from types import SimpleNamespace
import numpy as np

from mlbodytracking.server.routes.stream import _current_privacy_mode, _safe_frame


class _FakeSrc:
    def __init__(self, raw):
        self._raw = raw

    def latest(self):
        return self._raw, 123.0


class _FakeWorker:
    def __init__(self, ann=None, ann_slots=None, mode="off"):
        self._ann = ann
        self._ann_slots = ann_slots or {}
        self._mode = mode

    def annotated(self, privacy_mode=None):
        if privacy_mode is not None and privacy_mode != "off" and self._mode != privacy_mode:
            return None
        return self._ann

    def annotated_slot(self, slot, privacy_mode=None):
        if slot == 0:
            return self.annotated(privacy_mode=privacy_mode)
        if privacy_mode is not None and privacy_mode != "off" and self._mode != privacy_mode:
            return None
        return self._ann_slots.get(slot)


def test_current_privacy_mode_fails_closed():
    assert _current_privacy_mode(None) == "hide"
    assert _current_privacy_mode({}) == "hide"
    assert _current_privacy_mode({"config": SimpleNamespace(overlay=SimpleNamespace(privacy_mode=""))}) == "hide"
    assert _current_privacy_mode({"config": SimpleNamespace(overlay=SimpleNamespace(privacy_mode="BODY_MOSAIC"))}) == "body_mosaic"


def test_safe_frame_never_leaks_raw_when_privacy_enabled():
    raw = np.full((10, 10, 3), 255, dtype=np.uint8)
    src = _FakeSrc(raw)

    # hide always returns None
    assert _safe_frame(0, src, _FakeWorker(ann=raw, mode="hide"), "hide") is None
    assert _safe_frame(1, src, _FakeWorker(ann_slots={1: raw}, mode="hide"), "hide") is None

    # no worker -> never raw when privacy != off
    assert _safe_frame(0, src, None, "body_mosaic") is None
    assert _safe_frame(1, src, None, "skeleton") is None

    # stale frame rendered under "off" must not leak when mode switched to "body_mosaic"
    stale_worker = _FakeWorker(ann=raw, ann_slots={1: raw}, mode="off")
    assert _safe_frame(0, src, stale_worker, "body_mosaic") is None
    assert _safe_frame(1, src, stale_worker, "body_mosaic") is None

    # missing secondary annotated slot (e.g. 1-Cam Low-Latency) must not fall back to raw
    worker_no_slot1 = _FakeWorker(ann=raw, ann_slots={}, mode="skeleton")
    assert _safe_frame(1, src, worker_no_slot1, "skeleton") is None

    # matching privacy-processed frame IS allowed
    masked = np.zeros((10, 10, 3), dtype=np.uint8)
    ok_worker = _FakeWorker(ann=masked, ann_slots={1: masked}, mode="body_mosaic")
    assert _safe_frame(0, src, ok_worker, "body_mosaic") is masked
    assert _safe_frame(1, src, ok_worker, "body_mosaic") is masked


def test_safe_frame_allows_raw_only_when_explicitly_off():
    raw = np.full((10, 10, 3), 123, dtype=np.uint8)
    src = _FakeSrc(raw)
    assert _safe_frame(0, src, None, "off") is raw
    assert _safe_frame(1, src, _FakeWorker(ann_slots={}, mode="off"), "off") is raw
