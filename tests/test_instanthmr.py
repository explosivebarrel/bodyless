from unittest.mock import MagicMock
import numpy as np
import pytest

from mlbodytracking.pose.instanthmr import InstantHMRDetector, keypoint_box


def test_keypoint_box_bounds_and_padding():
    w, h = 1280, 720
    j2d = np.zeros((70, 2), dtype=np.float32)
    # Simulate body keypoints centered around (400, 300) with size (100, 200)
    j2d[:, 0] = np.linspace(350, 450, 70)
    j2d[:, 1] = np.linspace(200, 400, 70)

    box = keypoint_box(j2d, w, h)
    assert len(box) == 4
    x1, y1, x2, y2 = box

    # Must be within frame bounds
    assert 0 <= x1 < x2 <= w
    assert 0 <= y1 < y2 <= h

    # Bounding box should encompass the keypoints plus padding
    assert x1 < 350
    assert x2 > 450
    assert y1 < 200
    assert y2 > 400


def test_keypoint_box_minimum_size():
    # Collapsed keypoints (all at single point)
    w, h = 1280, 720
    j2d = np.full((70, 2), 500.0, dtype=np.float32)

    box = keypoint_box(j2d, w, h)
    x1, y1, x2, y2 = box
    # Half size clamped to minimum 25.0 -> width and height >= 50.0
    assert (x2 - x1) >= 50.0
    assert (y2 - y1) >= 50.0


def test_person_box_cadence_and_cache():
    detector = InstantHMRDetector(det_frequency=4)
    detector._ensure_loaded = MagicMock()

    mock_det = MagicMock()
    # Mock detector returning a box [100, 100, 300, 500]
    mock_det.return_value = np.array([[100.0, 100.0, 300.0, 500.0]], dtype=np.float32)
    detector._det = mock_det

    dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    # Frame 1: First call -> runs detector
    box1, ran_det1 = detector._person_box(dummy_frame)
    assert ran_det1 is True
    assert mock_det.call_count == 1
    assert box1 is not None

    # Frame 2: Cached -> no detector run
    box2, ran_det2 = detector._person_box(dummy_frame)
    assert ran_det2 is False
    assert mock_det.call_count == 1
    np.testing.assert_array_almost_equal(box1, box2)

    # Frame 3: Cached -> no detector run
    _, ran_det3 = detector._person_box(dummy_frame)
    assert ran_det3 is False
    assert mock_det.call_count == 1

    # Frame 4: Cached -> no detector run
    _, ran_det4 = detector._person_box(dummy_frame)
    assert ran_det4 is False
    assert mock_det.call_count == 1

    # Frame 5: Cadence reached (since_det >= 4) -> runs detector again
    _, ran_det5 = detector._person_box(dummy_frame)
    assert ran_det5 is True
    assert mock_det.call_count == 2


def test_person_box_missed_det_resets_cadence():
    detector = InstantHMRDetector(det_frequency=4)
    detector._ensure_loaded = MagicMock()

    mock_det = MagicMock()
    # Detector misses (returns empty array)
    mock_det.return_value = np.zeros((0, 4), dtype=np.float32)
    detector._det = mock_det

    dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    # Frame 1: Misses, but resets _since_det = 1
    box1, ran_det1 = detector._person_box(dummy_frame)
    assert ran_det1 is True
    assert detector._since_det == 1

    # If we had a tracked box cache:
    detector._box_cache = np.array([50.0, 50.0, 200.0, 400.0], dtype=np.float32)

    # Frame 2: Should use cached box without running detector
    box2, ran_det2 = detector._person_box(dummy_frame)
    assert ran_det2 is False
    assert detector._since_det == 2
    np.testing.assert_array_equal(box2, detector._box_cache)


def test_keypoint_box_tracking_update_in_process():
    detector = InstantHMRDetector(det_frequency=8)
    detector._ensure_loaded = MagicMock()
    from mlbodytracking.pose.instanthmr import MHR_TO_SLOTS
    detector._joint_names = MagicMock(return_value={k: i for i, k in enumerate(MHR_TO_SLOTS)})

    mock_det = MagicMock()
    mock_det.return_value = np.array([[100.0, 100.0, 300.0, 500.0]], dtype=np.float32)
    detector._det = mock_det

    # Mock InstantHMR prediction
    mock_hmr = MagicMock()
    mock_pred = MagicMock()
    mock_pred.confidence = 0.95
    mock_pred.joints_3d_local = np.zeros((70, 3), dtype=np.float32)
    mock_pred.cam_trans = np.array([0.0, 0.0, 2.0], dtype=np.float32)

    # 2D keypoints centered around (600, 350)
    j2d_sim = np.zeros((70, 2), dtype=np.float32)
    j2d_sim[:, 0] = np.linspace(500, 700, 70)
    j2d_sim[:, 1] = np.linspace(200, 500, 70)
    mock_pred.joints_2d = j2d_sim

    mock_hmr.predict.return_value = [mock_pred]
    detector._hmr = mock_hmr

    dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    # Process frame 1: Detector must have been called
    annotated, stats, obs = detector.process(dummy_frame, draw=False)
    assert stats["detected"] is True
    assert mock_det.call_count == 1

    # The box cache must now be updated to follow the keypoints (around 500..700)
    tracked_box = detector._box_cache
    assert tracked_box is not None
    assert tracked_box[0] < 500  # padded
    assert tracked_box[2] > 700

    # Process frame 2: Should NOT run detector, det_ms must be 0.0
    annotated, stats2, obs2 = detector.process(dummy_frame, draw=False)
    assert stats2["detected"] is True
    assert mock_det.call_count == 1  # No additional detector call
    assert stats2["det_ms"] == 0.0   # Zero det time
