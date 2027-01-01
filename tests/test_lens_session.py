"""Unit tests for coverage-guided LensCalibrationSession."""

import numpy as np

from mlbodytracking.solve.lens_session import LensCalibrationSession, _board_signature


def test_board_signature_buckets_grid_and_scale():
    # Small board in top-left corner -> cell 0, far (area = 40*40 / (640*480) = 0.005)
    pts_tl = np.array([[10, 10], [50, 10], [50, 50], [10, 50]], dtype=np.float32)
    cx, cy, area, cell, bucket = _board_signature(pts_tl, 640, 480)
    assert cell == 0
    assert bucket == "far"
    assert 0.0 < cx < 0.33 and 0.0 < cy < 0.33

    # Large board in bottom-right corner -> cell 8, near (area >= 0.020)
    pts_br = np.array([[300, 200], [630, 200], [630, 470], [300, 470]], dtype=np.float32)
    cx2, cy2, area2, cell2, bucket2 = _board_signature(pts_br, 640, 480)
    assert cell2 == 8
    assert bucket2 == "near"
    assert area2 >= 0.020


def test_session_rejects_blank_and_blurry_frames():
    sess = LensCalibrationSession(slot=0, target_frames=12)
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    st = sess.add_frame(blank)
    assert st["accepted"] is False
    assert "blurry" in st["reason"]
    assert st["count"] == 0
    assert st["covered_cells"] == 0


def test_session_solve_requires_min_frames():
    sess = LensCalibrationSession(slot=0, target_frames=12)
    res = sess.solve(min_frames=8)
    assert "error" in res
    assert sess.pending_result is None
