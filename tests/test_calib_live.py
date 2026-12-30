"""Unit tests for live ArUco/ChArUco marker detection preview."""

import cv2
import numpy as np

from mlbodytracking.solve.cam_calib import detect_markers_preview


def test_detect_markers_preview_empty_frame():
    res = detect_markers_preview(np.zeros((240, 320, 3), dtype=np.uint8), mode="aruco")
    assert res["ids"] == []
    assert res["markers"] == []
    assert res["ready"] is False


def test_detect_markers_preview_finds_aruco_normalized():
    if not hasattr(cv2, "aruco"):
        return
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(dictionary, 2, 180)
    canvas = np.full((480, 640, 3), 255, dtype=np.uint8)
    m_bgr = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    canvas[150:330, 230:410] = m_bgr

    res = detect_markers_preview(canvas, mode="aruco")
    assert 2 in res["ids"]
    assert res["ready"] is True
    assert len(res["markers"]) == 1
    corners = res["markers"][0]["corners"]
    assert len(corners) == 4
    for x, y in corners:
        assert 0.0 <= x <= 1.0
        assert 0.0 <= y <= 1.0
