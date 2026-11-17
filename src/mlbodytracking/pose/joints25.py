"""Lightweight preview drawing: the 25 main body joints of the 133-keypoint
COCO-Wholebody layout (0-17 body, 18-24 feet). rtmlib's draw_skeleton walks
all 133 points and ~150 edges in pure Python every frame — 10x more work than
this fixed edge list, and the face/hand points are unreadable noise anyway.
"""

import cv2
import numpy as np

# COCO-17 body edges + torso; feet points draw as circles only
EDGES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8),
         (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
         (12, 14), (14, 16)]

COLOR = (0, 200, 0)


def draw_body_skeleton(img: np.ndarray, kpt2d: np.ndarray,
                       scores: np.ndarray, thr: float = 0.5) -> np.ndarray:
    """kpt2d (133,2) image px, scores (133,) — draws onto img in place."""
    for a, b in EDGES:
        if scores[a] >= thr and scores[b] >= thr:
            pa = tuple(np.round(kpt2d[a]).astype(int))
            pb = tuple(np.round(kpt2d[b]).astype(int))
            cv2.line(img, pa, pb, COLOR, 2, cv2.LINE_AA)
    for i in range(25):
        if scores[i] >= thr:
            cv2.circle(img, tuple(np.round(kpt2d[i]).astype(int)), 3,
                       COLOR, -1, cv2.LINE_AA)
    return img
