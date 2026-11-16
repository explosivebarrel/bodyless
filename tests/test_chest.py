"""Chest tracker placement: sternum, not the lower abdomen (user-reported bug:
chest was 10 cm above the hips — a 0.25 torso ratio placed it on the belly)."""

import numpy as np

from mlbodytracking.solve.skeleton import SkeletonSolver
from tests.test_skeleton import synthetic_standing_person


def test_chest_sits_at_sternum():
    k3, k2, w, h, _ = synthetic_standing_person()
    solver = SkeletonSolver(camera_height_m=1.2, hip_height_m=1.0,
                            user_height_m=1.75)
    t = {x.name: x for x in solver.solve(k3, k2, w, h)}

    torso_top = 1.0 + 0.28 * 1.75          # shoulder height in the synthetic
    torso_len = torso_top - 1.0            # hip -> shoulder vertical span
    chest_frac = (t["chest"].position[1] - 1.0) / torso_len
    # sternum zone: 55..75% up the torso (was 0.25 = belly)
    assert 0.55 < chest_frac < 0.75, chest_frac

    # and strictly between hips and shoulders
    assert 1.0 < t["chest"].position[1] < torso_top
