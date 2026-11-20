"""Unit tests: VRChat Euler (Z→X→Y degrees) round-trip and chirality."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from mlbodytracking.output.osc import quat_to_vrc_euler


@pytest.mark.parametrize("seed", range(20))
def test_euler_round_trip(seed):
    rng = np.random.default_rng(seed)
    q = R.from_euler("xyz", rng.uniform(-170, 170, size=3), degrees=True).as_quat()
    e = quat_to_vrc_euler(q)
    # e is [x (pitch), y (yaw), z (roll)]. Unity applies Z then X then Y:
    rebuilt = (R.from_euler("y", e[1], degrees=True) *
               R.from_euler("x", e[0], degrees=True) *
               R.from_euler("z", e[2], degrees=True)).as_quat()
    # quats are double-covered: equal up to sign
    assert np.allclose(rebuilt, q, atol=1e-6) or np.allclose(rebuilt, -q, atol=1e-6)


def test_known_yaw():
    # 90 degrees of yaw (around Y) must come out as y_deg = ±90, x=z=0
    q = R.from_euler("y", 90, degrees=True).as_quat()
    x, y, z = quat_to_vrc_euler(q)
    assert abs(x) < 1e-6 and abs(z) < 1e-6
    assert abs(abs(y) - 90) < 1e-6


def test_known_pitch():
    q = R.from_euler("x", 30, degrees=True).as_quat()
    x, y, z = quat_to_vrc_euler(q)
    assert abs(x - 30) < 1e-6 or abs(x + 30) < 1e-6
    assert abs(y) < 1e-6 and abs(z) < 1e-6
