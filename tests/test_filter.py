"""One Euro filter behaviour: kills rest jitter, keeps fast moves snappy."""

import numpy as np

from mlbodytracking.filter.one_euro import OneEuroVec3, TrackerFilterSet
from mlbodytracking.solve.skeleton import TrackerPose


def test_rest_jitter_is_filtered():
    f = OneEuroVec3(min_cutoff=1.0, beta=0.02)
    rng = np.random.default_rng(0)
    t = 0.0
    raw, out = [], []
    for _ in range(200):
        t += 1 / 30
        true_pos = np.array([0.0, 1.0, 0.0])
        noisy = true_pos + rng.normal(0, 0.03, 3)  # 3 cm jitter
        filtered = f.filter(noisy, t)
        raw.append(np.linalg.norm(noisy - true_pos))
        out.append(np.linalg.norm(filtered - true_pos))
    assert np.mean(out) < np.mean(raw) * 0.5


def test_fast_step_not_lagged_forever():
    f = OneEuroVec3(min_cutoff=1.0, beta=0.05)
    t = 0.0
    for _ in range(30):
        t += 1 / 30
        f.filter(np.array([0.0, 1.0, 0.0]), t)
    # teleport 1 m: filter must mostly converge within ~0.5 s (15 frames)
    for _ in range(15):
        t += 1 / 30
        out = f.filter(np.array([1.0, 1.0, 0.0]), t)
    assert np.linalg.norm(out - np.array([1.0, 1.0, 0.0])) < 0.2


def test_tracker_filter_set_shapes():
    fs = TrackerFilterSet()
    tr = TrackerPose("hip", np.array([0.0, 1.0, 0.0]),
                     np.array([0.0, 0.0, 0.0, 1.0]))
    out = fs.apply([tr], 1.0)
    assert len(out) == 1
    assert np.isfinite(out[0].position).all()
    assert abs(np.linalg.norm(out[0].quat_xyzw) - 1.0) < 1e-6
