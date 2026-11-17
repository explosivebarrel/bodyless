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


def test_foot_trackers_get_harder_smoothing():
    """Feet/ankles must sit still: foot_min_cutoff_scale < 1 gives leg
    trackers a lower min_cutoff than hand trackers with the same config."""
    from mlbodytracking.filter.one_euro import OneEuroVec3, TrackerFilterSet
    from mlbodytracking.solve.skeleton import TrackerPose

    fs = TrackerFilterSet(min_cutoff=1.0, beta=0.02,
                          foot_min_cutoff_scale=0.4)
    assert fs._params("r_foot")[0] == 0.4
    assert fs._params("l_ankle")[0] == 0.4
    assert fs._params("hip") == (1.0, 0.02)
    assert fs._params("chest")[1] == 0.02

    # behavioral: same jitter input, stationary base — the foot channel
    # suppresses noise harder than the hand channel
    rng = np.random.default_rng(0)
    fs2 = TrackerFilterSet(min_cutoff=1.0, beta=0.02,
                           foot_min_cutoff_scale=0.4)
    foot_err, hand_err = [], []
    for i in range(120):
        t = i / 30.0
        jitter = rng.normal(0, 0.02)
        foot = fs2.apply([TrackerPose("r_foot", np.array([1.0 + jitter, 0, 0]),
                                      np.array([0, 0, 0, 1.0]))], t)
        hand = fs2.apply([TrackerPose("r_hand", np.array([1.0 + jitter, 0, 0]),
                                       np.array([0, 0, 0, 1.0]))], t)
        if i > 40:  # steady-state window
            foot_err.append(abs(foot[0].position[0] - 1.0))
            hand_err.append(abs(hand[0].position[0] - 1.0))
    assert np.mean(foot_err) < np.mean(hand_err)
