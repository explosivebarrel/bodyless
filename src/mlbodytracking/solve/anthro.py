"""Body anthropometry: T-pose measurement, height normalization, priors.

The T-pose snapshot is a metric skeleton (world points from the solver).
Raw segment lengths are measured, the implied total height is reconstructed
from Drillis-Contini body fractions, and every segment is scaled so the
profile matches the user's real height:

    shoulder line at 0.818*H, hip joints at 0.530*H
    -> ankle_y + shin + thigh + torso = 0.818 * H
    -> H_implied = that sum / 0.818
    -> scale = user_height_m / H_implied

Depth errors cancel in this step: all segments scale uniformly with the
(possibly wrong) camera distance, so the RATIOS are depth-independent.
"""

import numpy as np

SEGMENT_NAMES = ["torso_len", "shoulder_w", "hip_w", "leg", "thigh", "shin",
                 "foot_len", "upper_arm", "forearm"]

HEAD_OVER_SHOULDER = 0.182   # shoulder line at 0.818*H (Drillis-Contini)
NOSE_GAP_TO_TOP = 0.095      # nose sits ~0.095*H below the head top


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _mid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a + b) / 2.0


def _slot_ok(pts: np.ndarray, *idxs: int) -> bool:
    """Mesh detectors fill only the slots they have — unmapped joints stay
    (0, 0, 0). A segment touching a zero slot is not measurable."""
    return all(np.linalg.norm(pts[i]) > 1e-6 for i in idxs)


def validate_tpose(pts: np.ndarray) -> dict | None:
    """Return {"error": ...} if the skeleton is not a plausible T-pose
    (arms horizontal, spread outward from the shoulders), else None.
    Arms without wrist slots (some mesh detectors) skip the check."""
    errors = []
    for sh_i, wr_i in ((5, 9), (6, 10)):
        if not _slot_ok(pts, sh_i, wr_i):
            continue
        sh, wr = pts[sh_i], pts[wr_i]
        dy = abs(float(wr[1] - sh[1]))
        if dy > 0.15:
            side = "left" if sh_i == 5 else "right"
            errors.append(f"{side} arm not horizontal "
                          f"(wrist {dy:.2f} m off shoulder line)")
    if errors:
        return {"error": "not a T-pose: " + "; ".join(errors)}
    return None


def measure_from_tpose(pts: np.ndarray, user_height_m: float) -> dict:
    """pts: (133,3) world-space median skeleton in T-pose.
    Returns {"segments": {...meters...}, "scale", "h_implied"} or
    {"error": ...}. Segments whose slots the current detector does not
    emit (mesh models: no separate heel, etc.) fall back to the priors
    instead of poisoning the profile with zeros."""
    fail = validate_tpose(pts)
    if fail:
        return fail

    shoulder_mid = _mid(pts[5], pts[6])
    hip_mid = _mid(pts[11], pts[12])
    prior = priors(user_height_m)
    def _foot_len(heel_i: int, big_i: int, small_i: int) -> float | None:
        if not _slot_ok(pts, heel_i, big_i):
            return None
        toe = _mid(pts[big_i], pts[small_i]) if _slot_ok(pts, small_i) else pts[big_i]
        return _dist(pts[heel_i], toe)

    foot_vals = [v for v in (_foot_len(19, 17, 18), _foot_len(22, 20, 21)) if v is not None]

    seg = {
        "torso_len": _dist(shoulder_mid, hip_mid),
        "shoulder_w": _dist(pts[5], pts[6]),
        "hip_w": _dist(pts[11], pts[12]),
        "leg": _dist(hip_mid, (pts[15] + pts[16]) / 2.0),
        "upper_arm": ( _dist(pts[5], pts[7]) + _dist(pts[6], pts[8])) / 2.0,
        "forearm": (_dist(pts[7], pts[9]) + _dist(pts[8], pts[10])) / 2.0,
        "thigh": (_dist(pts[11], pts[13]) + _dist(pts[12], pts[14])) / 2.0,
        "shin": (_dist(pts[13], pts[15]) + _dist(pts[14], pts[16])) / 2.0,
        "foot_len": (sum(foot_vals) / len(foot_vals)) if foot_vals else prior["foot_len"],
    }
    # zero-slot guards (values from unmapped joints are 0-distance garbage)
    if not _slot_ok(pts, 7, 8):
        seg["upper_arm"] = prior["upper_arm"]
    if not _slot_ok(pts, 7, 8, 9, 10):
        seg["forearm"] = prior["forearm"]

    # In standard biomechanics (Drillis-Contini):
    # shoulder line sits at 0.818*H, ankle joint sits at ~0.039*H.
    # The anatomical span from ankle to shoulder (shin + thigh + torso) is 0.779*H.
    measured_span = seg["shin"] + seg["thigh"] + seg["torso_len"]
    h_implied = measured_span / 0.779
    scale = user_height_m / h_implied if h_implied > 0.3 else 1.0

    nose_over_shoulder = pts[0][1] - shoulder_mid[1]
    segments = {k: round(v * scale, 4) for k, v in seg.items()}

    # Sanity guard: torso_len and foot_len must remain within plausible human bounds
    # so noisy/partial detections cannot poison depth estimation or saved profiles.
    min_torso = round(0.22 * user_height_m, 4)
    max_torso = round(0.36 * user_height_m, 4)
    segments["torso_len"] = float(np.clip(segments["torso_len"], min_torso, max_torso))
    min_foot = round(0.10 * user_height_m, 4)
    max_foot = round(0.22 * user_height_m, 4)
    segments["foot_len"] = float(np.clip(segments["foot_len"], min_foot, max_foot))

    return {"segments": segments, "scale": round(scale, 4),
            "h_implied_m": round(h_implied, 3),
            "nose_over_shoulder_m": round(float(nose_over_shoulder), 3)}


def priors(user_height_m: float) -> dict:
    """Drillis-Contini style segment priors from total height."""
    h = user_height_m
    return {
        "torso_len": round(0.288 * h, 4),
        "shoulder_w": round(0.259 * h, 4),
        "hip_w": round(0.155 * h, 4),
        "leg": round(0.485 * h, 4),
        "thigh": round(0.245 * h, 4),
        "shin": round(0.246 * h, 4),
        "foot_len": round(0.152 * h, 4),
        "upper_arm": round(0.186 * h, 4),
        "forearm": round(0.146 * h, 4),
    }


def apply_to_solver(solver, segments: dict) -> None:
    """Feed measured/manual segments into the solver: they drive the
    multi-segment depth vote and chest placement."""
    solver.segments_m = dict(segments)
    if segments.get("torso_len"):
        solver.torso_len_m = float(segments["torso_len"])


def measure_from_frames(frames: list[np.ndarray],
                        user_height_m: float) -> dict:
    """Median skeleton over collected T-pose frames -> measurement."""
    if not frames:
        return {"error": "no valid frames collected "
                         "(no person / low body_score during collection)"}
    median_pts = np.median(np.stack(frames), axis=0)
    return measure_from_tpose(median_pts, user_height_m)
