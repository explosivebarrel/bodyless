"""UI capability contract — the single source of truth for what exists.

The backend serves GET /api/config/capabilities and the frontend renders
its selects/branches from it instead of hardcoding lists that rot (the
detector-switch 400 lived exactly in such a drift). The detector-endpoint
engine validation imports the same vocabularies, so the contract and the
validation cannot diverge.
"""

from mlbodytracking.pose.multihmr import MHMR_VARIANTS

DETECTOR_ENGINES = {
    "rtmw3d": ("cuda", "tensorrt", "pytorch", "onnx"),
    "multihmr": ("pytorch", "onnx", "tensorrt"),
    "instanthmr": ("cuda", "tensorrt"),
    "nlf": ("pytorch", "torchscript"),
}
DEFAULT_ENGINE = {"rtmw3d": "cuda", "multihmr": "pytorch",
                  "instanthmr": "cuda", "nlf": "pytorch"}
MESH_DETECTORS = ("multihmr", "instanthmr", "nlf")
IHMR_VARIANTS = ("nano", "tiny", "small", "medium")
IHMR_POSE_FILTERS = ("off", "one-euro", "alpha-beta")
SOLVER_STRATEGIES = ("keypoint_dz", "kinematic", "mesh")


def capabilities() -> dict:
    detectors = {}
    for name, eng in DETECTOR_ENGINES.items():
        d = {"engines": list(eng), "default_engine": DEFAULT_ENGINE[name],
             "strategy": "mesh" if name in MESH_DETECTORS
             else "keypoint_dz",
             "has_pose_model_block": name == "rtmw3d"}
        if name == "multihmr":
            d["variants"] = sorted(MHMR_VARIANTS)
        if name == "instanthmr":
            d["variants"] = list(IHMR_VARIANTS)
            d["fit_options"] = [0, 1, 2]
            d["pose_filter_options"] = list(IHMR_POSE_FILTERS)
            d["det_precisions"] = ["fp16", "fp32"]
            d["det_cadence_modes"] = ["periodic", "loss_only"]
            d["det_intervals_s"] = [0.5, 1.0, 2.0, 3.0, 5.0]
        detectors[name] = d
    from mlbodytracking.hardware import get_gpu_devices
    return {
        "detectors": detectors,
        "solver_strategies": list(SOLVER_STRATEGIES),
        "pose_precisions": ["fp32", "fp16"],
        "pose_engines": ["cuda", "tensorrt"],
        "depth_modes": ["body_size", "ground", "fixed"],
        "motion": {
            "predict_methods": ["none", "linear_ema", "damped_taylor", "kalman"],
            "interp_methods": ["hermite_slerp", "dead_reckoning", "lerp"],
            "rates_hz": [0, 60, 72, 90, 120, 144],
        },
        "devices": get_gpu_devices(include_live=False),
    }
