"""Detailed end-to-end pipeline profiler.

Measures the exact latency of every single pipeline stage:
- Capture / decode handoff
- 2D Person Detection (YOLOX)
- 3D Pose / Mesh Regression (RTMW3D / InstantHMR)
- 3D Skeleton & Rig Solving
- Filtering (OneEuro)
- Extrapolation / Prediction
- Output formatting & sending (OSC / SlimeVR / SteamVR)

Usage:
    python scripts/profile_pipeline.py
    python scripts/profile_pipeline.py --detector rtmw3d --frames 60
    python scripts/profile_pipeline.py --footage assets/test/actions_footage/jumping_on_place.mkv
"""

import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from mlbodytracking.config import AppConfig
from mlbodytracking.filter.one_euro import TrackerFilterSet
from mlbodytracking.output.osc import OSCTrackerSender
from mlbodytracking.solve.contracts import Observation
from mlbodytracking.solve.pipeline import Pipeline
from mlbodytracking.solve.predict import PosePredictor
from mlbodytracking.solve.strategies import build_solver


def profile(footage_path: str, detector_name: str, engine: str, n_frames: int):
    print("=" * 85)
    print(f"MLBodyTracking Pipeline Profiler")
    print(f"Detector: {detector_name.upper()} ({engine}) | Footage: {os.path.basename(footage_path)}")
    print(f"Analyzing {n_frames} frames...")
    print("=" * 85)

    config = AppConfig.load()
    config.pose.detector = detector_name
    config.pose.detector_engine = engine

    # Load detector
    print(f"[*] Initializing detector '{detector_name}'...")
    t_load = time.perf_counter()
    if detector_name == "instanthmr":
        from mlbodytracking.pose.instanthmr import InstantHMRDetector
        detector = InstantHMRDetector(
            device=engine if engine in ("cuda", "tensorrt") else "cuda",
            fov_deg=config.solve.fov_deg,
            fit=config.pose.ihmr_fit)
        strategy = "mesh"
    elif detector_name == "multihmr":
        from mlbodytracking.pose.multihmr import MultiHMRDetector
        detector = MultiHMRDetector(
            engine=engine,
            variant=config.pose.mhmr_variant,
            fov_deg=config.solve.fov_deg)
        strategy = "mesh"
    else:
        from mlbodytracking.pose.rtmw3d import RTMW3D, resolve_precision
        pose_path, prec = resolve_precision(config.pose.model_path, config.pose.model_precision)
        detector = RTMW3D(
            model_path=pose_path,
            det_model_path=config.pose.det_model_path,
            det_frequency=config.pose.det_frequency,
            device=config.pose.device,
            kpt_thr=config.pose.kpt_thr,
            precision=prec,
            engine=engine)
        strategy = "keypoint_dz"

    print(f"[+] Detector loaded in {time.perf_counter() - t_load:.2f}s")

    solver = build_solver(config.solve, config.anthro, strategy, getattr(config, "rig", None))
    filters = TrackerFilterSet(
        min_cutoff=config.filt.min_cutoff,
        beta=config.filt.beta,
        rot_base_alpha=config.filt.rot_alpha) if config.filt.enabled else None
    predictor = PosePredictor()
    sender = OSCTrackerSender(config.osc.ip, config.osc.port, send_head=config.osc.send_head) if config.osc.enabled else None

    pipeline = Pipeline(
        solver=solver, filters=filters, predictor=predictor,
        sender=sender, config=config)

    cap = cv2.VideoCapture(footage_path)
    if not cap.isOpened():
        print(f"[-] Error: Could not open video file '{footage_path}'")
        return

    # Warmup 3 frames
    for _ in range(3):
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
        detector.process(frame, draw=False)

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # Metrics storage
    stages = {
        "Capture read": [],
        "2D Det (YOLOX)": [],
        "3D Pose / Mesh": [],
        "Detector Total": [],
        "Solve (Rig/Skel)": [],
        "Filter (OneEuro)": [],
        "Prediction": [],
        "OSC Send": [],
        "Total Pipeline": [],
    }

    processed = 0
    while processed < n_frames:
        t_cap = time.perf_counter()
        ret, frame = cap.read()
        cap_ms = (time.perf_counter() - t_cap) * 1000.0
        if not ret:
            # loop video
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
            if not ret:
                break

        t_start = time.perf_counter()
        annotated, stats, obs = detector.process(frame, draw=False)
        det_total_ms = stats.get("infer_ms", (time.perf_counter() - t_start) * 1000.0)

        # Pipeline stages
        trackers = pipeline.process(obs, stats)
        total_pipe_ms = (time.perf_counter() - t_start) * 1000.0

        stages["Capture read"].append(cap_ms)
        stages["2D Det (YOLOX)"].append(stats.get("det_ms", 0.0))
        stages["3D Pose / Mesh"].append(stats.get("pose_ms", det_total_ms))
        stages["Detector Total"].append(det_total_ms)
        stages["Solve (Rig/Skel)"].append(stats.get("solve_ms", 0.0))
        stages["Filter (OneEuro)"].append(stats.get("filt_ms", 0.0))
        stages["Prediction"].append(stats.get("pred_us", 0.0) / 1000.0)
        stages["OSC Send"].append(stats.get("osc_ms", 0.0) if stats.get("osc_ms") is not None else 0.0)
        stages["Total Pipeline"].append(total_pipe_ms)

        processed += 1

    cap.release()

    # Print summary table
    print()
    print("-" * 88)
    print(f"{'STAGE':<26} | {'MEAN':>8} | {'P50':>8} | {'P90':>8} | {'P99':>8} | {'MIN':>7} | {'MAX':>7} | {'% TOTAL':>7}")
    print("-" * 88)

    total_mean = np.mean(stages["Total Pipeline"]) if stages["Total Pipeline"] else 1.0

    for name, vals in stages.items():
        if not vals or np.all(np.array(vals) == 0):
            continue
        arr = np.array(vals)
        mean_v = float(np.mean(arr))
        p50_v = float(np.percentile(arr, 50))
        p90_v = float(np.percentile(arr, 90))
        p99_v = float(np.percentile(arr, 99))
        min_v = float(np.min(arr))
        max_v = float(np.max(arr))
        pct = (mean_v / total_mean) * 100.0 if name != "Total Pipeline" and total_mean > 0 else 100.0

        is_total = (name == "Total Pipeline")
        prefix = ">> " if is_total else "   "
        line = f"{prefix + name:<26} | {mean_v:>7.2f}m | {p50_v:>7.2f}m | {p90_v:>7.2f}m | {p99_v:>7.2f}m | {min_v:>6.2f}m | {max_v:>6.2f}m | {pct:>6.1f}%"
        if is_total:
            print("-" * 88)
        print(line)

    print("=" * 88)
    effective_fps = 1000.0 / total_mean if total_mean > 0 else 0
    print(f"Effective Pipeline Throughput: {effective_fps:.1f} FPS (Frame time: {total_mean:.1f} ms)")
    print("=" * 88)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Profile MLBodyTracking pipeline")
    parser.add_argument("--detector", default="instanthmr", choices=["instanthmr", "rtmw3d", "multihmr"])
    parser.add_argument("--engine", default="tensorrt")
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--footage", default="")
    args = parser.parse_args()

    footage = args.footage
    if not footage:
        candidates = glob.glob("assets/test/actions_footage/*.mkv")
        footage = candidates[0] if candidates else "../InstantHMR/assets/demo_desktop.gif"

    profile(footage, args.detector, args.engine, args.frames)
