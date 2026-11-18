"""Offline footage replay: run the real pipeline against recorded clips.

Purpose: test solve/filter/OSC changes without driving the physical camera
(phone + scrcpy + OBS chain) — recorded clips in assets/test/actions_footage
cover the motions that historically broke depth (arms, walking, sitting).

Examples:
    python scripts/run_footage.py                     # all clips, stats only
    python scripts/run_footage.py jumping_on_place    # one clip by substring
    python scripts/run_footage.py --send-osc hands_wide  # also send to VRChat
"""

import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

from mlbodytracking.config import AppConfig
from mlbodytracking.filter.one_euro import TrackerFilterSet
from mlbodytracking.output.osc import OSCTrackerSender
from mlbodytracking.pose.rtmw3d import RTMW3D, resolve_precision
from mlbodytracking.solve.skeleton import SkeletonSolver


def replay_video(path: str, estimator: RTMW3D, pipeline, solver: SkeletonSolver,
                 filters, max_frames: int) -> dict:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return {"error": "cannot open"}
    # warmup on the first frame: the very first det+pose calls pay ORT/CUDA
    # compile cost that would poison this clip's infer_ms_mean
    ok_w, warm = cap.read()
    if ok_w:
        estimator.process(warm)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    # per-clip isolation: depth/filter history from the previous clip must
    # not leak into this clip's stability numbers
    solver.reset()
    if filters is not None:
        filters.reset()
    stats = {"frames": 0, "detected": 0, "sent": 0, "low_score": 0,
             "infer_ms": [], "body_score": [], "hip": [],
             "z_out": [],
             "foot_yaw": {"r_foot": [], "l_foot": []},
             "foot_pos": {"r_foot": [], "l_foot": []}}
    t = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if stats["frames"] >= max_frames > 0:
            break
        stats["frames"] += 1
        annotated, st, obs = estimator.process(frame)
        stats["infer_ms"].append(st["infer_ms"])
        if obs.keypoints is None and obs.world_pts is None:
            continue
        stats["detected"] += 1
        st["body_score"] = st.get("body_score") or 0.0
        trackers = pipeline.process(obs, st)
        z_out = getattr(solver, "_z_out", None)
        stats["z_out"].append(None if z_out is None else float(z_out))
        gate = st.get("gate", "sent")
        stats[gate] += 1
        stats["body_score"].append(st.get("body_score") or 0.0)
        stats["hip"].append(tuple(np.round(trackers[0].position, 3)))
        for tr in trackers:
            if tr.name in stats["foot_yaw"]:
                stats["foot_yaw"][tr.name].append(float(
                    R.from_quat(tr.quat_xyzw).as_euler("xyz", degrees=True)[1]))
            if tr.name in stats["foot_pos"]:
                stats["foot_pos"][tr.name].append(
                    (round(tr.position[0], 3), round(tr.position[1], 3),
                     round(tr.position[2], 3)))
    cap.release()
    fps = stats["frames"] / max(time.time() - t, 1e-6)
    yaw_stds = [np.std(v) for v in stats["foot_yaw"].values() if len(v) > 1]
    out = {"path": path, **{k: v for k, v in stats.items()
                            if not isinstance(v, (list, dict))},
           "replay_fps": round(fps, 1)}
    if stats["infer_ms"]:
        out["infer_ms_mean"] = round(float(np.mean(stats["infer_ms"])), 1)
    if stats["body_score"]:
        out["body_score_mean"] = round(float(np.mean(stats["body_score"])), 3)
        out["body_score_min"] = round(float(np.min(stats["body_score"])), 3)
    if stats["hip"]:
        hip = np.array(stats["hip"])
        out["hip_xyz_mean"] = [round(v, 3) for v in hip.mean(axis=0)]
        # per-axis std: z = depth stability (the artifact), y includes real
        # sit/stand motion — do not mix them into one number
        out["hip_x_std_m"] = round(float(hip[:, 0].std()), 3)
        out["hip_y_std_m"] = round(float(hip[:, 1].std()), 3)
        out["hip_z_std_m"] = round(float(hip[:, 2].std()), 3)
    if yaw_stds:
        out["foot_yaw_std_deg"] = round(float(max(yaw_stds)), 1)
    if stats["z_out"]:
        zs = [v for v in stats["z_out"] if v is not None]
        out["solver_z_std"] = round(float(np.std(zs)), 3) if zs else None
    pos_stds = [np.std(np.array(v), axis=0).max()
                for v in stats["foot_pos"].values() if len(v) > 1]
    if pos_stds:
        out["foot_pos_std_m"] = round(float(max(pos_stds)), 3)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pattern", nargs="?", default="assets/test/actions_footage",
                    help="video file, substring filter, or directory")
    ap.add_argument("--send-osc", action="store_true",
                    help="send trackers to VRChat while replaying")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="cap frames per video (0 = all)")
    ap.add_argument("--config",
                    default="assets/test/actions_footage/config.json",
                    help="config to replay with; defaults to the footage "
                    "test config next to the clips (the live config would "
                    "drag personal calibration into the test)")
    args = ap.parse_args()

    if os.path.exists(args.config):
        config = AppConfig.load(args.config)
        print(f"config: {args.config}")
    else:
        config = AppConfig.load()
        print(f"config: LIVE (no test config at {args.config})")
    if config.pose.enabled and not glob.glob(config.pose.model_path):
        sys.exit(f"pose model not found: {config.pose.model_path}")

    if config.pose.detector == "multihmr":
        from mlbodytracking.pose.multihmr import MultiHMRDetector
        estimator = MultiHMRDetector(engine=config.pose.detector_engine,
                                     variant=config.pose.mhmr_variant)
        pose_path = config.pose.model_path
        precision = config.pose.model_precision
    elif config.pose.detector == "instanthmr":
        from mlbodytracking.pose.instanthmr import InstantHMRDetector
        estimator = InstantHMRDetector(
            device=config.pose.detector_engine
            if config.pose.detector_engine in ("cuda", "tensorrt") else "cuda",
            fov_deg=config.solve.fov_deg, fit=config.pose.ihmr_fit)
    else:
        pose_path, precision = resolve_precision(config.pose.model_path,
                                                 config.pose.model_precision)
        estimator = RTMW3D(model_path=pose_path,
                           det_model_path=config.pose.det_model_path,
                           det_frequency=config.pose.det_frequency,
                           device=config.pose.device,
                           kpt_thr=config.pose.kpt_thr,
                           motion_gate_enabled=config.pose.motion_gate_enabled,
                           motion_gate_frac=config.pose.motion_gate_frac,
                           motion_gate_force=config.pose.motion_gate_force,
                           precision=precision,
                           baked_decoder=config.pose.baked_decoder)
    from mlbodytracking.solve.strategies import build_solver
    solver = build_solver(config.solve, config.anthro,
                          config.solve.strategy)
    solver.apply_config(config.solve)
    solver.torso_len_m = config.anthro.segments_m.get("torso_len")
    solver.segments_m = dict(config.anthro.segments_m)
    filters = TrackerFilterSet(min_cutoff=config.filt.min_cutoff,
                               beta=config.filt.beta,
                               rot_base_alpha=config.filt.rot_alpha,
                               foot_min_cutoff_scale=config.filt.foot_min_cutoff_scale,
                               foot_beta_scale=config.filt.foot_beta_scale) \
        if config.filt.enabled else None
    sender = OSCTrackerSender(config.osc.ip, config.osc.port) \
        if args.send_osc else None
    from mlbodytracking.solve.pipeline import Pipeline
    from mlbodytracking.solve.predict import PosePredictor
    pipeline = Pipeline(solver=solver, filters=filters,
                        predictor=PosePredictor(), sender=sender,
                        config=config)

    if args.pattern.endswith((".mkv", ".mp4", ".avi")):
        videos = [args.pattern]
    elif os.path.isdir(args.pattern):
        videos = sorted(glob.glob(f"{args.pattern}/*.mkv"))
    else:
        # substring against the default footage dir
        videos = [v for v in sorted(glob.glob("assets/test/actions_footage/*.mkv"))
                  if args.pattern in v]
    if not videos:
        sys.exit(f"no videos matched: {args.pattern}")

    for v in videos:
        res = replay_video(v, estimator, pipeline, solver, filters,
                           args.max_frames)
        print(res)


if __name__ == "__main__":
    main()
