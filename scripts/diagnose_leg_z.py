"""Per-joint z-noise diagnostic (docs/ROADMAP.md §2).

Replays footage clips through the real estimator and measures how much the
model's root-relative z (dz = joint z - hip-mid z) swings per frame, per joint
group. The solver unprojects every joint with Z_hip - dz*gain, so this dz IS
the leg-displacement error the user sees in the iso view.

Usage: python scripts/diagnose_leg_z.py [clip-substring] [--config path]
"""

import argparse
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mlbodytracking.config import AppConfig  # noqa: E402
from mlbodytracking.pose.rtmw3d import RTMW3D, resolve_precision  # noqa: E402

GROUPS = {
    "shoulders": (5, 6), "elbows": (7, 8), "wrists": (9, 10),
    "hips": (11, 12), "knees": (13, 14), "ankles": (15, 16),
    "heels": (19, 22), "toes": (17, 20),
}


def replay(path: str, estimator: RTMW3D, max_frames: int) -> dict:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return {"error": "cannot open"}
    ok_w, warm = cap.read()
    if ok_w:
        estimator.process(warm)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    dz = {name: [] for name in GROUPS}
    hip_z = []
    ankle2d = []
    n = 0
    while max_frames <= 0 or n < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        _, _, raw = estimator.process(frame)
        k3 = raw.get("keypoints")
        if k3 is None:
            continue
        zref = (k3[11][2] + k3[12][2]) / 2.0
        hip_z.append(zref)
        for name, idxs in GROUPS.items():
            dz[name].append([float(k3[i][2] - zref) for i in idxs])
        ankle2d.append([float(np.hypot(k3[15][0] - k3[11][0],
                                       k3[15][1] - k3[11][1])),
                        float(np.hypot(k3[16][0] - k3[12][0],
                                       k3[16][1] - k3[11][1]))])
    cap.release()
    return {"frames": len(hip_z), "dz": dz,
            "hip_z_std": float(np.std(hip_z)) if len(hip_z) > 1 else 0.0,
            "ankle2d_std_px": [float(np.std(a)) for a in
                               np.array(ankle2d).T] if ankle2d else [0, 0]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern", nargs="?", default="")
    ap.add_argument("--config", default="assets/test/actions_footage/config.json")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    config = AppConfig.load(args.config)
    pose_path, precision = resolve_precision(config.pose.model_path,
                                             config.pose.model_precision)
    estimator = RTMW3D(model_path=pose_path,
                       det_model_path=config.pose.det_model_path,
                       det_frequency=config.pose.det_frequency,
                       device=config.pose.device,
                       motion_gate_enabled=False,  # every frame for stats
                       precision=precision,
                       engine=config.pose.engine,
                       baked_decoder=config.pose.baked_decoder)

    videos = sorted(glob.glob("assets/test/actions_footage/*.mkv"))
    if args.pattern:
        videos = [v for v in videos if args.pattern in v]

    print(f"{'clip':40} {'group':10} {'|dz| p50':>9} {'p95':>7} {'max':>7} "
          f"{'std':>7}  (meters, relative to hip-mid z)")
    for v in videos:
        res = replay(v, estimator, args.max_frames)
        if "error" in res:
            print(f"{os.path.basename(v)[:40]:40} {res['error']}")
            continue
        name = os.path.basename(v)[:40]
        print(f"{name:40} hip_z_std {res['hip_z_std']:.3f}  "
              f"ankle2d_std {res['ankle2d_std_px'][0]:.1f}/"
              f"{res['ankle2d_std_px'][1]:.1f} px")
        for group, vals in res["dz"].items():
            arr = np.abs(np.array(vals))
            if arr.size == 0:
                continue
            print(f"{'':40} {group:10} {np.percentile(arr, 50):9.3f} "
                  f"{np.percentile(arr, 95):7.3f} {arr.max():7.3f} "
                  f"{arr.std():7.3f}")


if __name__ == "__main__":
    main()
