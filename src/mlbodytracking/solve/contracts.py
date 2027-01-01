"""Contracts for the mocap-style detector/solver split.

A Detector turns a camera frame into an Observation; a SolverStrategy turns
an Observation into tracker poses. The two are independently switchable
(factory in solve/strategies.py) — the whole downstream (One Euro, predictor,
OSC/SlimeVR/SteamVR, ground constraint) only knows list[TrackerPose].
"""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

# required tracker names, in OSC index order (hip=1 .. l_knee=6); ankles ride
# only to SlimeVR/SteamVR (VRChat OSC has no ankle role)
TRACKER_NAMES = ("hip", "chest", "r_foot", "l_foot", "r_knee", "l_knee",
                 "r_ankle", "l_ankle")


@dataclass
class Observation:
    """Everything a solver strategy may need from one detector frame.

    k2d: (N,2) keypoints in original-image pixels (COCO-WholeBody order for
        the rtmw3d detector).
    z_rel: (N,) root-relative depth in meters — detector-specific; None for
        detectors that output metric world points directly.
    scores: (N,) per-keypoint confidence 0-1.
    world_pts: (133,3) metric camera-space points in the COCO-WholeBody
        slot layout (5/6 shoulders, 11/12 hips, 13/14 knees, 15/16
        ankles), OpenCV Y-down, metres — mesh/depth detectors set this
        instead of z_rel; MeshSolver consumes it source-agnostically.
    """
    keypoints: np.ndarray | None = None      # (N,3) crop px xy + z-rel m
    k2d: np.ndarray | None = None            # (N,2) image px
    scores: np.ndarray | None = None         # (N,)
    world_pts: np.ndarray | None = None      # (133,3) metric COCO slots
    frame_w: int = 0
    frame_h: int = 0
    frame_ts: float | None = None            # wall clock from the source

    @property
    def body_score(self) -> float | None:
        """Mean confidence over the body joints the pipeline actually uses
        (face/hands drag the 133-landmark mean to useless levels)."""
        if self.scores is None:
            return None
        idx = [5, 6, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
        return float(np.mean(self.scores[idx]))


@runtime_checkable
class SolverStrategy(Protocol):
    """Protocol every solver strategy implements."""

    name: str
    last_metric: np.ndarray | None   # (N,3) metric points for calib/SteamVR

    def solve_obs(self, obs: Observation) -> list:
        ...

    def reset(self) -> None:
        ...

    def apply_config(self, cfg) -> None:
        """Apply a SolveConfig live; must invalidate learned history when
        geometry/depth params changed."""
        ...


@runtime_checkable
class PoseEstimator(Protocol):
    """Protocol implemented by detectors (RTMW3D, MultiHMRDetector, InstantHMRDetector)."""

    def process(self, frame: np.ndarray,
                draw: bool = True,
                slot: int = 0) -> tuple[np.ndarray | None, dict, Observation | None]:
        ...


@runtime_checkable
class BatchPoseEstimator(PoseEstimator, Protocol):
    """Optional extension for estimators supporting batched multi-camera inference."""

    def process_batch(
        self,
        frames: dict[int, np.ndarray],
        draw: bool = True,
    ) -> dict[int, tuple[np.ndarray | None, dict, Observation | None]]:
        ...


@runtime_checkable
class TrackerSender(Protocol):
    """Protocol for output senders (OSCTrackerSender, SteamVRDriver, SlimeVRFeeder, VMT, OpenVRNative)."""

    def send(self, trackers: list) -> None:
        ...
