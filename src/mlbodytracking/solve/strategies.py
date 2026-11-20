"""Solver strategy factory: builds a SolverStrategy from config by name.

Strategies are independent ways to turn an Observation into trackers:
- keypoint_dz — SkeletonSolver: keypoint dz + multi-segment depth voting
  (the original pipeline);
- kinematic — solve/kinematic.py: 2D + anthropometric IK, model z as a weak
  prior (mocap-style).

Live switching: build_solver() rebuilds the strategy object; the caller
swaps runtime["solver"] + pipeline.solver (same pattern as the model hot
swap).
"""

import logging

from mlbodytracking.solve.contracts import SolverStrategy

log = logging.getLogger(__name__)


def build_solver(cfg_solve, anthro, strategy: str, rig_cfg=None) -> SolverStrategy:
    """cfg_solve: SolveConfig; anthro: AnthroConfig (segments/height); rig_cfg: RigConfig."""
    from mlbodytracking.solve.skeleton import SkeletonSolver

    if strategy == "keypoint_dz":
        solver = SkeletonSolver(
            ground_constraint=getattr(cfg_solve, "ground_constraint", True),
            rig_config=rig_cfg)
        solver.apply_config(cfg_solve)
        solver.torso_len_m = anthro.segments_m.get("torso_len")
        solver.segments_m = dict(anthro.segments_m)
        return solver
    if strategy == "kinematic":
        from mlbodytracking.solve.kinematic import KinematicSolver
        return KinematicSolver.from_config(cfg_solve, anthro, rig_config=rig_cfg)
    if strategy == "mesh":
        from mlbodytracking.solve.mesh_solver import MeshSolver
        return MeshSolver.from_config(cfg_solve, anthro, rig_cfg=rig_cfg)
    raise ValueError(f"unknown solver strategy {strategy!r} "
                     f"(known: {sorted(known_strategies())})")


def known_strategies() -> list[str]:
    return ["keypoint_dz", "kinematic", "mesh"]
