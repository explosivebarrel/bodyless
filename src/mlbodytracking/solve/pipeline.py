"""Single orchestration point for the post-inference stages.

solve -> filter -> predict -> gate -> outputs (OSC/SteamVR/SlimeVR) ->
telemetry + anthropometry collection. Used by BOTH the live frame_hook and
the offline footage replay so the regression harness exercises the same
pipeline as production (the two used to drift: replay missed foot filter
scales, calibrated segments, the predictor).

All components are optional/duck-typed; None disables the stage (offline
replay passes sender=None etc.). Config is read through `runtime["config"]`
when a runtime dict is provided (live: reload swaps the object) or through
the frozen config passed at construction (offline).
"""

import logging
import math
import time

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from mlbodytracking.solve.skeleton import TrackerPose

log = logging.getLogger(__name__)


def mirror_tracker(t: TrackerPose) -> TrackerPose:
    """Mirror the tracker across the camera's YZ plane (x -> -x).
    Position x flips, rotations conjugate, and left/right tracker roles
    swap (r_foot <-> l_foot) so humanoid avatar limbs do not cross in VRChat."""
    pos = t.position.copy()
    pos[0] = -pos[0]
    q = t.quat_xyzw.copy()
    q[1] = -q[1]
    q[2] = -q[2]
    name = t.name
    if name.startswith("r_"):
        name = "l_" + name[2:]
    elif name.startswith("l_"):
        name = "r_" + name[2:]
    return TrackerPose(name, pos, q)


def undo_yaw(trackers: list, yaw_deg: float,
             rotates_position: bool,
             rotates_quats: bool | None = None) -> list:
    """Undo the solver's yaw calibration in a single vectorized pass."""
    if not trackers or yaw_deg == 0.0:
        return trackers
    inv = Rot.from_euler("y", -yaw_deg, degrees=True)
    if rotates_quats is None:
        rotates_quats = rotates_position

    n = len(trackers)
    positions = np.empty((n, 3), dtype=np.float64)
    for i, t in enumerate(trackers):
        positions[i] = t.position

    if rotates_position:
        new_positions = inv.apply(positions)
    else:
        hip = next((t for t in trackers if t.name == "hip"), None)
        if hip is None:
            return trackers
        hip_pos = hip.position
        new_positions = hip_pos + inv.apply(positions - hip_pos)

    if rotates_quats:
        quats = np.empty((n, 4), dtype=np.float64)
        for i, t in enumerate(trackers):
            quats[i] = t.quat_xyzw
        new_quats = (inv * Rot.from_quat(quats)).as_quat()
    else:
        new_quats = [t.quat_xyzw for t in trackers]

    return [TrackerPose(t.name, new_positions[i], new_quats[i])
            for i, t in enumerate(trackers)]


class Pipeline:
    def __init__(self, solver, filters, predictor, sender=None, steamvr=None,
                 slimevr=None, vmt=None, openvr_native=None,
                 telemetry=None, config=None, runtime=None):
        self.solver = solver
        self.filters = filters
        self.predictor = predictor
        self.sender = sender
        self.steamvr = steamvr
        self.slimevr = slimevr
        self.vmt = vmt
        self.openvr_native = openvr_native
        self.telemetry = telemetry
        self._config = config
        self._runtime = runtime
        self.pose_frozen: bool = False
        self._frozen_trackers: list[TrackerPose] = []
        self._last_valid_trackers: list[TrackerPose] = []

    def set_pose_frozen(self, frozen: bool) -> bool:
        """Freeze or unfreeze tracker output on the last valid pose."""
        motion_engine = self._runtime.get("motion_engine") if self._runtime else None
        if frozen:
            snap: list[TrackerPose] = []
            if motion_engine is not None:
                snap = motion_engine.sample(time.time()) or []
            if not snap:
                snap = self._last_valid_trackers
            self._frozen_trackers = [
                TrackerPose(
                    t.name,
                    t.position.copy(),
                    t.quat_xyzw.copy() if t.quat_xyzw is not None else None,
                )
                for t in snap
            ]
            self.pose_frozen = bool(self._frozen_trackers)
            if motion_engine is not None and self.pose_frozen:
                motion_engine.set_frozen(True, fallback_trackers=self._frozen_trackers)
        else:
            self.pose_frozen = False
            self._frozen_trackers = []
            if motion_engine is not None:
                motion_engine.set_frozen(False)
        if self._runtime is not None:
            self._runtime["pose_frozen"] = self.pose_frozen
        return self.pose_frozen

    def iter_senders(self) -> list[tuple[str, object]]:
        """Return enabled output senders as (name, sender) pairs."""
        out: list[tuple[str, object]] = []
        for name, obj in (
            ("osc", self.sender),
            ("vmt", self.vmt),
            ("openvr_native", self.openvr_native),
            ("slimevr", self.slimevr),
            ("steamvr", self.steamvr),
        ):
            if obj is not None:
                out.append((name, obj))
        return out

    def _emit_direct(self, trackers: list, cfg, gate: str = "sent"):
        osc_ms = slimevr_ms = vmt_ms = openvr_native_ms = None
        if self.sender:
            t_o = time.perf_counter()
            self.sender.send([t for t in trackers if not t.name.endswith("_ankle")])
            osc_ms = (time.perf_counter() - t_o) * 1000
        if self.vmt:
            t_v = time.perf_counter()
            self.vmt.send([t for t in trackers if not t.name.endswith("_ankle")])
            vmt_ms = (time.perf_counter() - t_v) * 1000
        if self.openvr_native:
            t_ov = time.perf_counter()
            self.openvr_native.send([t for t in trackers if not t.name.endswith("_ankle")])
            openvr_native_ms = (time.perf_counter() - t_ov) * 1000
        if self.slimevr:
            t_sl = time.perf_counter()
            feed = trackers if gate == "sent" else []
            yaw = float(getattr(self.solver, "yaw_offset_deg", 0.0)
                        if self.solver is not None else 0.0)
            if yaw and feed:
                feed = undo_yaw(feed, yaw,
                                getattr(self.solver, "yaw_rotates_position", True),
                                getattr(self.solver, "yaw_rotates_quats", True))
            self.slimevr.update(feed, time.time())
            slimevr_ms = (time.perf_counter() - t_sl) * 1000
        return osc_ms, slimevr_ms, vmt_ms, openvr_native_ms

    # -- config access: live identity when available -------------------------

    def _cfg(self):
        if self._runtime is not None:
            return self._runtime["config"]
        return self._config

    # -- main entry ----------------------------------------------------------

    def process(self, obs, stats: dict) -> list:
        """obs: the detector's Observation (contracts.py). Returns the final
        tracker list; stats is updated in place with gate / per-stage
        timings."""
        cfg = self._cfg()
        now = time.monotonic()

        motion_engine = self._runtime.get("motion_engine") if self._runtime else None
        emitter = self._runtime.get("emitter") if self._runtime else None
        is_high_rate = bool(
            emitter and getattr(cfg.filt, "interp_enabled", True) and getattr(cfg.filt, "interp_rate_hz", 0) > 0
        )

        if self.pose_frozen and self._frozen_trackers:
            if not is_high_rate:
                self._emit_direct(self._frozen_trackers, cfg, gate="sent")
            stats["gate"] = "frozen"
            stats["trackers_sent"] = len(self._frozen_trackers)
            return list(self._frozen_trackers)

        if obs.keypoints is None and obs.world_pts is None:
            stats["gate"] = "no_person"
            if self.telemetry is not None:
                frame_ts = getattr(obs, "frame_ts", None)
                e2e_ms = round(max((time.time() - frame_ts) * 1000, 0.0), 1) if frame_ts is not None else None
                if e2e_ms is not None:
                    stats["e2e_ms"] = e2e_ms
                self.telemetry.record({
                    "seq": stats.get("seq", 0),
                    "t": round(now, 3),
                    "detected": False,
                    "gate": "no_person",
                    "queue_ms": stats.get("queue_ms"),
                    "det_ms": stats.get("det_ms"),
                    "pose_ms": stats.get("pose_ms"),
                    "fusion_ms": stats.get("fusion_ms"),
                    "infer_ms": stats.get("infer_ms"),
                    "draw_ms": stats.get("draw_ms"),
                    "e2e_ms": e2e_ms,
                    "trackers_sent": 0,
                })
            return []

        t0 = time.perf_counter()
        trackers = self.solver.solve_obs(obs)
        solve_ms = (time.perf_counter() - t0) * 1000
        stats["solve_ms"] = round(solve_ms, 1)
        if stats.get("body_score") is None:
            stats["body_score"] = getattr(obs, "body_score", None)                 if hasattr(obs, "body_score") else obs.scores.mean()                 if obs.scores is not None else None
        # decode-to-send latency: the Wi-Fi/capture leg before the decode is
        # not visible here (phone-side timestamps are not) — wall clock,
        # matching the frame_ts the source stamps
        frame_ts = obs.frame_ts
        if frame_ts is not None:
            e2e = (time.time() - frame_ts) * 1000
            stats["e2e_ms"] = round(max(e2e, 0.0), 1)

        t_f = time.perf_counter()
        if self.filters is not None:
            trackers = self.filters.apply(trackers, now)
        stats["filt_ms"] = round((time.perf_counter() - t_f) * 1000, 2)

        if cfg.solve.mirror_trackers:
            trackers = [mirror_tracker(t) for t in trackers]

        # predictive compensation and motion engine observation feed
        predict_ms = cfg.filt.predict_ms
        t_p = time.perf_counter()

        # hard floor only: really garbage frames are not sent; gating on the
        # 133-landmark mean froze the trackers, the body_score floor (14
        # body joints) is the proven variant
        osc_ms = steamvr_ms = slimevr_ms = vmt_ms = openvr_native_ms = None
        gate = "sent"
        if (stats.get("body_score") or 0.0) < cfg.solve.min_mean_score:
            gate = "low_score"
        else:
            self._last_valid_trackers = [
                TrackerPose(
                    t.name,
                    t.position.copy(),
                    t.quat_xyzw.copy() if t.quat_xyzw is not None else None,
                )
                for t in trackers
            ]
            if motion_engine is not None:
                motion_engine.update_observation(trackers, time.time())

            # If high-rate emitter is active, it handles OSC / SlimeVR / VMT / OpenVR at 60-144 Hz
            if is_high_rate and emitter is not None:
                e_stats = emitter.stats() if hasattr(emitter, "stats") else {}
                stats["interp_ms"] = e_stats.get("interp_ms")
                stats["emitter_actual_hz"] = e_stats.get("actual_hz", 0.0)
                if e_stats.get("osc_ms") is not None:
                    osc_ms = e_stats.get("osc_ms")
                if e_stats.get("slimevr_ms") is not None:
                    slimevr_ms = e_stats.get("slimevr_ms")
                if e_stats.get("vmt_ms") is not None:
                    vmt_ms = e_stats.get("vmt_ms")
                if e_stats.get("openvr_native_ms") is not None:
                    openvr_native_ms = e_stats.get("openvr_native_ms")
                if motion_engine is not None and predict_ms > 0:
                    preview_trackers = motion_engine.sample(time.time())
                    if preview_trackers:
                        trackers = preview_trackers
            else:
                if self.predictor is not None and predict_ms > 0:
                    trackers = self.predictor.apply(trackers, now, predict_ms)
                osc_ms, slimevr_ms, vmt_ms, openvr_native_ms = self._emit_direct(trackers, cfg, gate=gate)

            if self.steamvr and self.solver.last_metric is not None:
                t_sv = time.perf_counter()
                self.steamvr.update_trackers(
                    self.solver.last_metric,
                    cfg.steamvr.hmd_to_neck_offset)
                steamvr_ms = (time.perf_counter() - t_sv) * 1000

        pred_dur = time.perf_counter() - t_p
        stats["predict_ms"] = predict_ms
        stats["pred_us"] = round(pred_dur * 1e6, 1)
        stats["pred_ms"] = round(pred_dur * 1000.0, 2)

        stats["gate"] = gate
        stats["trackers_sent"] = len(trackers) if gate == "sent" else 0
        stats["steamvr_connected"] = self.steamvr.connected if self.steamvr \
            else False
        if osc_ms is not None:
            stats["osc_ms"] = round(osc_ms, 2)
        if steamvr_ms is not None:
            stats["steamvr_ms"] = round(steamvr_ms, 2)
        if slimevr_ms is not None:
            stats["slimevr_ms"] = round(slimevr_ms, 2)
        if vmt_ms is not None:
            stats["vmt_ms"] = round(vmt_ms, 2)
        if openvr_native_ms is not None:
            stats["openvr_native_ms"] = round(openvr_native_ms, 2)

        if self.telemetry is not None:
            rec = {"body_score": stats.get("body_score"),
                   "queue_ms": stats.get("queue_ms"),
                   "det_ms": stats.get("det_ms"),
                   "pose_ms": stats.get("pose_ms"),
                    "fusion_ms": stats.get("fusion_ms"),
                   "infer_ms": stats.get("infer_ms"),
                   "solve_ms": stats.get("solve_ms"),
                   "filt_ms": stats.get("filt_ms"),
                   "pred_ms": stats.get("pred_ms"),
                   "interp_ms": stats.get("interp_ms"),
                   "emitter_hz": stats.get("emitter_actual_hz"),
                   "draw_ms": stats.get("draw_ms"),
                   "osc_ms": stats.get("osc_ms"),
                   "steamvr_ms": stats.get("steamvr_ms"),
                   "slimevr_ms": stats.get("slimevr_ms"),
                   "vmt_ms": stats.get("vmt_ms"),
                   "openvr_native_ms": stats.get("openvr_native_ms"),
                   "e2e_ms": stats.get("e2e_ms"),
                   "predict_ms": predict_ms,
                   "gate": gate,
                   "trackers_sent": stats["trackers_sent"]}
            if trackers:
                rec.update({"hip_y": round(float(trackers[0].position[1]), 3),
                            "hip_z": round(float(trackers[0].position[2]), 3),
                            "r_foot_y": round(float(trackers[2].position[1]),
                                              3)})
            self.telemetry.record(rec)
            self._anthro_collect(stats)

        return trackers

    def _anthro_collect(self, stats: dict) -> None:
        """T-pose measurement collection (live only: needs runtime)."""
        if self._runtime is None:
            return
        collect = self._runtime.get("anthro_collect")
        if collect is None:
            return
        cfg = self._cfg()
        if (stats.get("body_score") or 0) >= 0.4 \
                and self.solver.last_metric is not None:
            collect["frames"].append(self.solver.last_metric.copy())
        collect["frames_n"] = len(collect["frames"])
        if (len(collect["frames"]) >= collect["frames_needed"]
                or time.monotonic() - collect["started"] > collect["timeout_s"]):
            self._runtime["anthro_collect"] = None
            from mlbodytracking.solve.anthro import measure_from_frames
            height = cfg.anthro.user_height_m
            res = measure_from_frames(collect["frames"], height)
            if "error" not in res:
                segs = res["segments"]
                self.solver.torso_len_m = segs["torso_len"]
                self.solver.segments_m = dict(segs)
                ac = cfg.anthro
                ac.segments_m = segs
                ac.source = {k: "tpose" for k in segs}
                cfg.save()
                res["saved"] = True
            self._runtime["anthro_result"] = res
