"""Background pose estimation worker thread shared across all detectors."""

import logging
import threading
import time
from dataclasses import replace
from typing import Any

import numpy as np

from mlbodytracking.solve.contracts import Observation, PoseEstimator

log = logging.getLogger(__name__)


class PoseWorker:
    """Runs RTMW3D on the latest camera frame in a background thread.

    frame_hook(frame, annotated, stats, raw) -> (annotated, stats) is invoked
    per fresh frame (solve/OSC stages plug in here) and may update stats.
    want_draw() -> bool gates skeleton drawing (preview client count); when
    it returns False the annotated frame is not even built.
    """

    def __init__(self, camera, estimator: PoseEstimator, frame_hook=None,
                 want_draw=None, multi_hub=None, runtime=None):
        self.camera = camera
        self.estimator = estimator
        self.frame_hook = frame_hook
        self.want_draw = want_draw
        self.multi_hub = multi_hub
        self.runtime = runtime
        self._lock = threading.Lock()
        self._est_lock = threading.Lock()
        self._stop = threading.Event()
        self._annotated = None
        self._annotated_slots: dict[int, np.ndarray] = {}
        self._stats: dict = {}
        self._last_ts = 0.0
        from mlbodytracking.pose.privacy import PrivacyProcessor
        self._privacy = PrivacyProcessor()
        self._thread = threading.Thread(target=self._loop, name="pose", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            if hasattr(self.camera, "wait_frame"):
                frame, ts = self.camera.wait_frame(self._last_ts, timeout=0.02)
                if frame is None or ts == self._last_ts:
                    continue
            else:
                frame, ts = self.camera.latest()
                if frame is None or ts == self._last_ts:
                    time.sleep(0.001)
                    continue
            self._last_ts = ts
            now_t = time.time()
            queue_ms = (now_t - ts) * 1000.0 if ts > 0 else 0.0
            try:
                draw = self.want_draw() if self.want_draw else True
                synced: dict[int, tuple] = {}
                all_frames: dict[int, tuple] = {}
                skews: dict[int, float] = {}
                cfg_app = self.runtime.get("config") if self.runtime is not None else None
                solve_cfg = getattr(cfg_app, "solve", None)
                triangulate_on = bool(getattr(solve_cfg, "multicam_triangulate", True))
                sync_mode = str(getattr(solve_cfg, "multicam_sync_mode", "sync") or "sync").lower()
                max_skew_ms = (
                    1e9 if sync_mode == "latest"
                    else float(getattr(solve_cfg, "multicam_max_skew_ms", 90.0) or 90.0)
                )
                if triangulate_on and self.multi_hub is not None and hasattr(self.multi_hub, "latest_synced_all"):
                    synced, all_frames, skews = self.multi_hub.latest_synced_all(max_skew_ms=max_skew_ms)
                    if 0 in synced:
                        frame, ts = synced[0]
                elif triangulate_on and self.multi_hub is not None and self.multi_hub.secondary is not None:
                    (f0, ts0), sec_pair, skew_ms = self.multi_hub.latest_synced(max_skew_ms=max_skew_ms)
                    if f0 is not None:
                        frame, ts = f0, ts0
                    synced = {0: (frame, ts)}
                    all_frames = {0: (frame, ts)}
                    if sec_pair is not None:
                        synced[1] = sec_pair
                        all_frames[1] = sec_pair
                    elif draw:
                        sp = self.multi_hub.secondary.latest()
                        if sp[0] is not None:
                            all_frames[1] = sp
                    if skew_ms is not None:
                        skews[1] = skew_ms

                cfg_app = self.runtime.get("config") if self.runtime is not None else None
                privacy_mode = str(getattr(getattr(cfg_app, "overlay", None), "privacy_mode", "off") or "off")
                draw_est = draw and (privacy_mode == "off")
                ann_slots: dict[int, np.ndarray] = {}
                raw_synced: dict[int, Any] = {}
                raw_all: dict[int, Any] = {}
                with self._est_lock:
                    if self.estimator is None:
                        time.sleep(0.02)
                        continue
                    iter_slots = (sorted(all_frames.keys()) if draw else sorted(synced.keys())) if triangulate_on else [0]
                    extra_slots = [s for s in iter_slots if s != 0]
                    if extra_slots and hasattr(self.estimator, "process_batch"):
                        frames_batch = {0: frame}
                        for s in extra_slots:
                            frames_batch[s] = all_frames[s][0]
                        batch_out = self.estimator.process_batch(frames_batch, draw=draw_est)
                        annotated, stats, raw = batch_out[0]
                        for s in extra_slots:
                            ann_i, st_i, raw_i = batch_out[s]
                            if raw_i is not None:
                                raw_all[s] = raw_i
                            if ann_i is not None:
                                ann_slots[s] = ann_i
                            if s in synced and raw_i is not None:
                                raw_synced[s] = raw_i
                            if st_i:
                                for k in ("infer_ms", "pose_ms", "det_ms"):
                                    if k in st_i and st_i[k] is not None:
                                        stats[k] = round(float(stats.get(k) or 0.0) + float(st_i[k]), 1)
                    else:
                        annotated, stats, raw = self.estimator.process(frame, draw=draw_est, slot=0)
                        for s in extra_slots:
                            s_frame = all_frames[s][0]
                            is_synced = s in synced
                            ann_i, st_i, raw_i = self.estimator.process(s_frame, draw=draw_est, slot=s)
                            if raw_i is not None:
                                raw_all[s] = raw_i
                            if ann_i is not None:
                                ann_slots[s] = ann_i
                            if is_synced and raw_i is not None:
                                raw_synced[s] = raw_i
                            if st_i:
                                for k in ("infer_ms", "pose_ms", "det_ms"):
                                    if k in st_i and st_i[k] is not None:
                                        stats[k] = round(float(stats.get(k) or 0.0) + float(st_i[k]), 1)

                if draw and privacy_mode != "off":
                    import math as _math
                    from mlbodytracking.pose.joints25 import draw_body_skeleton
                    from mlbodytracking.pose.instanthmr import draw_slot_skeleton

                    def _focal_for(frm: np.ndarray, sl: int) -> float:
                        fh_i, fw_i = frm.shape[:2]
                        if hasattr(self.estimator, "_focal_px"):
                            return float(self.estimator._focal_px(fw_i, fh_i))
                        fov = float(getattr(getattr(cfg_app, "solve", None), "fov_deg", 80.0))
                        return (fw_i * 0.5) / max(_math.tan(_math.radians(fov * 0.5)), 1e-4)

                    ov_cfg = getattr(cfg_app, "overlay", None)
                    priv_kw = {
                        "blur_body": bool(getattr(ov_cfg, "privacy_blur_body", True)),
                        "blur_head": bool(getattr(ov_cfg, "privacy_blur_head", True)),
                        "mosaic_px": int(getattr(ov_cfg, "privacy_mosaic_px", 16) or 16),
                        "posterize_levels": int(getattr(ov_cfg, "privacy_posterize_levels", 4) or 4),
                        "contours_edge": int(getattr(ov_cfg, "privacy_contours_edge", 45) or 45),
                    }
                    k0_raw = raw.k2d if (raw is not None and raw.k2d is not None) else (raw.keypoints if raw is not None else None)
                    sc0_raw = raw.scores if raw is not None else None
                    w0_raw = raw.world_pts if raw is not None else None
                    f0_px = _focal_for(frame, 0)
                    annotated = self._privacy.apply(
                        frame, privacy_mode, k2d=k0_raw, scores=sc0_raw,
                        world_pts=w0_raw, focal_px=f0_px, slot=0, **priv_kw,
                    )
                    if privacy_mode != "hide":
                        if k0_raw is not None and sc0_raw is not None:
                            draw_body_skeleton(annotated, k0_raw, sc0_raw, thr=0.3)
                        elif w0_raw is not None:
                            draw_slot_skeleton(annotated, w0_raw, f0_px)
                    for s in extra_slots:
                        s_frm = all_frames[s][0]
                        s_raw = raw_all.get(s)
                        ki_raw = s_raw.k2d if (s_raw is not None and s_raw.k2d is not None) else (s_raw.keypoints if s_raw is not None else None)
                        sci_raw = s_raw.scores if s_raw is not None else None
                        wi_raw = s_raw.world_pts if s_raw is not None else None
                        fi_px = _focal_for(s_frm, s)
                        ann_s = self._privacy.apply(
                            s_frm, privacy_mode, k2d=ki_raw, scores=sci_raw,
                            world_pts=wi_raw, focal_px=fi_px, slot=s, **priv_kw,
                        )
                        if privacy_mode != "hide":
                            if ki_raw is not None and sci_raw is not None:
                                draw_body_skeleton(ann_s, ki_raw, sci_raw, thr=0.3)
                            elif wi_raw is not None:
                                draw_slot_skeleton(ann_s, wi_raw, fi_px)
                        ann_slots[s] = ann_s

                stats["queue_ms"] = round(max(queue_ms, 0.0), 1)
                obs = replace(raw, frame_ts=ts) if raw is not None else raw
                k0 = obs.k2d if (obs is not None and obs.k2d is not None) else (obs.keypoints if obs is not None else None)
                ext_map: dict[int, tuple] = {}
                if self.runtime is not None:
                    em = self.runtime.get("triangulate_extrinsics_map")
                    if isinstance(em, dict) and em:
                        ext_map = em
                    elif (ext1 := self.runtime.get("triangulate_extrinsics")) is not None:
                        ext_map = {1: ext1}

                if k0 is not None and raw_synced and ext_map:
                    h0, w0 = frame.shape[:2]
                    fov0 = next(iter(ext_map.values()))[2]
                    cfg_app = self.runtime.get("config") if self.runtime is not None else None
                    dist_profs = getattr(getattr(cfg_app, "solve", None), "dist_profiles", None) or {}
                    views = [{
                        "k2": k0, "scores": obs.scores, "w": w0, "h": h0, "fov": fov0,
                        "dist": dist_profs.get(f"slot0:{w0}x{h0}"),
                        "R_to_0": np.eye(3, dtype=np.float64), "t_to_0": np.zeros(3, dtype=np.float64),
                    }]
                    for s, raw_i in sorted(raw_synced.items()):
                        if s not in ext_map:
                            continue
                        ki = raw_i.k2d if raw_i.k2d is not None else raw_i.keypoints
                        if ki is None:
                            continue
                        hi, wi = all_frames[s][0].shape[:2]
                        R_i0, t_i0, _, fovi = ext_map[s]
                        views.append({
                            "k2": ki, "scores": raw_i.scores, "w": wi, "h": hi, "fov": fovi,
                            "dist": dist_profs.get(f"slot{s}:{wi}x{hi}"),
                            "R_to_0": R_i0, "t_to_0": t_i0,
                        })
                    if len(views) >= 2:
                        hc = self.runtime.get("human_refine_collect") if self.runtime is not None else None
                        if isinstance(hc, dict) and time.time() <= hc.get("until", 0.0):
                            samples_map = hc.setdefault("samples", {})
                            for s, raw_i in sorted(raw_synced.items()):
                                if s not in ext_map:
                                    continue
                                ki = raw_i.k2d if raw_i.k2d is not None else raw_i.keypoints
                                if ki is None:
                                    continue
                                lst = samples_map.setdefault(s, [])
                                if len(lst) < 120:
                                    hi, wi = all_frames[s][0].shape[:2]
                                    hc.setdefault("sizes", {})[s] = (wi, hi)
                                    hc["sizes"][0] = (w0, h0)
                                    lst.append((
                                        k0.copy(),
                                        obs.scores.copy() if obs.scores is not None else None,
                                        ki.copy(),
                                        raw_i.scores.copy() if raw_i.scores is not None else None,
                                    ))
                        from mlbodytracking.solve.triangulate import (
                            fuse_multiview_poses,
                            scale_reproj_px,
                            triangulate_multiview,
                        )
                        t_fuse = time.perf_counter()
                        cfg_app = self.runtime.get("config") if self.runtime is not None else None
                        base_reproj = float(getattr(getattr(cfg_app, "solve", None), "reproj_max_px", 28.0))
                        reproj_thr = scale_reproj_px(base_reproj, w0, h0)
                        w_pts, valid, tri_stats = triangulate_multiview(views, max_reproj_px=reproj_thr)
                        extra_3d_views = [
                            {
                                "w3d": raw_i.world_pts,
                                "R_to_0": ext_map[s][0],
                                "t_to_0": ext_map[s][1],
                            }
                            for s, raw_i in sorted(raw_synced.items())
                            if s in ext_map and raw_i.world_pts is not None
                        ]
                        if obs.world_pts is not None and extra_3d_views:
                            fused_pts, fuse_stats = fuse_multiview_poses(
                                obs.world_pts,
                                extra_3d_views,
                                tri_pts=w_pts if tri_stats["triangulated"] >= 4 else None,
                                tri_valid=valid if tri_stats["triangulated"] >= 4 else None,
                                tri_reproj_px=tri_stats.get("joint_reproj_px"),
                                prev_anchor_shift=getattr(self, "_tri_shift_ema", None),
                            )
                            self._tri_shift_ema = fuse_stats.get("anchor_shift")
                            obs = replace(obs, world_pts=fused_pts)
                            stats["fused_views"] = fuse_stats["fused_views"]
                            stats["fusion_rejected_views"] = fuse_stats["rejected_views"]
                            stats["fused_joints"] = fuse_stats["fused_joints"]
                            stats["fusion_outliers"] = fuse_stats["rejected_outliers"]
                            stats["tri_blended"] = fuse_stats["tri_blended"]
                            if fuse_stats["root_delta_m"] is not None:
                                stats["root_delta_m"] = fuse_stats["root_delta_m"]
                        elif tri_stats["triangulated"] >= 8:
                            if obs.world_pts is not None and len(obs.world_pts) == len(w_pts) and valid.any():
                                delta = np.median(w_pts[valid] - obs.world_pts[valid], axis=0)
                                merged = obs.world_pts.copy() + delta
                                merged[valid] = w_pts[valid]
                                w_pts = merged
                            obs = replace(obs, world_pts=w_pts)
                        stats["fusion_ms"] = round((time.perf_counter() - t_fuse) * 1000.0, 2)
                        stats["triangulated"] = tri_stats["triangulated"]
                        stats["reproj_px"] = tri_stats["mean_reproj_px"]
                        if skews:
                            stats["cam_skew_ms"] = max(skews.values())

                if self.frame_hook is not None:
                    annotated, stats = self.frame_hook(frame, annotated, stats, obs)
                if draw and ann_slots and self.runtime is not None and ext_map:
                    sv = self.runtime.get("solver")
                    if sv is not None:
                        from mlbodytracking.solve.geometry import draw_slot_floor_geometry
                        cfg_app = self.runtime.get("config")
                        ov = vars(cfg_app.overlay) if cfg_app is not None else None
                        for s, ann_i in ann_slots.items():
                            if s in ext_map:
                                draw_slot_floor_geometry(ann_i, sv, ext_map[s], overlay=ov)
                if draw and self.runtime is not None:
                    vcam = self.runtime.get("virtual_cam")
                    if vcam is not None:
                        v_slot = int(getattr(vcam, "slot", 0))
                        v_frame = ann_slots.get(v_slot, annotated) if v_slot != 0 else annotated
                        if v_frame is not None:
                            vcam.send(v_frame)
            except Exception:  # keep the worker alive on single-frame failures
                log.exception("pose stage failed")
                time.sleep(0.2)
                continue
            with self._lock:
                self._annotated = annotated
                self._annotated_privacy_mode = privacy_mode
                for s, ann_i in ann_slots.items():
                    self._annotated_slots[s] = ann_i
                active_slots = set(all_frames.keys())
                for stale in [k for k in self._annotated_slots if k not in active_slots]:
                    del self._annotated_slots[stale]
                self._stats = stats
            # Lightweight 30s health snapshot (~100 KB per 6-hour session, auto-rotated)
            now_mono = time.monotonic()
            if stats.get("detected") and (now_mono - getattr(self, "_last_health_log", 0.0)) >= 30.0:
                self._last_health_log = now_mono
                log.info(
                    "health: pose=%.1fms det=%.1fms fusion=%.1fms | fuse=%sv(-%s) j=%s out=%s clamp=%s root_d=%s | 2d=%s/%s reproj=%spx skew=%sms",
                    float(stats.get("pose_ms") or 0.0),
                    float(stats.get("det_ms") or 0.0),
                    float(stats.get("fusion_ms") or 0.0),
                    stats.get("fused_views", "-"),
                    stats.get("fusion_rejected_views", 0),
                    stats.get("fused_joints", "-"),
                    stats.get("fusion_outliers", 0),
                    stats.get("bone_clamped", 0),
                    stats.get("root_delta_m", "-"),
                    stats.get("triangulated", "-"),
                    stats.get("tri_blended", 0),
                    stats.get("reproj_px", "-"),
                    stats.get("cam_skew_ms", "-"),
                )

    def annotated(self, privacy_mode: str | None = None):
        with self._lock:
            if privacy_mode is not None and privacy_mode != "off":
                if getattr(self, "_annotated_privacy_mode", "off") != privacy_mode:
                    return None
            return self._annotated.copy() if self._annotated is not None else None

    def annotated_slot(self, slot: int, privacy_mode: str | None = None):
        if slot == 0:
            return self.annotated(privacy_mode=privacy_mode)
        with self._lock:
            if privacy_mode is not None and privacy_mode != "off":
                if getattr(self, "_annotated_privacy_mode", "off") != privacy_mode:
                    return None
            frm = self._annotated_slots.get(slot)
            return frm.copy() if frm is not None else None

    def stats(self) -> dict:
        with self._lock:
            return dict(self._stats)

    def swap_estimator(self, new_est: PoseEstimator) -> PoseEstimator:
        """Atomically replace estimator so any in-flight process() finishes first."""
        with self._est_lock:
            old = self.estimator
            self.estimator = new_est
            return old

    def build_and_swap(self, builder_fn) -> None:
        """Destroy old estimator and build+install new one under _est_lock
        so DirectML/CUDA sessions never overlap across threads."""
        import gc
        with self._est_lock:
            old = self.estimator
            self.estimator = None
            del old
            gc.collect()
            self.estimator = builder_fn()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3)
