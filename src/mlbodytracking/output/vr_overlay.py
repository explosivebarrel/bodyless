"""SteamVR Overlay plugin (pyopenvr + Pillow + D3D11 SetOverlayTexture)."""

from __future__ import annotations

import ctypes
import logging
import os
import threading
import time
from typing import Any

import numpy as np

from mlbodytracking.filter.one_euro import TrackerFilterSet
from mlbodytracking.output.vr_d3d11 import (  # noqa: F401 (re-export)
    _D3D11TextureUploader,
    _build_hmd_matrix34,
    _compute_gaze_alpha,
    _is_steamvr_running,
)
from mlbodytracking.output.vr_overlay_ui import (  # noqa: F401 (re-export)
    FILTER_PRESETS,
    PANEL_H,
    PANEL_W,
    THUMB_SZ,
    ButtonRect,
    VROverlayRenderer,
    _make_thumbnail_rgba,
)

log = logging.getLogger(__name__)

OVERLAY_KEY = "bodyless.vr.dashboard"
OVERLAY_NAME = "BodyLess"


def _snapshot_runtime(runtime: dict[str, Any] | None) -> dict[str, Any]:
    """Read a consistent snapshot of solver, config, outputs, and telemetry."""
    rt = runtime or {}
    cfg = rt.get("config")
    solver = rt.get("solver")
    tel = rt.get("telemetry")

    records = tel.recent(60) if tel is not None and hasattr(tel, "recent") else []
    e2e_series = [float(r["e2e_ms"]) for r in records if r.get("e2e_ms") is not None]
    last_rec = records[-1] if records else {}

    fps = 0.0
    if records and len(records) >= 2:
        dt = float(records[-1].get("t", 0.0) - records[0].get("t", 0.0))
        if dt > 0.05:
            fps = (len(records) - 1) / dt

    sv_cfg = getattr(cfg, "solve", None)
    flt_cfg = getattr(cfg, "filt", None)

    scale = float(getattr(solver, "scale_m", getattr(sv_cfg, "scale_m", 1.0)) if (solver or sv_cfg) else 1.0)
    yaw = float(getattr(solver, "yaw_offset_deg", getattr(sv_cfg, "yaw_offset_deg", 0.0)) if (solver or sv_cfg) else 0.0)

    return {
        "pose_frozen": bool(rt.get("pose_frozen", False)),
        "gate": str(last_rec.get("gate", "idle")),
        "e2e_ms": last_rec.get("e2e_ms"),
        "e2e_series": e2e_series,
        "fps": fps,
        "triangulate": bool(getattr(sv_cfg, "multicam_triangulate", True)) if sv_cfg else True,
        "mirror_trackers": bool(getattr(sv_cfg, "mirror_trackers", False)) if sv_cfg else False,
        "anchor_relative": bool(getattr(sv_cfg, "anchor_relative", False)) if sv_cfg else False,
        "scale_m": scale,
        "yaw_offset_deg": yaw,
        "osc": bool(getattr(getattr(cfg, "osc", None), "enabled", False)),
        "slimevr": bool(getattr(getattr(cfg, "slimevr", None), "enabled", False)),
        "vmt": bool(getattr(getattr(cfg, "vmt", None), "enabled", False)),
        "openvr_native": bool(getattr(getattr(cfg, "openvr_native", None), "enabled", False)),
        "interp_rate_hz": int(getattr(flt_cfg, "interp_rate_hz", 90) if flt_cfg else 90),
        "filt_enabled": bool(getattr(flt_cfg, "enabled", True) if flt_cfg else True),
        "min_cutoff": float(getattr(flt_cfg, "min_cutoff", 1.2) if flt_cfg else 1.2),
        "beta": float(getattr(flt_cfg, "beta", 0.8) if flt_cfg else 0.8),
        "rot_alpha": float(getattr(flt_cfg, "rot_alpha", 0.85) if flt_cfg else 0.85),
        "predict_ms": float(getattr(flt_cfg, "predict_ms", 0.0) if flt_cfg else 0.0),
    }


def execute_vr_action(action_id: str, runtime: dict[str, Any] | None) -> bool:
    """Apply a VR dashboard button action directly to runtime & config."""
    if not runtime:
        return False
    cfg = runtime.get("config")
    solver = runtime.get("solver")
    pipe = runtime.get("pipeline")
    motion_engine = runtime.get("motion_engine")

    if action_id == "freeze_pose":
        target = not bool(runtime.get("pose_frozen", False))
        if pipe is not None and hasattr(pipe, "set_pose_frozen"):
            pipe.set_pose_frozen(target)
        elif motion_engine is not None and hasattr(motion_engine, "set_frozen"):
            runtime["pose_frozen"] = motion_engine.set_frozen(target)
        return True

    if action_id == "align_hmd":
        from mlbodytracking.output.openvr_native import OpenVRNativeSender
        ovn = runtime.get("openvr_native")
        if ovn is None and cfg is not None and getattr(cfg, "openvr_native", None):
            ovn = OpenVRNativeSender(ip=cfg.openvr_native.ip, port=cfg.openvr_native.port)
        if ovn is not None:
            ovn.align_to_hmd()
        return True

    if cfg is None:
        return False

    if action_id == "toggle_triangulate":
        cfg.solve.multicam_triangulate = not bool(getattr(cfg.solve, "multicam_triangulate", True))
        cfg.save()
        return True

    if action_id == "toggle_mirror":
        cfg.solve.mirror_trackers = not bool(cfg.solve.mirror_trackers)
        cfg.save()
        return True

    if action_id == "toggle_anchor":
        new_val = not bool(cfg.solve.anchor_relative)
        cfg.solve.anchor_relative = new_val
        if solver is not None and hasattr(solver, "anchor_relative"):
            solver.anchor_relative = new_val
        cfg.save()
        return True

    if action_id in ("toggle_osc", "toggle_slimevr", "toggle_vmt", "toggle_openvr"):
        _toggle_output(action_id, runtime, cfg)
        cfg.save()
        return True

    if action_id.startswith("scale:"):
        delta = float(action_id.split(":", 1)[1])
        cur = float(getattr(solver, "scale_m", cfg.solve.scale_m) if solver else cfg.solve.scale_m)
        nxt = round(max(0.5, min(2.0, cur + delta)), 3)
        cfg.solve.scale_m = nxt
        if solver is not None:
            solver.scale_m = nxt
        cfg.save()
        return True

    if action_id.startswith("yaw:"):
        delta = float(action_id.split(":", 1)[1])
        cur = float(getattr(solver, "yaw_offset_deg", cfg.solve.yaw_offset_deg) if solver else cfg.solve.yaw_offset_deg)
        nxt = round(((cur + delta + 180.0) % 360.0) - 180.0, 1)
        cfg.solve.yaw_offset_deg = nxt
        if solver is not None:
            solver.yaw_offset_deg = nxt
        cfg.save()
        return True

    if action_id.startswith("fps:"):
        hz = int(action_id.split(":", 1)[1])
        cfg.filt.interp_rate_hz = hz
        if motion_engine is not None:
            motion_engine.configure(interp_rate_hz=hz)
        cfg.save()
        return True

    if action_id == "filter:toggle":
        cfg.filt.enabled = not bool(cfg.filt.enabled)
        _apply_filter_live(runtime, cfg)
        cfg.save()
        return True

    if action_id.startswith("filter:"):
        pname = action_id.split(":", 1)[1]
        if pname in FILTER_PRESETS:
            mc, b, ra = FILTER_PRESETS[pname]
            cfg.filt.enabled = True
            cfg.filt.min_cutoff = mc
            cfg.filt.beta = b
            cfg.filt.rot_alpha = ra
            _apply_filter_live(runtime, cfg)
            cfg.save()
            return True

    if action_id.startswith("predict:"):
        ms = float(action_id.split(":", 1)[1])
        cfg.filt.predict_ms = ms
        if motion_engine is not None:
            motion_engine.configure(predict_ms=ms)
        cfg.save()
        return True

    return False


def _apply_filter_live(runtime: dict[str, Any], cfg: Any) -> None:
    new_flt = (
        TrackerFilterSet(
            min_cutoff=cfg.filt.min_cutoff,
            beta=cfg.filt.beta,
            rot_base_alpha=cfg.filt.rot_alpha,
            foot_min_cutoff_scale=cfg.filt.foot_min_cutoff_scale,
            foot_beta_scale=cfg.filt.foot_beta_scale,
        )
        if cfg.filt.enabled
        else None
    )
    ctx_swap = runtime.get("swap_filters")
    if callable(ctx_swap):
        ctx_swap(new_flt)
    else:
        runtime["filters"] = new_flt
        pipe = runtime.get("pipeline")
        if pipe is not None:
            pipe.filters = new_flt


def _toggle_output(action_id: str, runtime: dict[str, Any], cfg: Any) -> None:
    if action_id == "toggle_osc":
        en = not bool(cfg.osc.enabled)
        cfg.osc.enabled = en
        if en:
            from mlbodytracking.output.osc import OSCTrackerSender
            obj = OSCTrackerSender(cfg.osc.ip, cfg.osc.port, send_head=cfg.osc.send_head)
        else:
            obj = None
        _swap_runtime_output(runtime, "sender", obj)
    elif action_id == "toggle_slimevr":
        en = not bool(cfg.slimevr.enabled)
        cfg.slimevr.enabled = en
        if en:
            from mlbodytracking.output.slimevr import SlimeVRFeeder
            obj = SlimeVRFeeder(host=cfg.slimevr.host, port=cfg.slimevr.port, mac=cfg.slimevr.mac)
        else:
            obj = None
        _swap_runtime_output(runtime, "slimevr", obj)
    elif action_id == "toggle_vmt":
        en = not bool(cfg.vmt.enabled)
        cfg.vmt.enabled = en
        if en:
            from mlbodytracking.output.vmt import VMTTrackerSender
            obj = VMTTrackerSender(ip=cfg.vmt.ip, port=cfg.vmt.port, time_offset=cfg.vmt.time_offset)
        else:
            obj = None
        _swap_runtime_output(runtime, "vmt", obj)
    elif action_id == "toggle_openvr":
        en = not bool(cfg.openvr_native.enabled)
        cfg.openvr_native.enabled = en
        if en:
            from mlbodytracking.output.openvr_native import OpenVRNativeSender
            obj = OpenVRNativeSender(ip=cfg.openvr_native.ip, port=cfg.openvr_native.port)
        else:
            obj = None
        _swap_runtime_output(runtime, "openvr_native", obj)


def _swap_runtime_output(runtime: dict[str, Any], key: str, new_obj: Any) -> None:
    old = runtime.get(key)
    if old is not None and hasattr(old, "close"):
        try:
            old.close()
        except Exception:
            pass
    runtime[key] = new_obj
    pipe = runtime.get("pipeline")
    if pipe is not None and hasattr(pipe, key):
        setattr(pipe, key, new_obj)


class VROverlayPlugin:
    """Manages the SteamVR Overlay lifecycle in a background thread."""

    def __init__(
        self,
        runtime: dict[str, Any] | None = None,
        mode: str = "dashboard",
        width_m: float = 1.6,
        fps: int = 12,
        alpha: float = 0.95,
        gaze_fade_deg: float = 0.0,
        pos_xyz: tuple[float, float, float] = (0.0, 0.08, -0.15),
        rot_pyr: tuple[float, float, float] = (-25.0, 0.0, 0.0),
    ) -> None:
        self.runtime = runtime
        self.mode = mode if mode in ("dashboard", "left_hand", "right_hand", "hmd", "world") else "dashboard"
        self.width_m = float(width_m)
        self.fps = max(2, min(30, int(fps)))
        self.alpha = float(max(0.1, min(1.0, alpha)))
        self.gaze_fade_deg = float(max(0.0, min(180.0, gaze_fade_deg)))
        self.pos_xyz = tuple(float(v) for v in pos_xyz)
        self.rot_pyr = tuple(float(v) for v in rot_pyr)
        self._cfg_lock = threading.Lock()
        self._dirty_transform = True
        self._recreate_needed = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._renderer = VROverlayRenderer()
        self.connected = False
        self.visible = False
        self.last_error: str | None = None

    def apply_config(
        self,
        mode: str | None = None,
        width_m: float | None = None,
        fps: int | None = None,
        alpha: float | None = None,
        gaze_fade_deg: float | None = None,
        pos_xyz: tuple[float, float, float] | None = None,
        rot_pyr: tuple[float, float, float] | None = None,
    ) -> None:
        with self._cfg_lock:
            if mode is not None and mode in ("dashboard", "left_hand", "right_hand", "hmd", "world") and mode != self.mode:
                self.mode = mode
                self._recreate_needed = True
            if width_m is not None:
                self.width_m = float(max(0.15, min(3.0, width_m)))
                self._dirty_transform = True
            if fps is not None:
                self.fps = max(2, min(30, int(fps)))
            if alpha is not None:
                self.alpha = float(max(0.1, min(1.0, alpha)))
            if gaze_fade_deg is not None:
                self.gaze_fade_deg = float(max(0.0, min(180.0, gaze_fade_deg)))
            if pos_xyz is not None:
                self.pos_xyz = tuple(float(v) for v in pos_xyz)
                self._dirty_transform = True
            if rot_pyr is not None:
                self.rot_pyr = tuple(float(v) for v in rot_pyr)
                self._dirty_transform = True

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="vr_overlay_plugin", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        self.connected = False
        self.visible = False

    def close(self) -> None:
        self.stop()

    def _apply_live_transform(self, openvr_mod: Any, ov_sys: Any, main_h: Any, mode: str, width_m: float, pos_xyz: tuple, rot_pyr: tuple) -> None:
        ov_sys.setOverlayWidthInMeters(main_h, width_m)
        if mode == "dashboard":
            return
        m34 = _build_hmd_matrix34(openvr_mod, pos_xyz, rot_pyr)
        if mode in ("left_hand", "right_hand"):
            role = openvr_mod.TrackedControllerRole_LeftHand if mode == "left_hand" else openvr_mod.TrackedControllerRole_RightHand
            dev_idx = openvr_mod.VRSystem().getTrackedDeviceIndexForControllerRole(role)
            if dev_idx != openvr_mod.k_unTrackedDeviceIndexInvalid:
                ov_sys.setOverlayTransformTrackedDeviceRelative(main_h, dev_idx, m34)
        elif mode == "hmd":
            ov_sys.setOverlayTransformTrackedDeviceRelative(main_h, openvr_mod.k_unTrackedDeviceIndex_Hmd, m34)
        elif mode == "world":
            ov_sys.setOverlayTransformAbsolute(main_h, openvr_mod.TrackingUniverseStanding, m34)

    def _run(self) -> None:
        try:
            import openvr
        except Exception as exc:
            self.last_error = f"openvr import failed: {exc}"
            log.warning("vr_overlay: %s", self.last_error)
            return

        rgba_buf = (ctypes.c_ubyte * (PANEL_W * PANEL_H * 4))()

        while not self._stop.is_set():
            if not _is_steamvr_running():
                self.connected = False
                self.visible = False
                self.last_error = "Waiting for SteamVR (vrcompositor.exe)..."
                self._stop.wait(2.0)
                continue
            ov_sys = None
            main_h = None
            d3d_up: _D3D11TextureUploader | None = None
            try:
                openvr.init(openvr.VRApplication_Overlay)
                ov_sys = openvr.VROverlay()
                if os.name == "nt":
                    try:
                        d3d_up = _D3D11TextureUploader(PANEL_W, PANEL_H)
                    except Exception as dx_exc:
                        log.warning("vr_overlay D3D11 init failed, falling back to setOverlayRaw: %s", dx_exc)
                        d3d_up = None
                with self._cfg_lock:
                    cur_mode = self.mode
                    cur_w = self.width_m
                    cur_pos = self.pos_xyz
                    cur_rot = self.rot_pyr
                    self._recreate_needed = False
                    self._dirty_transform = False

                if cur_mode == "dashboard":
                    main_h, thumb_h = ov_sys.createDashboardOverlay(OVERLAY_KEY, OVERLAY_NAME)
                    thumb_buf = _make_thumbnail_rgba()
                    ov_sys.setOverlayRaw(thumb_h, thumb_buf, THUMB_SZ, THUMB_SZ, 4)
                else:
                    main_h = ov_sys.createOverlay(f"{OVERLAY_KEY}.floating", OVERLAY_NAME)
                    ov_sys.showOverlay(main_h)

                ov_sys.setOverlayInputMethod(main_h, openvr.VROverlayInputMethod_Mouse)
                scale = openvr.HmdVector2_t()
                scale.v[0] = float(PANEL_W)
                scale.v[1] = float(PANEL_H)
                ov_sys.setOverlayMouseScale(main_h, scale)
                self._apply_live_transform(openvr, ov_sys, main_h, cur_mode, cur_w, cur_pos, cur_rot)

                self.connected = True
                self.last_error = None
                hover_action: str | None = None
                buttons: list[ButtonRect] = []
                ev = openvr.VREvent_t()
                last_proc_check = time.monotonic()
                last_tex_upload = 0.0
                prev_raw_bytes: bytes | None = None
                prev_alpha: float = -1.0
                attached_hand = False
                force_redraw = True
                poses_arr = (openvr.TrackedDevicePose_t * openvr.k_unMaxTrackedDeviceCount)()

                while not self._stop.is_set():
                    t0 = time.perf_counter()
                    now_m = time.monotonic()
                    if (now_m - last_proc_check) >= 1.0:
                        last_proc_check = now_m
                        if not _is_steamvr_running():
                            break
                    with self._cfg_lock:
                        if self._recreate_needed:
                            break
                        need_tf = self._dirty_transform
                        cur_mode = self.mode
                        cur_w = self.width_m
                        cur_pos = self.pos_xyz
                        cur_rot = self.rot_pyr
                        cur_alpha = self.alpha
                        cur_gaze = self.gaze_fade_deg
                        interval = 1.0 / self.fps
                        self._dirty_transform = False

                    if need_tf or (cur_mode in ("left_hand", "right_hand") and not attached_hand):
                        self._apply_live_transform(openvr, ov_sys, main_h, cur_mode, cur_w, cur_pos, cur_rot)
                        if cur_mode in ("left_hand", "right_hand"):
                            role = openvr.TrackedControllerRole_LeftHand if cur_mode == "left_hand" else openvr.TrackedControllerRole_RightHand
                            attached_hand = openvr.VRSystem().getTrackedDeviceIndexForControllerRole(role) != openvr.k_unTrackedDeviceIndexInvalid
                        force_redraw = True

                    # Update overlay opacity (including fpsVR-style gaze-angle fade)
                    eff_alpha = cur_alpha
                    if cur_mode != "dashboard" and cur_gaze > 0.0:
                        try:
                            openvr.VRSystem().getDeviceToAbsoluteTrackingPose(
                                openvr.TrackingUniverseStanding, 0.0, poses_arr
                            )
                            if poses_arr[0].bPoseIsValid:
                                hmd_m = np.array([[poses_arr[0].mDeviceToAbsoluteTracking.m[r][c] for c in range(4)] for r in range(3)], dtype=float)
                                m_rel_ov = _build_hmd_matrix34(openvr, cur_pos, cur_rot)
                                m_rel = np.array([[m_rel_ov.m[r][c] for c in range(4)] for r in range(3)], dtype=float)
                                if cur_mode == "world":
                                    ov_m = m_rel
                                elif cur_mode == "hmd":
                                    hmd_4 = np.vstack([hmd_m, [0, 0, 0, 1]])
                                    rel_4 = np.vstack([m_rel, [0, 0, 0, 1]])
                                    ov_m = (hmd_4 @ rel_4)[:3, :]
                                else:
                                    role = openvr.TrackedControllerRole_LeftHand if cur_mode == "left_hand" else openvr.TrackedControllerRole_RightHand
                                    dev_idx = openvr.VRSystem().getTrackedDeviceIndexForControllerRole(role)
                                    if dev_idx != openvr.k_unTrackedDeviceIndexInvalid and poses_arr[dev_idx].bPoseIsValid:
                                        dev_m = np.array([[poses_arr[dev_idx].mDeviceToAbsoluteTracking.m[r][c] for c in range(4)] for r in range(3)], dtype=float)
                                        dev_4 = np.vstack([dev_m, [0, 0, 0, 1]])
                                        rel_4 = np.vstack([m_rel, [0, 0, 0, 1]])
                                        ov_m = (dev_4 @ rel_4)[:3, :]
                                    else:
                                        ov_m = None
                                if ov_m is not None:
                                    eff_alpha = _compute_gaze_alpha(hmd_m, ov_m, cur_alpha, cur_gaze)
                        except Exception:
                            pass
                    if abs(eff_alpha - prev_alpha) > 0.01:
                        try:
                            ov_sys.setOverlayAlpha(main_h, float(eff_alpha))
                            prev_alpha = eff_alpha
                        except Exception:
                            pass

                    vis = bool(ov_sys.isOverlayVisible(main_h))
                    self.visible = vis

                    # Always drain events so VREvent_Quit and clicks are processed promptly
                    while True:
                        has_ev, ev = ov_sys.pollNextOverlayEvent(main_h, ev)
                        if not has_ev:
                            break
                        if ev.eventType == openvr.VREvent_Quit:
                            raise RuntimeError("SteamVR requested quit")
                        if ev.eventType in (openvr.VREvent_MouseMove, openvr.VREvent_MouseButtonDown):
                            px = float(ev.data.mouse.x)
                            py = float(PANEL_H) - float(ev.data.mouse.y)
                            hit = next((b for b in buttons if b.contains(px, py)), None)
                            new_hover = hit.action_id if hit is not None else None
                            if new_hover != hover_action:
                                hover_action = new_hover
                                force_redraw = True
                            if ev.eventType == openvr.VREvent_MouseButtonDown and hit is not None:
                                try:
                                    execute_vr_action(hit.action_id, self.runtime)
                                    force_redraw = True
                                except Exception as act_exc:
                                    log.warning("vr_overlay action %s failed: %s", hit.action_id, act_exc)

                    # Use D3D11 SetOverlayTexture (GPU-native, flicker-free like fpsVR) when available
                    if (vis or not buttons) and (force_redraw or (now_m - last_tex_upload) >= 0.5):
                        snap = _snapshot_runtime(self.runtime)
                        raw_bytes, buttons = self._renderer.render(
                            snap, hover_action=hover_action, cursor_xy=None
                        )
                        if raw_bytes != prev_raw_bytes:
                            ctypes.memmove(rgba_buf, raw_bytes, len(raw_bytes))
                            if d3d_up is not None:
                                d3d_up.upload(rgba_buf)
                                vr_tex = openvr.Texture_t()
                                vr_tex.handle = d3d_up.handle
                                vr_tex.eType = openvr.TextureType_DirectX
                                vr_tex.eColorSpace = openvr.ColorSpace_Auto
                                ov_sys.setOverlayTexture(main_h, vr_tex)
                            else:
                                ov_sys.setOverlayRaw(main_h, rgba_buf, PANEL_W, PANEL_H, 4)
                            prev_raw_bytes = raw_bytes
                        last_tex_upload = now_m
                        force_redraw = False

                    dt = time.perf_counter() - t0
                    sleep_s = max(0.01, interval - dt)
                    self._stop.wait(sleep_s)
            except Exception as exc:
                self.connected = False
                self.visible = False
                self.last_error = str(exc)
                if not self._stop.is_set():
                    self._stop.wait(2.0)
            finally:
                if d3d_up is not None:
                    d3d_up.close()
                if ov_sys is not None and main_h is not None:
                    try:
                        ov_sys.destroyOverlay(main_h)
                    except Exception:
                        pass
                try:
                    openvr.shutdown()
                except Exception:
                    pass
                self.connected = False
                self.visible = False
