"""Pure-Pillow renderer and layout for the SteamVR Overlay dashboard panel."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageDraw, ImageFont

PANEL_W = 960
PANEL_H = 640
THUMB_SZ = 128

# OneEuro presets kept in sync with web/src/components/FilteringPanel.tsx
FILTER_PRESETS: dict[str, tuple[float, float, float]] = {
    "low_latency": (1.2, 0.8, 0.85),
    "balanced": (0.8, 0.3, 0.65),
    "smooth": (0.4, 0.05, 0.30),
}


@dataclass(frozen=True)
class ButtonRect:
    action_id: str
    label: str
    x0: int
    y0: int
    x1: int
    y1: int
    active: bool = False
    accent: str = "#3b82f6"
    disabled: bool = False

    def contains(self, px: float, py: float) -> bool:
        return self.x0 <= px <= self.x1 and self.y0 <= py <= self.y1


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _make_thumbnail_rgba() -> ctypes.Array:
    img = Image.new("RGBA", (THUMB_SZ, THUMB_SZ), (18, 22, 32, 255))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([8, 8, THUMB_SZ - 9, THUMB_SZ - 9], radius=24, fill=(28, 36, 54, 255), outline=(96, 165, 250, 255), width=4)
    f_big = _load_font(44, bold=True)
    f_sm = _load_font(16, bold=True)
    d.text((THUMB_SZ // 2, 50), "BL", fill=(235, 244, 255, 255), font=f_big, anchor="mm")
    d.text((THUMB_SZ // 2, 96), "FBT", fill=(96, 165, 250, 255), font=f_sm, anchor="mm")
    raw = img.tobytes()
    return (ctypes.c_ubyte * len(raw)).from_buffer_copy(raw)


def _active_filter_preset(snap: dict[str, Any]) -> str | None:
    for name, (mc, b, ra) in FILTER_PRESETS.items():
        if (
            abs(snap["min_cutoff"] - mc) < 0.05
            and abs(snap["beta"] - b) < 0.05
            and abs(snap["rot_alpha"] - ra) < 0.05
        ):
            return name
    return None


def build_layout(snap: dict[str, Any]) -> list[ButtonRect]:
    """Compute all clickable VR buttons for the current snapshot."""
    buttons: list[ButtonRect] = []

    # Top-right Freeze Pose button
    buttons.append(ButtonRect(
        "freeze_pose",
        "Unfreeze" if snap["pose_frozen"] else "Freeze Pose",
        750, 18, 940, 68,
        active=snap["pose_frozen"],
        accent="#06b6d4",
    ))

    # Row 1: Quick Actions (y=194..246)
    actions = [
        ("align_hmd", "Align to HMD", False, "#8b5cf6"),
        ("toggle_triangulate", "2-Cam Triang." if snap["triangulate"] else "1-Cam Low-Lat", not snap["triangulate"], "#10b981"),
        ("toggle_mirror", "Mirror", snap["mirror_trackers"], "#3b82f6"),
        ("toggle_anchor", "Anchor Rel", snap["anchor_relative"], "#3b82f6"),
    ]
    w_act = (PANEL_W - 40 - 3 * 12) // 4
    for i, (aid, lbl, act, acc) in enumerate(actions):
        x0 = 20 + i * (w_act + 12)
        buttons.append(ButtonRect(aid, lbl, x0, 194, x0 + w_act, 246, active=act, accent=acc))

    # Row 2: Outputs (y=260..312)
    outputs = [
        ("toggle_osc", "OSC", snap["osc"]),
        ("toggle_slimevr", "SlimeVR", snap["slimevr"]),
        ("toggle_vmt", "VMT", snap["vmt"]),
        ("toggle_openvr", "SteamVR Native", snap["openvr_native"]),
    ]
    for i, (aid, lbl, act) in enumerate(outputs):
        x0 = 20 + i * (w_act + 12)
        buttons.append(ButtonRect(aid, lbl, x0, 260, x0 + w_act, 312, active=act, accent="#2563eb"))

    # Row 3: Scale & Yaw steppers (y=356..408)
    scale_steps = [
        ("scale:-0.05", "-0.05"),
        ("scale:-0.01", "-0.01"),
        ("scale:+0.01", "+0.01"),
        ("scale:+0.05", "+0.05"),
    ]
    for i, (aid, lbl) in enumerate(scale_steps):
        x0 = 20 + i * 108
        buttons.append(ButtonRect(aid, lbl, x0, 356, x0 + 98, 408))

    yaw_steps = [
        ("yaw:-15", "-15°"),
        ("yaw:-5", "-5°"),
        ("yaw:+5", "+5°"),
        ("yaw:+15", "+15°"),
    ]
    for i, (aid, lbl) in enumerate(yaw_steps):
        x0 = 500 + i * 110
        buttons.append(ButtonRect(aid, lbl, x0, 356, x0 + 100, 408))

    # Row 4: Target Output FPS (y=452..500)
    hz_vals = (60, 72, 90, 120, 144)
    w_hz = (PANEL_W - 40 - 4 * 10) // 5
    for i, hz in enumerate(hz_vals):
        x0 = 20 + i * (w_hz + 10)
        buttons.append(ButtonRect(
            f"fps:{hz}", f"{hz} Hz", x0, 452, x0 + w_hz, 500,
            active=(snap["interp_rate_hz"] == hz), accent="#3b82f6",
        ))

    # Row 5: OneEuro Filter + Predict Ahead (y=544..602)
    cur_preset = _active_filter_preset(snap)
    filt_btns = [
        ("filter:toggle", "Filter ON" if snap["filt_enabled"] else "Filter OFF", snap["filt_enabled"], "#10b981"),
        ("filter:low_latency", "Low Latency", cur_preset == "low_latency", "#3b82f6"),
        ("filter:balanced", "Balanced", cur_preset == "balanced", "#3b82f6"),
        ("filter:smooth", "Smooth", cur_preset == "smooth", "#3b82f6"),
    ]
    for i, (aid, lbl, act, acc) in enumerate(filt_btns):
        x0 = 20 + i * 130
        buttons.append(ButtonRect(aid, lbl, x0, 544, x0 + 120, 602, active=act, accent=acc))

    pred_vals = (0, 25, 35, 50)
    for i, ms in enumerate(pred_vals):
        x0 = 560 + i * 96
        buttons.append(ButtonRect(
            f"predict:{ms}", f"{ms}ms", x0, 544, x0 + 88, 602,
            active=(abs(snap["predict_ms"] - ms) < 1.0), accent="#8b5cf6",
        ))

    return buttons


class VROverlayRenderer:
    """Pure-Pillow renderer for the VR dashboard (stateless, easy to test)."""

    def __init__(self) -> None:
        self._f_title = _load_font(26, bold=True)
        self._f_sec = _load_font(16, bold=True)
        self._f_btn = _load_font(19, bold=True)
        self._f_stat = _load_font(18, bold=False)

    def render(
        self,
        snap: dict[str, Any],
        hover_action: str | None = None,
        cursor_xy: tuple[float, float] | None = None,
    ) -> tuple[bytes, list[ButtonRect]]:
        img = Image.new("RGBA", (PANEL_W, PANEL_H), (15, 18, 26, 255))
        d = ImageDraw.Draw(img)
        buttons = build_layout(snap)

        # Outer border
        d.rounded_rectangle([2, 2, PANEL_W - 3, PANEL_H - 3], radius=18, outline=(55, 65, 85, 255), width=2)

        # Header
        d.text((24, 30), "BodyLess VR", fill=(240, 245, 255, 255), font=self._f_title)
        e2e_txt = f"{snap['e2e_ms']:.0f} ms" if snap.get("e2e_ms") is not None else "-- ms"
        fps_txt = f"{snap['fps']:.1f} FPS" if snap.get("fps", 0.0) > 0 else "-- FPS"
        gate_txt = snap["gate"].upper()
        gate_col = (52, 211, 153, 255) if snap["gate"] == "sent" else (56, 189, 248, 255) if snap["pose_frozen"] else (248, 113, 113, 255)
        d.text((230, 34), f"{fps_txt}   |   E2E: {e2e_txt}   |   ", fill=(180, 192, 212, 255), font=self._f_stat)
        d.text((490, 34), gate_txt, fill=gate_col, font=self._f_sec)

        # Telemetry sparkline card (y=82..178)
        d.rounded_rectangle([20, 82, PANEL_W - 20, 178], radius=12, fill=(22, 27, 38, 255), outline=(45, 55, 72, 255), width=1)
        d.text((34, 92), "TELEMETRY E2E LATENCY (ms)", fill=(148, 163, 184, 255), font=self._f_sec)
        series = snap.get("e2e_series") or []
        if len(series) >= 2:
            lo = min(series)
            hi = max(series)
            span = max(10.0, hi - lo)
            d.text((PANEL_W - 210, 92), f"min {lo:.0f} / max {hi:.0f} ms", fill=(148, 163, 184, 255), font=self._f_sec)
            gx0, gy0, gx1, gy1 = 34, 118, PANEL_W - 34, 168
            pts = []
            n = len(series)
            for idx, val in enumerate(series):
                x = gx0 + (gx1 - gx0) * idx / max(1, n - 1)
                y = gy1 - (gy1 - gy0) * ((val - lo) / span)
                pts.append((x, y))
            d.line(pts, fill=(56, 189, 248, 255), width=3)
        else:
            d.text((34, 130), "Waiting for telemetry samples...", fill=(100, 116, 139, 255), font=self._f_stat)

        # Section labels
        d.text((22, 330), f"SCALE: {snap['scale_m']:.3f}", fill=(203, 213, 225, 255), font=self._f_sec)
        d.text((502, 330), f"YAW: {snap['yaw_offset_deg']:.1f}°", fill=(203, 213, 225, 255), font=self._f_sec)
        d.text((22, 426), "TARGET OUTPUT FPS", fill=(148, 163, 184, 255), font=self._f_sec)
        d.text((22, 518), f"ONEEURO FILTER (cutoff {snap['min_cutoff']:.1f} / beta {snap['beta']:.1f})", fill=(148, 163, 184, 255), font=self._f_sec)
        d.text((562, 518), "PREDICT AHEAD", fill=(148, 163, 184, 255), font=self._f_sec)

        # Draw buttons
        for b in buttons:
            hovered = (hover_action == b.action_id)
            if b.active:
                fill = b.accent
                outline = "#93c5fd" if hovered else b.accent
                text_col = (255, 255, 255, 255)
            else:
                fill = (44, 54, 74, 255) if hovered else (30, 37, 52, 255)
                outline = (125, 160, 220, 255) if hovered else (55, 68, 92, 255)
                text_col = (226, 232, 240, 255)
            d.rounded_rectangle([b.x0, b.y0, b.x1, b.y1], radius=10, fill=fill, outline=outline, width=2)
            cx = (b.x0 + b.x1) // 2
            cy = (b.y0 + b.y1) // 2
            d.text((cx, cy), b.label, fill=text_col, font=self._f_btn, anchor="mm")

        # Subtle laser pointer dot
        if cursor_xy is not None:
            cx, cy = cursor_xy
            if 0 <= cx <= PANEL_W and 0 <= cy <= PANEL_H:
                d.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=(56, 189, 248, 220), outline=(255, 255, 255, 255), width=2)

        return img.tobytes(), buttons

