"""Enumerate video capture devices with DirectShow friendly names (#id name).

Matches OpenCV CAP_DSHOW device indices 1:1 on Windows using COM ICreateDevEnum
with zero external dependencies. Falls back to probing VideoCapture indices on
non-Windows platforms.
"""

from __future__ import annotations

import os
from typing import Any


def _enumerate_dshow_names() -> list[str]:
    """Return DirectShow VideoInputDevice FriendlyNames in OpenCV index order."""
    import ctypes
    import uuid
    from ctypes import wintypes

    ole32 = ctypes.windll.ole32
    oleaut32 = ctypes.windll.oleaut32

    class GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    def make_guid(s: str) -> GUID:
        u = uuid.UUID(s)
        return GUID(
            u.time_low,
            u.time_mid,
            u.time_hi_version,
            (ctypes.c_ubyte * 8)(*u.bytes[8:]),
        )

    class VARIANT(ctypes.Structure):
        _fields_ = [
            ("vt", wintypes.WORD),
            ("r1", wintypes.WORD),
            ("r2", wintypes.WORD),
            ("r3", wintypes.WORD),
            ("val", ctypes.c_void_p),
            ("pad", ctypes.c_void_p),
        ]

    clsid_sys_enum = make_guid("{62BE5D10-60EB-11d0-BD3B-00A0C911CE86}")
    iid_create_enum = make_guid("{29840822-5B84-11D0-BD3B-00A0C911CE86}")
    clsid_video_cat = make_guid("{860BB310-5D01-11d0-BD3B-00A0C911CE86}")
    iid_prop_bag = make_guid("{55272A00-42CB-11CE-8135-00AA004BB851}")

    # COINIT_MULTITHREADED (0) or COINIT_APARTMENTTHREADED (2); handle RPC_E_CHANGED_MODE cleanly
    hr_init = ole32.CoInitializeEx(None, 2)
    should_uninit = hr_init in (0, 1)

    names: list[str] = []
    dev_enum = ctypes.c_void_p()
    enum_mon = ctypes.c_void_p()
    try:
        hr = ole32.CoCreateInstance(
            ctypes.byref(clsid_sys_enum), None, 1,
            ctypes.byref(iid_create_enum), ctypes.byref(dev_enum),
        )
        if hr != 0 or not dev_enum:
            return []

        vtbl = ctypes.cast(
            ctypes.cast(dev_enum, ctypes.POINTER(ctypes.c_void_p))[0],
            ctypes.POINTER(ctypes.c_void_p),
        )
        create_enum = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(GUID),
            ctypes.POINTER(ctypes.c_void_p), wintypes.DWORD,
        )(vtbl[3])

        if create_enum(dev_enum, ctypes.byref(clsid_video_cat), ctypes.byref(enum_mon), 0) != 0 or not enum_mon:
            return []

        m_vtbl = ctypes.cast(
            ctypes.cast(enum_mon, ctypes.POINTER(ctypes.c_void_p))[0],
            ctypes.POINTER(ctypes.c_void_p),
        )
        next_fn = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, wintypes.ULONG,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(wintypes.ULONG),
        )(m_vtbl[3])

        while True:
            mon = ctypes.c_void_p()
            fetched = wintypes.ULONG()
            if next_fn(enum_mon, 1, ctypes.byref(mon), ctypes.byref(fetched)) != 0 or not mon:
                break
            mon_vtbl = ctypes.cast(
                ctypes.cast(mon, ctypes.POINTER(ctypes.c_void_p))[0],
                ctypes.POINTER(ctypes.c_void_p),
            )
            bind_storage = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p),
            )(mon_vtbl[9])
            prop_bag = ctypes.c_void_p()
            if bind_storage(mon, None, None, ctypes.byref(iid_prop_bag), ctypes.byref(prop_bag)) == 0 and prop_bag:
                pb_vtbl = ctypes.cast(
                    ctypes.cast(prop_bag, ctypes.POINTER(ctypes.c_void_p))[0],
                    ctypes.POINTER(ctypes.c_void_p),
                )
                read_fn = ctypes.WINFUNCTYPE(
                    ctypes.c_long, ctypes.c_void_p, wintypes.LPCWSTR,
                    ctypes.POINTER(VARIANT), ctypes.c_void_p,
                )(pb_vtbl[3])
                v = VARIANT()
                oleaut32.VariantInit(ctypes.byref(v))
                if read_fn(prop_bag, "FriendlyName", ctypes.byref(v), None) == 0 and v.val:
                    names.append(ctypes.wstring_at(v.val))
                else:
                    names.append("Unknown Camera")
                oleaut32.VariantClear(ctypes.byref(v))
                ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(pb_vtbl[2])(prop_bag)
            ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(mon_vtbl[2])(mon)
    finally:
        if enum_mon:
            m_vtbl = ctypes.cast(
                ctypes.cast(enum_mon, ctypes.POINTER(ctypes.c_void_p))[0],
                ctypes.POINTER(ctypes.c_void_p),
            )
            ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(m_vtbl[2])(enum_mon)
        if dev_enum:
            vtbl = ctypes.cast(
                ctypes.cast(dev_enum, ctypes.POINTER(ctypes.c_void_p))[0],
                ctypes.POINTER(ctypes.c_void_p),
            )
            ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vtbl[2])(dev_enum)
        if should_uninit:
            ole32.CoUninitialize()
    return names


def list_capture_devices() -> list[dict[str, Any]]:
    """Return available capture devices formatted as {index, name, label: '#id name'}."""
    if os.name == "nt":
        try:
            names = _enumerate_dshow_names()
            if names:
                return [
                    {"index": i, "name": n, "label": f"#{i} {n}"}
                    for i, n in enumerate(names)
                ]
        except Exception:
            pass

    # Fallback: probe indices 0..7
    import cv2
    out: list[dict[str, Any]] = []
    for i in range(8):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            out.append({"index": i, "name": f"Camera {i}", "label": f"#{i} Camera {i}"})
        cap.release()
    return out


_MODE_CACHE: dict[str, list[dict[str, Any]]] = {}


def clear_mode_cache() -> None:
    """Drop the in-memory mode cache (used after forced re-probing)."""
    _MODE_CACHE.clear()

_FORMAT_TO_FOURCC: dict[str, str] = {
    "yuyv422": "YUY2",
    "mjpeg": "MJPG",
    "nv12": "NV12",
    "h264": "H264",
    "yuv420p": "I420",
    "yvyu422": "YVYU",
    "uyvy422": "UYVY",
}


def _format_to_fourcc(fmt: str) -> str:
    key = (fmt or "").strip().lower()
    return _FORMAT_TO_FOURCC.get(key, key.upper())


def list_camera_modes(
    index: int, name: str | None = None, dshow: bool = True
) -> list[dict[str, Any]]:
    """Query supported (width, height, fps, formats, fourccs) modes for a capture device."""
    import re
    import shutil
    import subprocess

    dev_name = name
    dup_num = 0
    if os.name == "nt":
        devs = list_capture_devices()
        if not dev_name:
            for d in devs:
                if d["index"] == index:
                    dev_name = d["name"]
                    break
        if dev_name:
            dup_num = sum(1 for d in devs if d["index"] < index and d["name"] == dev_name)

    cache_key = f"{index}:{dev_name or ''}:{'dshow' if dshow else 'msmf'}"
    if cache_key in _MODE_CACHE:
        return _MODE_CACHE[cache_key]

    # Prefer empirically verified modes from disk cache if available
    try:
        from mlbodytracking.capture.probe import device_fingerprint, load_cached_profile

        fp = device_fingerprint(dev_name, dup_num, dshow)
        cached_prof = load_cached_profile(fp)
        if cached_prof and cached_prof.get("modes"):
            out_verified = list(cached_prof["modes"])
            _MODE_CACHE[cache_key] = out_verified
            return out_verified
    except Exception:
        pass

    modes_map: dict[tuple[int, int, int], set[str]] = {}
    if os.name == "nt" and dev_name and shutil.which("ffmpeg"):
        try:
            cmd = [
                "ffmpeg", "-hide_banner", "-f", "dshow", "-list_options", "true",
                "-video_device_number", str(dup_num),
                "-i", f"video={dev_name}",
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=4,
            )
            txt = (proc.stdout or "") + "\n" + (proc.stderr or "")
            pat = re.compile(r"(?:pixel_format|vcodec)=([^\s]+).*?max s=(\d+)x(\d+)\s+fps=([0-9.]+)")
            for m in pat.finditer(txt):
                fmt, w, h, fps = m.group(1), int(m.group(2)), int(m.group(3)), int(round(float(m.group(4))))
                if w > 0 and h > 0 and fps > 0:
                    modes_map.setdefault((w, h, fps), set()).add(fmt)
        except Exception:
            pass

    if os.name == "nt" and not dshow:
        # DirectShow often omits compressed MJPG 30fps modes that Windows MediaFoundation
        # (CAP_MSMF) negotiates natively without locking the camera here.
        seen_res = {w_h for (w_h, _) in [((k[0], k[1]), k[2]) for k in modes_map]}
        base_res = [(1920, 1080), (1440, 1080), (1280, 960), (1280, 720), (640, 480), (640, 360)]
        for rw, rh in base_res:
            if not seen_res or (rw, rh) in seen_res or (rw, rh) == (1440, 1080):
                # Replace low-fps uncompressed dshow-only caps with MSMF 30fps entries
                for stale in [k for k in modes_map if k[0] == rw and k[1] == rh and k[2] < 30]:
                    del modes_map[stale]
                modes_map.setdefault((rw, rh, 30), set()).add("mjpeg")
        if not modes_map:
            for rw, rh in base_res:
                modes_map[(rw, rh, 30)] = {"mjpeg"}

    if modes_map:
        out = [
            {
                "width": w,
                "height": h,
                "fps": fps,
                "formats": sorted(fmts),
                "fourccs": sorted({_format_to_fourcc(f) for f in fmts}),
                "label": f"{w}×{h} · {fps} fps",
            }
            for (w, h, fps), fmts in sorted(
                modes_map.items(),
                key=lambda kv: (kv[0][0] * kv[0][1], kv[0][2]),
                reverse=True,
            )
        ]
    else:
        out = [
            {"width": 1920, "height": 1080, "fps": 30, "formats": [], "fourccs": [], "label": "1920×1080 · 30 fps"},
            {"width": 1280, "height": 720, "fps": 30, "formats": [], "fourccs": [], "label": "1280×720 · 30 fps"},
            {"width": 640, "height": 480, "fps": 30, "formats": [], "fourccs": [], "label": "640×480 · 30 fps"},
            {"width": 640, "height": 360, "fps": 30, "formats": [], "fourccs": [], "label": "640×360 · 30 fps"},
        ]

    _MODE_CACHE[cache_key] = out
    return out
