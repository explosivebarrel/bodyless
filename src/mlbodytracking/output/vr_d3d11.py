"""Low-level D3D11 texture uploader, OpenVR matrix math, and SteamVR process helpers."""

from __future__ import annotations

import ctypes
import os
from typing import Any

import numpy as np


def _build_hmd_matrix34(openvr_mod: Any, pos_xyz: tuple[float, float, float], rot_pyr: tuple[float, float, float]) -> Any:
    """Build OpenVR HmdMatrix34_t from translation (x, y, z) and Euler (pitch, yaw, roll) deg."""
    from scipy.spatial.transform import Rotation as Rot
    pitch, yaw, roll = rot_pyr
    mat = Rot.from_euler("yxz", [yaw, pitch, roll], degrees=True).as_matrix()
    m34 = openvr_mod.HmdMatrix34_t()
    for r in range(3):
        for c in range(3):
            m34.m[r][c] = float(mat[r, c])
        m34.m[r][3] = float(pos_xyz[r])
    return m34


def _com_call(obj_ptr: ctypes.c_void_p, idx: int, restype: Any, argtypes: list[Any], *args: Any) -> Any:
    vtbl = ctypes.cast(ctypes.cast(obj_ptr, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
    fn_type = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)
    return fn_type(vtbl[idx])(obj_ptr, *args)


class _D3D11TextureUploader:
    """Zero-dependency D3D11 texture uploader for flicker-free OpenVR SetOverlayTexture."""

    def __init__(self, width: int, height: int) -> None:
        import ctypes.wintypes as wt

        class _TEX2D_DESC(ctypes.Structure):
            _fields_ = [
                ("Width", wt.UINT), ("Height", wt.UINT),
                ("MipLevels", wt.UINT), ("ArraySize", wt.UINT),
                ("Format", wt.UINT),
                ("SampleDesc_Count", wt.UINT), ("SampleDesc_Quality", wt.UINT),
                ("Usage", wt.UINT), ("BindFlags", wt.UINT),
                ("CPUAccessFlags", wt.UINT), ("MiscFlags", wt.UINT),
            ]

        self.width = int(width)
        self.height = int(height)
        self._dev = ctypes.c_void_p()
        self._ctx = ctypes.c_void_p()
        self._tex = ctypes.c_void_p()

        d3d11 = ctypes.windll.d3d11
        fl = ctypes.c_uint()
        # D3D_DRIVER_TYPE_HARDWARE=1, D3D11_SDK_VERSION=7
        hr = d3d11.D3D11CreateDevice(
            None, 1, None, 0, None, 0, 7,
            ctypes.byref(self._dev), ctypes.byref(fl), ctypes.byref(self._ctx),
        )
        if hr != 0:
            raise RuntimeError(f"D3D11CreateDevice failed: 0x{hr & 0xFFFFFFFF:08x}")

        desc = _TEX2D_DESC(
            Width=self.width, Height=self.height, MipLevels=1, ArraySize=1,
            Format=28,  # DXGI_FORMAT_R8G8B8A8_UNORM
            SampleDesc_Count=1, SampleDesc_Quality=0,
            Usage=0,     # D3D11_USAGE_DEFAULT
            BindFlags=8, # D3D11_BIND_SHADER_RESOURCE
            CPUAccessFlags=0, MiscFlags=0,
        )
        hr2 = _com_call(
            self._dev, 5, ctypes.c_long,
            [ctypes.POINTER(_TEX2D_DESC), ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
            ctypes.byref(desc), None, ctypes.byref(self._tex),
        )
        if hr2 != 0:
            self.close()
            raise RuntimeError(f"CreateTexture2D failed: 0x{hr2 & 0xFFFFFFFF:08x}")

    @property
    def handle(self) -> ctypes.c_void_p:
        return self._tex

    def upload(self, rgba_buf: ctypes.Array) -> None:
        import ctypes.wintypes as wt
        # ID3D11DeviceContext::UpdateSubresource (vtable 48) + Flush (vtable 111)
        _com_call(
            self._ctx, 48, None,
            [ctypes.c_void_p, wt.UINT, ctypes.c_void_p, ctypes.c_void_p, wt.UINT, wt.UINT],
            self._tex, 0, None, rgba_buf, self.width * 4, 0,
        )
        _com_call(self._ctx, 111, None, [])

    def close(self) -> None:
        import ctypes.wintypes as wt
        for ptr_name in ("_tex", "_ctx", "_dev"):
            ptr = getattr(self, ptr_name, None)
            if ptr and ptr.value:
                try:
                    _com_call(ptr, 2, wt.ULONG, [])
                except Exception:
                    pass
                setattr(self, ptr_name, ctypes.c_void_p())


def _is_steamvr_running() -> bool:
    """Return True only when SteamVR's compositor is already running (Windows).

    Calling openvr.init(VRApplication_Overlay) while SteamVR is closed auto-launches
    vrserver/vrmonitor without an HMD and triggers SteamVR critical-error dialogs.
    """
    if os.name != "nt":
        return True
    try:
        import ctypes.wintypes as wt
        TH32CS_SNAPPROCESS = 0x00000002

        class PROCESSENTRY32W(ctypes.Structure):
            _fields_ = [
                ("dwSize", wt.DWORD),
                ("cntUsage", wt.DWORD),
                ("th32ProcessID", wt.DWORD),
                ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)),
                ("th32ModuleID", wt.DWORD),
                ("cntThreads", wt.DWORD),
                ("th32ParentProcessID", wt.DWORD),
                ("pcPriClassBase", wt.LONG),
                ("dwFlags", wt.DWORD),
                ("szExeFile", wt.WCHAR * 260),
            ]

        k32 = ctypes.windll.kernel32
        snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
        if snap == wt.HANDLE(-1).value:
            return False
        try:
            pe = PROCESSENTRY32W()
            pe.dwSize = ctypes.sizeof(PROCESSENTRY32W)
            ok = k32.Process32FirstW(snap, ctypes.byref(pe))
            while ok:
                if pe.szExeFile.lower() == "vrcompositor.exe":
                    return True
                ok = k32.Process32NextW(snap, ctypes.byref(pe))
        finally:
            k32.CloseHandle(snap)
    except Exception:
        return False
    return False


def _compute_gaze_alpha(
    hmd_mat34: np.ndarray,
    ov_mat34: np.ndarray,
    base_alpha: float,
    gaze_fade_deg: float,
) -> float:
    """Compute effective overlay alpha from angle between panel normal (+Z) and view ray."""
    if gaze_fade_deg <= 0.0:
        return float(base_alpha)
    ov_pos = ov_mat34[:, 3]
    hmd_pos = hmd_mat34[:, 3]
    to_hmd = hmd_pos - ov_pos
    dist = float(np.linalg.norm(to_hmd))
    if dist < 1e-4:
        return float(base_alpha)
    to_hmd /= dist
    ov_normal = ov_mat34[:, 2]
    n_norm = float(np.linalg.norm(ov_normal))
    if n_norm < 1e-4:
        return float(base_alpha)
    cos_ang = float(np.clip(np.dot(ov_normal / n_norm, to_hmd), -1.0, 1.0))
    angle_deg = float(np.degrees(np.arccos(cos_ang)))
    lo = max(0.0, gaze_fade_deg - 10.0)
    hi = gaze_fade_deg + 5.0
    if angle_deg <= lo:
        return float(base_alpha)
    if angle_deg >= hi:
        return 0.0
    t = (angle_deg - lo) / max(1e-4, hi - lo)
    return float(base_alpha * (1.0 - t))

