# -*- mode: python ; coding: utf-8 -*-
"""Thin windowed PyInstaller spec for BodyLess (Windows 10/11).

Intentionally excludes heavy GPU runtimes (CUDA/TensorRT/onnxruntime-gpu) and
AI model weights so the distributable stays small. On first use, the app
checks installed runtimes/models via mlbodytracking.runtime_check and asks
explicit user consent before downloading.
"""

from pathlib import Path
from PyInstaller.utils.hooks import collect_all

ROOT = Path(SPECPATH).resolve().parents[1]

webview_datas, webview_binaries, webview_hidden = collect_all("webview")
pn_datas, pn_binaries, pn_hidden = collect_all("pythonnet")
cl_datas, cl_binaries, cl_hidden = collect_all("clr_loader")

datas = [
    (str(ROOT / "web" / "dist"), "web/dist"),
] + webview_datas + pn_datas + cl_datas

binaries = webview_binaries + pn_binaries + cl_binaries

# Include OpenVR native driver if already built
driver_dll = ROOT / "drivers" / "bodyless_openvr" / "driver_bodyless.dll"
if driver_dll.exists():
    datas.append((str(driver_dll), "drivers/bodyless_openvr"))

hiddenimports = [
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
    "pystray._win32",
    "clr",
    "pythonnet",
    "clr_loader",
] + webview_hidden + pn_hidden + cl_hidden

excludes = [
    "onnxruntime",
    "torch",
    "torchvision",
    "torchaudio",
    "tensorrt",
    "pytest",
]

a = Analysis(
    [str(ROOT / "src" / "mlbodytracking" / "desktop.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="BodyLess",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,  # Windowed mode — no console window
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="BodyLess",
)
