"""Consent-gated background installer for optional GPU runtimes and models.

Never starts automatically — only runs when explicitly triggered via
POST /api/runtime/install after user confirmation.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("mlbodytracking.installer")


@dataclass
class _InstallState:
    running: bool = False
    done: bool = False
    phase: str = "idle"
    progress_pct: float = 0.0
    message: str = ""
    error: str | None = None
    log: list[str] = field(default_factory=list)
    started_at: float | None = None
    finished_at: float | None = None

    def snapshot(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "done": self.done,
            "phase": self.phase,
            "progress_pct": round(self.progress_pct, 1),
            "message": self.message,
            "error": self.error,
            "log": list(self.log[-40:]),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


_lock = threading.Lock()
_state = _InstallState()


def get_install_status() -> dict[str, Any]:
    with _lock:
        return _state.snapshot()


def _append_log(line: str, progress: float | None = None, message: str | None = None, phase: str | None = None) -> None:
    clean = line.strip()
    with _lock:
        if clean:
            _state.log.append(clean)
            if len(_state.log) > 200:
                _state.log = _state.log[-200:]
        if progress is not None:
            _state.progress_pct = max(0.0, min(100.0, progress))
        if message is not None:
            _state.message = message
        if phase is not None:
            _state.phase = phase


def _run_pip_command(args: list[str], start_pct: float, end_pct: float, label: str) -> None:
    _append_log(f"> {' '.join(args)}", progress=start_pct, message=label, phase="installing_runtime")
    proc = subprocess.Popen(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None
    step_count = 0
    for line in proc.stdout:
        step_count += 1
        frac = min(0.95, step_count / 40.0)
        _append_log(line, progress=start_pct + (end_pct - start_pct) * frac)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"pip command failed with exit code {rc}: {label}")
    _append_log(f"OK: {label}", progress=end_pct)


def _worker(install_runtime: bool) -> None:
    try:
        if install_runtime:
            if getattr(sys, "frozen", False):
                raise RuntimeError(
                    "In the standalone Windows .exe build, pip is not bundled. "
                    "Please install the GPU runtime pack or run from the Python environment: "
                    "pip install onnxruntime-gpu && pip install rtmlib --no-deps && pip install tqdm"
                )
            _run_pip_command(
                [sys.executable, "-m", "pip", "install", "--upgrade", "onnxruntime-gpu"],
                start_pct=5.0,
                end_pct=70.0,
                label="Installing onnxruntime-gpu (CUDA)",
            )
            _run_pip_command(
                [sys.executable, "-m", "pip", "install", "--no-deps", "rtmlib"],
                start_pct=70.0,
                end_pct=88.0,
                label="Installing rtmlib (--no-deps)",
            )
            _run_pip_command(
                [sys.executable, "-m", "pip", "install", "tqdm"],
                start_pct=88.0,
                end_pct=100.0,
                label="Installing tqdm",
            )
        with _lock:
            _state.progress_pct = 100.0
            _state.phase = "done"
            _state.message = "Installation complete. Restart BodyLess to activate GPU tracking."
            _state.done = True
            _state.running = False
            _state.finished_at = time.time()
        log.info("runtime_installer: completed successfully")
    except Exception as exc:
        log.exception("runtime_installer: failed")
        with _lock:
            _state.phase = "error"
            _state.error = str(exc)
            _state.message = f"Failed: {exc}"
            _state.done = False
            _state.running = False
            _state.finished_at = time.time()


def start_install(install_runtime: bool = True) -> dict[str, Any]:
    """Start background installation if not already running."""
    with _lock:
        if _state.running:
            return _state.snapshot()
        _state.running = True
        _state.done = False
        _state.error = None
        _state.phase = "starting"
        _state.progress_pct = 1.0
        _state.message = "Preparing installation…"
        _state.log = []
        _state.started_at = time.time()
        _state.finished_at = None

    t = threading.Thread(target=_worker, args=(install_runtime,), name="runtime-installer", daemon=True)
    t.start()
    return get_install_status()
