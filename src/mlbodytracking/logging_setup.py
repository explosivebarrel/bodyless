"""Central Log4j-style logging configuration for MLBodyTracking.

Writes structured, timestamped logs with severity level, thread name, logger
name, source filename:line, function name, and full exception tracebacks to:
  - console (INFO+)
  - logs/app.log (rotating, 10 MB x 5 backups, INFO+ by default)
  - logs/error.log (rotating, 5 MB x 3 backups, WARNING+ with tracebacks)

Also installs ``sys.excepthook`` and ``threading.excepthook`` so uncaught
exceptions in any thread are recorded cleanly.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_FORMAT = (
    "%(asctime)s.%(msecs)03d | %(levelname)-7s | %(threadName)-14s | "
    "%(name)s (%(filename)s:%(lineno)d %(funcName)s) | %(message)s"
)
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"

CONSOLE_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
CONSOLE_DATEFMT = "%H:%M:%S"

_CONFIGURED = False


def setup_logging(
    log_dir: str | Path = "logs",
    level: int | str | None = None,
    install_hooks: bool = True,
) -> Path:
    """Configure root logging with console + rotating app.log + error.log (idempotent)."""
    global _CONFIGURED
    if level is None:
        env_lvl = os.environ.get("MLBT_LOG_LEVEL", "INFO").strip().upper()
        level = getattr(logging, env_lvl, logging.INFO)
    elif isinstance(level, str):
        level = getattr(logging, level.strip().upper(), logging.INFO)

    target_dir = Path(log_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    app_log = target_dir / "app.log"
    err_log = target_dir / "error.log"

    root = logging.getLogger()
    root.setLevel(min(level, logging.INFO))

    if _CONFIGURED:
        return app_log

    # Remove bare default handlers created by early basicConfig calls
    for h in list(root.handlers):
        root.removeHandler(h)

    file_fmt = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATEFMT)
    console_fmt = logging.Formatter(CONSOLE_FORMAT, datefmt=CONSOLE_DATEFMT)

    # 1. Console handler
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)
    console.setFormatter(console_fmt)
    root.addHandler(console)

    # 2. Rotating full application log (INFO+)
    app_handler = RotatingFileHandler(
        str(app_log),
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    app_handler.setLevel(level)
    app_handler.setFormatter(file_fmt)
    root.addHandler(app_handler)

    # 3. Rotating warning/error log (WARNING+ with full stack traces)
    err_handler = RotatingFileHandler(
        str(err_log),
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    err_handler.setLevel(logging.WARNING)
    err_handler.setFormatter(file_fmt)
    root.addHandler(err_handler)

    # Quiet down noisy third-party loggers slightly
    for noisy in ("uvicorn.access", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if install_hooks:
        _install_excepthooks()

    _CONFIGURED = True
    logging.getLogger("mlbodytracking").info(
        "Logging initialized (level=%s, app_log=%s, error_log=%s)",
        logging.getLevelName(level),
        app_log,
        err_log,
    )
    return app_log


def _install_excepthooks() -> None:
    log = logging.getLogger("mlbodytracking.uncaught")
    orig_sys = sys.excepthook

    def _sys_hook(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            orig_sys(exc_type, exc_value, exc_tb)
            return
        log.critical("Uncaught exception in main thread", exc_info=(exc_type, exc_value, exc_tb))
        orig_sys(exc_type, exc_value, exc_tb)

    sys.excepthook = _sys_hook

    if hasattr(threading, "excepthook"):
        orig_thread = threading.excepthook

        def _thread_hook(args):
            tname = args.thread.name if args.thread is not None else "unknown"
            log.error(
                "Uncaught exception in thread %s",
                tname,
                exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
            )
            orig_thread(args)

        threading.excepthook = _thread_hook
