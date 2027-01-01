"""Desktop launcher for BodyLess: background server + WebView window + tray icon.

Designed to run windowed (no console) on Windows 10/11 (Edge WebView2) and
Linux (WebKitGTK). Falls back to opening the system browser if pywebview is
not installed.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
import urllib.request
import webbrowser
from typing import Any

log = logging.getLogger("mlbodytracking.desktop")


def _make_tray_icon_image(size: int = 64):
    """Generate a minimal BodyLess icon in memory via Pillow."""
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    pad = max(2, size // 16)
    draw.ellipse((pad, pad, size - pad, size - pad), fill=(14, 20, 23, 255), outline=(130, 211, 244, 255), width=max(2, size // 14))
    inner = size // 4
    draw.ellipse((inner, inner, size - inner, size - inner), fill=(130, 211, 244, 255))
    return img


def _http_post_json(url: str, payload: dict[str, Any]) -> None:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=2.0):
        pass


def _wait_for_server(url: str, timeout_s: float = 25.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/api/status", timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.15)
    return False


def _run_server_thread(host: str, port: int, stop_event: threading.Event, server_holder: dict[str, Any]) -> None:
    """Run BodyLess backend + uvicorn inside a background thread."""
    import uvicorn
    from mlbodytracking.config import AppConfig
    from mlbodytracking.context import AppContext
    from mlbodytracking.capture.source import SourceHub, build_source
    from mlbodytracking.capture.multi import MultiCameraHub, build_secondary_source
    from mlbodytracking.server.app import create_app
    from mlbodytracking.port import ensure_port_available

    config = AppConfig.load()
    config.server.host = host
    config.server.port = port
    source = SourceHub(build_source(config))
    extras = [build_secondary_source(ec) for ec in getattr(config, "extra_cameras", []) if ec.enabled]
    multi_hub = MultiCameraHub(source, build_secondary_source(config.secondary_camera), extras=extras)
    runtime = AppContext({
        "config": config, "solver": None, "sender": None,
        "steamvr": None, "slimevr": None, "filters": None,
        "camera": source, "multi_hub": multi_hub,
        "pattern": None, "telemetry": None,
        "anthro_collect": None, "anthro_result": None,
        "preview_clients": 0, "pipeline": None,
    })

    app = create_app(source, config.camera, pose_worker=None, solver=None, runtime=runtime)
    actual_port, _ = ensure_port_available(host, port, match="mlbodytracking")
    server_holder["port"] = actual_port
    server_holder["runtime"] = runtime
    server_holder["source"] = source
    server_holder["multi_hub"] = multi_hub

    uv_cfg = uvicorn.Config(app, host=host, port=actual_port, log_level="warning", timeout_graceful_shutdown=2)
    server = uvicorn.Server(uv_cfg)
    server_holder["uvicorn"] = server

    def _watcher() -> None:
        stop_event.wait()
        server.should_exit = True

    threading.Thread(target=_watcher, name="desktop-stop-watch", daemon=True).start()
    try:
        server.run()
    finally:
        if runtime.get("shutdown_event") is not None:
            runtime["shutdown_event"].set()
        multi_hub.close()
        source.close()


def main() -> int:
    from mlbodytracking.logging_setup import setup_logging
    from mlbodytracking.config import AppConfig

    setup_logging()
    cfg = AppConfig.load()
    host = cfg.server.host or "127.0.0.1"
    port = int(cfg.server.port or 8100)

    stop_event = threading.Event()
    server_holder: dict[str, Any] = {"port": port}
    srv_thread = threading.Thread(
        target=_run_server_thread,
        args=(host, port, stop_event, server_holder),
        name="bodyless-server",
        daemon=True,
    )
    srv_thread.start()

    base_url = f"http://{host}:{server_holder['port']}"
    if not _wait_for_server(base_url, timeout_s=20.0):
        log.error("desktop: backend did not become ready at %s", base_url)
        stop_event.set()
        return 1

    base_url = f"http://{host}:{server_holder['port']}"
    window_ref: dict[str, Any] = {"window": None}
    tray_ref: dict[str, Any] = {"icon": None}

    def _quit_app() -> None:
        stop_event.set()
        icon = tray_ref.get("icon")
        if icon is not None:
            try:
                icon.stop()
            except Exception:
                pass
        win = window_ref.get("window")
        if win is not None:
            try:
                win.destroy()
            except Exception:
                pass

    def _show_window() -> None:
        win = window_ref.get("window")
        if win is not None:
            try:
                win.show()
                win.restore()
            except Exception:
                pass
        else:
            webbrowser.open(base_url)

    def _toggle_privacy_hide() -> None:
        try:
            _http_post_json(f"{base_url}/api/overlay", {"privacy_mode": "hide"})
        except Exception:
            log.exception("desktop: failed to enable privacy hide from tray")

    def _start_tray() -> None:
        try:
            import pystray
        except ImportError:
            log.info("desktop: pystray not installed — running without tray icon")
            return

        image = _make_tray_icon_image(64)
        menu = pystray.Menu(
            pystray.MenuItem("Open BodyLess", lambda _i, _it: _show_window(), default=True),
            pystray.MenuItem("Privacy: Hide Video", lambda _i, _it: _toggle_privacy_hide()),
            pystray.MenuItem("Open in Browser", lambda _i, _it: webbrowser.open(base_url)),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit", lambda _i, _it: _quit_app()),
        )
        icon = pystray.Icon("bodyless", image, "BodyLess", menu)
        tray_ref["icon"] = icon
        icon.run()

    tray_thread = threading.Thread(target=_start_tray, name="bodyless-tray", daemon=True)
    tray_thread.start()

    try:
        import webview  # type: ignore

        win = webview.create_window(
            "BodyLess",
            base_url,
            width=1360,
            height=860,
            min_size=(960, 620),
            background_color="#0e1417",
        )
        window_ref["window"] = win

        def _on_closing() -> bool:
            # Hide to tray instead of killing tracking if tray icon is active
            if tray_ref.get("icon") is not None and not stop_event.is_set():
                try:
                    win.hide()
                    return False
                except Exception:
                    pass
            stop_event.set()
            return True

        win.events.closing += _on_closing
        webview.start(debug=False)
    except ImportError:
        log.warning("desktop: pywebview not installed — opening default browser at %s", base_url)
        webbrowser.open(base_url)
        try:
            while not stop_event.is_set() and srv_thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
    finally:
        _quit_app()
        srv_thread.join(timeout=4.0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
