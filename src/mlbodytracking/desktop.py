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
    """Run the full BodyLess backend + tracking pipeline in a background thread."""
    from mlbodytracking.main import main as run_backend

    server_holder["port"] = port
    run_backend(stop_event=stop_event, server_holder=server_holder)


def main() -> int:
    import os
    # PyInstaller --windowed sets sys.stdout/stderr to None, which breaks
    # libraries that call .isatty() or .write() (uvicorn, tqdm, etc.).
    if sys.stdin is None:
        sys.stdin = open(os.devnull, "r", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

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

    def _start_pystray() -> None:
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

    def _start_winforms_tray() -> None:
        """Create a native System.Windows.Forms.NotifyIcon on the pywebview UI thread.

        Avoids running pystray._win32 ctypes WNDPROC on a competing thread,
        which triggers clr.dll 0xc0000005 / 0x80131506 in frozen PyInstaller builds.
        """
        try:
            import clr  # type: ignore
            import io
            clr.AddReference("System.Windows.Forms")
            clr.AddReference("System.Drawing")
            from System.Drawing import Icon as DrawingIcon  # type: ignore
            from System.IO import MemoryStream  # type: ignore
            from System.Windows.Forms import ContextMenuStrip, NotifyIcon  # type: ignore

            img = _make_tray_icon_image(64)
            buf = io.BytesIO()
            img.save(buf, format="ICO")
            ico_bytes = buf.getvalue()
            ms = MemoryStream(ico_bytes)
            drawing_icon = DrawingIcon(ms)

            menu = ContextMenuStrip()
            item_open = menu.Items.Add("Open BodyLess")
            item_open.Click += lambda _s, _e: _show_window()
            item_priv = menu.Items.Add("Privacy: Hide Video")
            item_priv.Click += lambda _s, _e: _toggle_privacy_hide()
            item_browser = menu.Items.Add("Open in Browser")
            item_browser.Click += lambda _s, _e: webbrowser.open(base_url)
            menu.Items.Add("-")
            item_quit = menu.Items.Add("Quit")
            item_quit.Click += lambda _s, _e: _quit_app()

            ni = NotifyIcon()
            ni.Icon = drawing_icon
            ni.Text = "BodyLess"
            ni.ContextMenuStrip = menu
            ni.Visible = True
            ni.DoubleClick += lambda _s, _e: _show_window()

            class _TrayHandle:
                def stop(self) -> None:
                    try:
                        ni.Visible = False
                        ni.Dispose()
                    except Exception:
                        pass

            # Keep strong references alive so CLR GC cannot collect callbacks
            tray_ref["winforms_refs"] = (ni, menu, drawing_icon, ms, item_open, item_priv, item_browser, item_quit)
            tray_ref["icon"] = _TrayHandle()
            log.info("desktop: native WinForms tray icon ready")
        except Exception:
            log.exception("desktop: failed to initialize WinForms tray icon")

    if not os.environ.get("BODYLESS_NO_TRAY") and sys.platform != "win32":
        tray_thread = threading.Thread(target=_start_pystray, name="bodyless-tray", daemon=True)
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
        storage_dir = os.path.join(os.environ.get("LOCALAPPDATA") or os.getcwd(), "BodyLess", "webview")
        os.makedirs(storage_dir, exist_ok=True)
        log.info("desktop: starting pywebview (gui=%s, storage=%s) at %s",
                 "edgechromium" if sys.platform == "win32" else "auto", storage_dir, base_url)
        def _after_start() -> None:
            if not os.environ.get("BODYLESS_NO_TRAY") and sys.platform == "win32":
                try:
                    from webview.platforms.winforms import BrowserView  # type: ignore
                    form = BrowserView.instances.get(win.uid)
                    if form is not None:
                        from System import Action  # type: ignore
                        form.Invoke(Action(_start_winforms_tray))
                except Exception:
                    log.exception("desktop: failed to dispatch WinForms tray icon")

        if sys.platform == "win32":
            webview.start(func=_after_start, gui="edgechromium", debug=False, storage_path=storage_dir)
        else:
            webview.start(debug=False, storage_path=storage_dir)
        log.info("desktop: pywebview exited cleanly")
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
