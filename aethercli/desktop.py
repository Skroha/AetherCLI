"""Desktop shell, browser launcher and headless daemon entry points."""
from __future__ import annotations

import os
import platform
import shutil
import signal
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import config, os_tools
from .runtime import (
    DAEMON_PID_FILE,
    DESKTOP_ENTRY_PATH,
    ICON_PATH,
    UI_STATE_FILE,
    AppRuntime,
    active_ui_session,
    auth_headers,
    create_server,
    get_daemon_pid,
)

__all__ = [
    "AppRuntime",
    "create_desktop_server",
    "ensure_desktop_assets",
    "launch_desktop_app",
    "run_daemon",
]


def _main_script_path() -> Path:
    repo_main = Path(__file__).resolve().parent.parent / "main.py"
    if repo_main.exists():
        return repo_main
    return Path.home() / "AetherCLI" / "main.py"


def ensure_desktop_assets() -> dict[str, str]:
    """Install the SVG icon and the Linux .desktop entry."""
    from .runtime import ICON_SVG

    ICON_PATH.parent.mkdir(parents=True, exist_ok=True)
    ICON_PATH.write_text(ICON_SVG, encoding="utf-8")

    result = {"icon": str(ICON_PATH), "desktop": ""}
    if platform.system() == "Linux":
        DESKTOP_ENTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
        py = sys.executable or shutil.which("python3") or "python3"
        main_py = _main_script_path()
        DESKTOP_ENTRY_PATH.write_text(
            "[Desktop Entry]\n"
            "Type=Application\n"
            "Name=Aether\n"
            "GenericName=AI Companion\n"
            "Comment=Local AI Personal Companion & Task Manager\n"
            f'Exec="{py}" "{main_py}"\n'
            f"Icon={ICON_PATH}\n"
            "Terminal=false\n"
            "StartupNotify=true\n"
            "StartupWMClass=Aether\n"
            "Categories=Utility;Office;\n",
            encoding="utf-8",
        )
        DESKTOP_ENTRY_PATH.chmod(0o755)
        result["desktop"] = str(DESKTOP_ENTRY_PATH)
    return result


def _has_display() -> bool:
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def create_desktop_server(initial_checkin: bool = False, start_hidden: bool = False) -> tuple[AppRuntime, ThreadingHTTPServer]:
    """Create a running local HTTP server with an active UI state file."""
    runtime = AppRuntime(initial_checkin=initial_checkin)
    auth_token = runtime.auth_token
    server = create_server(runtime)
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}"

    config.ensure_dirs()
    UI_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.atomic_write_json(
        UI_STATE_FILE,
        {"pid": os.getpid(), "port": port, "url": url, "token": auth_token},
    )
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.4}, daemon=True).start()
    return runtime, server


def launch_desktop_app(initial_checkin: bool = False, start_hidden: bool = False) -> None:
    """Start the local web server and run the native GTK/WebKit2 + Tray shell."""
    ensure_desktop_assets()

    existing_session = active_ui_session()
    if existing_session:
        existing_url, existing_token = existing_session
        if initial_checkin:
            try:
                req = urllib.request.Request(
                    f"{existing_url}/api/checkin-now",
                    data=b"{}",
                    headers=auth_headers(existing_token, json_body=True),
                    method="POST",
                )
                urllib.request.urlopen(req, timeout=1.5).close()
            except (urllib.error.URLError, OSError):
                pass
        if not start_hidden:
            try:
                req = urllib.request.Request(
                    f"{existing_url}/api/show",
                    data=b"{}",
                    headers=auth_headers(existing_token, json_body=True),
                    method="POST",
                )
                urllib.request.urlopen(req, timeout=1.5).close()
            except (urllib.error.URLError, OSError):
                pass
        return

    runtime, server = create_desktop_server(initial_checkin=initial_checkin, start_hidden=start_hidden)
    page_url = f"http://{server.server_address[0]}:{server.server_address[1]}/?token={urllib.parse.quote(runtime.auth_token, safe='')}"

    try:
        if platform.system() == "Linux" and _has_display():
            from .native_shell import NativeDesktopShell

            shell = NativeDesktopShell(
                url=page_url,
                icon_path=ICON_PATH,
                on_checkin_timer=runtime.trigger_checkin_now,
                on_accountability_timer=runtime.maybe_run_accountability_check,
                on_timer_changed=lambda _mins: None,
                on_quit=lambda: threading.Thread(target=server.shutdown, daemon=True).start(),
                start_hidden=start_hidden,
            )
            runtime.attach_shell(
                on_show=shell.show_window,
                on_hide=shell.hide_window,
                on_timer_sync=lambda m: (shell.reschedule_checkin(), shell.sync_timer_menu(m)),
                on_quit=shell.quit_completely,
                on_show_mini=shell.show_mini_popup,
                is_mini=shell.is_mini_mode,
            )

            def _sig_handler(_signum: int, _frame: Any) -> None:
                shell.quit_completely()

            signal.signal(signal.SIGINT, _sig_handler)
            signal.signal(signal.SIGTERM, _sig_handler)
            shell.run()
            return

        # Cross-platform pywebview fallback (zero external browser).
        import webview  # type: ignore[import-not-found]

        win = webview.create_window(
            "Aether",
            page_url,
            width=1140,
            height=760,
            background_color="#0b1120",
        )
        runtime.attach_shell(
            on_show=win.show,
            on_hide=win.hide,
            on_timer_sync=lambda _m: None,
            on_quit=win.destroy,
        )
        webview.start()
    except ImportError as exc:
        raise RuntimeError(
            "Native WebKit2/pywebview backend unavailable. "
            "On Ubuntu install python3-gi gir1.2-webkit2-4.1, or `pip install pywebview`."
        ) from exc
    finally:
        server.shutdown()
        server.server_close()
        try:
            UI_STATE_FILE.unlink(missing_ok=True)
        except OSError:
            pass


def run_daemon() -> None:
    """Run a persistent headless check-in watcher (or desktop shell when possible)."""
    if platform.system() == "Linux" and _has_display():
        try:
            launch_desktop_app(initial_checkin=False, start_hidden=True)
            return
        except Exception:  # noqa: BLE001, S110
            pass

    config.ensure_dirs()
    existing = get_daemon_pid()
    if existing and existing != os.getpid():
        return

    DAEMON_PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.atomic_write_text(DAEMON_PID_FILE, str(os.getpid()))
    stop_event = threading.Event()

    def _stop(_signum: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    last_trigger = time.monotonic()
    try:
        while not stop_event.is_set():
            cfg = config.get_agent_config()
            mins = int(cfg.get("checkin_minutes", config.DEFAULT_CHECKIN_MINUTES) or 0)
            if mins <= 0:
                stop_event.wait(15.0)
                last_trigger = time.monotonic()
                continue

            interval_sec = mins * 60
            elapsed = time.monotonic() - last_trigger
            if elapsed >= interval_sec:
                last_trigger = time.monotonic()
                from . import agent

                msg = agent.build_checkin_message(cfg)
                os_tools.send_desktop_notification("Aether Check-in", msg)

                ui_session = active_ui_session()
                if ui_session:
                    ui_url, ui_token = ui_session
                    headers = auth_headers(ui_token, json_body=True)
                    try:
                        req = urllib.request.Request(
                            f"{ui_url}/api/checkin-now",
                            data=b"{}",
                            headers=headers,
                            method="POST",
                        )
                        urllib.request.urlopen(req, timeout=1.5).close()
                        req2 = urllib.request.Request(
                            f"{ui_url}/api/show",
                            data=b"{}",
                            headers=headers,
                            method="POST",
                        )
                        urllib.request.urlopen(req2, timeout=1.5).close()
                    except (urllib.error.URLError, OSError):
                        pass
                continue

            stop_event.wait(min(10.0, max(1.0, interval_sec - elapsed)))
    finally:
        try:
            if DAEMON_PID_FILE.exists() and DAEMON_PID_FILE.read_text().strip() == str(os.getpid()):
                DAEMON_PID_FILE.unlink()
        except OSError:
            pass
