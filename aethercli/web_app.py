"""Lightweight local web server, native desktop window host, and background tray watcher.

Zero external web browser dependency: renders the animated HTML UI inside
NativeDesktopShell (GTK3 + WebKit2 + Ubuntu top-bar tray icon) or pywebview.
"""
from __future__ import annotations

import ast
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from . import agent, config, memory, os_tools

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML = STATIC_DIR / "index.html"
ICON_PATH = Path.home() / ".local" / "share" / "icons" / "aethercli.svg"
DESKTOP_ENTRY_PATH = Path.home() / ".local" / "share" / "applications" / "aethercli.desktop"
DAEMON_PID_FILE = config.CONFIG_DIR / "daemon.pid"
UI_STATE_FILE = config.CONFIG_DIR / "ui.json"

ICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0f172a"/>
      <stop offset="100%" stop-color="#0b1120"/>
    </linearGradient>
    <radialGradient id="orb" cx="40%" cy="35%" r="65%">
      <stop offset="0%" stop-color="#7dd3fc"/>
      <stop offset="50%" stop-color="#38bdf8"/>
      <stop offset="100%" stop-color="#818cf8"/>
    </radialGradient>
    <linearGradient id="ring" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.9"/>
      <stop offset="100%" stop-color="#818cf8" stop-opacity="0.35"/>
    </linearGradient>
  </defs>
  <rect x="6" y="6" width="116" height="116" rx="28" fill="url(#bg)" stroke="#1e293b" stroke-width="3"/>
  <circle cx="64" cy="64" r="40" fill="none" stroke="url(#ring)" stroke-width="3.5"/>
  <circle cx="64" cy="64" r="24" fill="url(#orb)"/>
  <circle cx="55" cy="54" r="6" fill="#ffffff" fill-opacity="0.65"/>
</svg>
"""


def _main_script_path() -> Path:
    repo_main = Path(__file__).resolve().parent.parent / "main.py"
    if repo_main.exists():
        return repo_main
    return Path.home() / "AetherCLI" / "main.py"


def ensure_desktop_assets() -> dict[str, str]:
    """Install SVG icon and ~/.local/share/applications/aethercli.desktop on Linux."""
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


# ---------------------------------------------------------------------------
# Process & daemon helpers
# ---------------------------------------------------------------------------
def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def get_daemon_pid() -> int | None:
    try:
        pid = int(DAEMON_PID_FILE.read_text().strip())
        if _pid_alive(pid):
            return pid
    except (FileNotFoundError, ValueError, OSError):
        pass
    return None


def _active_ui_url() -> str | None:
    try:
        data = json.loads(UI_STATE_FILE.read_text())
        url = data.get("url", "")
        pid = int(data.get("pid", 0))
        if url and _pid_alive(pid):
            with urllib.request.urlopen(f"{url}/api/health", timeout=0.8) as resp:
                if resp.status == 200:
                    return url
    except (FileNotFoundError, json.JSONDecodeError, ValueError, OSError, urllib.error.URLError):
        pass
    return None


def ensure_daemon_running() -> int | None:
    """Return running background tray/daemon PID if active (or start headless watcher)."""
    ui_url = _active_ui_url()
    if ui_url:
        try:
            data = json.loads(UI_STATE_FILE.read_text())
            return int(data.get("pid", 0)) or None
        except (FileNotFoundError, json.JSONDecodeError, ValueError):
            pass
    existing = get_daemon_pid()
    if existing is not None:
        return existing
    cfg = config.get_agent_config()
    if (cfg.get("checkin_minutes") or 0) <= 0:
        return None
    py = sys.executable or shutil.which("python3") or "python3"
    main_py = _main_script_path()
    if not main_py.exists():
        return None
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if platform.system() == "Windows":
        kwargs["creationflags"] = 0x00000008 | 0x00000200
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen([py, str(main_py), "--daemon"], **kwargs)
    return proc.pid


# ---------------------------------------------------------------------------
# Shared state builder & command handler
# ---------------------------------------------------------------------------
class AppRuntime:
    """Thread-safe controller backing the HTTP/SSE API."""

    def __init__(self, initial_checkin: bool = False) -> None:
        self.server: ThreadingHTTPServer | None = None
        self.shutdown_event = threading.Event()
        self.pending_checkin_msg: str | None = None
        self._lock = threading.Lock()
        self._installed_models: list[str] = []

        self._on_show: Callable[[], None] | None = None
        self._on_hide: Callable[[], None] | None = None
        self._on_timer_sync: Callable[[int], None] | None = None
        self._on_quit: Callable[[], None] | None = None

        resolved_cfg, installed, _ = config.resolve_runtime_model()
        self._installed_models = installed
        memory.init_manager()
        self.carry_over = memory.rollover_tasks()
        agent.set_host(resolved_cfg.get("host", config.DEFAULT_HOST), resolved_cfg.get("language"))

        if initial_checkin:
            self.trigger_checkin_now()

    def attach_shell(
        self,
        on_show: Callable[[], None],
        on_hide: Callable[[], None],
        on_timer_sync: Callable[[int], None],
        on_quit: Callable[[], None],
    ) -> None:
        self._on_show = on_show
        self._on_hide = on_hide
        self._on_timer_sync = on_timer_sync
        self._on_quit = on_quit

    def show_window(self) -> None:
        if self._on_show is not None:
            self._on_show()

    def hide_window(self) -> None:
        if self._on_hide is not None:
            self._on_hide()

    def sync_timer(self, mins: int) -> None:
        if self._on_timer_sync is not None:
            self._on_timer_sync(mins)

    def build_state(self) -> dict[str, Any]:
        snap = memory.get_context_snapshot()
        cfg = config.get_agent_config()
        raw_cfg = config.load()
        st = os_tools.autostart_status()
        if not self._installed_models:
            self._installed_models = config.fetch_installed_models(cfg["host"], timeout=1.0)
        models = config.order_models(self._installed_models) if self._installed_models else [cfg["model"]]
        if cfg["model"] and cfg["model"] not in models:
            models.insert(0, cfg["model"])

        today = time.strftime("%Y-%m-%d")
        tasks = memory.load_tasks()
        for t in tasks:
            t["carry_over"] = bool(t.get("status") == "pending" and (t.get("due_date") or "9999") <= today)

        return {
            "config": {
                "host": cfg["host"],
                "model": cfg["model"],
                "models": models,
                "user_name": cfg["user_name"],
                "language": cfg["language"],
                "checkin_minutes": cfg["checkin_minutes"],
                "autostart": st["enabled"],
                "onboarded": bool(raw_cfg.get("onboarded")),
                "daemon_active": True,
            },
            "tasks": tasks,
            "events": snap.get("upcoming_events", []),
            "facts": _humanize_facts(snap.get("facts", [])),
            "preferences": snap.get("preferences", []),
            "activities": snap.get("recent_activities", []),
            "history": agent.get_history(),
            "carry_over_count": len([t for t in tasks if t.get("carry_over")]),
            "pending_checkin": self.pop_checkin(),
        }

    def pop_checkin(self) -> str | None:
        with self._lock:
            msg = self.pending_checkin_msg
            self.pending_checkin_msg = None
            return msg

    def trigger_checkin_now(self) -> str:
        msg = agent.build_checkin_message(config.get_agent_config())
        memory.log_activity("checkin", msg[:120])
        agent.record_assistant_message(msg)
        with self._lock:
            self.pending_checkin_msg = msg
        return msg

    def handle_slash_command(self, text: str) -> tuple[bool, str]:
        s = text.lstrip()
        if s.startswith("/"):
            parts = s[1:].split(maxsplit=1)
            cmd = parts[0].lower()
            rest = parts[1].strip() if len(parts) > 1 else ""
        elif s.startswith("+"):
            cmd, rest = "add", s[1:].strip()
        else:
            return False, ""

        if cmd == "add":
            if not rest:
                return True, "Usage: `/add <task title>`"
            task = memory.add_task(rest)
            return True, f"Added task **{task['id']}**: “{task['title']}” (due {task['due_date']})"
        if cmd == "done":
            if not rest:
                return True, "Usage: `/done <task id or keyword>`"
            return True, memory.complete_task(rest)
        if cmd in ("remember", "rem"):
            if not rest:
                return True, "Usage: `/remember <fact>`"
            return True, memory.add_fact(rest)
        if cmd == "event":
            if not rest:
                return True, "Usage: `/event <title> | <date/time>`"
            if "|" in rest:
                ev_title, ev_when = (p.strip() for p in rest.split("|", 1))
            else:
                ev_title, ev_when = rest.strip(), "upcoming"
            if not ev_title:
                return True, "Usage: `/event <title> | <date/time>`"
            ev = memory.add_event(ev_title, ev_when)
            return True, f"Scheduled **{ev['title']}** ({ev['when']})"
        if cmd == "timer":
            if not rest:
                cur = config.get_agent_config().get("checkin_minutes", config.DEFAULT_CHECKIN_MINUTES)
                lbl = f"{cur}m" if cur > 0 else "off"
                return True, f"Check-in timer is **{lbl}**. Use `/timer 30` or `/timer off`."
            arg = rest.lower()
            if arg in ("off", "0", "disable", "stop"):
                config.set_checkin_minutes(0)
                self.sync_timer(0)
                return True, "Check-in timer turned **off**."
            try:
                mins = int(arg.rstrip("m"))
                if mins <= 0:
                    raise ValueError
            except ValueError:
                return True, "Usage: `/timer <minutes>` (e.g. `/timer 30`) or `/timer off`"
            saved = config.set_checkin_minutes(mins)
            self.sync_timer(saved)
            return True, f"Check-in timer set to **{saved}m**."
        if cmd in ("help", "h"):
            return True, (
                "**Fast commands:**\n"
                "- `/add <task>` — add a task\n"
                "- `/done <id/keyword>` — complete a task\n"
                "- `/remember <fact>` — store a fact\n"
                "- `/event <title> | <when>` — schedule an exam/event\n"
                "- `/timer <minutes|off>` — set check-in interval"
            )
        return False, ""

    def dismiss_to_tray(self, lang: str = "bn", raw_text: str = "dismiss") -> str:
        """Log session end, return goodbye, and hide window while tray/timer remain active."""
        cfg = config.get_agent_config()
        bye = agent.dismissal_goodbye(lang, cfg.get("checkin_minutes", config.DEFAULT_CHECKIN_MINUTES))
        memory.log_activity("session-end", f"dismissed: {raw_text[:80]}")
        threading.Timer(1.5, self.hide_window).start()
        return bye

    def request_shutdown(self) -> None:
        self.shutdown_event.set()
        if self._on_quit is not None:
            self._on_quit()
        if self.server is not None:
            threading.Thread(target=self.server.shutdown, daemon=True).start()


def _humanize_facts(raw_facts: list[Any]) -> list[str]:
    """Turn any legacy dict-string facts into clean human-readable lines."""
    clean: list[str] = []
    skip_keys = {"name", "classes", "projects", "preferences", "habits", "people", "dates"}
    for item in raw_facts or []:
        text = str(item or "").strip()
        if not text:
            continue
        if text.startswith("{") and text.endswith("}"):
            parsed = None
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                try:
                    parsed = ast.literal_eval(text)
                except (ValueError, SyntaxError):
                    parsed = None
            if isinstance(parsed, dict):
                for key, val in parsed.items():
                    k_low = str(key).strip().lower()
                    if k_low == "name" and str(val).strip().lower() in ("aether", "friend", ""):
                        continue
                    if k_low == "jobs" and val == ["personal manager"]:
                        continue
                    if isinstance(val, list):
                        vals = [str(v).strip() for v in val if str(v).strip()]
                        if vals:
                            clean.append(f"{str(key).capitalize()}: {', '.join(vals)}")
                    elif isinstance(val, str) and val.strip():
                        if k_low not in skip_keys or k_low == "name":
                            clean.append(f"{str(key).capitalize()}: {val.strip()}")
                continue
        if text not in clean:
            clean.append(text)
    return clean


def _make_handler(runtime: AppRuntime):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, payload: Any, status: int = 200) -> None:
            self._send_bytes(
                json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                "application/json; charset=utf-8",
                status=status,
            )

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            try:
                data = json.loads(raw)
                return data if isinstance(data, dict) else {}
            except json.JSONDecodeError:
                return {}

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                if INDEX_HTML.exists():
                    self._send_bytes(INDEX_HTML.read_bytes(), "text/html; charset=utf-8")
                else:
                    self._send_bytes(b"<h1>Aether UI missing</h1>", "text/html; charset=utf-8", 404)
                return
            if path == "/favicon.svg":
                self._send_bytes(ICON_SVG.encode("utf-8"), "image/svg+xml")
                return
            if path == "/api/health":
                self._send_json({"ok": True, "pid": os.getpid()})
                return
            if path == "/api/state":
                self._send_json(runtime.build_state())
                return
            if path == "/api/search":
                q = ""
                if "?" in self.path:
                    from urllib.parse import parse_qs
                    q = parse_qs(self.path.split("?", 1)[1]).get("q", [""])[0]
                self._send_json(memory.fast_search(q))
                return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            data = self._read_json()

            if path == "/api/heartbeat":
                pending = runtime.pop_checkin()
                mins = int(config.get_agent_config().get("checkin_minutes", config.DEFAULT_CHECKIN_MINUTES) or 0)
                self._send_json({"ok": True, "pending_checkin": pending, "checkin_minutes": mins})
                return

            if path == "/api/show":
                runtime.show_window()
                self._send_json({"ok": True})
                return

            if path == "/api/hide":
                runtime.hide_window()
                self._send_json({"ok": True})
                return

            if path == "/api/tasks":
                title = (data.get("title") or "").strip()
                if not title:
                    self._send_json({"error": "Title required"}, status=400)
                    return
                task = memory.add_task(title, data.get("due_date") or None, data.get("notes") or "")
                self._send_json({"task": task, "state": runtime.build_state()})
                return

            if path == "/api/tasks/toggle":
                msg = memory.toggle_task((data.get("id") or "").strip())
                self._send_json({"message": msg, "state": runtime.build_state()})
                return

            if path == "/api/tasks/delete":
                msg = memory.delete_task((data.get("id") or "").strip())
                self._send_json({"message": msg, "state": runtime.build_state()})
                return

            if path == "/api/events":
                title = (data.get("title") or "").strip()
                when = (data.get("when") or "").strip() or "upcoming"
                if not title:
                    self._send_json({"error": "Title required"}, status=400)
                    return
                ev = memory.add_event(title, when)
                self._send_json({"event": ev, "state": runtime.build_state()})
                return

            if path == "/api/events/delete":
                msg = memory.delete_event((data.get("id") or "").strip())
                self._send_json({"message": msg, "state": runtime.build_state()})
                return

            if path == "/api/facts":
                msg = memory.add_fact((data.get("fact") or "").strip())
                self._send_json({"message": msg, "state": runtime.build_state()})
                return

            if path == "/api/settings":
                cfg = config.load()
                if "checkin_minutes" in data:
                    cfg["checkin_minutes"] = int(data["checkin_minutes"])
                if "model" in data and data["model"]:
                    cfg["model"] = str(data["model"]).strip()
                if "language" in data and data["language"]:
                    cfg["language"] = str(data["language"]).strip()
                if "user_name" in data and data["user_name"]:
                    cfg["user_name"] = str(data["user_name"]).strip()
                    profile = memory.load_profile()
                    profile["name"] = cfg["user_name"]
                    memory.save_profile(profile)
                cfg["onboarded"] = True
                config.save(cfg)
                if "autostart" in data:
                    os_tools.set_autostart(bool(data["autostart"]))
                agent.set_host(cfg.get("host", config.DEFAULT_HOST), cfg.get("language"))
                if "checkin_minutes" in data:
                    runtime.sync_timer(int(cfg["checkin_minutes"]))
                self._send_json({"ok": True, "state": runtime.build_state()})
                return

            if path == "/api/checkin-now":
                msg = runtime.trigger_checkin_now()
                self._send_json({"ok": True, "message": msg, "state": runtime.build_state()})
                return

            if path == "/api/dismiss":
                lang = data.get("lang") or (
                    "bn" if config.get_agent_config().get("language") in ("Auto", "Banglish", "Both") else "en"
                )
                bye = runtime.dismiss_to_tray(lang=lang, raw_text=data.get("text") or "button")
                self._send_json({"ok": True, "goodbye": bye})
                return

            if path == "/api/chat":
                user_text = (data.get("message") or "").strip()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

                def _emit(obj: dict) -> None:
                    try:
                        line = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
                        self.wfile.write(line)
                        self.wfile.flush()
                    except OSError:
                        pass

                done_sent = False
                try:
                    if not user_text:
                        return

                    handled, cmd_reply = runtime.handle_slash_command(user_text)
                    if handled:
                        _emit({"type": "command", "content": cmd_reply})
                        return

                    dismiss, d_lang = agent.detect_dismissal(user_text)
                    if dismiss:
                        bye = runtime.dismiss_to_tray(lang=d_lang, raw_text=user_text)
                        _emit({"type": "dismiss", "content": bye})
                        _emit({"type": "done", "done": True})
                        done_sent = True
                        return

                    try:
                        for chunk in agent.stream_chat(user_text):
                            if chunk:
                                _emit({"type": "chunk", "content": chunk})
                    except Exception as exc:  # noqa: BLE001
                        _emit({"type": "error", "content": f"Ollama error: {exc}"})
                finally:
                    if not done_sent:
                        try:
                            state_payload = runtime.build_state()
                            _emit({"type": "done", "done": True, "state": state_payload})
                        except Exception:  # noqa: BLE001
                            _emit({"type": "done", "done": True})
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    return Handler


# ---------------------------------------------------------------------------
# Native desktop shell launcher (zero external browser)
# ---------------------------------------------------------------------------
def _has_display() -> bool:
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def launch_desktop_app(initial_checkin: bool = False, start_hidden: bool = False) -> None:
    """Start the local web server and run the native GTK/WebKit2 + Tray shell."""
    ensure_desktop_assets()

    existing_url = _active_ui_url()
    if existing_url:
        if initial_checkin:
            try:
                req = urllib.request.Request(f"{existing_url}/api/checkin-now", data=b"{}", method="POST")
                urllib.request.urlopen(req, timeout=1.5).close()
            except (urllib.error.URLError, OSError):
                pass
        if not start_hidden:
            try:
                req = urllib.request.Request(f"{existing_url}/api/show", data=b"{}", method="POST")
                urllib.request.urlopen(req, timeout=1.5).close()
            except (urllib.error.URLError, OSError):
                pass
        return

    runtime = AppRuntime(initial_checkin=initial_checkin)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(runtime))
    runtime.server = server
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}"

    config.ensure_dirs()
    UI_STATE_FILE.write_text(json.dumps({"pid": os.getpid(), "port": port, "url": url}))
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.4}, daemon=True).start()

    try:
        if platform.system() == "Linux" and _has_display():
            from .native_shell import NativeDesktopShell

            shell = NativeDesktopShell(
                url=url,
                icon_path=ICON_PATH,
                on_checkin_timer=runtime.trigger_checkin_now,
                on_timer_changed=lambda _mins: None,
                on_quit=lambda: threading.Thread(target=server.shutdown, daemon=True).start(),
                start_hidden=start_hidden,
            )
            runtime.attach_shell(
                on_show=shell.show_window,
                on_hide=shell.hide_window,
                on_timer_sync=lambda m: (shell.reschedule_checkin(), shell.sync_timer_menu(m)),
                on_quit=shell.quit_completely,
            )

            def _sig_handler(_signum, _frame) -> None:
                shell.quit_completely()

            signal.signal(signal.SIGINT, _sig_handler)
            signal.signal(signal.SIGTERM, _sig_handler)
            shell.run()
            return

        # Cross-platform pywebview fallback (zero external browser)
        import webview  # type: ignore[import-not-found]
        win = webview.create_window("Aether", url, width=1140, height=760, background_color="#0b1120")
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


# ---------------------------------------------------------------------------
# Background watcher (--daemon)
# ---------------------------------------------------------------------------
def run_daemon() -> None:
    """Run persistent Ubuntu tray + check-in watcher (or headless loop when no display)."""
    if platform.system() == "Linux" and _has_display():
        try:
            launch_desktop_app(initial_checkin=False, start_hidden=True)
            return
        except Exception:  # noqa: BLE001
            pass

    config.ensure_dirs()
    existing = get_daemon_pid()
    if existing and existing != os.getpid():
        return

    DAEMON_PID_FILE.write_text(str(os.getpid()))
    stop_event = threading.Event()

    def _stop(_signum, _frame) -> None:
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
                msg = agent.build_checkin_message(cfg)
                os_tools.send_desktop_notification("Aether Check-in", msg)

                ui_url = _active_ui_url()
                if ui_url:
                    try:
                        req = urllib.request.Request(f"{ui_url}/api/checkin-now", data=b"{}", method="POST")
                        urllib.request.urlopen(req, timeout=1.5).close()
                        req2 = urllib.request.Request(f"{ui_url}/api/show", data=b"{}", method="POST")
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
