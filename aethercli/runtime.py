"""Server runtime, state builder, authentication and PID helpers for Aether."""
from __future__ import annotations

import ast
import hmac
import json
import os
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import agent, config, memory, model_downloader, ollama_setup, os_tools
from .routes import handle_get, handle_post
from .routes.base import RequestError

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML = STATIC_DIR / "index.html"
ICON_PATH = Path.home() / ".local" / "share" / "icons" / "aethercli.svg"
DESKTOP_ENTRY_PATH = Path.home() / ".local" / "share" / "applications" / "aethercli.desktop"
DAEMON_PID_FILE = config.CONFIG_DIR / "daemon.pid"
UI_STATE_FILE = config.CONFIG_DIR / "ui.json"
MAX_REQUEST_BODY_BYTES = 2 * 1024 * 1024
_OVERSIZE_DRAIN_LIMIT_BYTES = MAX_REQUEST_BODY_BYTES + 2 * 1024 * 1024
MODEL_REFRESH_INTERVAL_SEC = 45.0
MODEL_REFRESH_TIMEOUT_SEC = 1.5
_PUBLIC_HTTP_PATHS = frozenset({"/", "/index.html", "/favicon.svg"})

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


def generate_session_token() -> str:
    """Create a fresh random bearer token for one local UI session."""
    return secrets.token_urlsafe(32)


def auth_headers(token: str, *, json_body: bool = False) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {token}"}
    if json_body:
        headers["Content-Type"] = "application/json"
    return headers


def active_ui_session() -> tuple[str, str] | None:
    """Return (base_url, bearer_token) for a live local UI session, if any."""
    try:
        data = json.loads(UI_STATE_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        url = str(data.get("url", "")).rstrip("/")
        token = str(data.get("token", "") or "")
        pid = int(data.get("pid", 0))
        if not (url and token and _pid_alive(pid)):
            return None
        req = urllib.request.Request(
            f"{url}/api/health",
            headers=auth_headers(token),
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=0.8) as resp:
            if resp.status == 200:
                return url, token
    except (FileNotFoundError, json.JSONDecodeError, ValueError, TypeError, OSError,
            urllib.error.URLError):
        pass
    return None


def active_ui_url() -> str | None:
    session = active_ui_session()
    return session[0] if session else None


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
                    elif isinstance(val, str) and val.strip() and (k_low not in skip_keys or k_low == "name"):
                        clean.append(f"{str(key).capitalize()}: {val.strip()}")
                continue
        if text not in clean:
            clean.append(text)
    return clean


class AppRuntime:
    """Thread-safe controller backing the HTTP/SSE API."""

    def __init__(self, initial_checkin: bool = False, auto_bootstrap: bool = True) -> None:
        self.server: ThreadingHTTPServer | None = None
        self.auth_token: str = generate_session_token()
        self.shutdown_event = threading.Event()
        self.pending_checkin_msg: str | None = None
        self._lock = threading.Lock()
        self._installed_models: list[str] = []
        self._pull_thread_started = False
        self._models_refresh_thread: threading.Thread | None = None
        self._models_refresh_started = False
        self._pull_status: dict[str, Any] = {
            "active": False,
            "model": config.FAST_MODEL,
            "status": "idle",
            "percent": 0,
            "just_completed": False,
            "needs_permission": False,
            "permission_dismissed": False,
        }
        # Local model download status
        self._local_model_status: dict[str, Any] = {
            "active": False,
            "status": "idle",
            "percent": 0,
            "downloaded_bytes": 0,
            "total_bytes": 0,
        }
        self._local_model_thread: threading.Thread | None = None
        self._setup_state: dict[str, Any] = {"stage": "detecting"}
        self._setup_thread_running = False

        self._on_show: Callable[[], None] | None = None
        self._on_show_mini: Callable[[], None] | None = None
        self._on_hide: Callable[[], None] | None = None
        self._is_mini: Callable[[], bool] | None = None
        self._on_timer_sync: Callable[[int], None] | None = None
        self._on_quit: Callable[[], None] | None = None
        self.latest_reminder: str | None = None
        self._last_nudge_ts: float = 0.0
        self._last_nudge_ts_nudge: float = 0.0
        self._focus_until: float | None = None
        self._focus_label: str = ""
        # Pomodoro focus mode
        self._pomodoro_active: bool = False
        self._pomodoro_end: float | None = None
        self._pomodoro_cycle: str = ""  # "focus" | "break" | ""
        self._pomodoro_total_minutes: int = 0
        self._pomodoro_completed_cycles: int = 0
        # Daily planner (Phase 1)
        self._plan_date: str = ""
        self._plan_thread_running: bool = False

        raw_cfg = config.load()
        host = raw_cfg.get("host", config.DEFAULT_HOST)
        if auto_bootstrap:
            config.ensure_ollama_running(host, wait_seconds=4.0)

        resolved_cfg, installed, _ = config.resolve_runtime_model(raw_cfg)
        self._installed_models = installed
        memory.init_manager()
        self.carry_over = memory.rollover_tasks()

        best_fast = config.pick_best_model(installed) or ""
        fast_model = (
            best_fast
            if any(best_fast.lower().startswith(p) for p in ("qwen2.5:3b", "qwen2.5:1.5b", "llama3.2"))
            else ""
        )
        agent.set_host(
            resolved_cfg.get("host", config.DEFAULT_HOST),
            resolved_cfg.get("language"),
        )

        has_fast = (
            config.has_model_installed(installed, config.FAST_MODEL)
            or config.has_model_installed(installed, config.DEFAULT_MODEL)
        )
        if has_fast:
            self._pull_status.update({"status": "ready", "percent": 100, "needs_permission": False})
        else:
            self._pull_status.update({"status": "missing", "percent": 0, "needs_permission": True})

        # Check and trigger local model download if needed
        if config.is_local_model_available():
            self._local_model_status.update({"status": "ready", "percent": 100})
        else:
            self._local_model_status.update({"status": "missing", "percent": 0, "needs_permission": True})
            if auto_bootstrap:
                self.start_local_model_download()

        detected = ollama_setup.detect(resolved_cfg.get("host", config.DEFAULT_HOST))
        self._setup_state = self._stage_from_detection(detected)

        if initial_checkin:
            self.trigger_checkin_now()
        self.start_models_refresh()
        # Draft today's plan in the background (never blocks startup).
        self._plan_date = time.strftime("%Y-%m-%d")
        self._start_daily_plan_thread()

    def _start_daily_plan_thread(self) -> None:
        """Generate today's plan off the main thread (LLM or template)."""
        with self._lock:
            if self._plan_thread_running:
                return
            self._plan_thread_running = True

        def worker() -> None:
            try:
                agent.generate_daily_plan()
            except Exception:  # noqa: BLE001 - plan must never take the app down
                pass
            finally:
                with self._lock:
                    self._plan_thread_running = False

        threading.Thread(target=worker, name="aether-daily-plan", daemon=True).start()

    def get_daily_plan(self, regenerate: bool = False) -> dict[str, Any]:
        """Today's plan: cached from disk, or generated on demand (blocking)."""
        today = time.strftime("%Y-%m-%d")
        if not regenerate:
            cached = memory.load_daily_plan(today)
            if cached:
                return cached
        return agent.generate_daily_plan(force=regenerate)

    # ------------------------------------------------------------------
    # Model cache & setup lifecycle
    # ------------------------------------------------------------------
    def start_models_refresh(self) -> None:
        if self._models_refresh_started:
            return
        self._models_refresh_started = True
        self._models_refresh_thread = threading.Thread(
            target=self._models_refresh_loop,
            name="aether-model-cache",
            daemon=True,
        )
        self._models_refresh_thread.start()

    def refresh_installed_models(self, host: str | None = None) -> list[str]:
        target_host = (host or config.get_agent_config().get("host") or config.DEFAULT_HOST).rstrip("/")
        refreshed = config.fetch_installed_models(target_host, timeout=MODEL_REFRESH_TIMEOUT_SEC)
        if refreshed:
            with self._lock:
                self._installed_models = list(refreshed)
        with self._lock:
            return list(self._installed_models)

    def _models_refresh_loop(self) -> None:
        while not self.shutdown_event.wait(MODEL_REFRESH_INTERVAL_SEC):
            try:
                self.refresh_installed_models()
            except Exception:  # noqa: BLE001, S110
                pass

    # ------------------------------------------------------------------
    # Local model download
    # ------------------------------------------------------------------
    def start_local_model_download(self) -> bool:
        """Start downloading the Aether-3b GGUF model in background."""
        if self._local_model_thread and self._local_model_thread.is_alive():
            return False

        with self._lock:
            self._local_model_status.update({
                "active": True,
                "status": "starting",
                "percent": 0,
                "downloaded_bytes": 0,
                "total_bytes": 0,
            })

        def _on_progress(progress: dict) -> None:
            with self._lock:
                self._local_model_status.update(progress)

        def _worker() -> None:
            try:
                model_downloader.download_model(on_progress=_on_progress)
                with self._lock:
                    self._local_model_status.update({
                        "active": False,
                        "status": "done",
                        "percent": 100,
                    })
            except Exception as exc:
                with self._lock:
                    self._local_model_status.update({
                        "active": False,
                        "status": f"error: {exc}",
                        "percent": 0,
                    })

        self._local_model_thread = threading.Thread(target=_worker, daemon=True, name="aether-local-model-download")
        self._local_model_thread.start()
        return True

    def get_local_model_status(self) -> dict[str, Any]:
        """Get the current local model download status."""
        with self._lock:
            return dict(self._local_model_status)

    def _stage_from_detection(self, det: dict) -> dict[str, Any]:
        if det.get("ready"):
            return {"stage": "ready", "model": det.get("setup_model")}
        if det.get("dismissed"):
            return {"stage": "dismissed"}
        if not det.get("ollama_installed"):
            return {
                "stage": "needs_install",
                "command": det.get("install_command", ""),
            }
        return {
            "stage": "download_needed",
            "model": det.get("setup_model"),
            "size": det.get("setup_model_size", ""),
        }

    def get_setup_state(self) -> dict[str, Any]:
        with self._lock:
            snap = dict(self._setup_state)
        if self._setup_thread_running:
            snap["active"] = True
            snap["percent"] = self._pull_status.get("percent", 0)
            snap["status"] = self._pull_status.get("status", "downloading")
        return snap

    def allow_setup(self) -> dict[str, Any]:
        host = config.get_agent_config().get("host", config.DEFAULT_HOST)
        model = ollama_setup.SETUP_MODEL
        if self._setup_thread_running:
            return self.get_setup_state()
        with self._lock:
            self._setup_thread_running = True
            self._pull_status.update({
                "active": True,
                "model": model,
                "status": "starting",
                "percent": 0,
                "needs_permission": False,
            })
            self._setup_state.update({"stage": "installing", "model": model})

        def _on_progress(pct: int, status: str) -> None:
            with self._lock:
                self._pull_status.update({"percent": pct, "status": status})
                if status == "done":
                    self._setup_state.update({"stage": "ready", "model": model})

        threading.Thread(
            target=self._run_setup_worker, args=(host, model, _on_progress), daemon=True
        ).start()
        return self.get_setup_state()

    def _run_setup_worker(self, host: str, model: str, on_progress: Callable[[int, str], None]) -> None:
        try:
            result = ollama_setup.run_setup(host, model, on_progress)
            with self._lock:
                if result.get("ok"):
                    refreshed = config.fetch_installed_models(host, timeout=2.0)
                    self._installed_models = refreshed
                    agent.set_fast_model(model)
                    self._pull_status.update({
                        "active": False,
                        "status": "completed",
                        "percent": 100,
                        "just_completed": True,
                        "needs_permission": False,
                    })
                    self._setup_state.update({"stage": "ready", "model": model})
                else:
                    self._pull_status.update({"active": False, "status": f"error: {result.get('detail', 'setup failed')}"})
                    self._setup_state.update({"stage": "error", "detail": result.get("detail", "Setup failed.")})
        finally:
            with self._lock:
                self._setup_thread_running = False

    def skip_setup(self) -> dict[str, Any]:
        ollama_setup._set_dismissed(True)
        with self._lock:
            self._setup_state = {"stage": "dismissed"}
        return self.get_setup_state()

    def retry_setup(self) -> dict[str, Any]:
        host = config.get_agent_config().get("host", config.DEFAULT_HOST)
        detected = ollama_setup.detect(host)
        with self._lock:
            self._setup_state = self._stage_from_detection(detected)
        return self.get_setup_state()

    def get_pull_status(self, consume_completed: bool = False) -> dict[str, Any]:
        with self._lock:
            snap = dict(self._pull_status)
            if consume_completed and snap.get("just_completed"):
                self._pull_status["just_completed"] = False
            return snap

    def start_fast_model_pull(self, host: str | None = None) -> bool:
        target_host = (host or config.get_agent_config().get("host") or config.DEFAULT_HOST).rstrip("/")
        with self._lock:
            if self._pull_thread_started or self._pull_status.get("active"):
                return False
            self._pull_thread_started = True
            self._pull_status.update({
                "active": True,
                "model": config.FAST_MODEL,
                "status": "starting",
                "percent": 0,
                "just_completed": False,
                "needs_permission": False,
            })

        def _pull_worker() -> None:
            url = f"{target_host}/api/pull"
            payload = json.dumps({"name": config.FAST_MODEL, "stream": True}).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=600) as resp:
                    for raw_line in resp:
                        if self.shutdown_event.is_set():
                            return
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        try:
                            evt = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        total = int(evt.get("total") or 0)
                        completed = int(evt.get("completed") or 0)
                        st = str(evt.get("status") or "downloading")
                        pct = int((completed * 100) / total) if total > 0 else self._pull_status.get("percent", 0)
                        with self._lock:
                            self._pull_status["status"] = st
                            self._pull_status["percent"] = max(0, min(100, pct))
                refreshed = config.fetch_installed_models(target_host, timeout=2.0)
                if config.has_model_installed(refreshed, config.FAST_MODEL):
                    self._installed_models = refreshed
                    agent.set_fast_model(config.FAST_MODEL)
                    cfg_now = config.load()
                    cfg_now["model"] = config.FAST_MODEL
                    config.save(cfg_now)
                    with self._lock:
                        self._pull_status.update({
                            "active": False,
                            "status": "completed",
                            "percent": 100,
                            "just_completed": True,
                            "needs_permission": False,
                        })
                    return
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._pull_status.update({"active": False, "status": f"error: {exc}"})
                return
            with self._lock:
                self._pull_status["active"] = False

        threading.Thread(target=_pull_worker, daemon=True).start()
        return True

    def dismiss_pull_prompt(self) -> dict[str, Any]:
        with self._lock:
            self._pull_status["permission_dismissed"] = True
            self._pull_status["needs_permission"] = False
            return dict(self._pull_status)

    # ------------------------------------------------------------------
    # Shell hooks
    # ------------------------------------------------------------------
    def attach_shell(
        self,
        on_show: Callable[[], None],
        on_hide: Callable[[], None],
        on_timer_sync: Callable[[int], None],
        on_quit: Callable[[], None],
        on_show_mini: Callable[[], None] | None = None,
        is_mini: Callable[[], bool] | None = None,
    ) -> None:
        self._on_show = on_show
        self._on_hide = on_hide
        self._on_timer_sync = on_timer_sync
        self._on_quit = on_quit
        self._on_show_mini = on_show_mini
        self._is_mini = is_mini

    def show_window(self) -> None:
        if self._on_show is not None:
            self._on_show()

    def show_mini_popup(self) -> None:
        if self._on_show_mini is not None:
            self._on_show_mini()

    def is_mini_mode(self) -> bool:
        return bool(self._is_mini()) if self._is_mini is not None else False

    def hide_window(self) -> None:
        if self._on_hide is not None:
            self._on_hide()

    # ------------------------------------------------------------------
    # Focus / check-in behaviour
    # ------------------------------------------------------------------
    def start_focus_session(self, minutes: int = 25, label: str = "Focus Study Session") -> dict[str, Any]:
        mins = max(1, int(minutes or 25))
        with self._lock:
            self._focus_until = time.time() + mins * 60
            self._focus_label = label
        entry = memory.record_actual_activity(label, category="study")
        memory.log_activity("focus-start", f"{mins}m: {label}")
        return {
            "ok": True,
            "focus_remaining_sec": mins * 60,
            "focus_label": label,
            "entry": entry,
        }

    def focus_remaining_sec(self) -> int:
        with self._lock:
            if not self._focus_until:
                return 0
            rem = int(self._focus_until - time.time())
            if rem <= 0:
                self._focus_until = None
                return 0
            return rem

    def _pomodoro_tick(self) -> None:
        """Internal tick to cycle focus/break periods."""
        with self._lock:
            if self._pomodoro_active and self._pomodoro_end and time.time() >= self._pomodoro_end:
                self._pomodoro_active = False
                self._pomodoro_cycle = ""
                self._pomodoro_completed_cycles += 1
                # Auto-start break after focus, or focus after break
                if self._pomodoro_total_minutes > 0:
                    self._pomodoro_total_minutes -= 25  # one focus cycle done
                    if self._pomodoro_total_minutes > 0:
                        # Start break
                        self._pomodoro_end = time.time() + 5 * 60  # 5 min break
                        self._pomodoro_cycle = "break"
                        self.show_mini_popup()
                        # Could emit via handler here
                    else:
                        # All cycles done
                        self.hide_window()
                        msg = f"Pomodoro complete! Completed {self._pomodoro_completed_cycles} cycles."
                        agent.record_assistant_message(msg)
                        self.latest_reminder = msg

    def start_pomodoro(self, minutes: int = 25, cycles: int | None = None) -> dict[str, Any]:
        """Start a Pomodoro focus session.

        Args:
            minutes: Focus minutes per cycle (default 25)
            cycles: Number of cycles (None = auto based on checkin config)
        """
        mins = max(1, int(minutes or 25))
        cfg = config.get_agent_config()
        default_cycles = cfg.get("pomodoro_cycles", 4)  # will need to add this config
        if cycles is None:
            cycles = default_cycles
        cycles = max(1, int(cycles))

        total = mins * cycles
        with self._lock:
            self._pomodoro_active = True
            self._pomodoro_end = time.time() + (mins * 60)
            self._pomodoro_cycle = "focus"
            self._pomodoro_total_minutes = total
            self._pomodoro_completed_cycles = 0

        entry = memory.record_actual_activity(
            f"Pomodoro: {mins}min focus (×{cycles})", category="study"
        )
        memory.log_activity("pomodoro-start", f"{mins}min × {cycles} cycles, total={total}min")

        result = {
            "ok": True,
            "pomodoro_active": True,
            "focus_remaining_sec": mins * 60,
            "focus_label": f"{mins}min Focus",
            "total_cycles": cycles,
            "cycles_completed": 0,
            "entry": entry,
        }
        return result

    def pomodoro_status(self) -> dict[str, Any]:
        """Return current Pomodoro status."""
        with self._lock:
            rem = 0
            if self._pomodoro_active and self._pomodoro_end:
                rem = max(0, int(self._pomodoro_end - time.time()))
            cycle = self._pomodoro_cycle if self._pomodoro_active else ""
            return {
                "ok": True,
                "pomodoro_active": self._pomodoro_active,
                "focus_remaining_sec": rem,
                "cycle": cycle,
                "completed_cycles": self._pomodoro_completed_cycles,
            }

    def maybe_run_accountability_check(self, force: bool = False) -> str | None:
        """Accountability check: muted during active Pomodoro focus."""
        # If Pomodoro is active, skip accountability nudges
        with self._lock:
            if self._pomodoro_active and self.focus_remaining_sec() > 0 and not force:
                return None
        last_ts = 0.0 if force else self._last_nudge_ts
        should, urgent_item, activity = agent.should_trigger_accountability(last_ts)
        if not should or not urgent_item:
            return None
        # Double-check Pomodoro status after acquiring lock
        with self._lock:
            if self._pomodoro_active and self.focus_remaining_sec() > 0 and not force:
                return None
        msg = agent.generate_motivation_nudge(urgent_item, activity=activity)
        with self._lock:
            self._last_nudge_ts = time.time()
            self.pending_checkin_msg = msg
            self.latest_reminder = msg
        memory.log_activity("accountability-nudge", f"{urgent_item.get('title')}: {msg[:80]}")
        agent.record_assistant_message(msg)
        return msg

    def sync_timer(self, mins: int) -> None:
        if self._on_timer_sync is not None:
            self._on_timer_sync(mins)

    def build_state(self) -> dict[str, Any]:
        snap = memory.get_context_snapshot()
        cfg = config.get_agent_config()
        raw_cfg = config.load()
        st = os_tools.autostart_status()
        with self._lock:
            installed_models = list(self._installed_models)
        models = config.order_models(installed_models) if installed_models else [cfg["model"]]

        # Add local model to the list if available
        if config.is_local_model_available():
            local_name = config.get_local_model_name()
            if local_name not in models:
                models.insert(0, local_name)

        if cfg["model"] and cfg["model"] not in models:
            models.insert(0, cfg["model"])

        today = time.strftime("%Y-%m-%d")
        # Day boundary: draft the new day's plan in the background.
        if today != self._plan_date:
            self._plan_date = today
            self._start_daily_plan_thread()
        tasks = memory.active_tasks(today)
        for task in tasks:
            due = (task.get("due_date") or "").strip()
            task["carry_over"] = bool(task.get("is_overdue")) or (
                task.get("status") == "pending" and bool(due) and due <= today
            )

        user_name = memory.get_user_name()
        return {
            "config": {
                "host": cfg["host"],
                "model": cfg["model"],
                "models": models,
                "user_name": user_name,
                "needs_name": not bool(user_name),
                "current_date": today,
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
            "carry_over_count": len([task for task in tasks if task.get("carry_over")]),
            "today_plan": memory.load_daily_plan(today),
            "pending_checkin": self.pop_checkin(),
            "mini_mode": self.is_mini_mode(),
            "mini_reminder": self.latest_reminder,
            "focus_remaining_sec": self.focus_remaining_sec(),
            "pull_status": self.get_pull_status(),
            "setup_state": self.get_setup_state(),
            "local_model_status": self.get_local_model_status(),
            "workflow": memory.get_workflow_data(),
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
            self.latest_reminder = msg
        return msg

    def get_weekly_analytics(self) -> dict[str, Any]:
        """Return weekly analytics: planned vs completed, Pomodoro focus minutes, streak."""
        today = time.strftime("%Y-%m-%d")
        today_dt = datetime.strptime(today, "%Y-%m-%d")

        # Collect 7 days of data
        daily_planned: dict[str, int] = {}
        daily_completed: dict[str, int] = {}
        daily_focus_minutes: dict[str, int] = {}

        # Gather actual activities from logs
        try:
            logs_path = memory.LOGS_FILE
            if logs_path.exists():
                logs_data = json.loads(logs_path.read_text(encoding="utf-8"))
                if isinstance(logs_data, dict):
                    for date_key, day_entries in logs_data.items():
                        if not isinstance(day_entries, list):
                            continue
                        for entry in day_entries:
                            if not isinstance(entry, dict):
                                continue
                            event = entry.get("event", "")
                            ts = entry.get("ts", "")
                            if date_key == "actual_activities":
                                continue
                            # Extract date from ts if date_key isn't a date
                            if not date_key or len(date_key) != 10:
                                if ts:
                                    date_key = ts[:10]
                                else:
                                    continue
                            try:
                                datetime.strptime(date_key, "%Y-%m-%d")
                            except ValueError:
                                continue
                            if event in ("task-complete", "pomodoro-start", "focus-start", "task-add"):
                                date_val = date_key
                                if event == "task-complete":
                                    daily_completed[date_val] = daily_completed.get(date_val, 0) + 1
                                elif event in ("focus-start", "pomodoro-start"):
                                    daily_focus_minutes[date_val] = daily_focus_minutes.get(date_val, 0) + 25
        except Exception:
            pass

        # Count tasks due within 7 days
        for i in range(6, -1, -1):
            day = (today_dt - timedelta(days=i)).strftime("%Y-%m-%d")
            daily_planned[day] = 0
            daily_completed.setdefault(day, 0)
            daily_focus_minutes.setdefault(day, 0)

        all_tasks = memory.load_tasks()
        now_7_days_start = today_dt - timedelta(days=6)
        now_7_days_end = today_dt

        planned_count = 0
        completed_count = 0

        for task in all_tasks:
            due = task.get("due_date", "")
            if not due:
                continue
            try:
                due_dt = datetime.strptime(due[:10], "%Y-%m-%d")
            except ValueError:
                continue
            if now_7_days_start <= due_dt <= now_7_days_end:
                planned_count += 1
                day_str = due_dt.strftime("%Y-%m-%d")
                daily_planned[day_str] = daily_planned.get(day_str, 0) + 1
                if task.get("status") == "completed":
                    completed_count += 1
                    day_key = day_str
                    daily_completed[day_key] = daily_completed.get(day_key, 0) + 1

        total_planned = sum(daily_planned.values())
        total_completed = sum(daily_completed.values())
        total_focus_minutes = sum(daily_focus_minutes.values())

        completion_rate = round((total_completed / total_planned * 100), 1) if total_planned > 0 else 0.0

        # Streak: consecutive days with completion > 0
        streak_days = 0
        for i in range(6, -1, -1):
            day = (today_dt - timedelta(days=i)).strftime("%Y-%m-%d")
            if daily_completed.get(day, 0) > 0:
                streak_days += 1
            else:
                break

        # Count Pomodoro cycles completed
        pomodoro_cycles = self._pomodoro_completed_cycles

        return {
            "ok": True,
            "period_days": 7,
            "planned_count": planned_count,
            "completed_count": completed_count,
            "completion_rate_percent": completion_rate,
            "total_focus_minutes": total_focus_minutes,
            "pomodoro_cycles_completed": pomodoro_cycles,
            "current_streak_days": streak_days,
            "daily": {
                day: {
                    "planned": daily_planned.get(day, 0),
                    "completed": daily_completed.get(day, 0),
                    "focus_minutes": daily_focus_minutes.get(day, 0),
                }
                for day in sorted(daily_planned.keys())
            },
        }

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
                "- `/timer <minutes|off>` — set check-in interval\n"
                "- `/list` — list pending tasks\n"
                "- `/delete <id>` — soft-delete a task\n"
                "- `/undo` — restore last soft-deleted task\n"
                "- `/search <keyword>` — FTS5 search tasks\n"
                "- `/pomodoro <minutes|cycles>` — start Pomodoro focus\n"
                "- `/pomodoro-status` — check Pomodoro status\n"
                "- `/plan` — today's AI-drafted plan (`/plan regenerate` to redo)\n"
            )
        if cmd == "list":
            tasks = memory.pending_tasks()
            if not tasks:
                return True, "No pending tasks."
            lines = [f"[{t['id']}] {t['title']} (due {t.get('due_date', '-')}, pri={t.get('priority', 'med')}, tags={t.get('tags', [])})" for t in tasks]
            return True, "\n".join(lines)
        if cmd == "delete":
            if not rest:
                return True, "Usage: `/delete <id>`"
            result = memory.soft_delete_task(rest)
            if result:
                return True, f"Soft-deleted task: {result['title']}"
            return True, f"No task found with id '{rest}'."
        if cmd == "undo":
            restored = memory.restore_task(rest)
            if restored:
                return True, f"Restored task: {restored['title']}"
            return True, f"No soft-deleted task to restore for '{rest}'."
        if cmd == "search":
            if not rest:
                return True, "Usage: `/search <keyword>`"
            results = memory.task_fts_search(rest, limit=10)
            if not results:
                return True, f"No tasks found matching '{rest}'."
            lines = [f"[{t['id']}] {t['title']} (due {t.get('due_date', '-')})" for t in results]
            return True, "FTS5 search results:\n" + "\n".join(lines)
        if cmd == "pomodoro":
            # Parse: `/pomodoro 25` or `/pomodoro 25 4` or `/pomodoro 4`
            parts = rest.split()
            mins = int(parts[0]) if parts else 25
            cycles = int(parts[1]) if len(parts) > 1 else None
            result = self.start_pomodoro(mins, cycles)
            if result.get("ok"):
                return True, f"Pomodoro started: {mins}min × {result.get('total_cycles', '?')} cycles"
            return True, result.get("message", "Failed to start Pomodoro.")
        if cmd == "pomodoro-status":
            status = self.pomodoro_status()
            if status.get("pomodoro_active"):
                rem = status.get("focus_remaining_sec", 0)
                cycle = status.get("cycle", "")
                return True, f"Pomodoro active ({cycle}): {rem//60}m {rem%60}s remaining, completed {status.get('completed_cycles', 0)} cycles"
            return True, "Pomodoro not active."
        if cmd in ("plan", "plans"):
            if rest.lower() in ("regenerate", "regen", "redo", "refresh"):
                plan = self.get_daily_plan(regenerate=True)
                return True, f"**Today's plan** (regenerated via {plan.get('source', '?')})\n{plan.get('plan', '')}"
            plan = self.get_daily_plan()
            return True, f"**Today's plan** (via {plan.get('source', '?')})\n{plan.get('plan', 'Nothing planned yet.')}"
        return False, ""

    def dismiss_to_tray(self, lang: str = "bn", raw_text: str = "dismiss") -> str:
        cfg = config.get_agent_config()
        bye = agent.dismissal_goodbye(lang, cfg.get("checkin_minutes", config.DEFAULT_CHECKIN_MINUTES))
        memory.log_activity("session-end", f"dismissed: {raw_text[:80]}")
        threading.Timer(1.5, self.hide_window).start()
        return bye


def make_handler(runtime: AppRuntime, auth_token: str | None = None) -> type[BaseHTTPRequestHandler]:
    """Build the HTTP handler class for one local Aether server instance."""
    token = auth_token or getattr(runtime, "auth_token", None) or generate_session_token()
    try:
        if not getattr(runtime, "auth_token", None):
            runtime.auth_token = token
    except Exception:  # noqa: BLE001, S110
        pass

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
            self._response_started = True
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

        def _send_error_json(self, status: int, message: str) -> None:
            if getattr(self, "_response_started", False):
                self.close_connection = True
                return
            try:
                self._send_json({"error": message}, status=status)
            except OSError:
                self.close_connection = True

        def _valid_host_header(self) -> bool:
            raw = (self.headers.get("Host") or "").strip().lower()
            if not raw or any(ch in raw for ch in "/\\@ \t\r\n"):
                return False
            if raw.startswith("["):
                end = raw.find("]")
                if end < 0:
                    return False
                hostname = raw[1:end]
                suffix = raw[end + 1:]
                if suffix and not suffix.startswith(":"):
                    return False
                port_text = suffix[1:] if suffix else ""
            else:
                if raw.count(":") > 1:
                    return False
                hostname, sep, port_text = raw.partition(":")
                if not sep:
                    port_text = ""
            if hostname not in ("127.0.0.1", "localhost", "::1"):
                return False
            if port_text:
                if not port_text.isdigit():
                    return False
                try:
                    server_port = int(self.server.server_port)
                except (AttributeError, TypeError, ValueError):
                    return False
                if int(port_text) != server_port:
                    return False
            return True

        def _valid_origin_header(self) -> bool:
            raw = (self.headers.get("Origin") or "").strip()
            if not raw:
                return True
            if raw.lower() == "null":
                return False
            try:
                parsed = urllib.parse.urlsplit(raw)
            except ValueError:
                return False
            if parsed.scheme.lower() != "http" or parsed.username or parsed.password:
                return False
            if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
                return False
            hostname = (parsed.hostname or "").lower()
            if hostname not in ("127.0.0.1", "localhost", "::1"):
                return False
            try:
                origin_port = parsed.port
                server_port = int(self.server.server_port)
            except (AttributeError, TypeError, ValueError):
                return False
            return origin_port == server_port

        def _validate_local_request(self) -> bool:
            if not self._valid_host_header():
                self._send_error_json(403, "Forbidden: invalid Host header")
                return False
            if not self._valid_origin_header():
                self._send_error_json(403, "Forbidden: invalid Origin header")
                return False
            return True

        def _is_authorized(self) -> bool:
            raw = self.headers.get("Authorization") or ""
            parts = raw.split(None, 1)
            if len(parts) != 2 or parts[0].lower() != "bearer":
                return False
            provided = parts[1].strip()
            if not provided:
                return False
            return hmac.compare_digest(provided.encode("utf-8"), token.encode("utf-8"))

        def _read_json(self) -> dict:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None or raw_len == "":
                return {}
            try:
                length = int(raw_len.strip())
            except ValueError:
                raise RequestError(400, "Invalid Content-Length header") from None
            if length < 0:
                raise RequestError(400, "Invalid Content-Length header")
            if length > MAX_REQUEST_BODY_BYTES:
                self.close_connection = True
                if length <= _OVERSIZE_DRAIN_LIMIT_BYTES:
                    remaining = length
                    while remaining > 0:
                        chunk = self.rfile.read(min(remaining, 64 * 1024))
                        if not chunk:
                            break
                        remaining -= len(chunk)
                raise RequestError(413, "Request body too large (max 2 MB)")
            if length == 0:
                return {}
            raw_bytes = self.rfile.read(length)
            if len(raw_bytes) < length:
                raise RequestError(400, "Incomplete request body")
            try:
                raw = raw_bytes.decode("utf-8")
                data = json.loads(raw)
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise RequestError(400, "Invalid JSON body") from None
            if not isinstance(data, dict):
                raise RequestError(400, "JSON body must be an object")
            return data

        def do_GET(self) -> None:
            self._response_started = False
            try:
                if not self._validate_local_request():
                    return
                path = self.path.split("?", 1)[0]
                query = self.path.split("?", 1)[1] if "?" in self.path else ""
                if path not in _PUBLIC_HTTP_PATHS and not self._is_authorized():
                    self._send_error_json(401, "Unauthorized: invalid or missing bearer token")
                    return
                if path in ("/", "/index.html"):
                    if INDEX_HTML.exists():
                        self._send_bytes(INDEX_HTML.read_bytes(), "text/html; charset=utf-8")
                    else:
                        self._send_bytes(b"<h1>Aether UI missing</h1>", "text/html; charset=utf-8", 404)
                    return
                if path.startswith("/static/"):
                    static_file = STATIC_DIR.parent / path.lstrip("/")
                    if static_file.exists():
                        content_type = "text/plain"
                        if path.endswith(".css"): content_type = "text/css"
                        elif path.endswith(".js"): content_type = "application/javascript"
                        self._send_bytes(static_file.read_bytes(), content_type)
                    else:
                        self._send_bytes(b"File not found", "text/plain", 404)
                    return
                if path == "/favicon.svg":
                    self._send_bytes(ICON_SVG.encode("utf-8"), "image/svg+xml")
                    return
                handle_get(self, runtime, path, query)
            except RequestError as exc:
                self._send_error_json(exc.status, exc.message)
            except Exception:  # noqa: BLE001
                self._send_error_json(500, "Internal server error")

        def do_POST(self) -> None:
            self._response_started = False
            try:
                if not self._validate_local_request():
                    return
                if not self._is_authorized():
                    self.close_connection = True
                    self._send_error_json(401, "Unauthorized: invalid or missing bearer token")
                    return
                content_type = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                if content_type != "application/json":
                    self.close_connection = True
                    self._send_error_json(415, "Content-Type must be application/json")
                    return
                path = self.path.split("?", 1)[0]
                data = self._read_json()
                handle_post(self, runtime, path, data)
            except RequestError as exc:
                self._send_error_json(exc.status, exc.message)
            except ValueError as exc:
                self._send_error_json(400, f"Invalid request: {exc}")
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
                self.close_connection = True
            except Exception:  # noqa: BLE001
                self._send_error_json(500, "Internal server error")

    return Handler


def create_server(runtime: AppRuntime, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    """Create (but do not start) a local Aether HTTP server on the requested port."""
    handler_cls = make_handler(runtime, runtime.auth_token)
    server = ThreadingHTTPServer((host, port), handler_cls)
    runtime.server = server
    return server
