"""Focus, check-in and window-state routes."""
from __future__ import annotations

import time
from typing import Any

from .. import agent, config
from .base import optional_bool, optional_text, parse_int_field


def post(handler: Any, runtime: Any, path: str, data: dict[str, Any]) -> bool:
    if path == "/api/heartbeat":
        pending = runtime.pop_checkin()
        checkin_minutes = int(config.get_agent_config().get("checkin_minutes", config.DEFAULT_CHECKIN_MINUTES) or 0)
        pull_status = runtime.get_pull_status(consume_completed=True)
        handler._send_json(
            {
                "ok": True,
                "pending_checkin": pending,
                "mini_mode": runtime.is_mini_mode(),
                "mini_reminder": runtime.latest_reminder,
                "focus_remaining_sec": runtime.focus_remaining_sec(),
                "pomodoro_status": runtime.pomodoro_status(),
                "current_date": time.strftime("%Y-%m-%d"),
                "checkin_minutes": checkin_minutes,
                "pull_status": pull_status,
                "setup_state": runtime.get_setup_state(),
            }
        )
        return True

    if path == "/api/focus/start":
        minutes = parse_int_field(
            data.get("minutes"),
            "minutes",
            default=25,
            minimum=1,
            maximum=24 * 60,
        )
        result = runtime.start_focus_session(minutes=minutes)
        runtime.hide_window()
        result["state"] = runtime.build_state()
        handler._send_json(result)
        return True

    if path == "/api/pomodoro/start":
        minutes = parse_int_field(
            data.get("minutes"),
            "minutes",
            default=25,
            minimum=1,
            maximum=24 * 60,
        )
        cycles = parse_int_field(
            data.get("cycles"),
            "cycles",
            default=None,
            minimum=1,
            maximum=20,
        ) if "cycles" in data else None
        result = runtime.start_pomodoro(minutes=minutes, cycles=cycles)
        handler._send_json(result)
        return True

    if path == "/api/pomodoro/status":
        status = runtime.pomodoro_status()
        status["state"] = runtime.build_state()
        handler._send_json(status)
        return True

    if path == "/api/pomodoro/stop":
        with runtime._lock:
            runtime._pomodoro_active = False
            runtime._pomodoro_cycle = ""
            runtime._pomodoro_end = None
        handler._send_json({"ok": True})
        return True

    if path == "/api/accountability/check":
        force = optional_bool(data, "force")
        message = runtime.maybe_run_accountability_check(force=force)
        if message:
            runtime.show_mini_popup()
        handler._send_json({"ok": True, "triggered": bool(message), "message": message})
        return True

    if path == "/api/checkin-now":
        message = runtime.trigger_checkin_now()
        handler._send_json({"ok": True, "message": message, "state": runtime.build_state()})
        return True

    if path in ("/api/show", "/api/expand"):
        runtime.show_window()
        handler._send_json({"ok": True, "mini_mode": False})
        return True

    if path == "/api/mini-popup":
        message = optional_text(data, "message")
        if message:
            runtime.latest_reminder = message
            agent.record_assistant_message(message)
            with runtime._lock:
                runtime.pending_checkin_msg = message
        else:
            message = runtime.trigger_checkin_now()
        runtime.show_mini_popup()
        handler._send_json({"ok": True, "mini_mode": True, "reminder": message})
        return True

    if path == "/api/hide":
        runtime.hide_window()
        handler._send_json({"ok": True})
        return True

    return False
