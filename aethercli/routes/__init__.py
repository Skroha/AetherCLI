"""HTTP route dispatching for the local Aether server."""
from __future__ import annotations

import os
import time
from http import HTTPStatus
from typing import Any

from .. import memory
from . import base, chat, focus, settings, tasks, workflow

__all__ = ["base", "chat", "focus", "settings", "tasks", "workflow"]


def handle_get(handler: Any, runtime: Any, path: str, query: str) -> None:
    if path == "/api/health":
        handler._send_json({"ok": True, "pid": os.getpid()})
        return
    if path == "/api/state":
        handler._send_json(runtime.build_state())
        return
    if path == "/api/analytics/weekly":
        handler._send_json(runtime.get_weekly_analytics())
        return
    if path == "/api/plan":
        today = time.strftime("%Y-%m-%d")
        handler._send_json({"date": today, "plan": memory.load_daily_plan(today)})
        return
    if workflow.get(handler, runtime, path, query):
        return
    if settings.get(handler, runtime, path, query):
        return
    handler._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)


def handle_post(handler: Any, runtime: Any, path: str, data: dict[str, Any]) -> None:
    if path == "/api/plan":
        regenerate = data.get("regenerate", True)
        plan = runtime.get_daily_plan(regenerate=bool(regenerate))
        handler._send_json({"date": plan.get("date"), "plan": plan})
        return
    if focus.post(handler, runtime, path, data):
        return
    if tasks.post(handler, runtime, path, data):
        return
    if workflow.post(handler, runtime, path, data):
        return
    if settings.post(handler, runtime, path, data):
        return
    if chat.post(handler, runtime, path, data):
        return
    handler._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
