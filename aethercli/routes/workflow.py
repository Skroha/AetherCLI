"""Workflow board routes."""
from __future__ import annotations

from typing import Any
from urllib.parse import parse_qs

from .. import agent, memory
from .base import optional_text, require_text


def get(handler: Any, runtime: Any, path: str, query: str) -> bool:
    if path != "/api/workflow":
        return False
    date_param = parse_qs(query).get("date", [""])[0].strip() or None
    handler._send_json(memory.get_workflow_data(date_param))
    return True


def post(handler: Any, runtime: Any, path: str, data: dict[str, Any]) -> bool:
    if path == "/api/workflow/activity":
        label = require_text(data, "label")
        category = optional_text(data, "category") or "general"
        entry = memory.record_actual_activity(label, category=category)
        handler._send_json({"entry": entry, "workflow": memory.get_workflow_data()})
        return True

    if path == "/api/workflow/activity/delete":
        activity_id = require_text(data, "id")
        deleted = memory.delete_actual_activity(activity_id)
        handler._send_json({"ok": deleted, "workflow": memory.get_workflow_data()})
        return True

    if path == "/api/workflow/node/delete":
        node_id = (require_text(data, "id", default="") or optional_text(data, "title")).strip()
        if not node_id or node_id in ("task-", "ev-"):
            from .base import RequestError

            raise RequestError(400, "Node id or title is required")
        date_param = optional_text(data, "date")
        if node_id.startswith("task-"):
            message = memory.delete_task(node_id[5:])
            deleted = message.startswith("Deleted")
        elif node_id.startswith("ev-"):
            message = memory.delete_event(node_id[3:])
            deleted = message.startswith("Deleted")
        else:
            deleted = memory.delete_actual_activity(node_id, date_param or None)
            message = "Deleted activity." if deleted else "No activity matched."
        handler._send_json({"ok": deleted, "message": message, "state": runtime.build_state()})
        return True

    if path == "/api/workflow/compare":
        date_param = optional_text(data, "date") or None
        insight = agent.compare_workflow_sync(date_str=date_param)
        handler._send_json({"ok": True, "insight": insight, "workflow": memory.get_workflow_data(date_param)})
        return True

    return False
