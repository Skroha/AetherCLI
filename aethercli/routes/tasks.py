"""Task, event, fact and profile routes."""
from __future__ import annotations

from typing import Any

from .. import memory
from .base import RequestError, optional_text, require_text


def post(handler: Any, runtime: Any, path: str, data: dict[str, Any]) -> bool:
    if path == "/api/tasks":
        title = require_text(data, "title")
        due_date = optional_text(data, "due_date") or None
        due_time = optional_text(data, "due_time") or None
        notes = optional_text(data, "notes")
        priority = optional_text(data, "priority") or "medium"
        tags = optional_text(data, "tags")
        recurring = optional_text(data, "recurring")
        task = memory.add_task(title, due_date, due_time, notes, priority, tags, recurring)
        handler._send_json({"task": task, "state": runtime.build_state()})
        return True

    if path == "/api/tasks/toggle":
        task_id = require_text(data, "id")
        message = memory.toggle_task(task_id)
        handler._send_json({"message": message, "state": runtime.build_state()})
        return True

    if path == "/api/tasks/delete":
        task_id = require_text(data, "id")
        message = memory.delete_task(task_id)
        handler._send_json({"message": message, "state": runtime.build_state()})
        return True

    if path == "/api/tasks/soft-delete":
        task_id = require_text(data, "id")
        deleted = memory.soft_delete_task(task_id)
        if deleted:
            handler._send_json({"ok": True, "deleted": deleted, "state": runtime.build_state()})
        else:
            handler._send_json({"error": f"No task matched '{task_id}'"}, status=404)
        return True

    if path == "/api/tasks/undo":
        task_id = require_text(data, "id")
        restored = memory.restore_task(task_id)
        if restored:
            handler._send_json({"ok": True, "restored": restored, "state": runtime.build_state()})
        else:
            handler._send_json({"error": f"No soft-deleted task found for '{task_id}'"}, status=404)
        return True

    if path == "/api/tasks/soft-delete-trash":
        task_id = require_text(data, "id")
        count = memory.purge_trash(older_than_minutes=5)
        handler._send_json({"ok": True, "purged": count, "state": runtime.build_state()})
        return True

    if path == "/api/tasks/list":
        filter_type = optional_text(data, "filter") or "pending"
        tasks = memory.list_tasks(filter_type)
        handler._send_json({"tasks": tasks, "state": runtime.build_state()})
        return True

    if path == "/api/tasks/search":
        keyword = require_text(data, "keyword")
        results = memory.search_tasks(keyword)
        handler._send_json({"results": results, "state": runtime.build_state()})
        return True

    if path == "/api/events":
        title = require_text(data, "title")
        when = optional_text(data, "when") or "upcoming"
        event = memory.add_event(title, when)
        handler._send_json({"event": event, "state": runtime.build_state()})
        return True

    if path == "/api/events/delete":
        identifier = require_text(data, "id", default="").strip() or optional_text(data, "title")
        if not identifier:
            raise RequestError(400, "Event id or title is required")
        message = memory.delete_event(identifier)
        handler._send_json({"message": message, "state": runtime.build_state()})
        return True

    if path == "/api/facts":
        fact = require_text(data, "fact")
        message = memory.add_fact(fact)
        handler._send_json({"message": message, "state": runtime.build_state()})
        return True

    if path == "/api/profile/name":
        name = require_text(data, "name")
        saved = memory.set_user_name(name)
        handler._send_json({"ok": True, "name": saved, "state": runtime.build_state()})
        return True

    return False
