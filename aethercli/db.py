"""SQLite database handling for Aether."""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from . import config

DB_FILE = config.CONFIG_DIR / "aether.db"


def init_db() -> None:
    """Create the SQLite database and tables if they do not exist."""
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    # Enable foreign keys
    cur.execute("PRAGMA foreign_keys = ON")
    # Create tasks table with priority, tags, recurring
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS tasks (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            due_date TEXT,
            due_time TEXT,
            notes TEXT,
            priority TEXT DEFAULT 'medium',
            tags TEXT DEFAULT '',
            recurring TEXT DEFAULT '',
            deleted_at TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )
    # Create FTS5 virtual table for full-text search on title and notes
    cur.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS tasks_fts USING fts5(
            title, notes, content='tasks', content_rowid='rowid'
        );
        """
    )
    # Trigger to keep FTS index in sync on INSERT
    cur.execute(
        """
        CREATE TRIGGER IF NOT EXISTS tasks_ai AFTER INSERT ON tasks BEGIN
            INSERT INTO tasks_fts(rowid, title, notes) VALUES (new.rowid, new.title, new.notes);
        END;
        """
    )
    # Trigger to keep FTS index in sync on DELETE
    cur.execute(
        """
        CREATE TRIGGER IF NOT EXISTS tasks_ad AFTER DELETE ON tasks BEGIN
            DELETE FROM tasks_fts WHERE rowid = old.rowid;
        END;
        """
    )
    # Trigger to keep FTS index in sync on UPDATE
    cur.execute(
        """
        CREATE TRIGGER IF NOT EXISTS tasks_au AFTER UPDATE ON tasks BEGIN
            UPDATE tasks_fts SET title = new.title, notes = new.notes WHERE rowid = new.rowid;
        END;
        """
    )
    # Phase 0b migration: add the completed_at column to pre-existing databases.
    # Idempotent: no-op when the column is already present.
    cols = [r[1] for r in cur.execute("PRAGMA table_info(tasks)").fetchall()]
    if "completed_at" not in cols:
        cur.execute("ALTER TABLE tasks ADD COLUMN completed_at TEXT")
    if "due_time" not in cols:
        cur.execute("ALTER TABLE tasks ADD COLUMN due_time TEXT")
    # Phase 0b: refresh the FTS index from the current tasks content. Heals
    # stale index entries left behind by pre-0b deletes (direct DELETE on an
    # external-content FTS5 table does not de-index in this SQLite build).
    cur.execute("INSERT INTO tasks_fts(tasks_fts) VALUES('rebuild')")
    conn.commit()
    conn.close()


def _now() -> str:
    return datetime.utcnow().isoformat()


def add_task(
    title: str,
    due_date: Optional[str],
    due_time: Optional[str] = None,
    notes: Optional[str] = None,
    priority: str = "medium",
    tags: Optional[str] = None,
    recurring: Optional[str] = None,
) -> Dict[str, Any]:
    """Insert a new task and return its dict representation."""
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    # Phase 0b: short 8-hex ids, same namespace as event/activity ids.
    task_id = uuid.uuid4().hex[:8]
    while cur.execute("SELECT 1 FROM tasks WHERE id = ?", (task_id,)).fetchone():
        task_id = uuid.uuid4().hex[:8]
    now = _now()
    tags_str = tags if tags else ""
    cur.execute(
        "INSERT INTO tasks (id, title, due_date, due_time, notes, priority, tags, recurring, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (task_id, title, due_date, due_time, notes, priority, tags_str, recurring, now, now),
    )
    conn.commit()
    conn.close()
    return {
        "id": task_id,
        "title": title,
        "due_date": due_date,
        "due_time": due_time,
        "notes": notes,
        "priority": priority,
        "tags": tags_str,
        "recurring": recurring if recurring else "",
        "deleted_at": None,
        "created_at": now,
        "updated_at": now,
        "completed_at": None,
        "status": "pending",
    }


def get_task_by_id(task_id: str) -> Optional[Dict[str, Any]]:
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute(
        "SELECT id, title, due_date, due_time, notes, priority, tags, recurring, deleted_at, created_at, updated_at, completed_at FROM tasks WHERE id = ?",
        (task_id,),
    )
    row = cur.fetchone()
    conn.close()
    if not row:
        return None
    return {
        "id": row[0],
        "title": row[1],
        "due_date": row[2],
        "due_time": row[3],
        "notes": row[4],
        "priority": row[5],
        "tags": row[6],
        "recurring": row[7],
        "deleted_at": row[8],
        "created_at": row[9],
        "updated_at": row[10],
        "completed_at": row[11],
        "status": "completed" if row[11] else "pending",
    }


def update_task(
    task_id: str,
    title: Optional[str] = None,
    due_date: Optional[str] = None,
    due_time: Optional[str] = None,
    notes: Optional[str] = None,
    priority: Optional[str] = None,
    tags: Optional[str] = None,
    recurring: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    fields = []
    values = []
    if title is not None:
        fields.append("title = ?")
        values.append(title)
    if due_date is not None:
        fields.append("due_date = ?")
        values.append(due_date)
    if due_time is not None:
        fields.append("due_time = ?")
        values.append(due_time)
    if notes is not None:
        fields.append("notes = ?")
        values.append(notes)
    if priority is not None:
        fields.append("priority = ?")
        values.append(priority)
    if tags is not None:
        fields.append("tags = ?")
        values.append(tags)
    if recurring is not None:
        fields.append("recurring = ?")
        values.append(recurring)
    if not fields:
        conn.close()
        return None
    values.append(_now())
    values.append(task_id)
    cur.execute(f"UPDATE tasks SET {', '.join(fields)}, updated_at = ? WHERE id = ?", values)
    conn.commit()
    conn.close()
    return get_task_by_id(task_id)


def complete_task(task_id: str) -> Optional[Dict[str, Any]]:
    """Persist completion: set completed_at to now. Returns the updated task."""
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute(
        "UPDATE tasks SET completed_at = ?, updated_at = ? WHERE id = ?",
        (_now(), _now(), task_id),
    )
    changed = cur.rowcount
    conn.commit()
    conn.close()
    if not changed:
        return None
    return get_task_by_id(task_id)


def uncomplete_task(task_id: str) -> Optional[Dict[str, Any]]:
    """Reopen a completed task: clear completed_at. Returns the updated task."""
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute(
        "UPDATE tasks SET completed_at = NULL, updated_at = ? WHERE id = ?",
        (_now(), task_id),
    )
    changed = cur.rowcount
    conn.commit()
    conn.close()
    if not changed:
        return None
    return get_task_by_id(task_id)


def toggle_task(task_id: str) -> str:
    """Flip pending <-> completed (sidebar checklist)."""
    task = get_task_by_id(task_id)
    if not task:
        return f"Unknown task id '{task_id}'."
    if task.get("status") == "completed":
        result = uncomplete_task(task_id)
    else:
        result = complete_task(task_id)
    if result is None:
        return f"Could not toggle task '{task_id}'."
    return f"Task '{task.get('title')}' -> {result['status']}"


def delete_task(task_id: str) -> str:
    """Permanently delete a task."""
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
    conn.commit()
    conn.close()
    return f"Task {task_id} permanently deleted."


def soft_delete_task(task_id: str) -> bool:
    """Soft-delete a task (mark as deleted, restorable within 5 minutes)."""
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("UPDATE tasks SET deleted_at = ? WHERE id = ?", (_now(), task_id))
    conn.commit()
    conn.close()
    return True


def restore_task(task_id: str) -> bool:
    """Restore a soft-deleted task from trash."""
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("UPDATE tasks SET deleted_at = NULL WHERE id = ?", (task_id,))
    conn.commit()
    conn.close()
    return True


def purge_trash(older_than_minutes: int = 5) -> int:
    """Purge tasks deleted longer than older_than_minutes (default 5 min)."""
    cutoff = datetime.utcnow() - timedelta(minutes=older_than_minutes)
    cutoff_iso = cutoff.isoformat()
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute(
        "DELETE FROM tasks WHERE deleted_at IS NOT NULL AND deleted_at < ?",
        (cutoff_iso,),
    )
    deleted = cur.rowcount
    conn.commit()
    conn.close()
    return deleted


def search_tasks(keyword: str) -> List[Dict[str, Any]]:
    """Search tasks using FTS5 on title and notes, excluding deleted tasks."""
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute(
        "SELECT id, title, due_date, due_time, notes, priority, tags, recurring, deleted_at, created_at, updated_at, completed_at FROM tasks WHERE rowid IN (SELECT rowid FROM tasks_fts WHERE tasks_fts MATCH ?) AND deleted_at IS NULL",
        (keyword,),
    )
    rows = cur.fetchall()
    conn.close()
    return [_task_row_to_dict(r) for r in rows]


def generate_recurring_tasks() -> List[Dict[str, Any]]:
    """Advance overdue recurring tasks to their next future occurrence.

    Rolls each matching task's due_date forward in place (daily/weekly),
    jumping straight to the first future date so a stale template never
    cascades into a pile of backdated copies. Idempotent: once advanced,
    the task is no longer overdue. Returns the updated task dicts.
    """
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute(
        "SELECT id, title, due_date, due_time, notes, priority, tags, recurring, deleted_at, created_at, updated_at, completed_at "
        "FROM tasks WHERE recurring IS NOT NULL AND deleted_at IS NULL"
    )
    rows = cur.fetchall()
    updated = []
    today = datetime.utcnow().date()
    for row in rows:
        task_id, title, due_date, due_time, notes, priority, tags, recurring = row[:8]
        if not due_date:
            continue
        due_dt = datetime.fromisoformat(due_date)
        if due_dt > datetime.utcnow():
            continue
        # Determine the rollover period: 'daily', 'weekly'
        if recurring == "daily":
            period = timedelta(days=1)
        elif recurring == "weekly":
            period = timedelta(weeks=1)
        else:
            continue
        next_due = due_dt + period
        while next_due.date() <= today:
            next_due += period
        next_due_str = next_due.date().isoformat()
        now = _now()
        cur.execute(
            "UPDATE tasks SET due_date = ?, updated_at = ? WHERE id = ?",
            (next_due_str, now, task_id),
        )
        updated.append(
            _task_row_to_dict(
                (task_id, title, next_due_str, due_time, notes, priority, tags, recurring, row[8], row[9], now, row[11])
            )
        )
    conn.commit()
    conn.close()
    return updated


# ---------------------------------------------------------------------------
# Reader / predicate helpers used by memory.py (Phase 0a)
# ---------------------------------------------------------------------------
def get_all_tasks() -> List[Dict[str, Any]]:
    """Return all tasks, including soft-deleted ones (for trash listing)."""
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute(
        "SELECT id, title, due_date, due_time, notes, priority, tags, recurring, deleted_at, created_at, updated_at, completed_at FROM tasks ORDER BY created_at"
    )
    rows = cur.fetchall()
    conn.close()
    return [_task_row_to_dict(r) for r in rows]


def get_active_tasks(today_str: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return tasks that are not soft-deleted.

    Note: the tasks table has no completion column yet (Phase 0b), so
    "active" means "not deleted". `today_str` is accepted for API
    compatibility with memory.active_tasks().
    """
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute(
        "SELECT id, title, due_date, due_time, notes, priority, tags, recurring, deleted_at, created_at, updated_at, "
        "completed_at FROM tasks WHERE deleted_at IS NULL AND completed_at IS NULL "
        "ORDER BY CASE WHEN due_date IS NULL THEN 1 ELSE 0 END, due_date"
    )
    rows = cur.fetchall()
    conn.close()
    return [_task_row_to_dict(r) for r in rows]


def get_pending_tasks() -> List[Dict[str, Any]]:
    """Return pending tasks (not deleted) for today."""
    return get_active_tasks(datetime.now().strftime("%Y-%m-%d"))


def get_upcoming_tasks(days: int) -> List[Dict[str, Any]]:
    """Return not-deleted tasks due within the next `days` days (inclusive)."""
    today = datetime.now().strftime("%Y-%m-%d")
    target = (datetime.now() + timedelta(days=days)).strftime("%Y-%m-%d")
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute(
        "SELECT id, title, due_date, due_time, notes, priority, tags, recurring, deleted_at, created_at, updated_at, "
        "completed_at FROM tasks WHERE deleted_at IS NULL AND completed_at IS NULL AND due_date IS NOT NULL "
        "AND due_date >= ? AND due_date <= ? ORDER BY due_date",
        (today, target),
    )
    rows = cur.fetchall()
    conn.close()
    return [_task_row_to_dict(r) for r in rows]


def get_rollover_tasks() -> List[Dict[str, Any]]:
    """Return unfinished (not deleted) tasks due on or before today."""
    today = datetime.now().strftime("%Y-%m-%d")
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute(
        "SELECT id, title, due_date, due_time, notes, priority, tags, recurring, deleted_at, created_at, updated_at, "
        "completed_at FROM tasks WHERE deleted_at IS NULL AND completed_at IS NULL AND due_date IS NOT NULL "
        "AND due_date <= ? ORDER BY due_date",
        (today,),
    )
    rows = cur.fetchall()
    conn.close()
    return [_task_row_to_dict(r) for r in rows]


def task_fts_search(keyword: str, limit: int = 8) -> List[Dict[str, Any]]:
    """Delegate to search_tasks and cap results at `limit`."""
    return search_tasks(keyword)[:limit]


def _task_row_to_dict(row) -> Dict[str, Any]:
    """Convert a tasks-table row tuple to the dict shape used across the app.

    Phase 0b: `status` is derived from the completed_at column
    ("completed" when set, "pending" otherwise).
    """
    completed_at = row[11]
    return {
        "id": row[0],
        "title": row[1],
        "due_date": row[2],
        "due_time": row[3],
        "notes": row[4],
        "priority": row[5],
        "tags": row[6],
        "recurring": row[7],
        "deleted_at": row[8],
        "created_at": row[9],
        "updated_at": row[10],
        "completed_at": completed_at,
        "status": "completed" if completed_at else "pending",
    }


# Ensure DB is initialized on import
init_db()
