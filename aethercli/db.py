"""Durable SQLite-backed state for AetherCLI.

This module provides the low-level database operations. Tools should call these
functions and wrap their output into standardized JSON responses.
"""
from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from . import config

DB_FILE = config.CONFIG_DIR / "aether.db"


def _harden_db_permissions() -> None:
    """Keep config dir at 0700 and SQLite file at 0600 on POSIX."""
    try:
        DB_FILE.parent.mkdir(parents=True, exist_ok=True)
        if os.name == "posix":
            os.chmod(DB_FILE.parent, 0o700)
            if DB_FILE.exists():
                os.chmod(DB_FILE, 0o600)
    except OSError:
        pass


def init_db() -> None:
    """Create the SQLite database and tables if they do not exist."""
    DB_FILE.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("PRAGMA foreign_keys = ON")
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
            completed_at TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )
    cur.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS tasks_fts USING fts5(
            title, notes, content='tasks', content_rowid='rowid'
        );
        """
    )
    # Triggers for FTS
    cur.execute(
        """
        CREATE TRIGGER IF NOT EXISTS tasks_ai AFTER INSERT ON tasks BEGIN
            INSERT INTO tasks_fts(rowid, title, notes) VALUES (new.rowid, new.title, new.notes);
        END;
        """
    )
    cur.execute(
        """
        CREATE TRIGGER IF NOT EXISTS tasks_ad AFTER DELETE ON tasks BEGIN
            DELETE FROM tasks_fts WHERE rowid = old.rowid;
        END;
        """
    )
    cur.execute(
        """
        CREATE TRIGGER IF NOT EXISTS tasks_au AFTER UPDATE ON tasks BEGIN
            UPDATE tasks_fts SET title = new.title, notes = new.notes WHERE rowid = new.rowid;
        END;
        """
    )

    # Migrations
    cols = [r[1] for r in cur.execute("PRAGMA table_info(tasks)").fetchall()]
    if "completed_at" not in cols:
        cur.execute("ALTER TABLE tasks ADD COLUMN completed_at TEXT")
    if "due_time" not in cols:
        cur.execute("ALTER TABLE tasks ADD COLUMN due_time TEXT")

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS study_progress (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            subject TEXT NOT NULL UNIQUE COLLATE NOCASE,
            completed_topics TEXT NOT NULL DEFAULT '[]',
            remaining_topics TEXT NOT NULL DEFAULT '[]',
            notes TEXT DEFAULT '',
            updated_at TEXT NOT NULL
        );
        """
    )

    cur.execute("INSERT INTO tasks_fts(tasks_fts) VALUES('rebuild')")
    conn.commit()
    conn.close()
    _harden_db_permissions()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _row_to_dict(row: tuple) -> Dict[str, Any]:
    """Convert a tasks row to dict."""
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
        "completed_at": row[9],
        "created_at": row[10],
        "updated_at": row[11],
        "status": "completed" if row[9] else "pending",
    }


def add_task(
    title: str,
    due_date: Optional[str] = None,
    due_time: Optional[str] = None,
    notes: Optional[str] = None,
    priority: str = "medium",
    tags: str = "",
    recurring: str = "",
) -> Dict[str, Any]:
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    task_id = uuid.uuid4().hex[:8]
    while cur.execute("SELECT 1 FROM tasks WHERE id = ?", (task_id,)).fetchone():
        task_id = uuid.uuid4().hex[:8]
    now = _now()
    cur.execute(
        "INSERT INTO tasks (id, title, due_date, due_time, notes, priority, tags, recurring, created_at, updated_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?)",
        (task_id, title, due_date, due_time, notes, priority, tags, recurring, now, now),
    )
    conn.commit()
    conn.close()
    return get_task_by_id(task_id)  # type: ignore


def get_task_by_id(task_id: str) -> Optional[Dict[str, Any]]:
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute(
        "SELECT id, title, due_date, due_time, notes, priority, tags, recurring, deleted_at, completed_at, created_at, updated_at "
        "FROM tasks WHERE id = ?", (task_id,)
    )
    row = cur.fetchone()
    conn.close()
    return _row_to_dict(row) if row else None


def find_tasks_by_keyword(keyword: str, only_pending: bool = True) -> List[Dict[str, Any]]:
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    query = "SELECT id, title, due_date, due_time, notes, priority, tags, recurring, deleted_at, completed_at, created_at, updated_at FROM tasks "
    filters = ["deleted_at IS NULL"]
    params = []
    if only_pending:
        filters.append("completed_at IS NULL")

    if keyword:
        # Simple substring match for now, or use FTS
        filters.append("title LIKE ?")
        params.append(f"%{keyword}%")

    query += " WHERE " + " AND ".join(filters)
    cur.execute(query, params)
    rows = cur.fetchall()
    conn.close()
    return [_row_to_dict(r) for r in rows]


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
        return get_task_by_id(task_id)

    values.append(_now())
    values.append(task_id)
    cur.execute(f"UPDATE tasks SET {', '.join(fields)}, updated_at = ? WHERE id = ?", values)
    conn.commit()
    conn.close()
    return get_task_by_id(task_id)


def complete_task(task_id: str) -> Optional[Dict[str, Any]]:
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    now = _now()
    cur.execute("UPDATE tasks SET completed_at = ?, updated_at = ? WHERE id = ?", (now, now, task_id))
    conn.commit()
    conn.close()
    return get_task_by_id(task_id)


def delete_task(task_id: str) -> bool:
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
    count = cur.rowcount
    conn.commit()
    conn.close()
    return count > 0


def list_tasks(filter_type: str = "pending") -> List[Dict[str, Any]]:
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    query = "SELECT id, title, due_date, due_time, notes, priority, tags, recurring, deleted_at, completed_at, created_at, updated_at FROM tasks WHERE deleted_at IS NULL"
    if filter_type == "pending":
        query += " AND completed_at IS NULL"
    elif filter_type == "completed":
        query += " AND completed_at IS NOT NULL"

    query += " ORDER BY CASE WHEN due_date IS NULL THEN 1 ELSE 0 END, due_date, created_at"
    cur.execute(query)
    rows = cur.fetchall()
    conn.close()
    return [_row_to_dict(r) for r in rows]


# ---------------------------------------------------------------------------
# study_progress
# ---------------------------------------------------------------------------
def _normalize_topics(value: Any) -> Optional[List[str]]:
    """Normalize a topic list from list/tuple/JSON-string/comma-string."""
    if value is None:
        return None
    raw_items: List[Any]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = json.loads(text)
                raw_items = parsed if isinstance(parsed, list) else [text]
            except json.JSONDecodeError:
                raw_items = [part.strip() for part in text.split(",")]
        else:
            raw_items = [part.strip() for part in text.split(",")]
    elif isinstance(value, (list, tuple, set)):
        raw_items = list(value)
    else:
        raw_items = [str(value)]

    seen: set[str] = set()
    cleaned: List[str] = []
    for item in raw_items:
        topic = str(item).strip()
        if not topic:
            continue
        key = topic.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(topic)
    return cleaned


def _progress_row_to_dict(row: tuple) -> Dict[str, Any]:
    """Convert a study_progress row to a dict with parsed topic lists."""
    try:
        completed = json.loads(row[2] or "[]")
        if not isinstance(completed, list):
            completed = []
    except json.JSONDecodeError:
        completed = []
    try:
        remaining = json.loads(row[3] or "[]")
        if not isinstance(remaining, list):
            remaining = []
    except json.JSONDecodeError:
        remaining = []
    return {
        "id": row[0],
        "subject": row[1],
        "completed_topics": completed,
        "remaining_topics": remaining,
        "notes": row[4] or "",
        "updated_at": row[5],
    }


def upsert_study_progress(
    subject: str,
    completed_topics: Any = None,
    remaining_topics: Any = None,
    notes: Optional[str] = None,
) -> Dict[str, Any]:
    """Insert or update study progress for a subject (case-insensitive unique)."""
    clean_subject = (subject or "").strip()
    if not clean_subject:
        raise ValueError("subject is required.")

    init_db()
    norm_completed = _normalize_topics(completed_topics)
    norm_remaining = _normalize_topics(remaining_topics)
    clean_notes = None if notes is None else str(notes).strip()
    now = _now()

    conn = sqlite3.connect(DB_FILE)
    try:
        cur = conn.cursor()
        existing = cur.execute(
            "SELECT id, subject, completed_topics, remaining_topics, notes, updated_at "
            "FROM study_progress WHERE subject = ? COLLATE NOCASE",
            (clean_subject,),
        ).fetchone()

        if existing:
            prev = _progress_row_to_dict(existing)
            final_completed = prev["completed_topics"] if norm_completed is None else norm_completed
            if norm_remaining is None:
                completed_keys = {t.lower() for t in final_completed}
                final_remaining = [
                    t for t in prev["remaining_topics"] if t.lower() not in completed_keys
                ]
            else:
                final_remaining = norm_remaining
            final_notes = prev["notes"] if clean_notes is None else clean_notes

            cur.execute(
                "UPDATE study_progress "
                "SET completed_topics = ?, remaining_topics = ?, notes = ?, updated_at = ? "
                "WHERE id = ?",
                (
                    json.dumps(final_completed, ensure_ascii=False),
                    json.dumps(final_remaining, ensure_ascii=False),
                    final_notes,
                    now,
                    prev["id"],
                ),
            )
            row_id = prev["id"]
        else:
            final_completed = [] if norm_completed is None else norm_completed
            final_remaining = [] if norm_remaining is None else norm_remaining
            final_notes = "" if clean_notes is None else clean_notes
            cur.execute(
                "INSERT INTO study_progress (subject, completed_topics, remaining_topics, notes, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    clean_subject,
                    json.dumps(final_completed, ensure_ascii=False),
                    json.dumps(final_remaining, ensure_ascii=False),
                    final_notes,
                    now,
                ),
            )
            row_id = cur.lastrowid

        conn.commit()
        row = cur.execute(
            "SELECT id, subject, completed_topics, remaining_topics, notes, updated_at "
            "FROM study_progress WHERE id = ?",
            (row_id,),
        ).fetchone()
    finally:
        conn.close()

    _harden_db_permissions()
    return _progress_row_to_dict(row)  # type: ignore[arg-type]


def get_study_progress(subject: str) -> Optional[Dict[str, Any]]:
    """Fetch study progress for one subject (case-insensitive)."""
    clean_subject = (subject or "").strip()
    if not clean_subject:
        return None
    init_db()
    conn = sqlite3.connect(DB_FILE)
    try:
        row = conn.execute(
            "SELECT id, subject, completed_topics, remaining_topics, notes, updated_at "
            "FROM study_progress WHERE subject = ? COLLATE NOCASE",
            (clean_subject,),
        ).fetchone()
    finally:
        conn.close()
    return _progress_row_to_dict(row) if row else None


def list_study_progress() -> List[Dict[str, Any]]:
    """Return all tracked subjects ordered by most recently updated."""
    init_db()
    conn = sqlite3.connect(DB_FILE)
    try:
        rows = conn.execute(
            "SELECT id, subject, completed_topics, remaining_topics, notes, updated_at "
            "FROM study_progress ORDER BY updated_at DESC, subject COLLATE NOCASE ASC"
        ).fetchall()
    finally:
        conn.close()
    return [_progress_row_to_dict(r) for r in rows]
