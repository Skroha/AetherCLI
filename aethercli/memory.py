"""Persistent state: tasks.json, profile.json, daily_logs.json.

All files live in ~/.aether-cli/ so the app is fully portable.
"""
from __future__ import annotations

import copy
import json
import re
import threading
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from . import config

DATA_DIR = config.CONFIG_DIR
TASKS_FILE = DATA_DIR / "tasks.json"
PROFILE_FILE = DATA_DIR / "profile.json"
LOGS_FILE = DATA_DIR / "daily_logs.json"
EVENTS_FILE = DATA_DIR / "events.json"
ACTIVITY_FILE = DATA_DIR / "activity_log.json"

_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")

# Thread-safe in-memory RAM cache keyed by resolved Path -> (st_mtime_ns, data)
_CACHE_LOCK = threading.RLock()
_CACHE: dict[Path, tuple[int, Any]] = {}
_INIT_DIR: Path | None = None
_RECENCY_INDEX: dict[str, Any] = {}


def invalidate_cache() -> None:
    """Clear in-memory cache and index (useful for tests)."""
    with _CACHE_LOCK:
        _CACHE.clear()
        _RECENCY_INDEX.clear()


def init_manager() -> None:
    """Create the data directory and any missing files (idempotent, fast-cached)."""
    global _INIT_DIR
    with _CACHE_LOCK:
        if _INIT_DIR == DATA_DIR and TASKS_FILE.exists() and EVENTS_FILE.exists() and ACTIVITY_FILE.exists():
            return
        config.ensure_dirs()
        if not TASKS_FILE.exists():
            TASKS_FILE.write_text("[]")
        if not PROFILE_FILE.exists():
            PROFILE_FILE.write_text(json.dumps(
                {"name": "", "language": config.DEFAULT_LANGUAGE, "facts": [], "preferences": []},
                indent=2))
        if not LOGS_FILE.exists():
            LOGS_FILE.write_text("{}")
        if not EVENTS_FILE.exists():
            EVENTS_FILE.write_text("[]")
        if not ACTIVITY_FILE.exists():
            ACTIVITY_FILE.write_text("[]")
        _INIT_DIR = DATA_DIR


# ---------------------------------------------------------------------------
# helpers (mtime-checked RAM cache)
# ---------------------------------------------------------------------------
def _read_json(path: Path, default: Any) -> Any:
    with _CACHE_LOCK:
        try:
            st = path.stat()
            mtime_ns = st.st_mtime_ns
        except FileNotFoundError:
            _CACHE.pop(path, None)
            return copy.deepcopy(default)

        cached = _CACHE.get(path)
        if cached is not None and cached[0] == mtime_ns:
            return copy.deepcopy(cached[1])

        try:
            data = json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return copy.deepcopy(default)

        _CACHE[path] = (mtime_ns, copy.deepcopy(data))
        _RECENCY_INDEX.clear()
        return data


def _write_json(path: Path, data: Any) -> None:
    with _CACHE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
        try:
            mtime_ns = path.stat().st_mtime_ns
            _CACHE[path] = (mtime_ns, copy.deepcopy(data))
        except OSError:
            _CACHE.pop(path, None)
        _RECENCY_INDEX.clear()


# ---------------------------------------------------------------------------
# tasks
# ---------------------------------------------------------------------------
def load_tasks() -> list[dict]:
    init_manager()
    tasks = _read_json(TASKS_FILE, [])
    return tasks if isinstance(tasks, list) else []


def save_tasks(tasks: list[dict]) -> None:
    _write_json(TASKS_FILE, tasks)


def add_task(title: str, due_date: str | None = None, notes: str = "") -> dict:
    tasks = load_tasks()
    task = {
        "id": uuid.uuid4().hex[:8],
        "title": title,
        "status": "pending",
        "created_date": datetime.now().strftime("%Y-%m-%d"),
        "due_date": due_date or datetime.now().strftime("%Y-%m-%d"),
        "notes": notes,
    }
    tasks.append(task)
    save_tasks(tasks)
    log_activity("task-add", title)
    return task


def complete_task(task_id_or_keyword: str) -> str:
    tasks = load_tasks()
    key = (task_id_or_keyword or "").strip().lower()
    for task in tasks:
        if task.get("id") == key or key in task.get("title", "").lower():
            task["status"] = "completed"
            save_tasks(tasks)
            title = task.get("title", "")
            log_activity("task-complete", title)
            record_user_activity(f"completed task: {title}", category="task")
            return f"Task '{title}' marked completed."
    return f"No pending task matched '{task_id_or_keyword}'."


def delete_task(task_id_or_keyword: str) -> str:
    tasks = load_tasks()
    key = (task_id_or_keyword or "").strip().lower()
    kept, removed = [], []
    for task in tasks:
        (removed if (task.get("id") == key or key in task.get("title", "").lower())
         else kept).append(task)
    if removed:
        save_tasks(kept)
        log_activity("task-delete", ", ".join(t.get("title", "") for t in removed))
        return f"Deleted {len(removed)} task(s): {', '.join(t.get('title', '') for t in removed)}"
    return f"No task matched '{task_id_or_keyword}'."


def toggle_task(task_id: str) -> str:
    """Flip pending <-> completed (sidebar checklist)."""
    tasks = load_tasks()
    for task in tasks:
        if task.get("id") == task_id:
            task["status"] = "completed" if task.get("status") != "completed" else "pending"
            save_tasks(tasks)
            return f"Task '{task.get('title')}' -> {task['status']}"
    return f"Unknown task id '{task_id}'."


def list_tasks(filter_type: str = "pending") -> str:
    tasks = load_tasks()
    if filter_type in (None, "", "all"):
        selected = tasks
    else:
        selected = [t for t in tasks if t.get("status") == filter_type]
    if not selected:
        return f"No {filter_type or 'all'} tasks."
    return "\n".join(
        f"[{t.get('id')}] ({t.get('status', 'pending')}, due {t.get('due_date', '-')}) "
        f"{t.get('title')}" + (f" — {t['notes']}" if t.get("notes") else "")
        for t in selected
    )


def rollover_tasks() -> list[dict]:
    """Unfinished tasks due on/before today. Stamps last_rollover_date in
    the profile so the UI shows carry-over only once per day."""
    today = datetime.now().strftime("%Y-%m-%d")
    done = [
        t for t in load_tasks()
        if t.get("status") == "pending" and (t.get("due_date") or "9999") <= today
    ]
    profile = load_profile()
    profile["last_rollover_date"] = today
    save_profile(profile)
    log_activity("rollover", f"{len(done)} carry-over task(s)")
    return done


def upcoming_tasks(days: int = 3) -> list[dict]:
    today = datetime.now().strftime("%Y-%m-%d")
    limit = (datetime.now() + timedelta(days=days)).strftime("%Y-%m-%d")
    return [
        t for t in load_tasks()
        if t.get("status") == "pending" and today <= (t.get("due_date") or "9999") <= limit
    ]


def pending_tasks() -> list[dict]:
    """All pending tasks ordered with earliest due date first."""
    tasks = [t for t in load_tasks() if t.get("status") == "pending"]
    return sorted(tasks, key=lambda t: (t.get("due_date") or "9999-99-99", t.get("created_date") or ""))


def next_pending_task() -> dict | None:
    """Return the highest-priority pending task (earliest due / carry-over first)."""
    items = pending_tasks()
    return items[0] if items else None


# ---------------------------------------------------------------------------
# schedule / events (exams, classes, deadlines)
# ---------------------------------------------------------------------------
def _extract_iso_date(when_str: str) -> str:
    text = (when_str or "").strip()
    m = _ISO_DATE_RE.search(text)
    if m:
        return m.group(1)
    low = text.lower()
    if any(tok in low for tok in ("today", "ajke", "aj ", "আজ", "আজকে")):
        return datetime.now().strftime("%Y-%m-%d")
    if any(tok in low for tok in ("tomorrow", "kalker", "kal ", "kal", "কাল", "আগামীকাল")):
        return (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
    return ""


def load_events() -> list[dict]:
    init_manager()
    events = _read_json(EVENTS_FILE, [])
    return events if isinstance(events, list) else []


def save_events(events: list[dict]) -> None:
    _write_json(EVENTS_FILE, events)


def add_event(title: str, when: str = "", notes: str = "") -> dict:
    """Store an exam, class, or scheduled event."""
    events = load_events()
    clean_title = (title or "").strip() or "Untitled Event"
    clean_when = (when or "").strip() or "upcoming"
    event = {
        "id": uuid.uuid4().hex[:8],
        "title": clean_title,
        "when": clean_when,
        "date": _extract_iso_date(clean_when),
        "notes": (notes or "").strip(),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    events.append(event)
    save_events(events)
    log_activity("event-add", f"{clean_title} @ {clean_when}")
    return event


def delete_event(event_id_or_keyword: str) -> str:
    events = load_events()
    key = (event_id_or_keyword or "").strip().lower()
    kept, removed = [], []
    for ev in events:
        (removed if (ev.get("id") == key or key in ev.get("title", "").lower())
         else kept).append(ev)
    if removed:
        save_events(kept)
        log_activity("event-delete", ", ".join(e.get("title", "") for e in removed))
        return f"Deleted {len(removed)} event(s): {', '.join(e.get('title', '') for e in removed)}"
    return f"No event matched '{event_id_or_keyword}'."


def upcoming_events(limit: int = 5) -> list[dict]:
    """Return upcoming/undated events sorted soonest first."""
    today = datetime.now().strftime("%Y-%m-%d")
    valid = [
        ev for ev in load_events()
        if not ev.get("date") or ev["date"] >= today
    ]
    valid.sort(key=lambda e: (e.get("date") or "9999-99-99", e.get("created_at") or ""))
    return valid[:limit]


def list_events(include_past: bool = False) -> str:
    events = load_events() if include_past else upcoming_events(limit=50)
    if not events:
        return "No upcoming events."
    return "\n".join(
        f"[{e.get('id')}] {e.get('title')} — {e.get('when', 'upcoming')}"
        + (f" ({e['notes']})" if e.get("notes") else "")
        for e in events
    )


# ---------------------------------------------------------------------------
# profile (self-learning)
# ---------------------------------------------------------------------------
def load_profile() -> dict:
    init_manager()
    profile = _read_json(PROFILE_FILE, {})
    profile.setdefault("name", "")
    profile.setdefault("language", config.DEFAULT_LANGUAGE)
    profile.setdefault("facts", [])
    profile.setdefault("preferences", [])
    return profile


def save_profile(profile: dict) -> None:
    _write_json(PROFILE_FILE, profile)


def add_fact(fact: str) -> str:
    """Persist a durable user fact (used by the remember_fact tool)."""
    fact = (fact or "").strip()
    if not fact or (fact.startswith("{") and fact.endswith("}")):
        return "Nothing to remember."
    profile = load_profile()
    if fact not in profile["facts"]:
        profile["facts"].append(fact)
        save_profile(profile)
    return f"Remembered: {fact}"


def extract_facts(user_message: str, assistant_reply: str, host: str, model: str) -> list[str]:
    """Self-learning pass: ask the local model to extract stable user facts.

    Silent by design — extraction is a bonus, never a blocker.
    """
    try:
        from ollama import Client

        client = Client(host=host)
        prompt = (
            "You extract durable user facts for a personal manager. Understand "
            "English, Bangla, and Banglish (Bengali written in English letters). "
            "From the conversation below, return ONLY a JSON array of short factual "
            "strings in English about the user: name, jobs, exams, classes, projects, "
            "preferences, habits, people, dates. No transient chit-chat. If nothing durable, use [].\n"
            f"USER: {user_message[:800]}\nASSISTANT: {assistant_reply[:800]}"
        )
        kwargs: dict = {
            "keep_alive": "30m",
            "options": {"temperature": 0.1, "num_ctx": 1536},
        }
        if any((model or "").lower().startswith(f) for f in ("qwen3", "qwq", "deepseek-r1", "kimi", "gpt-oss", "llama4")):
            kwargs["think"] = False
        res = client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )
        text = ((res.get("message") or {}).get("content") or "").strip()
        start, end = text.find("["), text.rfind("]")
        candidates = json.loads(text[start:end + 1]) if -1 < start < end else []
        if not isinstance(candidates, list):
            return []
        facts: list[str] = []
        for item in candidates[:5]:
            if isinstance(item, dict):
                continue
            item = str(item).strip()
            if (
                item
                and not (item.startswith("{") and item.endswith("}"))
                and item.lower() not in ("none", "null", "n/a")
            ):
                facts.append(item)
                add_fact(item)
        return facts
    except Exception:  # noqa: BLE001
        return []


# ---------------------------------------------------------------------------
# daily logs & user activity log
# ---------------------------------------------------------------------------
def log_activity(event: str, detail: str = "") -> None:
    today = datetime.now().strftime("%Y-%m-%d")
    logs = _read_json(LOGS_FILE, {})
    logs.setdefault(today, []).append({
        "ts": datetime.now().isoformat(timespec="seconds"),
        "event": event,
        "detail": detail,
    })
    # keep the log bounded: retain last 30 days
    for key in sorted(logs.keys())[:-30]:
        del logs[key]
    _write_json(LOGS_FILE, logs)


def load_activity_log() -> list[dict]:
    init_manager()
    data = _read_json(ACTIVITY_FILE, [])
    return data if isinstance(data, list) else []


def record_user_activity(activity: str, category: str = "general") -> dict:
    """Log a timestamped user activity (e.g. 'watched movie', 'studied database')."""
    init_manager()
    clean = (activity or "").strip()
    entry = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "date": datetime.now().strftime("%Y-%m-%d"),
        "category": (category or "general").strip() or "general",
        "activity": clean,
    }
    if not clean:
        return entry
    entries = load_activity_log()
    entries.append(entry)
    # keep bounded to latest 200 entries
    _write_json(ACTIVITY_FILE, entries[-200:])
    log_activity(f"activity:{entry['category']}", clean)
    return entry


def recent_activities(limit: int = 6) -> list[dict]:
    """Return the most recent timestamped user activities (newest last)."""
    entries = load_activity_log()
    return entries[-limit:] if limit > 0 else entries


# ---------------------------------------------------------------------------
# fast indexed snapshot & search (<2ms from RAM cache)
# ---------------------------------------------------------------------------
def get_context_snapshot() -> dict:
    """Return a pre-indexed snapshot of profile, pending tasks, upcoming events, and recent activities."""
    with _CACHE_LOCK:
        init_manager()
        # Trigger mtime checks (fast cached reads; invalidates _RECENCY_INDEX if any file changed)
        profile = load_profile()
        tasks = load_tasks()
        events = load_events()
        activities = load_activity_log()
        _read_json(LOGS_FILE, {})

        cache_key = (str(DATA_DIR), len(tasks), len(events), len(activities))
        if _RECENCY_INDEX.get("key") == cache_key and "snapshot" in _RECENCY_INDEX:
            return _RECENCY_INDEX["snapshot"]

        today = datetime.now().strftime("%Y-%m-%d")
        pending = sorted(
            [t for t in tasks if t.get("status") == "pending"],
            key=lambda t: (t.get("due_date") or "9999-99-99", t.get("created_date") or ""),
        )
        upcoming_ev = sorted(
            [ev for ev in events if not ev.get("date") or ev["date"] >= today],
            key=lambda e: (e.get("date") or "9999-99-99", e.get("created_at") or ""),
        )[:5]

        snapshot = {
            "profile": profile,
            "pending_tasks": pending,
            "upcoming_events": upcoming_ev,
            "recent_activities": activities[-6:],
            "facts": profile.get("facts", []),
            "preferences": profile.get("preferences", []),
        }
        _RECENCY_INDEX["key"] = cache_key
        _RECENCY_INDEX["snapshot"] = snapshot
        return snapshot


def fast_search(query: str, limit: int = 8) -> dict:
    """Instant keyword/recency search across tasks, facts, events, and activity log."""
    snap = get_context_snapshot()
    q = (query or "").strip().lower()
    if not q:
        return {
            "tasks": snap["pending_tasks"][:limit],
            "events": snap["upcoming_events"][:limit],
            "facts": snap["facts"][-limit:],
            "activities": snap["recent_activities"][-limit:],
        }
    return {
        "tasks": [t for t in load_tasks() if q in t.get("title", "").lower() or q in t.get("notes", "").lower()][:limit],
        "events": [e for e in load_events() if q in e.get("title", "").lower() or q in e.get("when", "").lower()][:limit],
        "facts": [f for f in snap["facts"] if q in f.lower()][:limit],
        "activities": [a for a in load_activity_log() if q in a.get("activity", "").lower()][-limit:],
    }
