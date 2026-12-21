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

from . import config, db

DATA_DIR = config.CONFIG_DIR
TASKS_FILE = DATA_DIR / "tasks.json"
PROFILE_FILE = DATA_DIR / "profile.json"
LOGS_FILE = DATA_DIR / "daily_logs.json"
EVENTS_FILE = DATA_DIR / "events.json"
ACTIVITY_FILE = DATA_DIR / "activity_log.json"
DAILY_PLANS_FILE = DATA_DIR / "daily_plans.json"
DB_FILE = DATA_DIR / "aether.db"

_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_WEEKDAYS = {
    "monday": 0, "mon": 0, "sombar": 0,
    "tuesday": 1, "tue": 1, "tues": 1, "mongolbar": 1,
    "wednesday": 2, "wed": 2, "budhbar": 2,
    "thursday": 3, "thu": 3, "thurs": 3, "brihospotibar": 3,
    "friday": 4, "fri": 4, "shukrobar": 4,
    "saturday": 5, "sat": 5, "shonibar": 5,
    "sunday": 6, "sun": 6, "robibar": 6,
}
_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
    "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_DAY_MONTH_RE = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(" + "|".join(_MONTHS.keys()) + r")\b",
    re.IGNORECASE,
)
_MONTH_DAY_RE = re.compile(
    r"\b(" + "|".join(_MONTHS.keys()) + r")\s+(\d{1,2})(?:st|nd|rd|th)?\b",
    re.IGNORECASE,
)
_DAY_MONTH_RE = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(" + "|".join(_MONTHS.keys()) + r")\b",
    re.IGNORECASE,
)
_MONTH_DAY_RE = re.compile(
    r"\b(" + "|".join(_MONTHS.keys()) + r")\s+(\d{1,2})(?:st|nd|rd|th)?\b",
    re.IGNORECASE,
)

_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")


def resolve_relative_date(text: str, base_dt: datetime | None = None) -> str:
    """Resolve English/Banglish dates or relative expressions to YYYY-MM-DD, else ''."""
    s = (text or "").strip()
    if not s:
        return ""
    m = _ISO_DATE_RE.search(s)
    if m:
        return m.group(1)

    now = base_dt or datetime.now()
    low = re.sub(r"[?!.,。]+", " ", s.lower())
    low = re.sub(r"\s+", " ", low).strip()
    tokens = set(low.split())

    # Check day-after-tomorrow / porshu BEFORE tomorrow / kal
    if (
        "day after tomorrow" in low
        or any(t in tokens for t in ("porshu", "poroshu", "পরশু"))
    ):
        return (now + timedelta(days=2)).strftime("%Y-%m-%d")

    if any(t in tokens for t in ("tomorrow", "kalker", "kal", "agomikal", "কাল", "আগামীকাল")):
        return (now + timedelta(days=1)).strftime("%Y-%m-%d")

    if any(t in tokens for t in ("today", "ajke", "ajker", "aj", "আজ", "আজকে")):
        return now.strftime("%Y-%m-%d")

    for wd_name, wd_idx in _WEEKDAYS.items():
        if wd_name in tokens:
            delta = (wd_idx - now.weekday()) % 7
            if delta == 0:
                delta = 7
            return (now + timedelta(days=delta)).strftime("%Y-%m-%d")

    dm = _DAY_MONTH_RE.search(low)
    md = _MONTH_DAY_RE.search(low) if not dm else None
    if dm or md:
        day = int(dm.group(1) if dm else md.group(2))
        month_key = (dm.group(2) if dm else md.group(1)).lower()
        month = _MONTHS[month_key]
        year = now.year
        try:
            candidate = datetime(year, month, day)
            if candidate.date() < now.date():
                candidate = datetime(year + 1, month, day)
            return candidate.strftime("%Y-%m-%d")
        except ValueError:
            pass

    # Banglish "24 tarikh" -> the 24th (this month if not yet passed, else next month).
    tm = re.search(r"\b(\d{1,2})\s+tarikh\b", low)
    if tm:
        day = int(tm.group(1))
        year = now.year
        month = now.month
        try:
            candidate = datetime(year, month, day)
            if candidate.date() < now.date():
                # roll to next month
                if month == 12:
                    month = 1
                    year += 1
                else:
                    month += 1
                candidate = datetime(year, month, day)
            return candidate.strftime("%Y-%m-%d")
        except ValueError:
            pass

    return ""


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
        if _INIT_DIR == DATA_DIR and TASKS_FILE.exists() and EVENTS_FILE.exists() and ACTIVITY_FILE.exists() and DAILY_PLANS_FILE.exists():
            return
        config.ensure_dirs()
        if not TASKS_FILE.exists():
            config.atomic_write_json(TASKS_FILE, [])
            config.backup_if_valid(TASKS_FILE)
        if not PROFILE_FILE.exists():
            config.atomic_write_json(PROFILE_FILE, {
                "name": "", "language": config.DEFAULT_LANGUAGE, "facts": [], "preferences": [],
            })
            config.backup_if_valid(PROFILE_FILE)
        if not LOGS_FILE.exists():
            config.atomic_write_json(LOGS_FILE, {})
            config.backup_if_valid(LOGS_FILE)
        if not EVENTS_FILE.exists():
            config.atomic_write_json(EVENTS_FILE, [])
            config.backup_if_valid(EVENTS_FILE)
        if not ACTIVITY_FILE.exists():
            config.atomic_write_json(ACTIVITY_FILE, [])
            config.backup_if_valid(ACTIVITY_FILE)
        if not DAILY_PLANS_FILE.exists():
            config.atomic_write_json(DAILY_PLANS_FILE, {})
            config.backup_if_valid(DAILY_PLANS_FILE)
        _RECENCY_INDEX.clear()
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
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            _CACHE.pop(path, None)
            return copy.deepcopy(default)
        except (json.JSONDecodeError, UnicodeDecodeError):
            # Corrupt JSON: keep the bad file as <name>.corrupt and restore from .bak.
            recovered = config.recover_json_file(path)
            _RECENCY_INDEX.clear()
            if recovered is None:
                _CACHE.pop(path, None)
                return copy.deepcopy(default)
            data = recovered
            try:
                mtime_ns = path.stat().st_mtime_ns
            except OSError:
                mtime_ns = 0
        except OSError:
            return copy.deepcopy(default)

        _CACHE[path] = (mtime_ns, copy.deepcopy(data))
        _RECENCY_INDEX.clear()
        return copy.deepcopy(data)


def _write_json(path: Path, data: Any) -> None:
    config.backup_if_valid(path)
    config.atomic_write_json(path, data)


def _task_sort_key(task: dict) -> str:
    return task.get("due_date", "") or ""


def _event_sort_key(event: dict) -> str:
    return event.get("date", "") or ""


def load_tasks() -> list[dict]:
    """Load all tasks from the database."""
    return db.get_all_tasks()


def active_tasks(today_str: str | None = None) -> list[dict]:
    """Return tasks that are active (not completed and not soft-deleted)."""
    return db.get_active_tasks(today_str)


def save_tasks(tasks: list[dict]) -> None:
    """Persist tasks list (kept for backward compatibility)."""
    pass  # SQLite handles persistence


def add_task(
    title: str,
    due_date: str | None = None,
    due_time: str | None = None,
    notes: str = "",
    priority: str = "medium",
    tags: list[str] | None = None,
    recurring: str | None = None,
) -> dict:
    tags_str = ", ".join(tags) if tags else ""
    task = db.add_task(title, due_date, due_time, notes, priority, tags_str, recurring)
    due_part = task.get('due_date') or ''
    time_part = task.get('due_time') or ''
    if time_part:
        due_part = f"{due_part} {time_part}" if due_part else time_part
    log_activity("task-add", f"{title} ({due_part}, pri={priority}, tags={tags or []})")
    return task


def _find_matching_items(items: list[dict], key: str) -> list[dict]:
    """Match exact 8-char ids first; otherwise search titles by keyword.

    `key` must already be stripped/lowercased. Keys shorter than
    `_MIN_KEYWORD_LEN` never match anything (prevents "" matching every title).
    """
    if len(key) == 8:
        exact = [it for it in items if str(it.get("id", "")).lower() == key.lower()]
        if exact:
            return exact
    if len(key) < 2:
        return []
    return [it for it in items if key in (it.get("title") or "").lower()]


def complete_task(task_id_or_keyword: str) -> str:
    key = (task_id_or_keyword or "").strip().lower()
    if len(key) < 2:
        return "Task id or keyword is required (at least 2 characters)."
    tasks = load_tasks()
    matched = _find_matching_items(tasks, key)
    if not matched:
        return f"No pending task matched '{task_id_or_keyword}'."
    task = matched[0]
    # Phase 0b: completion is durable via the completed_at column.
    if db.complete_task(task["id"]) is None:
        return f"Could not mark task '{task.get('title')}' as completed."
    title = task.get("title", "")
    log_activity("task-complete", title)
    record_user_activity(f"completed task: {title}", category="task")
    record_actual_activity(title, category="task")
    return f"Task '{title}' marked completed."


def delete_task(task_id_or_keyword: str) -> str:
    key = (task_id_or_keyword or "").strip()
    if len(key) < 2:
        return "Task id or keyword is required (at least 2 characters)."
    result = db.delete_task(key)
    log_activity("task-delete", key)
    return result


def toggle_task(task_id: str) -> str:
    """Flip pending <-> completed (sidebar checklist)."""
    task = db.get_task_by_id(task_id)
    if not task:
        return f"Unknown task id '{task_id}'."
    # Phase 0b: flip the durable completed_at column.
    if task.get("status") == "completed":
        result, new_status = db.uncomplete_task(task_id), "pending"
    else:
        result, new_status = db.complete_task(task_id), "completed"
    if result is None:
        return f"Could not toggle task '{task_id}'."
    log_activity("task-toggle", f"{task.get('title')} -> {new_status}")
    return f"Task '{task.get('title')}' -> {new_status}"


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
    """Unfinished tasks due on/before today. Stamps last_rollover_date in memory."""
    return db.get_rollover_tasks()


def upcoming_tasks(days: int = 3) -> list[dict]:
    return db.get_upcoming_tasks(days)


def pending_tasks() -> list[dict]:
    return db.get_pending_tasks()


def next_pending_task() -> dict | None:
    tasks = pending_tasks()
    return tasks[0] if tasks else None


def generate_recurring_tasks() -> list[dict]:
    """Advance due recurring tasks to their next future occurrence.

    Rolls each task's due_date forward in place. Returns the updated
    task dicts.
    """
    return db.generate_recurring_tasks()


# ---------------------------------------------------------------------------
# Soft-delete / Undo support
# ---------------------------------------------------------------------------
def _load_trash() -> list[dict]:
    init_manager()
    if not TASKS_FILE.exists():
        return []
    raw = _read_json(TASKS_FILE, [])
    if not isinstance(raw, list):
        return []
    # Filter to only soft-deleted tasks
    return [t for t in raw if t.get("deleted_at") is not None]


def _save_trash(trash: list[dict]) -> None:
    init_manager()
    config.atomic_write_json(TASKS_FILE, trash)


def soft_delete_task(task_id: str) -> dict | None:
    """Move a task to trash (soft delete). Returns the deleted task or None if not found."""
    db.soft_delete_task(task_id)
    log_activity("task-soft-delete", task_id)
    # Return what we can from the database
    task = db.get_task_by_id(task_id)
    if task:
        return {"id": task.get("id"), "status": "soft-deleted", "title": task.get("title", "")}
    return None


def restore_task(task_id: str) -> dict | None:
    """Restore a soft-deleted task from trash. Returns restored task or None."""
    db.restore_task(task_id)
    log_activity("task-restore", task_id)
    task = db.get_task_by_id(task_id)
    if task:
        return {"id": task.get("id"), "status": "pending", "title": task.get("title", "")}
    return None


def list_trash() -> list[dict]:
    """List all soft-deleted tasks (newest first)."""
    trash = _load_trash()
    return sorted(trash, key=lambda t: t.get("deleted_at", ""), reverse=True)


def purge_trash(older_than_minutes: int = 5) -> int:
    """Remove trash items older than N minutes. Returns count removed."""
    db.purge_trash(older_than_minutes)
    log_activity("purge-trash", f"{older_than_minutes}min")
    return db.purge_trash(older_than_minutes)


# ---------------------------------------------------------------------------
# schedule / events (exams, classes, deadlines)
# ---------------------------------------------------------------------------
def _extract_iso_date(when_str: str) -> str:
    return resolve_relative_date(when_str)


def load_events() -> list[dict]:
    init_manager()
    events = _read_json(EVENTS_FILE, [])
    if not isinstance(events, list):
        return []
    return sorted(events, key=_event_sort_key)


def save_events(events: list[dict]) -> None:
    _write_json(EVENTS_FILE, sorted(events, key=_event_sort_key))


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
    key = (event_id_or_keyword or "").strip().lower()
    if len(key) < 2:
        return "Event id or keyword is required (at least 2 characters)."
    events = load_events()
    matched = [e for e in events if key in (e.get("title") or "").lower() or e.get("id") == key]
    if not matched:
        return f"No event matched '{event_id_or_keyword}'."
    for m in matched:
        events.remove(m)
    save_events(events)
    log_activity("event-delete", f"{matched[0].get('title')} ({event_id_or_keyword})")
    return f"Deleted event: {matched[0].get('title')}"


def upcoming_events(limit: int = 5) -> list[dict]:
    """Return upcoming events (today or later) from the JSON store, up to `limit`.

    Phase 0a: events live in EVENTS_FILE (JSON); the schema has no events
    table, so db.get_upcoming_events is intentionally not part of Phase 0a.
    """
    events = load_events()
    today = datetime.now().strftime("%Y-%m-%d")
    upcoming = [e for e in events if not e.get("date") or e.get("date") >= today]
    return upcoming[:limit]


def list_events(include_past: bool = False) -> str:
    events = load_events()
    if include_past:
        return "\n".join(
            f"[{e.get('id')}] {e.get('title')} @ {e.get('when')}" for e in events
        )
    # Only upcoming
    upcoming = [e for e in events if e.get("when", "").lower() not in ("past", "completed")]
    return "\n".join(
        f"[{e.get('id')}] {e.get('title')} @ {e.get('when')}" for e in upcoming
    )


def load_profile() -> dict:
    init_manager()
    if not PROFILE_FILE.exists():
        return {"name": "", "language": config.DEFAULT_LANGUAGE, "facts": [], "preferences": []}
    return _read_json(PROFILE_FILE, {"name": "", "language": config.DEFAULT_LANGUAGE, "facts": [], "preferences": []})


def add_dated_plan(title: str, iso_date: str) -> dict | None:
    profile = load_profile()
    clean_title = (title or "").strip()
    if not clean_title:
        return None
    plan = {
        "id": uuid.uuid4().hex[:8],
        "title": clean_title,
        "date": iso_date,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    # Dated plans live in the profile (a dict) under a "plans" list;
    # dedupe on identical title + date.
    plans = profile.setdefault("plans", [])
    if any(
        p.get("title", "").lower() == clean_title.lower() and p.get("date") == iso_date
        for p in plans
    ):
        return plan
    plans.append(plan)
    save_profile(profile)
    return plan


def save_daily_plan(date_str: str, data: dict) -> None:
    """Persist a day's AI-drafted plan. Keeps only the last 30 days."""
    init_manager()
    plans = _read_json(DAILY_PLANS_FILE, {})
    if not isinstance(plans, dict):
        plans = {}
    plans[date_str] = data
    for key in sorted(plans.keys())[:-30]:
        del plans[key]
    _write_json(DAILY_PLANS_FILE, plans)


def load_daily_plan(date_str: str) -> dict | None:
    """Return the persisted plan for a date key, or None."""
    init_manager()
    plans = _read_json(DAILY_PLANS_FILE, {})
    if not isinstance(plans, dict):
        return None
    data = plans.get(date_str)
    return data if isinstance(data, dict) else None


def save_profile(profile: dict) -> None:
    _write_json(PROFILE_FILE, profile)


def get_user_name() -> str:
    return load_profile().get("name", "")


def set_user_name(name: str) -> str:
    profile = load_profile()
    profile["name"] = name
    save_profile(profile)
    log_activity("user-name-set", name)
    return name


def add_fact(fact: str) -> str:
    facts = load_profile().get("facts", [])
    fact_text = (fact or "").strip()
    if not fact_text:
        return "No fact provided."
    if fact_text not in facts:
        facts.append(fact_text)
        save_profile({"facts": facts})
        log_activity("fact-add", fact_text)
    return f"Added fact: {fact_text}"


def extract_facts(user_message: str, assistant_reply: str, host: str, model: str) -> list[str]:
    """Self-learning pass: ask the local model to extract durable user facts.

    Silent by design — extraction is a bonus, never a blocker. Returns a list
    of short fact strings (max 5) and merges them into the profile.
    """
    try:
        from ollama import Client

        client = Client(host=host, timeout=45.0)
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
        profile = load_profile()
        existing = profile.get("facts", [])
        for item in candidates[:5]:
            if isinstance(item, dict):
                continue
            item = str(item).strip()
            if (
                item
                and not (item.startswith("{") and item.endswith("}"))
                and item.lower() not in ("none", "null", "n/a")
                and item not in existing
            ):
                facts.append(item)
                existing.append(item)
        if facts:
            profile["facts"] = existing
            save_profile(profile)
        return facts
    except Exception:  # noqa: BLE001
        return []


def log_activity(event: str, detail: str = "") -> None:
    """Append {ts, time, event, detail} to daily_logs.json under today's date key."""
    today = datetime.now().strftime("%Y-%m-%d")
    logs = _read_json(LOGS_FILE, {})
    if not isinstance(logs, dict):
        logs = {}
    day_list = logs.get(today)
    if not isinstance(day_list, list):
        day_list = []
    day_list.append({
        "ts": datetime.now().isoformat(timespec="seconds"),
        "time": datetime.now().strftime("%I:%M %p"),
        "event": event,
        "detail": detail,
    })
    logs[today] = day_list
    # keep only date keys bounded to last 30 days (preserve actual_activities)
    date_keys = sorted(k for k in logs.keys() if _ISO_DATE_RE.fullmatch(k))
    for key in date_keys[:-30]:
        del logs[key]
    _write_json(LOGS_FILE, logs)


def record_actual_activity(label: str, category: str = "general", date_str: str | None = None) -> dict | None:
    """Record actual activity (for workflow board)."""
    init_manager()
    now = datetime.now()
    activity = {
        "id": uuid.uuid4().hex[:8],
        "label": label,
        "category": category,
        "date_str": date_str or now.strftime("%Y-%m-%d"),
        "at": now.strftime("%I:%M %p"),
    }
    # Append to activity log file
    activity_file = ACTIVITY_FILE
    if activity_file.exists():
        activities = _read_json(activity_file, [])
    else:
        activities = []
    activities.append(activity)
    _write_json(activity_file, activities)
    return activity


def get_actual_activities(date_str: str | None = None) -> list[dict]:
    init_manager()
    if date_str:
        activities = _read_json(ACTIVITY_FILE, [])
        return [a for a in activities if a.get("date_str") == date_str]
    return _read_json(ACTIVITY_FILE, [])


def delete_actual_activity(act_id: str, date_str: str | None = None) -> bool:
    init_manager()
    activity_file = ACTIVITY_FILE
    if not activity_file.exists():
        return False
    activities = _read_json(activity_file, [])
    activities = [a for a in activities if a.get("id") != act_id]
    if len(activities) == 0:
        activity_file.unlink(missing_ok=True)
    else:
        _write_json(activity_file, activities)
    return True


def get_workflow_data(date_str: str | None = None) -> dict:
    init_manager()
    tasks = load_tasks()
    events = load_events()
    actuals = get_actual_activities(date_str)
    # Build a quick lookup: task_id -> due_time
    due_time_map = {}
    for t in tasks:
        due_time_map[t["id"]] = t.get("due_time") or ""

    planned_nodes: list[dict] = []
    real_today = datetime.now().strftime("%Y-%m-%d")
    target_date = (date_str or "").strip() or real_today
    is_upcoming_view = target_date >= real_today

    for ev in events:
        ev_date = (ev.get("date") or "").strip()
        if is_upcoming_view:
            include_ev = (not ev_date) or (ev_date >= target_date)
        else:
            include_ev = (ev_date == target_date)
        if include_ev:
            planned_nodes.append({
                "id": f"ev-{ev.get('id')}",
                "label": ev.get("title", "Event"),
                "status": "pending",
                "time": ev.get("when", ev_date or "upcoming"),
                "due_date": ev_date or target_date,
                "kind": "event",
            })

    for t in tasks:
        due = (t.get("due_date") or real_today).strip()
        if is_upcoming_view:
            include_task = (
                due >= target_date
                and (
                    t.get("status") == "pending"
                    or (target_date == real_today and due == real_today)
                )
            )
        else:
            include_task = (due == target_date or t.get("created_date") == target_date)
        if not include_task:
            continue
        # Format the display time: include due_time if set
        due_time = due_time_map.get(t["id"], "") or ""
        time_display = due
        if due_time:
            time_display = f"{due} · {due_time}"
        planned_nodes.append({
            "id": f"task-{t.get('id')}",
            "label": t.get("title", "Task"),
            "status": t.get("status", "pending"),
            "time": time_display,
            "due_date": due,
            "kind": "task",
        })

    # Chronological ascending sort across combined events + tasks (stable for same date)
    planned_nodes.sort(key=lambda n: (n.get("due_date") or "9999-99-99"))

    planned_labels = [n["label"].lower() for n in planned_nodes]
    actual_nodes: list[dict] = []
    for act in actuals:
        lbl = act.get("label", "")
        lbl_low = lbl.lower()
        cat = act.get("category", "general")
        matched = cat == "task" or any(
            lbl_low in p or p in lbl_low for p in planned_labels if len(p) >= 3
        )
        actual_nodes.append({
            "id": act.get("id", ""),
            "label": lbl,
            "time": act.get("at", ""),
            "category": cat,
            "matched_plan": matched,
        })

    return {
        "date": target_date,
        "what_to_do": planned_nodes[:10],
        "what_i_did": actual_nodes[-10:],
    }


# ---------------------------------------------------------------------------
# Fast search (for slash commands)
# ---------------------------------------------------------------------------
def fast_search(query: str, limit: int = 8) -> dict:
    """Search tasks and events for a query string."""
    tasks = load_tasks()
    events = load_events()
    # Search tasks by title/notes
    task_matches = [t for t in tasks if query.lower() in (t.get("title") or "").lower()]
    # Search events by title/when
    event_matches = [e for e in events if query.lower() in (e.get("title") or "").lower() or query.lower() in (e.get("when") or "").lower()]
    # Combine and limit
    all_matches = (task_matches + event_matches)[:limit]
    return {"matches": all_matches, "type": "tasks_and_events"}


# ---------------------------------------------------------------------------
# Phase 0a: activity log, context snapshot, and FTS search helpers
# ---------------------------------------------------------------------------
def load_activity_log() -> list[dict]:
    """Return the raw user activity log (newest last)."""
    init_manager()
    data = _read_json(ACTIVITY_FILE, [])
    return data if isinstance(data, list) else []


def completed_task_titles(date_str: str) -> list[str]:
    """Titles of tasks completed on `date_str` (from the activity log)."""
    init_manager()
    logs = _read_json(LOGS_FILE, {})
    entries = logs.get(date_str) if isinstance(logs, dict) else None
    out: list[str] = []
    for entry in entries or []:
        if isinstance(entry, dict) and entry.get("event") == "task-complete" and entry.get("detail"):
            out.append(entry["detail"])
    return out


def record_user_activity(activity: str, category: str = "general") -> dict:
    """Log a timestamped user activity and return the stored entry dict.

    This is the contract used by the `log_user_activity` tool and by
    `complete_task` (which records the completed task as activity).
    """
    init_manager()
    clean = (activity or "").strip()
    now = datetime.now()
    entry = {
        "id": uuid.uuid4().hex[:8],
        "ts": now.isoformat(timespec="seconds"),
        "time": now.strftime("%H:%M"),
        "date": now.strftime("%Y-%m-%d"),
        "activity": clean,
        "category": (category or "general").strip() or "general",
    }
    if clean:
        entries = load_activity_log()
        entries.append(entry)
        _write_json(ACTIVITY_FILE, entries[-200:])
        log_activity(f"activity:{entry['category']}", clean)
    return entry


def recent_activities(limit: int = 6) -> list[dict]:
    """Return the most recent timestamped user activities (newest last)."""
    entries = load_activity_log()
    return entries[-limit:] if limit > 0 else entries


def get_context_snapshot() -> dict:
    """Return a pre-indexed snapshot of profile, pending tasks, upcoming events,
    recent activities, facts and preferences. Used by the system prompt and
    by build_state. All reads are mtime-cached so this stays fast.
    """
    with _CACHE_LOCK:
        init_manager()
        profile = load_profile()
        tasks = load_tasks()
        events = load_events()
        activities = load_activity_log()
        _read_json(LOGS_FILE, {})

        cache_key = (str(DATA_DIR), len(tasks), len(events), len(activities))
        if _RECENCY_INDEX.get("key") == cache_key and "snapshot" in _RECENCY_INDEX:
            return _RECENCY_INDEX["snapshot"]

        today = datetime.now().strftime("%Y-%m-%d")
        # Tasks come from SQLite; "pending" = not soft-deleted and not completed.
        pending = sorted(
            [t for t in tasks if t.get("deleted_at") is None and t.get("completed_at") is None],
            key=lambda t: (t.get("due_date") or "9999-99-99", t.get("created_at") or ""),
        )
        upcoming_ev = sorted(
            [ev for ev in events if not ev.get("date") or ev.get("date") >= today],
            key=lambda e: (e.get("date") or "9999-99-99", e.get("created_at") or ""),
        )[:5]

        snapshot = {
            "profile": profile,
            "pending_tasks": pending,
            "upcoming_events": upcoming_ev,
            "recent_activities": activities[-6:],
            "facts": profile.get("facts", []),
            "preferences": profile.get("preferences", []),
            "daily_plan": load_daily_plan(today),
        }
        _RECENCY_INDEX["key"] = cache_key
        _RECENCY_INDEX["snapshot"] = snapshot
        return snapshot


def task_fts_search(keyword: str, limit: int = 8) -> list[dict]:
    """Search tasks using the SQLite FTS5 index, capped at `limit`.

    Empty or FTS-hostile keywords (quotes, bare operators) fall back to a
    plain substring scan so `/api/search` never 500s on user input.
    """
    kw = (keyword or "").strip()
    if not kw:
        return []
    try:
        return db.task_fts_search(kw, limit)
    except Exception:  # noqa: BLE001 - FTS5 syntax errors, locked db, etc.
        kw_low = kw.lower()
        hits = [
            t for t in load_tasks()
            if kw_low in (t.get("title") or "").lower()
            or kw_low in (t.get("notes") or "").lower()
        ]
        return hits[:limit]


def search_tasks(keyword: str) -> list[dict]:
    """Search tasks by keyword via the FTS index (same guarded fallback)."""
    return task_fts_search(keyword, limit=50)

