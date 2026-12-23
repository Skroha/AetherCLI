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
_TARIKH_RE = re.compile(r"\b(\d{1,2})\s+tarikh\b", re.IGNORECASE)


def resolve_relative_date(text: str, base_dt: datetime | None = None) -> str:
    """Resolve English/Banglish dates or relative expressions to YYYY-MM-DD, else ''."""
    s = (text or "").strip()
    if not s:
        return ""
    m = _ISO_DATE_RE.search(s)
    if m:
        return m.group(1)

    now = base_dt or datetime.now()
    low = re.sub(r"[?!.,।]+", " ", s.lower())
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
    tm = _TARIKH_RE.search(low)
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
def _task_sort_key(task: dict) -> str:
    return (task.get("due_date") or "9999-99-99").strip()


def _event_sort_key(event: dict) -> str:
    return (event.get("date") or "9999-99-99").strip()


def load_tasks() -> list[dict]:
    init_manager()
    tasks = _read_json(TASKS_FILE, [])
    if not isinstance(tasks, list):
        return []
    return sorted(tasks, key=_task_sort_key)


def active_tasks(today_str: str | None = None) -> list[dict]:
    """Return tasks due today or in the future (>= today) sorted chronologically."""
    today = (today_str or "").strip() or datetime.now().strftime("%Y-%m-%d")
    return [
        t for t in load_tasks()
        if (t.get("due_date") or today) >= today
    ]


def save_tasks(tasks: list[dict]) -> None:
    _write_json(TASKS_FILE, sorted(tasks, key=_task_sort_key))


def add_task(title: str, due_date: str | None = None, notes: str = "") -> dict:
    tasks = load_tasks()
    resolved_due = ""
    if due_date:
        resolved_due = resolve_relative_date(due_date) or due_date.strip()
    else:
        resolved_due = resolve_relative_date(title) or datetime.now().strftime("%Y-%m-%d")
    task = {
        "id": uuid.uuid4().hex[:8],
        "title": title,
        "status": "pending",
        "created_date": datetime.now().strftime("%Y-%m-%d"),
        "due_date": resolved_due,
        "notes": notes,
    }
    tasks.append(task)
    save_tasks(tasks)
    log_activity("task-add", f"{title} ({resolved_due})")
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
            record_actual_activity(title, category="task")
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


def update_task(
    task_id_or_keyword: str,
    title: str | None = None,
    due_date: str | None = None,
    notes: str | None = None,
    status: str | None = None,
) -> dict | None:
    """Update a task matched by exact id or case-insensitive title keyword."""
    key = (task_id_or_keyword or "").strip().lower()
    if not key:
        return None
    tasks = load_tasks()
    target = next((t for t in tasks if (t.get("id") or "").lower() == key), None)
    if target is None:
        target = next((t for t in tasks if key in (t.get("title") or "").lower()), None)
    if target is None:
        return None

    if title is not None and str(title).strip():
        target["title"] = str(title).strip()
    if due_date is not None and str(due_date).strip():
        raw_due = str(due_date).strip()
        target["due_date"] = resolve_relative_date(raw_due) or raw_due
    if notes is not None:
        target["notes"] = str(notes).strip()
    if status is not None:
        norm_status = str(status).strip().lower()
        if norm_status in ("pending", "completed"):
            target["status"] = norm_status

    save_tasks(tasks)
    log_activity("task-update", f"{target.get('title', '')} ({target.get('due_date', '-')})")
    return target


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
    profile.setdefault("dated_plans", [])
    return profile


def add_dated_plan(title: str, iso_date: str) -> dict | None:
    """Record a dated plan/event inside profile.json['dated_plans'] (deduped)."""
    clean_title = (title or "").strip()
    clean_date = (iso_date or "").strip()
    if not clean_title or not clean_date:
        return None
    profile = load_profile()
    plans = profile.setdefault("dated_plans", [])
    for item in plans:
        if item.get("date") == clean_date and item.get("title", "").lower() == clean_title.lower():
            return item
    entry = {"title": clean_title, "date": clean_date}
    plans.append(entry)
    profile["dated_plans"] = plans[-50:]
    save_profile(profile)
    return entry


def save_profile(profile: dict) -> None:
    _write_json(PROFILE_FILE, profile)


def get_user_name() -> str:
    """Return the user's saved name from profile.json (or config.json), else ''."""
    prof_name = (load_profile().get("name") or "").strip()
    if prof_name and prof_name not in ("Friend", "Aether"):
        return prof_name
    cfg_name = (config.load().get("user_name") or "").strip()
    if cfg_name and cfg_name not in ("Friend", "Aether"):
        return cfg_name
    return ""


def set_user_name(name: str) -> str:
    """Persist the user's name to both profile.json and config.json."""
    clean = re.sub(r"\s+", " ", (name or "").strip())[:60]
    if not clean:
        return ""
    profile = load_profile()
    profile["name"] = clean
    save_profile(profile)
    cfg = config.load()
    cfg["user_name"] = clean
    cfg["onboarded"] = True
    config.save(cfg)
    log_activity("profile-name", clean)
    return clean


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
    day_list = logs.get(today)
    if not isinstance(day_list, list):
        day_list = []
    day_list.append({
        "ts": datetime.now().isoformat(timespec="seconds"),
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
    """Append a chronological node to daily_logs.json['actual_activities'][date_str]."""
    init_manager()
    clean = (label or "").strip()
    if not clean:
        return None
    target_date = date_str or datetime.now().strftime("%Y-%m-%d")
    now = datetime.now()
    logs = _read_json(LOGS_FILE, {})
    actual_map = logs.get("actual_activities")
    if not isinstance(actual_map, dict):
        actual_map = {}
    day_items = actual_map.get(target_date)
    if not isinstance(day_items, list):
        day_items = []

    # Avoid exact consecutive duplicate spam
    if day_items and day_items[-1].get("label", "").lower() == clean.lower():
        return day_items[-1]

    entry = {
        "id": uuid.uuid4().hex[:8],
        "ts": now.isoformat(timespec="seconds"),
        "time": now.strftime("%H:%M"),
        "label": clean,
        "category": (category or "general").strip() or "general",
    }
    day_items.append(entry)
    actual_map[target_date] = day_items[-60:]
    # Prune old actual_activities days beyond 30 days
    for old_k in sorted(k for k in actual_map.keys() if _ISO_DATE_RE.fullmatch(k))[:-30]:
        del actual_map[old_k]
    logs["actual_activities"] = actual_map
    _write_json(LOGS_FILE, logs)
    return entry


def get_actual_activities(date_str: str | None = None) -> list[dict]:
    """Return chronological actual_activities for date_str (defaults to today)."""
    init_manager()
    target_date = date_str or datetime.now().strftime("%Y-%m-%d")
    logs = _read_json(LOGS_FILE, {})
    actual_map = logs.get("actual_activities")
    if not isinstance(actual_map, dict):
        return []
    items = actual_map.get(target_date)
    return list(items) if isinstance(items, list) else []


def delete_actual_activity(act_id: str, date_str: str | None = None) -> bool:
    target_date = date_str or datetime.now().strftime("%Y-%m-%d")
    logs = _read_json(LOGS_FILE, {})
    actual_map = logs.get("actual_activities")
    if not isinstance(actual_map, dict):
        return False
    items = actual_map.get(target_date)
    if not isinstance(items, list):
        return False
    kept = [a for a in items if a.get("id") != act_id]
    if len(kept) == len(items):
        return False
    actual_map[target_date] = kept
    logs["actual_activities"] = actual_map
    _write_json(LOGS_FILE, logs)
    return True


def get_workflow_data(date_str: str | None = None) -> dict:
    """Build 'What to Do' (planned roadmap) vs 'What I Did' (actual) chains for any YYYY-MM-DD date."""
    init_manager()
    real_today = datetime.now().strftime("%Y-%m-%d")
    target_date = (date_str or "").strip() or real_today
    is_upcoming_view = target_date >= real_today
    tasks = load_tasks()
    events = load_events()

    planned_nodes: list[dict] = []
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
        planned_nodes.append({
            "id": f"task-{t.get('id')}",
            "label": t.get("title", "Task"),
            "status": t.get("status", "pending"),
            "time": due,
            "due_date": due,
            "kind": "task",
        })

    # Chronological ascending sort across combined events + tasks (stable for same date)
    planned_nodes.sort(key=lambda n: (n.get("due_date") or "9999-99-99"))

    planned_labels = [n["label"].lower() for n in planned_nodes]
    actual_nodes: list[dict] = []
    for act in get_actual_activities(target_date):
        lbl = act.get("label", "")
        lbl_low = lbl.lower()
        cat = act.get("category", "general")
        matched = cat == "task" or any(
            lbl_low in p or p in lbl_low for p in planned_labels if len(p) >= 3
        )
        actual_nodes.append({
            "id": act.get("id", ""),
            "label": lbl,
            "time": act.get("time", ""),
            "category": cat,
            "matched_plan": matched,
        })

    return {
        "date": target_date,
        "what_to_do": planned_nodes[:10],
        "what_i_did": actual_nodes[-10:],
    }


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
# study progress (SQLite-backed via db.py)
# ---------------------------------------------------------------------------
def upsert_study_progress(
    subject: str,
    completed_topics: Any = None,
    remaining_topics: Any = None,
    notes: str | None = None,
) -> dict:
    """Create or update study progress for a subject in aether.db."""
    from . import db

    row = db.upsert_study_progress(
        subject=subject,
        completed_topics=completed_topics,
        remaining_topics=remaining_topics,
        notes=notes,
    )
    log_activity(
        "study-progress",
        f"{row['subject']} ({len(row['completed_topics'])} done, {len(row['remaining_topics'])} left)",
    )
    return row


def list_study_progress() -> list[dict]:
    """Return all tracked study subjects from aether.db."""
    from . import db

    return db.list_study_progress()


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
