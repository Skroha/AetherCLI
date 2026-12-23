#!/usr/bin/env python3
"""The manager brain: persona prompt, Ollama tool-calling loop, streaming.

Built for reasoning models (qwen3): `think` blocks are stripped from display
output so the UI never stalls on chain-of-thought, and the model is asked to
run with thinking disabled for snappy manager-style replies. Tool execution
loops locally — no cloud, ever.
"""
from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from typing import Any, Generator

from ollama import Client

from . import config, memory, os_tools

try:
    from zoneinfo import ZoneInfo

    _BD_TZ: Any = ZoneInfo("Asia/Dhaka")
except Exception:  # noqa: BLE001
    _BD_TZ = timezone(timedelta(hours=6))

_TIME_12H_RE = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", re.IGNORECASE)
_TIME_24H_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")

_think_re = re.compile(r"(?s)^.*?\[/?think\]\s*", re.IGNORECASE)
_bn_script_re = re.compile(r"[ঀ-৿]")
_word_re = re.compile(r"[a-zA-Z]+")

_history: list[dict] = []
_SESSION_STATE: dict[str, Any] = {"pending_state": None, "last_task": None}
_client: Client | None = None
_CURRENT: dict = {"host": config.DEFAULT_HOST, "language": config.DEFAULT_LANGUAGE, "fast_model": ""}
_TIER1_TURN_COUNTER = 0

# Unambiguous Banglish tokens (Bengali written in Latin letters)
_BANGLISH_STRONG = {
    "ami", "tumi", "apni", "tui", "amar", "tomar", "apnar", "amake", "tomake",
    "amader", "tomader", "kemon", "keno", "kobe", "kothay", "kokhon", "ekhon",
    "ekhono", "ajke", "kalker", "porshu", "korsi", "korchi", "korbo", "korlam",
    "korte", "korse", "korche", "korechi", "korechhi", "korle", "koro",
    "deksi", "dekhsi", "dekhechi", "dekhbo", "dekhlam", "dekhi", "dekhle",
    "khelsi", "khelchi", "khelbo", "khelam", "khelechi", "khelle",
    "porsi", "porchi", "porbo", "porlam", "porechi", "porashona", "porikkha",
    "porikha", "khobor", "bhalo", "valo", "bhaloi", "kharap", "onek", "ektu",
    "kisu", "kichu", "kisui", "kichui", "hobe", "hoyeche", "hoise", "hoyni",
    "hoini", "nai", "ache", "ase", "chilo", "chhilo", "thak", "thako", "thakbo",
    "jabo", "jacchi", "jachi", "jau", "jao", "chole", "ashbo", "aschi", "gelam",
    "gese", "geche", "dilam", "dibo", "nibo", "nilam", "khabo", "kheyechi",
    "khaisi", "ghumabo", "ghumaichi", "ghumiye", "vachi", "bhabchi", "aktu", "pore",
    "kaaj", "kaj", "bashay", "basay", "obostha", "obosta", "kmn", "aso", "achis",
    "subho", "sokal", "dhonnobad", "dhonyobad", "bujhlam", "bujhsi", "ke",
    "assalamu", "alaikum", "assalamualaikum", "salam",
    "bondhu", "naki", "tobe", "kintu", "tarpor", "ebong", "bolsi", "bolchi",
    "bolbo", "bollam", "bolo", "lagbe", "lagse", "parbo", "parsi", "parchi",
    "parina", "thik", "accha", "achha", "kire", "shesh", "sesh", "shuru",
    "porer", "ajker", "biday", "hafez", "ghum", "ranna", "chhuti",
}

_BANGLISH_WEAK = {"ki", "na", "ha", "haa", "kal", "tai", "bol", "hoye", "aar", "ar", "moto"}

_BN_DISMISSALS = {
    "tumi chole jau", "tumi chole jao", "chole jau", "chole jao",
    "ekhon jau", "ekhon jao", "ekhon chole jau", "ekhon chole jao",
    "tumi ekhon jau", "tumi ekhon jao", "tumi ekhon chole jau", "tumi ekhon chole jao",
    "tui chole ja", "chole ja", "ekhon ja", "ajker moto thak",
    "khoda hafez", "allah hafez", "biday", "tata",
    "তুমি চলে যাও", "চলে যাও", "এখন যাও", "এখন চলে যাও",
    "তুমি এখন যাও", "তুমি এখন চলে যাও", "বিদায়", "আচ্ছা যাও", "বাই",
}

_EN_DISMISSALS = {
    "bye", "bye bye", "goodbye", "good bye", "see you", "see ya",
    "exit", "quit", "close app", "close aether", "shut down", "shutdown",
    "you can go", "go away", "dismiss", "leave now",
}

_DISMISSAL_PREFIXES = ("ok ", "okay ", "accha ", "achha ", "thik ache ", "well ", "hey ", "aether ", "আccc  ", "ঠিক আছে ")
_DISMISSAL_SUFFIXES = (" aether", " now", " please", " ekhon", " এখন")



def detect_user_language(text: str) -> str:
    """Classify user input as 'Bangla', 'Banglish', or 'English'."""
    s = (text or "").strip()
    if not s:
        return "English"
    if _bn_script_re.search(s):
        return "Bangla"
    words = [w.lower() for w in _word_re.findall(s)]
    if not words:
        return "English"
    strong_hits = sum(1 for w in words if w in _BANGLISH_STRONG)
    if strong_hits >= 1:
        return "Banglish"
    weak_hits = sum(1 for w in words if w in _BANGLISH_WEAK)
    if weak_hits >= 2:
        return "Banglish"
    return "English"


def detect_dismissal(text: str) -> tuple[bool, str]:
    """Return (is_dismissal, reply_lang) where reply_lang is 'bn' or 'en'."""
    raw = (text or "").strip()
    if not raw:
        return False, "en"
    norm = re.sub(r"[?!.,।~]+", " ", raw.lower())
    norm = re.sub(r"\s+", " ", norm).strip()

    candidates = {norm}
    changed = True
    while changed:
        changed = False
        for item in list(candidates):
            for p in _DISMISSAL_PREFIXES:
                if item.startswith(p):
                    trimmed = item[len(p):].strip()
                    if trimmed and trimmed not in candidates:
                        candidates.add(trimmed)
                        changed = True
            for suf in _DISMISSAL_SUFFIXES:
                if item.endswith(suf):
                    trimmed = item[:-len(suf)].strip()
                    if trimmed and trimmed not in candidates:
                        candidates.add(trimmed)
                        changed = True

    if any(c in _BN_DISMISSALS for c in candidates):
        return True, "bn"
    if any(c in _EN_DISMISSALS for c in candidates):
        return True, "en"
    return False, "en"


def dismissal_goodbye(lang: str, checkin_minutes: int | None = None) -> str:
    """Friendly goodbye message shown before auto-exit. Always English."""
    mins = config.load().get("checkin_minutes", 30) if checkin_minutes is None else checkin_minutes
    if mins and mins > 0:
        return f"Okay, heading out! I'll check back in {mins} minutes."
    return "Okay, heading out! Catch you later."


def _resolve_user_name(cfg: dict | None = None) -> str:
    """Return the user's saved name, or '' if not yet set."""
    if cfg:
        n = (cfg.get("user_name") or "").strip()
        if n and n not in ("Friend", "Aether"):
            return n
    return memory.get_user_name()


def build_checkin_message(cfg: dict | None = None) -> str:
    """Build a friendly, context-aware proactive check-in message."""
    cfg = cfg or config.get_agent_config()
    name = _resolve_user_name(cfg)
    mins = cfg.get("checkin_minutes", config.DEFAULT_CHECKIN_MINUTES)

    next_task = memory.next_pending_task()
    events = memory.upcoming_events(limit=1)
    next_ev = events[0] if events else None

    who_en = f" {name}" if name else ""
    parts = [f"Hey{who_en}! What have you been up to the last {mins} minutes? How's everything going?"]
    if next_ev:
        parts.append(f"(Heads up: '{next_ev['title']}' is coming up — {next_ev['when']}.)")
    elif next_task:
        parts.append(f"(Next pending task: '{next_task['title']}', due {next_task.get('due_date', 'today')}.)")
    return " ".join(parts)


def record_assistant_message(text: str) -> None:
    """Append an assistant message (e.g. proactive check-in) to conversation history."""
    if text:
        _history.append({"role": "assistant", "content": text})


# ---------------------------------------------------------------------------
# Proactive Deadline Accountability & Motivation Coach (72h horizon)
# ---------------------------------------------------------------------------
_ACCOUNTABILITY_COOLDOWN_SEC = 45 * 60


def _parse_deadline_dt(date_str: str) -> datetime | None:
    s = (date_str or "").strip()
    if not s:
        return None
    try:
        # Treat due date as end of that day (or 09:00 next morning) -> 23:59 local
        dt = datetime.strptime(s[:10], "%Y-%m-%d")
        return dt.replace(hour=23, minute=59)
    except ValueError:
        return None


def _format_time_left(hours_left: float) -> str:
    if hours_left <= 0:
        return "overdue / due today"
    if hours_left < 24:
        hrs = max(1, int(round(hours_left)))
        return f"in {hrs}h"
    days = max(1, int(round(hours_left / 24.0)))
    return f"in {days} day" if days == 1 else f"in {days} days"


def get_urgent_deadlines(hours: int = 72, now: datetime | None = None) -> list[dict]:
    """Return pending tasks and upcoming events due within `hours` (default 72h)."""
    ref = now or datetime.now()
    urgent: list[dict] = []

    for ev in memory.upcoming_events(limit=20):
        iso = ev.get("date") or memory.resolve_relative_date(ev.get("when", ""), base_dt=ref)
        due_dt = _parse_deadline_dt(iso)
        if due_dt is None:
            continue
        hours_left = (due_dt - ref).total_seconds() / 3600.0
        if -24.0 <= hours_left <= hours:
            urgent.append({
                "kind": "exam/event",
                "title": ev.get("title", "Upcoming event"),
                "date": iso,
                "when": ev.get("when", iso),
                "hours_left": hours_left,
            })

    for task in memory.pending_tasks():
        iso = task.get("due_date") or ""
        due_dt = _parse_deadline_dt(iso)
        if due_dt is None:
            continue
        hours_left = (due_dt - ref).total_seconds() / 3600.0
        if hours_left <= hours:
            urgent.append({
                "kind": "task",
                "title": task.get("title", "Pending task"),
                "date": iso,
                "when": iso,
                "hours_left": hours_left,
            })

    urgent.sort(key=lambda item: item["hours_left"])
    return urgent


def should_trigger_accountability(
    last_nudge_ts: float | None,
    now_ts: float | None = None,
    now_dt: datetime | None = None,
    cooldown_seconds: int = _ACCOUNTABILITY_COOLDOWN_SEC,
) -> tuple[bool, dict | None, dict]:
    """Decide whether to send an accountability motivation nudge right now."""
    import time as _time

    ts = now_ts if now_ts is not None else _time.time()
    if last_nudge_ts and (ts - last_nudge_ts) < cooldown_seconds:
        return False, None, {}

    ref = now_dt or datetime.now()
    urgent = get_urgent_deadlines(hours=72, now=ref)
    if not urgent:
        return False, None, {}

    activity = os_tools.get_active_activity_context()
    is_late_night = ref.hour >= 21 or ref.hour < 6
    cat = activity.get("category", "neutral")
    # Trigger if distracted, late at night, or idle/neutral (not actively studying)
    if cat == "distraction" or is_late_night or cat != "study":
        return True, urgent[0], activity
    return False, None, activity


def generate_motivation_nudge(
    urgent_item: dict,
    activity: dict | None = None,
    cfg: dict | None = None,
) -> str:
    """Generate a warm, realistic motivation nudge via local LLM (with fast fallback)."""
    cfg = cfg or config.get_agent_config()
    name = _resolve_user_name(cfg) or "Friend"
    title = urgent_item.get("title", "your upcoming goal")
    hours_left = float(urgent_item.get("hours_left", 24.0))
    time_left_en = _format_time_left(hours_left)
    act_cat = (activity or {}).get("category", "neutral")
    act_title = (activity or {}).get("title", "")

    context_note = ""
    if act_cat == "distraction" and act_title:
        context_note = f"User is currently distracted on '{act_title}'."
    elif datetime.now().hour >= 21 or datetime.now().hour < 6:
        context_note = "It is late night."

    prompt = (
        f"Write a heartfelt, non-robotic 2-sentence nudge to {name}. "
        f"Upcoming {urgent_item.get('kind', 'task')}: '{title}' ({time_left_en}). {context_note} "
        "Reply in warm, realistic, encouraging English. "
        "NEVER output Banglish or Bengali words. "
        "Encourage starting just a small 25-minute focus session right now."
    )

    try:
        model_name = _fast_model()
        kw = _chat_kwargs(model_name, tier=2)
        kw["options"] = {"num_ctx": 1024, "num_predict": 200, "temperature": 0.5, "repeat_penalty": 1.18}
        res = _get_client().chat(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            **kw,
        )
        reply = _strip_think((res.get("message") or {}).get("content", ""))
        if reply:
            sentences = re.split(r"(?<=[.!?])\s+", reply.strip())
            return " ".join(sentences[:3]).strip()
    except Exception:  # noqa: BLE001
        pass

    if act_cat == "distraction":
        return (
            f"Hey {name}, '{title}' is due {time_left_en} — let's pause the break and knock out just a 25-minute focus session right now!"
        )
    return (
        f"Hey {name}, '{title}' is coming up {time_left_en}. Starting a quick 25-minute focus block right now will make tomorrow way easier!"
    )


# ---------------------------------------------------------------------------
# persona
# ---------------------------------------------------------------------------
def _language_directive(language: str, user_text: str = "") -> str:
    # Enforces 100% English replies regardless of the user's input language.
    # (Banglish/Bangla/English input is understood; output is always English.)
    return (
        "LANGUAGE RULE (STRICT): The user may write in English, Banglish (Romanized Bengali), or "
        "Bengali. Understand their message accurately, and ALWAYS reply strictly in clear, natural "
        "English. NEVER output Banglish or Bengali words."
    )


def _now_bd() -> datetime:
    """Return the exact current date/time in Bangladesh Standard Time (UTC+6)."""
    return datetime.now(_BD_TZ)


def _extract_clock_time(text: str) -> tuple[int, int] | None:
    """Extract an explicit (hour, minute) 24h tuple from a natural date/time string."""
    s = (text or "").strip()
    if not s:
        return None
    m12 = _TIME_12H_RE.search(s)
    if m12:
        hour = int(m12.group(1))
        minute = int(m12.group(2) or 0)
        ampm = m12.group(3).lower()
        if 1 <= hour <= 12 and 0 <= minute <= 59:
            if ampm == "pm" and hour != 12:
                hour += 12
            elif ampm == "am" and hour == 12:
                hour = 0
            return (hour, minute)
    m24 = _TIME_24H_RE.search(s)
    if m24:
        return (int(m24.group(1)), int(m24.group(2)))
    return None


def _parse_guardian_deadline_dt(date_str: str, when_str: str, ref_bd: datetime) -> datetime | None:
    """Parse an event/task deadline into a timezone-aware BD datetime."""
    iso = (date_str or "").strip() or memory.resolve_relative_date(
        when_str, base_dt=ref_bd.replace(tzinfo=None)
    )
    if not iso:
        return None
    try:
        base = datetime.strptime(iso[:10], "%Y-%m-%d")
    except ValueError:
        return None
    clock = _extract_clock_time(when_str) or _extract_clock_time(date_str)
    hour, minute = clock if clock is not None else (23, 59)
    return base.replace(hour=hour, minute=minute, tzinfo=_BD_TZ)


def _format_exact_time_left(delta_seconds: float) -> str:
    """Format exact time remaining (e.g., '4h 40m left', '2d 5h left')."""
    total_mins = int(delta_seconds // 60)
    if delta_seconds < 0:
        overdue_mins = abs(int((-delta_seconds) // 60))
        if overdue_mins < 60:
            return f"overdue by {max(1, overdue_mins)}m"
        days, rem_mins = divmod(overdue_mins, 1440)
        hrs, mins = divmod(rem_mins, 60)
        if days > 0:
            return f"overdue by {days}d {hrs}h" if hrs else f"overdue by {days}d"
        return f"overdue by {hrs}h {mins}m" if mins else f"overdue by {hrs}h"

    if total_mins < 1:
        return "<1m left"
    if total_mins < 60:
        return f"{total_mins}m left"
    days, rem_mins = divmod(total_mins, 1440)
    hrs, mins = divmod(rem_mins, 60)
    if days > 0:
        return f"{days}d {hrs}h left" if hrs else f"{days}d left"
    return f"{hrs}h {mins}m left" if mins else f"{hrs}h left"


def _most_urgent_guardian_item(
    events: list[dict], pending: list[dict], ref_bd: datetime
) -> str:
    """Pick the soonest upcoming exam/task and format with exact BD time left."""
    candidates: list[tuple[float, str]] = []
    for ev in events:
        when_str = str(ev.get("when") or "")
        due_dt = _parse_guardian_deadline_dt(str(ev.get("date") or ""), when_str, ref_bd)
        if due_dt is None:
            continue
        delta = (due_dt - ref_bd).total_seconds()
        if delta >= -24 * 3600:
            candidates.append((delta, str(ev.get("title") or "Upcoming event")))

    for task in pending:
        due_str = str(task.get("due_date") or "")
        due_dt = _parse_guardian_deadline_dt(due_str, due_str, ref_bd)
        if due_dt is None:
            continue
        delta = (due_dt - ref_bd).total_seconds()
        candidates.append((delta, str(task.get("title") or "Pending task")))

    if not candidates:
        return "none scheduled"

    candidates.sort(key=lambda item: item[0])
    soonest_delta, soonest_title = candidates[0]
    return f"{soonest_title} — {_format_exact_time_left(soonest_delta)}"


def build_system_prompt(cfg: dict, user_text: str = "", now_dt: datetime | None = None) -> str:
    """Guardian persona prompt with real-time BD <GUARDIAN_CONTEXT> block."""
    snap = memory.get_context_snapshot()
    language = cfg.get("language", config.DEFAULT_LANGUAGE)
    if now_dt is None:
        ref_bd = _now_bd()
    elif now_dt.tzinfo is None:
        ref_bd = now_dt.replace(tzinfo=_BD_TZ)
    else:
        ref_bd = now_dt.astimezone(_BD_TZ)

    now_bd_str = ref_bd.strftime("%Y-%m-%d %I:%M %p (%A, BD UTC+6)")
    today = ref_bd.strftime("%Y-%m-%d")

    user_name = _resolve_user_name(cfg) or "Rohan"
    facts = "; ".join(snap.get("facts", [])[-4:]) or "none"
    prefs = "; ".join(snap.get("preferences", [])[-2:]) or "none"

    all_pending = snap.get("pending_tasks", [])
    pending = all_pending[:5]
    if pending:
        task_lines = "; ".join(
            f"[{t.get('id')}] {t.get('title')} (due {t.get('due_date', '-')}"
            f"{', carry-over' if (t.get('due_date') or '9999') <= today else ''})"
            for t in pending
        )
    else:
        task_lines = "none (all tasks done!)"

    events = snap.get("upcoming_events", [])[:4]
    event_lines = "; ".join(
        f"{e.get('title')} ({e.get('when', 'upcoming')})" for e in events
    ) or "none"

    urgent_line = _most_urgent_guardian_item(events, all_pending, ref_bd)

    try:
        progress_rows = memory.list_study_progress()
    except Exception:  # noqa: BLE001
        progress_rows = []
    if progress_rows:
        progress_line = " | ".join(
            f"{row.get('subject')}: {len(row.get('completed_topics') or [])} completed, "
            f"{len(row.get('remaining_topics') or [])} remaining"
            for row in progress_rows[:8]
        )
    else:
        progress_line = "none tracked yet"

    lang_rule = _language_directive(language, user_text)

    return (
        f"You are Aether, {user_name}'s warm, motivating, proactive AI guardian created by SK Tamgid Rohan.\n"
        f"{lang_rule}\n"
        "GUARDIAN PERSONA RULES:\n"
        "- Always check <GUARDIAN_CONTEXT>: if the user is gaming or procrastinating while an exam/deadline is close, gently and logically nudge them back to study and remind them to rest before the exam.\n"
        "- When adding an exam or study task, never just say \"Done\"—ask about their syllabus/topics and offer a concrete study plan.\n"
        "- Never claim a task/progress was saved or a file was opened unless the tool returned status: ok.\n"
        "MOTIVATION POLICY (STRICT): Give encouragement/motivation ONLY for study, exams, courses, "
        "assignments, labs, coding, and productive work. For casual/leisure activities (gaming, "
        "movies, going out, sleep, social media, chatting), react neutrally and concisely.\n"
        "<GUARDIAN_CONTEXT>\n"
        f"Current BD Date & Time: {now_bd_str}\n"
        f"Most Urgent Upcoming Exam/Task: {urgent_line}\n"
        f"Active Study Progress: {progress_line}\n"
        f"Pending Tasks: {task_lines}\n"
        f"Upcoming Events: {event_lines}\n"
        f"Facts: {facts} | Prefs: {prefs}\n"
        "</GUARDIAN_CONTEXT>"
    )


def get_history() -> list[dict]:
    """Return displayable user/assistant messages from current session history."""
    return [
        {"role": m["role"], "content": _strip_think(m.get("content", ""))}
        for m in _history
        if m.get("role") in ("user", "assistant") and (m.get("content") or "").strip()
    ]


def reset_history() -> None:
    _history.clear()
    _SESSION_STATE["pending_state"] = None
    _SESSION_STATE["last_task"] = None


def set_host(host: str, language: str | None = None, fast_model: str | None = None) -> None:
    global _client
    _CURRENT["host"] = host
    if language:
        _CURRENT["language"] = language
    if fast_model is not None:
        _CURRENT["fast_model"] = fast_model
    _client = Client(host=host)


def set_fast_model(model_name: str) -> None:
    """Set the dedicated fast model (e.g. qwen2.5:1.5b) for Tier 2 casual chat."""
    _CURRENT["fast_model"] = (model_name or "").strip()


def _get_client() -> Client:
    global _client
    if _client is None:
        _client = Client(host=_CURRENT["host"])
    return _client


def _model() -> str:
    return config.get_agent_config()["model"]


def _fast_model() -> str:
    fm = (_CURRENT.get("fast_model") or "").strip()
    if fm:
        return fm
    return _model()


# Model families that expose a hidden reasoning ("think") block. Only these
# receive a top-level `think=False` so the slow chain-of-thought is skipped;
# every other model is sent the field never, so plain models (e.g. qwen2.5:1.5b)
# are never given a kwarg they don't understand.
_THINKING_FAMILIES = ("qwen3", "qwq", "deepseek-r1", "kimi", "gpt-oss", "llama4")
# Long keep-alive keeps the model warm in RAM for 1 hour -> zero cold-start delay.
_KEEP_ALIVE = "1h"
_NUM_CTX = 1536
_TIER2_NUM_CTX = 1024
_TIER2_NUM_PREDICT = 180

# ---------------------------------------------------------------------------
# Aether Self-Knowledge (Identity Card) — for instant self/feature queries
# ---------------------------------------------------------------------------
AETHER_IDENTITY_CARD = """
=== AETHER IDENTITY CARD ===
Identity: Aether — a native, 100% offline-first local AI companion and daily productivity system built for Ubuntu Linux (powered by local Ollama LLMs, GTK/WebKit2 native shell, and top-bar tray daemon).

Core Built-In Features:
1. Smart Task & Exam Manager: Add tasks with future dates via calendar picker or natural Banglish/English chat ("kal exam", "24 tarikh assignment"), automatically sorted chronologically with 24-hour daily rollover.
2. Visual Interactive Workflow Board (What to Do vs What I Did): Animated node-and-arrow graph tracking planned tasks against actual daily activities (study, projects, gaming, breaks) with date-wise history navigation and AI comparison analysis.
3. Persistent Local Memory: Remembers user name, exams, facts, and daily logs locally (tasks.json, profile.json, daily_logs.json) with instant recall.
4. Proactive Check-In & Deadline Motivation Coach: Background daemon with floating bottom-right corner mini-popups, distraction awareness, 25-minute focus study timer, and personalized motivation before deadlines.
5. 3-Tier Ultra-Fast Hybrid Engine: Instant <5ms zero-LLM responses for daily queries, fast micro-prompts for casual chat, and full tool-calling for task/memory actions — understands English, Banglish, and Bengali input, always replying in crisp English.

Core USPs (Unique Selling Points):
- 100% offline privacy: zero cloud data leaks, all data stays on your machine.
- Zero subscription fees: completely free, runs locally forever.
- Sub-second hybrid speed on laptops: Tier 1 instant <5ms, Tier 2 <0.6s, Tier 3 full tools.
- Proactive accountability instead of passive waiting: deadline-aware nudges, distraction-aware coaching, 25-min focus timer.

Future Roadmap (Upcoming Upgrades):
- Voice wake-word & offline speech-to-text.
- Smart Pomodoro analytics & weekly productivity reports.
- Cross-device/calendar sync (CalDAV, Google Calendar, iCal).
- One-click compiled native binary distribution for Ubuntu.
"""

# ---------------------------------------------------------------------------
# Aether Self-Knowledge (Identity Card) — for instant self/feature queries
# ---------------------------------------------------------------------------
AETHER_IDENTITY_CARD = """
=== AETHER IDENTITY CARD ===
Identity: Aether — a native, 100% offline-first local AI companion and daily productivity system built for Ubuntu Linux (powered by local Ollama LLMs, GTK/WebKit2 native shell, and top-bar tray daemon).

Core Built-In Features:
1. Smart Task & Exam Manager: Add tasks with future dates via calendar picker or natural Banglish/English chat ("kal exam", "24 tarikh assignment"), automatically sorted chronologically with 24-hour daily rollover.
2. Visual Interactive Workflow Board (What to Do vs What I Did): Animated node-and-arrow graph tracking planned tasks against actual daily activities (study, projects, gaming, breaks) with date-wise history navigation and AI comparison analysis.
3. Persistent Local Memory: Remembers user name, exams, facts, and daily logs locally (tasks.json, profile.json, daily_logs.json) with instant recall.
4. Proactive Check-In & Deadline Motivation Coach: Background daemon with floating bottom-right corner mini-popups, distraction awareness, 25-minute focus study timer, and personalized motivation before deadlines.
5. 3-Tier Ultra-Fast Hybrid Engine: Instant <5ms zero-LLM responses for daily queries, fast micro-prompts for casual chat, and full tool-calling for task/memory actions — understands English, Banglish, and Bengali input, always replying in crisp English.

Core USPs (Unique Selling Points):
- 100% offline privacy: zero cloud data leaks, all data stays on your machine.
- Zero subscription fees: completely free, runs locally forever.
- Sub-second hybrid speed on laptops: Tier 1 instant <5ms, Tier 2 <0.6s, Tier 3 full tools.
- Proactive accountability instead of passive waiting: deadline-aware nudges, distraction-aware coaching, 25-min focus timer.

Future Roadmap (Upcoming Upgrades):
- Voice wake-word & offline speech-to-text.
- Smart Pomodoro analytics & weekly productivity reports.
- Cross-device/calendar sync (CalDAV, Google Calendar, iCal).
- One-click compiled native binary distribution for Ubuntu.
"""

# ---------------------------------------------------------------------------
# Tier 1: Zero-LLM Instant Conversational Engine (<5ms)
# ---------------------------------------------------------------------------
_TOKEN_SYNONYMS = {
    "hellow": "hello", "helo": "hello", "helow": "hello", "hlo": "hello",
    "hii": "hi", "hy": "hi", "heyy": "hey",
    "kmn": "kemon", "kamon": "kemon", "obosta": "obostha", "abostha": "obostha",
    "khbr": "khobor", "khobor": "khobor", "achis": "acho", "aso": "acho",
    "asen": "achen", "tnx": "thanks", "thnx": "thanks", "thx": "thanks",
    "dhonyobad": "dhonnobad", "donnobad": "dhonnobad", "achha": "accha",
    "acha": "accha", "bujlam": "bujhlam", "bujhsi": "bujhlam",
    "salam": "assalamu alaikum", "assalamualaikum": "assalamu alaikum",
    "shuvo": "subho", "shokal": "sokal", "gn": "good night", "gm": "good morning",
    "whats": "what's", "wht": "what", "u": "you", "r": "are",
}

_TIER1_GREETINGS = {
    "hi", "hello", "hey", "yo", "sup", "what's up", "whats up", "how are you",
    "hi how are you", "hello how are you", "hey how are you",
    "good morning", "good afternoon", "good evening", "good night",
    "ki obostha", "ki koro", "kemon acho", "kemon achen", "ki khobor",
    "bhalo acho", "valo acho", "assalamu alaikum", "subho sokal",
    "হ্যালো", "হাই", "কেমন আছো", "কেমন আছেন", "কি খবর", "কি করো", "কি অবস্থা",
    "শুভ সকাল", "শুভ রাত্রি", "আসসালামু আলাইকুম",
}
_TIER1_IDENTITY = {
    "tomar kaj ki", "tumi ke", "apni ke", "tumi ki koro", "tomar nam ki",
    "what can you do", "who are you", "what do you do", "help",
    "তোমার কাজ কি", "তুমি কে", "তুমি কি করো", "সাহায্য",
}
_TIER1_SCHEDULE = {
    "amar ki kaj ache", "amar ki kaaj ache", "ki kaj ache", "ajker plan ki",
    "ajke ki kaj", "next ki", "porer kaj ki", "exam kobe", "porikkha kobe",
    "amar exam kobe", "amar schedule ki", "what are my tasks", "my tasks",
    "what is my plan", "what's next", "whats next", "when is my exam",
    "next task", "upcoming events", "আমার কি কাজ আছে", "আজকের প্ল্যান কি", "পরীক্ষা কবে",
    "next task", "upcoming events",
}
_TIER1_REACTIONS = {
    "thanks", "thank you", "dhonnobad", "ok", "okay", "thik ache",
    "ধন্যবাদ", "ঠিক আছে", "আccc  ", "বুঝলাম", "ওকে",
}

# Explicit action/command triggers that actually require Tier 3 tools.
# Normal conversation (including casual remarks & activity chat) skips tools completely.
_TIER3_FORCE_KEYWORDS = (
    "add", "task", "tasks", "todo", "done", "complete", "delete", "remove",
    "event", "events", "remind", "reminder", "remember", "open", "launch",
    "file", "folder", "app", "notify", "notification", "exam", "exams",
    "schedule", "create",
)
_TIER3_PHRASES = (
    "add task", "new task", "mark done", "list tasks", "show tasks",
    "find file", "open app", "remind me", "schedule event",
)

# Natural-language "add task" trigger phrases (matched against normalized text).
_TASK_ADD_TRIGGERS = (
    "new task add koro", "task add koro", "add task", "add a task",
    "notun task", "amar task add koro", "add new task",
)
# Date tokens that turn a bare study/planning noun into a task-add phrase
# ("kal exam", "tomorrow dm exam", "aj assignment", "porshu lab").
_TASK_ADD_DATE_TOKENS = ("kal", "tomorrow", "aj", "today", "ajke", "porshu", "kalker", "ajker", "tarikh")
# Bare study/planning nouns: with a date token, "kal exam", "aj assignment" etc.
# are treated as task-add even without an explicit "add task" verb.
_TASK_ADD_BARE = frozenset(("exam", "exams", "assignment", "quiz", "lab", "class"))
# Trigger/filler words stripped from a task title (word-boundary, case-insensitive).
_TASK_FILLER_RE = re.compile(
    r"\b(?:new|notun|task|add|koro|kore|dao|deu|amar|kal|tomorrow|aj|today|porshu|poroshu|kalker|ajke|agomokal|e|te|please|pls|a|an)\b"
)
_TASK_DATE_EXPR_RE = re.compile(r"\b(?:\d{1,2}\s+tarikh|\d{4}-\d{2}-\d{2})\b")

# Casual/leisure domains: NEVER receive motivational encouragement.
# Study/exam/productive work is everything else — motivate those only.
_LEISURE_KWS = frozenset((
    "khela", "game", "bahire", "jabo", "ghurte", "movie", "chill", "relax",
    "sleeping", "adda", "fb", "youtube", "social", "leisure",
))

_STUDY_KWS = frozenset((
    "study", "studying", "studied", "study kortesi", "porsi", "porchi", "porlam",
    "porashona", "padhchi", "padha", "reading", "assignment", "assignment",
    "exam", "exams", "quiz", "lab", "class", "coding", "code",
    "project", "task", "homework",
))


def _is_leisure_task(title: str) -> bool:
    """True when a task title points at a casual/leisure activity (never motivate)."""
    low = re.sub(r"[^a-z0-9ঀ-৿]+", " ", (title or "").lower())
    toks = set(low.split())
    return bool(toks & _LEISURE_KWS) or any(k in low for k in ("khela", "bahire", "ghurte", "adda"))


def _is_study_task(title: str) -> bool:
    """True when a task title points at study/exam/productive work."""
    low = re.sub(r"[^a-z0-9ঀ-৹]+", " ", (title or "").lower())
    return bool(toks & _STUDY_KWS) if (toks := set(low.split())) else False


# Activity label normalization for "What are you doing right now?" replies.
# Banglish/English input -> clean English label -> category for daily_logs.
_ACTIVITY_LABEL_MAP = (
    # Study / exam / productive work - SPECIFIC FIRST
    (("coding", "code", "code kortesi", "project", "coding project", "project x"), "Coding / Project", "study"),
    (("study", "studying", "studied", "porsi", "porchi", "porlam", "pora", "padhchi", "padha",
      "porashona", "reading", "assignment", "exam", "exams", "quiz", "lab", "class",
      "task", "homework", "porchi kortesi"), "Studying", "study"),
    # Leisure / casual — never motivate
    (("game", "khelchi", "khelam", "khelsi", "khela", "playing", "game kheli", "gaming"), "Playing game", "leisure"),
    (("fb", "facebook", "fb dekhi", "facebook dekhi", "social"), "Watching Facebook", "leisure"),
    (("youtube", "yt"), "Watching Video", "leisure"),
    (("movie", "film", "cinema"), "Watching Video", "leisure"),
    (("sleeping", "ghumai", "ghum", "sleep", "nap"), "Sleeping", "leisure"),
    (("relax", "chill", "chilling"), "Relaxing", "leisure"),
)


def _normalize_activity_label(text: str) -> tuple[str, str]:
    """Normalize a 'what are you doing' reply into a clean label + category.

    Returns (label, category). Falls back to a title-cased raw text with
    category 'general' when nothing matches.
    """
    low = re.sub(r"[?!.,。~]+", " ", (text or "").lower())
    low = re.sub(r"\s+", " ", low).strip()
    if not low:
        return "Activity", "general"
    for kws, label, cat in _ACTIVITY_LABEL_MAP:
        if low in kws or any(k in low for k in kws):
            return label, cat
    # Fallback: title-case the raw input, trimmed of action words.
    cleaned = re.sub(r"\b(i am|i'm|i am|i|am|doing|do)\b", " ", low)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        cleaned = low
    return " ".join(w.capitalize() for w in cleaned.split()), "general"


def _is_task_add_message(text: str) -> bool:
    """True when the message is a natural-language 'add task' phrase.

    Used to skip the pre-extractor in stream_chat so such a message is created
    exactly once (by the Tier 1 block) and never duplicated by _auto_extract_chat_dates.
    """
    s = re.sub(r"[?!.,।~'\"`]+", " ", (text or "").lower())
    s = re.sub(r"\s+", " ", s).strip()
    if any(t in s for t in _TASK_ADD_TRIGGERS):
        return True
    words = set(s.split())
    # Same heuristic: date token + bare study noun.
    if any(t in words for t in ("kal", "tomorrow", "aj", "today", "ajke", "porshu", "kalker", "ajke", "tarikh")) or "24 tarikh" in s:
        return any(t in words for t in _TASK_ADD_BARE)
    return False


def _normalize_tier1(text: str) -> str:
    s = re.sub(r"[?!.,。~'\"`]+", " ", (text or "").lower())
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return ""
    tokens = []
    for w in s.split():
        c_end = re.sub(r"(.)\1+$", r"\1", w)
        c2 = re.sub(r"(.)\1{2,}", r"\1\1", w)
        c1 = re.sub(r"(.)\1+", r"\1", w)
        mapped = (
            _TOKEN_SYNONYMS.get(w)
            or _TOKEN_SYNONYMS.get(c_end)
            or _TOKEN_SYNONYMS.get(c2)
            or _TOKEN_SYNONYMS.get(c1)
            or c2
        )
        tokens.append(mapped)
    joined = " ".join(tokens)
    joined = re.sub(r"\b(aether|bondhu|bro|dude|friend)\b", "", joined).strip()
    return re.sub(r"\s+", " ", joined)


def _fuzzy_match_group(norm: str, phrases: set[str], threshold: float = 0.84) -> bool:
    if not norm:
        return False
    if norm in phrases:
        return True
    if len(norm) < 3:
        return False
    for p in phrases:
        if abs(len(norm) - len(p)) <= 4 and SequenceMatcher(None, norm, p).ratio() >= threshold:
            return True
    return False


def _pick_variant(variants: list[str]) -> str:
    global _TIER1_TURN_COUNTER
    idx = _TIER1_TURN_COUNTER % len(variants)
    _TIER1_TURN_COUNTER += 1
    return variants[idx]


_NAME_CAPTURE_RE = re.compile(
    r"^\s*(?:amar\s+nam|amar\s+name|my\s+name\s+is|i\s+am|i'm|im|call\s+me|আমার\s+নাম)\s+([A-Za-zঀ-৿][A-Za-zঀ-৿ .'-]{0,38}?)\s*[.!?।]*\s*$",
    re.IGNORECASE,
)


def _try_set_user_name_from_chat(user_text: str, cfg: dict | None = None) -> str | None:
    """Detect 'amar nam X' / 'my name is X', persist it, and return instant confirmation."""
    raw = (user_text or "").strip()
    if not raw or raw.startswith(("/", "+")):
        return None
    m = _NAME_CAPTURE_RE.match(raw)
    if not m:
        return None
    candidate = m.group(1).strip(" .,'\"-!?:")
    if not candidate or candidate.lower() in ("friend", "aether", "doing", "good", "fine", "here", "ready", "tired", "busy"):
        return None
    # Title-case Latin names if all-lowercase
    if candidate.isascii() and candidate.islower():
        candidate = " ".join(w.capitalize() for w in candidate.split())
    saved = memory.set_user_name(candidate)
    if not saved:
        return None
    return f"Nice to meet you, {saved}! I've saved your name. How can I help today?"


def try_tier1_instant_reply(user_text: str, cfg: dict | None = None) -> str | None:
    """Return an instant (<5ms) reply for name capture, greetings, identity, schedule, or reactions."""
    raw = (user_text or "").strip()
    if not raw or raw.startswith(("/", "+")):
        return None

    cfg = cfg or config.get_agent_config()
    name_ack = _try_set_user_name_from_chat(raw, cfg)
    if name_ack is not None:
        return name_ack

    # 2-step Planning -> Actual Activity Log FSM.
    # If we're awaiting the user's current activity after they added a task,
    # handle that reply before anything else.
    if _SESSION_STATE.get("pending_state") == "awaiting_current_activity":
        _SESSION_STATE["pending_state"] = None
        label, cat = _normalize_activity_label(raw)
        memory.record_actual_activity(label, category=cat)
        if cat == "study":
            return f"Logged '{label}' under What I Did. Keep up the focus!"
        return f"Logged '{label}' under What I Did."

    norm = _normalize_tier1(raw)
    words = norm.split()
    if not norm:
        return None

    # Never intercept pure-mutation/action commands that require Tier 3 tools.
    # ("add" was removed here so the task-creation block below can intercept it.)
    if any(w in ("done", "complete", "finish", "finished", "delete", "remove",
                 "remember", "open", "movie", "game", "khelsi", "deksi", "porsi", "studied")
               for w in words):
        return None

    # 0. Natural-language task creation (zero-LLM, persists to tasks.json)
    _has_task_trig = any(t in norm for t in _TASK_ADD_TRIGGERS)
    _has_date_tok = any(t in words for t in ("kal", "tomorrow", "aj", "today", "ajke", "porshu", "kalker", "ajke", "tarikh")) or "24 tarikh" in norm
    _has_bare_trig = any(t in words for t in _TASK_ADD_BARE)

    # For natural-language task phrases, allow >7 words (e.g. "amar exam 21 tarikh task e add koro").
    if not (_has_task_trig or (_has_date_tok and _has_bare_trig)) and len(words) > 7:
        return None

    if _has_task_trig or (_has_date_tok and _has_bare_trig):
        try:
            # Strip all trigger/filler words (word-boundary, case-insensitive).
            title_src = _TASK_FILLER_RE.sub(" ", norm)
            # Strip date expressions like "21 tarikh" and "2026-12-21".
            title_src = _TASK_DATE_EXPR_RE.sub(" ", title_src)
            title_src = re.sub(r"\s+", " ", title_src).strip()
            # Capitalize neatly so "exam" -> "Exam", "khela football" -> "Khela Football".
            title_src = " ".join(w.capitalize() for w in title_src.split())
            if not title_src:
                return "Please name the task. Example: 'add task kal exam'."
            due_date = memory.resolve_relative_date(raw)
            if not due_date:
                return "Could not tell which day. Example: 'add task kal exam'."
            # Deduplicate: same normalized title + same due date -> no second copy.
            norm_title = title_src.strip().lower()
            existing = [
                t for t in memory.load_tasks()
                if t.get("title", "").strip().lower() == norm_title and t.get("due_date") == due_date
            ]
            if existing:
                return f"Task '{title_src}' for {due_date} already exists."
            task = memory.add_task(title_src, due_date=due_date)
            # Arm the follow-up: ask what the user is doing right now.
            _SESSION_STATE["pending_state"] = "awaiting_current_activity"
            _SESSION_STATE["last_task"] = task
            # Motivation is reserved for study/exam/productive work only.
            if _is_leisure_task(title_src):
                return f"Added '{task['title']}' for {task['due_date']}. What are you doing right now?"
            if _is_study_task(title_src):
                return (
                    f"Added '{task['title']}' for {task['due_date']}. "
                    "What's your plan for it, and what are you doing right now?"
                )
            return (
                f"Added '{task['title']}' for {task['due_date']}. What are you doing right now?"
            )
        except Exception as exc:  # noqa: BLE001
            return f"Task saved (due {memory.resolve_relative_date(raw) or 'today'}). What are you doing right now?"

    name = _resolve_user_name(cfg) or "Friend"

    # 1. Live schedule / status check (reads cached memory in <1ms)
    if _fuzzy_match_group(norm, _TIER1_SCHEDULE, threshold=0.82):
        snap = memory.get_context_snapshot()
        pending = snap.get("pending_tasks", [])
        events = snap.get("upcoming_events", [])
        parts = []
        if pending:
            top_tasks = ", ".join(t.get("title", "?") for t in pending[:3])
            parts.append(f"{name}, you have {len(pending)} pending task(s): {top_tasks}.")
        else:
            parts.append(f"All caught up, {name}! No pending tasks right now.")
        if events:
            ev_str = ", ".join(f"{e.get('title')} ({e.get('when', 'upcoming')})" for e in events[:2])
            parts.append(f"Upcoming: {ev_str}.")
        return " ".join(parts)

    # 2. Self-Identity Intent (HIGHEST PRIORITY — BEFORE Memory Intent)
    # Explicit AI-referring phrases ONLY; bare "somporke" or "about" must NEVER match memory.
    _SELF_IDENTITY_KWS = (
        "tomar somporke", "nijer somporke", "tumi ke", "about you", "yourself",
        "who are you", "tell me about you", "teel me about you",
        "what can you do", "what can you do for me",
        "tomar kaj ki", "tomar kichu kaj", "kaj korte hobe", "kaj korte pari",
        "ababe koro", "abo koro", "abo koro na", "abo koro",
        "tell me about yourself", "teel me about you",
    )
    norm_lower = norm.lower()
    for phrase in _SELF_IDENTITY_KWS:
        if phrase in norm_lower:
            # Exact match for self-identity — return identity card immediately
            return AETHER_IDENTITY_CARD

    # UNIVERSAL WORK & MEMORY ROUTER (4 intents, instant <5ms)
    # A. Pending / Future Tasks & Exams
    _PENDING_KWS = (
        "task", "tasks", "taskes", "upcoming", "next", "future", "pending",
        "baki", "korte hobe", "korte hobe", "amar ki kaj", "amar ki kaaj",
        "ki kaj", "ki kaj ase", "kaj ase", "exam", "exams", "schedule",
        "plan", "plans", "what should i do", "what should i do", "next task",
        "আমার কাজ", "আমার কাজ কি", "আমার কাজ কি আছে", "কি কাজ", "কাজ আছে",
        "পরীক্ষা", "শেডিউল", "প্ল্যান", "বাকি", "করতে হবে"
    )
    # B. Completed Tasks & Today's Activity Log
    _DONE_KWS = (
        "sesh korsi", "ses korsi", "sesh korlam", "done", "completed", "finished",
        "ki korlam", "ki korlam", "sara din ki", "ajke ki korsi", "ajke ki korlam",
        "what did i do", "today log", "activity", "track record", "log", "logs",
        "ajke ki", "sara din", "korte pari",
        "শেষ করলাম", "শেষ করলাম", "কি করলাম", "সারা দিন কি", "আজকে কি করলাম",
        "আজকে কি করলাম", "আজকের লগ", "গতিবিধি", "ট্র্যাক রেকর্ড", "লগ", "লগস",
        "আজকে কি", "সারা দিন", "করতে পারি"
    )
    # C. Saved Memory & Past Records
    _MEMORY_KWS = (
        "amar somporke", "about me", "my memory", "amar memory",
        "what do you know about me", "recall memory", "purber kaj",
        "আমার সম্পর্কে", "আমার মেমরি", "আমার পূর্বের কাজ",
    )
    # D. Complete Overview
    _OVERVIEW_KWS = (
        "sob kaj", "sob kisu", "full status", "overview",
        "total", "total status", "sobar",
        "সব কাজ", "সব কিছু", "পূর্ণ স্ট্যাটাস", "সবকিছু", "ওভারভিউ",
        "টোটাল", "টোটাল স্ট্যাটাস", "সবার"
    )

    # Check for intent matches (Banglish/English/Bengali supported via normalization)
    words_set = set(words)
    matched_intent = None

    # Check multi-word phrases first (higher priority)
    if any(phrase in norm for phrase in (
        "amar ki kaj", "amar ki kaaj", "ki kaj ase", "ki kaj ase",
        "sesh korsi", "ses korsi", "sesh korlam", "ki korlam", "ki korlam",
        "sara din ki", "ajke ki korsi", "what did i do", "today log",
        "amar somporke", "about me", "my memory", "amar memory",
        "what do you know about me", "recall memory", "purber kaj",
        "sob kaj", "sob kisu", "full status", "total status",
        " সব কাজ", " সব কিছু", " পূর্ণ স্ট্যাটাস", " সবকিছু", " ওভারভিউ",
        " টোটাল", " টোটাল স্ট্যাটাস", " সবার"
    )):
        # Check each category
        for phrase in ("amar ki kaj", "amar ki kaaj", "ki kaj ase", "ki kaj ase",
                       "আমার কাজ", "আমার কাজ কি", "আমার কাজ কি আছে", "কি কাজ", "কাজ আছে",
                       "পরীক্ষা", "শেডিউল", "প্ল্যান", "বাকি", "করতে হবে"):
            if phrase in norm:
                matched_intent = "pending"
                break
        if not matched_intent:
            for phrase in ("sesh korsi", "ses korsi", "sesh korlam", "ki korlam", "ki korlam",
                          "sara din ki", "ajke ki korsi", "what did i do", "today log",
                          "ajke ki", "sara din", "korte pari",
                          "শেষ করলাম", "শেষ করলাম", "কি করলাম", "সারা দিন কি", "আজকে কি করলাম",
                          "আজকে কি করলাম", "আজকের লগ", "গতিবিধি", "ট্র্যাক রেকর্ড", "লগ", "লগস",
                          "আজকে কি", "সারা দিন", "করতে পারি"):
                if phrase in norm:
                    matched_intent = "done"
                    break
        if not matched_intent:
            for phrase in ("amar somporke", "about me", "my memory", "amar memory",
                          "what do you know about me", "recall memory", "purber kaj",
                          "আমার সম্পর্কে", "আমার মেমরি", "আমার পূর্বের কাজ"):
                if phrase in norm:
                    matched_intent = "memory"
                    break
        if not matched_intent:
            for phrase in ("sob kaj", "sob kisu", "full status", "total status", "everything",
                          "overview", "total", "sobar",
                          "সব কাজ", "সবকিছু", "পূর্ণ স্ট্যাটাস", "সবকিছু", "ওভারভিউ",
                          "টোটাল", "টোটাল স্ট্যাটাস", "সবার"):
                if phrase in norm:
                    matched_intent = "overview"
                    break

    # Fallback: keyword-based matching if no phrase matched
    if not matched_intent:
        if any(kw in words_set or kw in norm for kw in _PENDING_KWS):
            matched_intent = "pending"
        elif any(kw in words_set or kw in norm for kw in _DONE_KWS):
            matched_intent = "done"
        elif any(kw in words_set or kw in norm for kw in _MEMORY_KWS):
            matched_intent = "memory"
        elif any(kw in words_set or kw in norm for kw in _OVERVIEW_KWS):
            matched_intent = "overview"

    if matched_intent:
        snap = memory.get_context_snapshot()
        today = datetime.now().strftime("%Y-%m-%d")
        pending = snap.get("pending_tasks", [])
        events = snap.get("upcoming_events", [])
        completed_today = [
            t for t in memory.load_tasks()
            if t.get("status") == "completed" and t.get("due_date") == today
        ]
        actual_today = memory.get_actual_activities(today)
        profile = memory.load_profile()
        facts = profile.get("facts", [])
        name_val = profile.get("name", "").strip() or ""
        name_display = f" ({name_val})" if name_val else ""

        if matched_intent == "pending":
            # A. Pending / Future Tasks & Exams
            parts = []
            if pending:
                lines = [f"  • {t['title']} (due {t.get('due_date', 'no date')})" for t in pending]
                parts.append(f"Pending tasks & exams{name_display} ({len(pending)}):")
                parts.extend(lines)
            else:
                parts.append(f"No pending tasks{name_display}. All caught up!")
            if events:
                ev_lines = [f"  • {e['title']} ({e.get('when', 'upcoming')})" for e in events[:5]]
                parts.append("Upcoming exams & events:")
                parts.extend(ev_lines)
            return "\n".join(parts)

        elif matched_intent == "done":
            # B. Completed Tasks & Today's Activity Log
            parts = [f"Today's completed work & activity log:"]
            if completed_today:
                comp_lines = [f"  ✓ {t['title']}" for t in completed_today]
                parts.append(f"Completed tasks ({len(completed_today)}):")
                parts.extend(comp_lines)
            else:
                parts.append("  No completed tasks today.")
            if actual_today:
                act_lines = [f"  • {a['time']} — {a['label']} ({a.get('category', 'general')})"
                            for a in actual_today]
                parts.append(f"Activity log ({len(actual_today)}):")
                parts.extend(act_lines)
            else:
                parts.append("  No activities logged today.")
            return "\n".join(parts)

        elif matched_intent == "memory":
            # C. Saved Memory & Past Records
            parts = [f"Your memory{name_display}:"]
            if facts:
                fact_lines = [f"  • {f}" for f in facts[-10:]]
                parts.append(f"Facts & notes ({len(facts)}):")
                parts.extend(fact_lines)
            else:
                parts.append("  No facts stored yet.")
            # Recent task history
            all_tasks = memory.load_tasks()
            recent_tasks = [t for t in all_tasks if t.get("status") == "completed"][-5:]
            if recent_tasks:
                parts.append("Recent completed tasks:")
                for t in reversed(recent_tasks):
                    parts.append(f"  ✓ {t['title']} (was due {t.get('due_date', '?')})")
            # Past activity summary
            recent_act = memory.load_activity_log()[-5:]
            if recent_act:
                parts.append("Recent activity:")
                for a in reversed(recent_act):
                    parts.append(f"  {a.get('date', '')} {a.get('time', '')} — {a.get('activity', '')}")
            return "\n".join(parts)

        elif matched_intent == "overview":
            # D. Complete Overview
            parts = [f"Full status overview{name_display}:"]
            # Pending
            if pending:
                parts.append(f"\nPending tasks ({len(pending)}):")
                for t in pending:
                    parts.append(f"  • {t['title']} (due {t.get('due_date', 'no date')})")
            else:
                parts.append("\nNo pending tasks!")
            # Events
            if events:
                parts.append(f"\nUpcoming exams/events:")
                for e in events[:5]:
                    parts.append(f"  • {e['title']} ({e.get('when', 'upcoming')})")
            # Completed today
            if completed_today:
                parts.append(f"\nCompleted today ({len(completed_today)}):")
                for t in completed_today:
                    parts.append(f"  ✓ {t['title']}")
            # Activity log
            if actual_today:
                parts.append(f"\nToday's activity log ({len(actual_today)}):")
                for a in actual_today:
                    parts.append(f"  {a['time']} — {a['label']} ({a.get('category', 'general')})")
            # Memory facts
            if facts:
                parts.append(f"\nMemory facts ({len(facts)}):")
                for f in facts[-5:]:
                    parts.append(f"  • {f}")
            return "\n".join(parts)

    # SELF / FEATURE / USP / ROADMAP QUERIES — instant answers from AETHER_IDENTITY_CARD
    # Match questions about identity, features, USPs, roadmap, tracking ability, etc.
    _SELF_FEATURE_KWS = (
        "about you", "about yourself", "who are you", "what are you", "what is aether",
        "tumi ke", "apni ke", "tumi ki", "aether ki", "aether kemon",
        "what can you do", "what do you do", "tomar kaj ki", "tomar kichu kaj",
        "can you track", "track my", "track daily", "daily work", "daily workflow",
        "track my daily work", "can you track my work", "track daily activity",
        "usp", "usps", "special", "unique", "advantage", "benefit", "why aether",
        "features", "feature list", "what features", "capabilities", "ability",
        "future", "roadmap", "upcoming", "updates", "next version", "ki ashbe",
        "what's coming", "whats coming", "voice", "speech", "pomodoro", "analytics",
        "sync", "binary", "native", "binary", "cross device", "calendar sync",
        "teel me", "tell me about", "tell me about you", "teel me about you",
        "about aether", "aether ki", "aether ki shob", "aether kemon"
    )

    # SELF / FEATURE / USP / ROADMAP QUERIES — instant answers from AETHER_IDENTITY_CARD
    if any(phrase in norm for phrase in (
        "about you", "about yourself", "who are you", "what are you", "what is aether",
        "tumi ke", "apni ke", "tumi ki", "aether ki", "aether kemon",
        "what can you do", "what do you do", "tomar kaj ki", "tomar kichu kaj",
        "can you track", "track my", "track daily", "daily work", "daily workflow",
        "track my daily work", "can you track my work", "track daily activity",
        "usp", "usps", "special", "unique", "advantage", "benefit", "why aether",
        "features", "feature list", "what features", "capabilities", "ability",
        "future", "roadmap", "upcoming", "updates", "next version", "ki ashbe",
        "what's coming", "whats coming", "voice", "speech", "pomodoro", "analytics",
        "sync", "binary", "native", "binary", "cross device", "calendar sync",
        "teel me", "tell me about", "tell me about you", "teel me about you",
        "about aether", "aether ki", "aether ki shob", "aether kemon"
    )) or any(kw in words_set or kw in norm for kw in _SELF_FEATURE_KWS):
        # Build a focused answer from AETHER_IDENTITY_CARD
        parts = []
        if any(kw in norm for kw in ("about you", "about yourself", "who are you", "what are you", "what is aether", "tumi ke", "apni ke", "tumi ki", "aether ki", "aether kemon")):
            parts.append("I'm Aether — your 100% offline local AI companion built into your Ubuntu desktop. I run on local Ollama LLMs with a native GTK/WebKit2 shell and top-bar tray daemon. No cloud, zero data leaks.")
        if any(kw in norm for kw in ("what can you do", "what do you do", "tomar kaj ki", "tomar kichu kaj", "what can you do", "what do you do")):
            parts.append("I manage your tasks & exams with future dates, auto-sort them, roll over daily. I run a visual Workflow board (What to Do vs What I Did) that animates your planned vs actual activities. I remember your name, facts, exams, and daily logs locally. I run proactive check-ins with mini-popups, deadline nudges, and a 25-min focus timer. I understand English, Banglish, and Bengali — always reply in crisp English.")
        if any(kw in norm for kw in ("track my daily work", "track daily work", "track daily", "daily work", "daily workflow", "can you track", "track my", "track daily activity")):
            parts.append("YES — I track your daily work, tasks, exams, and workflow automatically. My Workflow board shows What to Do (planned tasks + exams) vs What I Did (completed tasks + logged activities like study, coding, gaming, breaks). It rolls over daily, keeps history, and the AI compares planned vs actual for insights.")
        if any(kw in norm for kw in ("usp", "usps", "special", "unique", "advantage", "benefit", "why aether", "features", "feature list", "what features", "capabilities", "ability", "what can you do", "what do you do", "tomar kaj ki")):
            parts.append("My USPs: 100% offline privacy (zero cloud, all data on your machine), zero subscription fees (free forever), sub-second hybrid speed (Tier 1 <5ms, Tier 2 <0.6s, Tier 3 full tools), proactive accountability (deadline nudges, distraction-aware coaching, 25-min focus timer) instead of passive waiting.")
        if any(kw in norm for kw in ("future", "roadmap", "upcoming", "updates", "next version", "ki ashbe", "what's coming", "whats coming", "voice", "speech", "pomodoro", "analytics", "sync", "binary", "native", "cross device", "calendar sync")):
            parts.append("Roadmap: Voice wake-word & offline speech-to-text, smart Pomodoro analytics & weekly productivity reports, cross-device/calendar sync (CalDAV, Google Calendar, iCal), one-click compiled native binary distribution for Ubuntu.")
        if not parts:
            # General identity/feature question
            parts.append("I'm Aether — your 100% offline local AI companion on Ubuntu. I track tasks/exams, run a Workflow board (What to Do vs What I Did), remember facts, run proactive check-ins with a focus timer, and never send your data to the cloud. Ask me about my features, USPs, or roadmap!")
        return " ".join(parts)

    # 2. Identity & capability questions

    # 3. Greetings & well-being
    if _fuzzy_match_group(norm, _TIER1_GREETINGS):
        snap = memory.get_context_snapshot()
        pending_count = len(snap.get("pending_tasks", []))
        if "good night" in norm or "শুভ রাত্রি" in norm:
            return f"Good night, {name}! Rest well and recharge for tomorrow."
        if "assalamu alaikum" in norm or "আসসালামু আলাইকুম" in norm:
            return f"Wa alaikum assalam, {name}! How are you doing today?"
        if "subho sokal" in norm or "শুভ সকাল" in norm or "good morning" in norm:
            hint_en = f" You have {pending_count} pending task(s) today." if pending_count else ""
            return f"Good morning, {name}!{hint_en} Ready to make today a great one?"

        hint_en = f" ({pending_count} task(s) on your list)" if pending_count else ""
        return _pick_variant([
            f"Hey {name}! Doing great — how's your day going?{hint_en}",
            f"Hi {name}! I'm right here and ready to help. What are you up to?",
            f"Doing awesome, {name}! How are things on your end?{hint_en}",
        ])

    # 4. Casual reactions
    if _fuzzy_match_group(norm, _TIER1_REACTIONS):
        return _pick_variant([
            f"Anytime, {name}! Let me know whenever you need anything.",
            "Got it! I'm right here whenever you want to jump back in.",
            f"Sounds good, {name}! Keep up the momentum.",
        ])

    return None


def classify_chat_tier(user_text: str, cfg: dict | None = None) -> int:
    """Classify a message into Tier 1 (instant), Tier 2 (fast LLM, tools=None), or Tier 3 (tools)."""
    raw = (user_text or "").strip()
    if not raw:
        return 1
    if try_tier1_instant_reply(raw, cfg) is not None:
        return 1
    if raw.startswith(("/", "+")):
        return 3
    norm = re.sub(r"[?!.,。~]+", " ", raw.lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    words = norm.split()
    if any(p in norm for p in _TIER3_PHRASES):
        return 3
    if any(kw in words for kw in _TIER3_FORCE_KEYWORDS):
        return 3
    return 2


def build_tier2_prompt(cfg: dict, user_text: str = "") -> str:
    """Ultra-compact 2-short-line prompt for normal chat (no JSON dump, zero tools)."""
    lang_rule = _language_directive(cfg.get("language", config.DEFAULT_LANGUAGE), user_text)
    name = _resolve_user_name(cfg) or "the user"
    # Inject compact live memory snapshot from memory.py
    snap = memory.get_context_snapshot()
    pending = snap.get("pending_tasks", [])
    events = snap.get("upcoming_events", [])
    today = datetime.now().strftime("%Y-%m-%d")
    completed_today = [t for t in memory.load_tasks() if t.get("status") == "completed" and t.get("due_date") == today]
    actual_today = memory.get_actual_activities(today)
    profile = memory.load_profile()
    facts = profile.get("facts", [])
    context_lines = []
    if pending:
        context_lines.append(f"Pending: {len(pending)} task(s) — " + "; ".join(f"{t['title']} (due {t.get('due_date','')})" for t in pending[:3]))
    if events:
        context_lines.append(f"Events: {len(events)} upcoming — " + "; ".join(f"{e['title']} ({e.get('when','')})" for e in events[:3]))
    if completed_today:
        context_lines.append(f"Done today: {len(completed_today)} — " + "; ".join(t['title'] for t in completed_today))
    if memory.get_actual_activities(today):
        context_lines.append(f"Logged today: {len(memory.get_actual_activities(today))} activities")
    if facts:
        context_lines.append(f"Memory facts: {len(facts)} — " + "; ".join(facts[-3:]))
    context_snapshot = " | ".join(context_lines) if context_lines else "(empty)"
    return (
        f"You are Aether, the user's 100% offline local AI companion built into their Ubuntu desktop app with full access to their Tasks, Workflow tracker (What to Do vs What I Did), Local Memory, Focus Timer, and Proactive Check-in daemon. NEVER claim you lack access to their personal tasks or cannot track their daily work. Always reply in clear, natural English.\n"
        f"Live context: {' | '.join(context_lines) if context_lines else '(empty)'}\n"
        "Warm and natural, 1-2 short sentences."
    )


def _supports_thinking(model: str) -> bool:
    m = (model or "").lower()
    return any(m.startswith(f) for f in _THINKING_FAMILIES)


def _chat_kwargs(model: str, tier: int = 3) -> dict:
    """Common client.chat() kwargs tuned for fast, warm responses.

    - Tier 2 uses num_ctx=512, num_predict=140, temperature=0.7 for <0.6s replies.
    - keep_alive='1h' keeps the model hot in RAM between turns.
    - think=False skips slow hidden reasoning on thinking-capable models.
    """
    if tier == 2:
        opts = {"num_ctx": _TIER2_NUM_CTX, "num_predict": _TIER2_NUM_PREDICT, "temperature": 0.7}
    else:
        opts = {"num_ctx": _NUM_CTX}
    kw: dict = {"keep_alive": _KEEP_ALIVE, "options": opts}
    if _supports_thinking(model):
        kw["think"] = False
    return kw


def _strip_think(text: str, strip_edges: bool = True) -> str:
    """Remove qwen3-style [think]...[/think] reasoning from display text."""
    if not text:
        return text
    cleaned = _think_re.sub("", text, count=1)
    return cleaned.strip() if strip_edges else cleaned


def _fn(name: str, desc: str, props: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props,
                       "required": required}}}


# Single source of truth: the 10-tool Guardian schema registry in os_tools.py.
def tool_schemas() -> list[dict]:
    return os_tools.schemas()


def dispatch_tool(name: str, args: dict | str) -> dict[str, Any]:
    return os_tools.execute(name, args or {})


_ACTIVITY_HINTS = (
    ("leisure", ("movie", "film", "series", "anime", "youtube", "netflix", "fb", "facebook", "reels", "tiktok", "মুভি", "নাটক", "সিনেমা")),
    ("gaming", ("game", "gaming", "valorant", "pubg", "fifa", "chess", "khelsi", "khelchi", "khelam", "khela", "practice", "গেম", "খেলা")),
    ("study", ("study", "studied", "studying", "porsi", "porchi", "porashona", "পড়া", "পড়ছি")),
    ("work", ("coding", "coded", "project", "work", "worked", "korsi", "kaaj", "kaj", "কাজ")),
    ("social", ("basai", "bashay", "kotha", "call", "called", "meeting", "talked", "কথা")),
    ("rest", ("chill", "chilling", "relax", "rest", "sleep", "nap", "ghum", "ghumabo", "ghumiye", "ঘুম")),
)

_PLAN_DATE_TRIGGERS = (
    "exam", "porikkha", "porikha", "quiz", "test", "class", "lab", "project",
    "assignment", "homework", "presentation", "meeting", "deadline", "submit",
    "practice", "khela", "trip", "vacation", "interview", "kaj", "kaaj",
    "study", "revise", "task", "event",
)
_DATE_NOISE_WORDS = {
    "amar", "amader", "ami", "i", "have", "got", "a", "an", "the", "my",
    "is", "on", "at", "for", "to", "next", "this", "ache", "ase", "hobe",
    "kal", "kalker", "porshu", "poroshu", "today", "tomorrow", "ajke", "aj",
    "day", "after", "add", "task", "event", "schedule",
}
_ACTIVITY_LABEL_MAP = (
    # Study / exam / productive work - SPECIFIC FIRST
    (("coding", "code", "code kortesi", "project", "coding project", "project x"), "Coding / Project", "study"),
    (("study", "studying", "studied", "porsi", "porchi", "porlam", "pora", "padhchi", "padha",
      "porashona", "reading", "assignment", "exam", "exams", "quiz", "lab", "class",
      "task", "homework", "porchi kortesi"), "Studying", "study"),
    # Leisure / casual — never motivate
    (("game", "khelchi", "khelam", "khelsi", "khela", "playing", "game kheli", "gaming"), "Playing game", "leisure"),
    (("fb", "facebook", "fb dekhi", "facebook dekhi", "social"), "Watching Facebook", "leisure"),
    (("youtube", "yt"), "Watching Video", "leisure"),
    (("movie", "film", "cinema"), "Watching Video", "leisure"),
    (("sleeping", "ghumai", "ghum", "sleep", "nap"), "Sleeping", "leisure"),
    (("relax", "chill", "chilling"), "Relaxing", "leisure"),
)


def _auto_extract_chat_dates(user_text: str) -> dict | None:
    """Detect relative/explicit dates in chat statements and save task + dated_plan."""
    raw = (user_text or "").strip()
    if not raw or raw.startswith(("/", "+")) or "?" in raw:
        return None
    low = re.sub(r"[?!.,。]+", " ", raw.lower())
    words = low.split()
    if any(q in words for q in ("kobe", "when", "what", "which", "ki")):
        return None
    iso_date = memory.resolve_relative_date(raw)
    if not iso_date:
        return None
    if not any(t in words for t in _PLAN_DATE_TRIGGERS):
        return None

    # Build clean concise title from non-noise words
    kept = [w for w in raw.split() if re.sub(r"[^a-zA-Z0-9ঀ-৿]", "", w).lower() not in _DATE_NOISE_WORDS]
    title = " ".join(kept).strip(" ,.-:") or raw[:60]
    title = title[:1].upper() + title[1:] if title else "Planned item"

    existing = [
        t for t in memory.load_tasks()
        if t.get("due_date") == iso_date and t.get("title", "").lower() == title.lower()
    ]
    task = existing[0] if existing else memory.add_task(title, due_date=iso_date)
    memory.add_dated_plan(title, iso_date)
    return {"task": task, "date": iso_date, "title": title}


def _auto_extract_actual_activities(user_text: str) -> list[dict]:
    """Extract chronological actual_activities nodes from casual/chat reports."""
    raw = (user_text or "").strip()
    if not raw or raw.startswith(("/", "+")) or "?" in raw:
        return []
    # Don't treat future dated plans ("kal exam") as already-done activities
    low = raw.lower()
    if any(tok in low.split() for tok in ("kal", "kalker", "porshu", "tomorrow")):
        return []

    clauses = re.split(r"(?:,|\btarpor\b|\bthen\b|\band\b|\bar\b)", raw, flags=re.IGNORECASE)
    recorded: list[dict] = []
    for clause in clauses:
        c_low = clause.strip().lower()
        if not c_low:
            continue
        c_words = set(re.findall(r"[a-zA-Zঀ-৿]+", c_low))
        matched_entry = None
        for keys, nice_label, cat in _ACTIVITY_LABEL_MAP:
            if any(k in c_words or (len(k) >= 4 and k in c_low) for k in keys):
                matched_entry = memory.record_actual_activity(nice_label, category=cat)
                break
        if matched_entry:
            recorded.append(matched_entry)
    return recorded


def compare_workflow_sync(cfg: dict | None = None, date_str: str | None = None) -> str:
    """Compare 'What to Do' vs 'What I Did' using local Ollama (with fast fallback)."""
    cfg = cfg or config.get_agent_config()
    wf = memory.get_workflow_data(date_str)
    planned = wf.get("what_to_do", [])
    actual = wf.get("what_i_did", [])

    plan_str = ", ".join(
        f"{n['label']} ({n['status']})" for n in planned
    ) or "nothing planned yet"
    did_str = ", ".join(
        f"{n['label']} @ {n.get('time', '')}" for n in actual
    ) or "nothing logged yet"

    user_name = _resolve_user_name(cfg) or "Friend"
    prompt = (
        f"Compare {user_name}'s planned workflow vs actual activities today ({wf['date']}).\n"
        f"What to Do (Planned): {plan_str}\n"
        f"What I Did (Actual): {did_str}\n"
        "Reply ONLY in clear, simple, friendly English — NEVER Banglish or Bengali words. "
        "Write ONLY 2-3 complete, non-repetitive sentences and stop. "
        "Praise completed goals and gently highlight any unplanned detours or next priority."
    )
    try:
        model_name = _fast_model()
        kw = _chat_kwargs(model_name, tier=2)
        kw["options"] = {"num_ctx": 1024, "num_predict": 320, "temperature": 0.4, "repeat_penalty": 1.18}
        res = _get_client().chat(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            **kw,
        )
        reply = _strip_think((res.get("message") or {}).get("content", ""))
        if reply:
            sentences = re.split(r"(?<=[.!?])\s+", reply.strip())
            return " ".join(sentences[:3]).strip()
    except Exception:  # noqa: BLE001
        pass

    done_count = sum(1 for n in planned if n.get("status") == "completed")
    detours = [n["label"] for n in actual if not n.get("matched_plan")]
    base = f"You completed {done_count} of {len(planned)} planned item(s) today."
    if detours:
        base += f" Unplanned detours: {', '.join(detours[:3])} — time to focus on the next priority!"
    return base


def _maybe_auto_log_activity(user_text: str, called_tools: list[str]) -> None:
    """Fallback logger so reported activities land in activity_log even without a tool call."""
    if any(t in ("log_user_activity", "complete_task") for t in called_tools):
        return
    low = (user_text or "").lower()
    for category, keywords in _ACTIVITY_HINTS:
        if any(k in low for k in keywords):
            memory.record_user_activity(user_text[:120], category=category)
            return


# ---------------------------------------------------------------------------
# streaming chat (sync generator — run inside a worker thread)
# ---------------------------------------------------------------------------
def is_casual_greeting(user_text: str) -> bool:
    """Backward-compatible helper: True when message routes to Tier 1 or Tier 2."""
    return classify_chat_tier(user_text) in (1, 2)


def stream_chat(user_text: str) -> Generator[str, None, None]:
    """3-Tier hybrid chat stream:
    Tier 1: Zero-LLM instant reply (<5ms) for greetings, identity, schedule checks, reactions.
    Tier 2: Universal fast-chat lane (<0.6s, zero tools, num_ctx=512, num_predict=140).
    Tier 3: Full agentic pipeline with memory snapshot & tool execution.
    """
    user_text = (user_text or "").strip()
    if not user_text:
        return

    cfg = config.get_agent_config()
    _history.append({"role": "user", "content": user_text})
    memory.log_activity("chat", user_text[:120])

    # Task-add phrases are created exactly once (by the Tier 1 block below), so
    # skip the pre-extractor that would otherwise append a duplicate task.
    if _is_task_add_message(user_text):
        pass
    else:
        _auto_extract_chat_dates(user_text)
        _auto_extract_actual_activities(user_text)

    # ---- Tier 1: Zero-LLM instant reply (<5ms) ----
    instant = try_tier1_instant_reply(user_text, cfg)
    if instant is not None:
        _history.append({"role": "assistant", "content": instant})
        yield instant
        return

    client = _get_client()
    tier = classify_chat_tier(user_text, cfg)

    # ---- Tier 2: Fast normal chat (tools=None, 2-line prompt, last 4 messages) ----
    if tier == 2:
        fast_model = _fast_model()
        stream = client.chat(
            model=fast_model,
            messages=[
                {"role": "system", "content": build_tier2_prompt(cfg, user_text=user_text)},
                *_history[-4:],
            ],
            tools=None,
            stream=True,
            **_chat_kwargs(fast_model, tier=2),
        )
        content_parts: list[str] = []
        for chunk in stream:
            text = (chunk.get("message") or {}).get("content") or ""
            if text:
                content_parts.append(text)
                cleaned = _strip_think(text, strip_edges=False)
                if cleaned:
                    yield cleaned
        _history.append({"role": "assistant", "content": "".join(content_parts)})
        _maybe_auto_log_activity(user_text, [])
        return

    # ---- Tier 3: Full agentic pipeline ----
    while True:
        stream = client.chat(
            model=_model(),
            messages=[{"role": "system", "content": build_system_prompt(cfg, user_text=user_text)},
                      *_history[-30:]],
            tools=tool_schemas(),
            stream=True,
            **_chat_kwargs(_model(), tier=3),
        )
        content_parts: list[str] = []
        tool_calls: list[dict] = []
        for chunk in stream:
            message = chunk.get("message") or {}
            text = message.get("content") or ""
            if text:
                content_parts.append(text)
                cleaned = _strip_think(text, strip_edges=False)
                if cleaned:
                    yield cleaned
            tool_calls.extend(message.get("tool_calls") or [])

        if not tool_calls:
            full = "".join(content_parts)
            _history.append({"role": "assistant", "content": full})
            _maybe_auto_log_activity(user_text, [])
            # Run self-learning fact extraction asynchronously so streaming finishes instantly.
            host_copy = _CURRENT["host"]
            model_copy = _model()
            reply_clean = _strip_think(full)

            def _bg_extract() -> None:
                facts = memory.extract_facts(user_text, reply_clean, host_copy, model_copy)
                if facts:
                    memory.log_activity("memory", f"learned {len(facts)} fact(s)")

            threading.Thread(target=_bg_extract, daemon=True).start()
            return

        # ---- execute tools locally, feed results back, get the wrap-up ----
        _history.append({"role": "assistant", "content": "".join(content_parts),
                         "tool_calls": tool_calls})
        called_names: list[str] = []
        for tc in tool_calls:
            fn = tc.get("function", {})
            fn_name = fn.get("name", "")
            called_names.append(fn_name)
            result = dispatch_tool(fn_name, fn.get("arguments"))
            content = json.dumps(result, ensure_ascii=False) if isinstance(result, (dict, list)) else str(result)
            tool_msg: dict = {"role": "tool", "content": content}
            if fn_name:
                tool_msg["tool_name"] = fn_name
            _history.append(tool_msg)

        _maybe_auto_log_activity(user_text, called_names)

        try:
            res = client.chat(
                model=_model(),
                messages=[{"role": "system", "content": build_system_prompt(cfg, user_text=user_text)},
                          *_history[-30:]],
                **_chat_kwargs(_model()),
            )
            reply = _strip_think((res.get("message") or {}).get("content", ""))
            _history.append({"role": "assistant",
                             "content": (res.get("message") or {}).get("content", "")})
            if reply:
                yield "\n" + reply
            memory.log_activity("tool", json.dumps(
                [tc.get("function", {}).get("name") for tc in tool_calls],
                ensure_ascii=False))
        except Exception as exc:  # noqa: BLE001
            yield f"\n(tools executed, but model follow-up failed: {exc})"
        return


def run_chat_sync(user_text: str) -> list[str]:
    """Blocking helper for the --no-tui REPL fallback."""
    return ["".join(stream_chat(user_text))]