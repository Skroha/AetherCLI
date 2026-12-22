#!/usr/bin/env python3
"""The manager brain: persona prompt, Ollama tool-calling loop, streaming.

Built for reasoning models (qwen3): `think` blocks are stripped from display
output so the UI never stalls on chain-of-thought, and the model is asked to
run with thinking disabled for snappy manager-style replies. Tool execution
loops locally — no cloud, ever.
"""
from __future__ import annotations

import inspect
import json
import re
import threading
import time
from collections.abc import Generator
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from typing import Any

from ollama import Client

from . import config, db, memory, os_tools

# Complete think blocks in either angle-tag or [think]...[/think] form.
_THINK_BLOCK_RE = re.compile(
    r"(?is)\x3cthink\b[^>]*\x3e.*?\x3c/think\s*\x3e\s*|\[think\b[^\]]*\].*?\[/think\s*\]\s*"
)
# Truncated/unclosed opening think block -> drop reasoning to end of text.
_THINK_UNCLOSED_RE = re.compile(r"(?is)\x3cthink\b[^>]*\x3e|\[think\b[^\]]*\]")
# Stray unmatched closing tags.
_THINK_STRAY_CLOSE_RE = re.compile(r"(?is)\x3c/think\s*\x3e|\[/think\s*\]")
_THINK_OPEN_TAGS: tuple[str, ...] = ("\x3cthink\x3e", "[think]")
_THINK_CLOSE_TAGS: tuple[str, ...] = ("\x3c/think\x3e", "[/think]")
_bn_script_re = re.compile(r"[ঀ-৿]")
_word_re = re.compile(r"[a-zA-Z]+")

_ACTIVITY_FSM_TTL_SEC = 480.0  # 8 minutes to answer "what are you doing right now?"


class ChatSession:
    """Thread-safe chat state for one conversation.

    Replaces the old module-level ``_history`` / ``_SESSION_STATE`` /
    ``_CURRENT`` / ``_client`` / ``_TIER1_TURN_COUNTER`` globals: every
    mutable piece of conversation state lives on the instance and is guarded
    by a per-session re-entrant lock, so two sessions never share history,
    pending state, or settings.

    ``persist_history=True`` saves/loads the user+assistant history in the
    SQLite ``chat_history`` table (``~/.aether-cli/aether.db``, WAL mode).
    """

    def __init__(
        self,
        session_id: str = "default",
        host: str | None = None,
        language: str | None = None,
        fast_model: str | None = None,
        persist_history: bool = False,
    ) -> None:
        self.session_id = (session_id or "default").strip() or "default"
        self._lock = threading.RLock()
        self.history: list[dict] = []
        # `pending_state_at` is a time.monotonic() timestamp so stale FSM states expire.
        self.state: dict[str, Any] = {
            "pending_state": None,
            "pending_state_at": 0.0,
            "last_task": None,
        }
        self.current: dict[str, str] = {
            "host": host or config.DEFAULT_HOST,
            "language": language or config.DEFAULT_LANGUAGE,
            "fast_model": fast_model or "",
        }
        self._client: Client | None = None
        self._tier1_counter = 0
        self.persist_history = bool(persist_history)
        if self.persist_history:
            self.load_history()

    # -- client & settings -------------------------------------------------
    def client(self) -> Client:
        with self._lock:
            if self._client is None:
                self._client = Client(host=self.current["host"], timeout=_CHAT_TIMEOUT_SEC)
            return self._client

    def host(self) -> str:
        with self._lock:
            return self.current["host"]

    def fast_model(self) -> str:
        with self._lock:
            fm = (self.current.get("fast_model") or "").strip()
        return fm or _model()

    def set_host(self, host: str, language: str | None = None, fast_model: str | None = None) -> None:
        with self._lock:
            self.current["host"] = host
            if language:
                self.current["language"] = language
            if fast_model is not None:
                self.current["fast_model"] = fast_model
            self._client = Client(host=host, timeout=_CHAT_TIMEOUT_SEC)

    def set_fast_model(self, model_name: str) -> None:
        with self._lock:
            self.current["fast_model"] = (model_name or "").strip()

    # -- tier-1 variant rotation ------------------------------------------
    def pick_variant(self, variants: list[str]) -> str:
        with self._lock:
            idx = self._tier1_counter % len(variants)
            self._tier1_counter += 1
        return variants[idx]

    # -- history -----------------------------------------------------------
    def get_history(self) -> list[dict]:
        """Return displayable user/assistant messages from this session."""
        with self._lock:
            return [
                {"role": m["role"], "content": _strip_think(m.get("content", ""))}
                for m in self.history
                if m.get("role") in ("user", "assistant") and (m.get("content") or "").strip()
            ]

    def record_assistant_message(self, text: str) -> None:
        """Append an assistant message (e.g. proactive check-in) to this session."""
        if not text:
            return
        with self._lock:
            self.history.append({"role": "assistant", "content": text})
            self._persist()

    def reset_history(self) -> None:
        with self._lock:
            self.history.clear()
            self.state["pending_state"] = None
            self.state["pending_state_at"] = 0.0
            self.state["last_task"] = None
            self._persist(clear=True)

    def clear_pending_activity(self) -> None:
        with self._lock:
            self.state["pending_state"] = None
            self.state["pending_state_at"] = 0.0

    # -- optional SQLite persistence --------------------------------------
    def load_history(self) -> None:
        """Load this session's persisted user/assistant history from SQLite."""
        with self._lock:
            self.history = [
                {"role": m["role"], "content": m["content"]}
                for m in memory.load_chat_history(self.session_id)
            ]

    def save_history(self) -> int:
        """Persist this session's user/assistant history to SQLite."""
        with self._lock:
            return memory.save_chat_history(self.session_id, self.history)

    def _persist(self, clear: bool = False) -> None:
        if not self.persist_history:
            return
        if clear:
            memory.clear_chat_history(self.session_id)
            return
        memory.save_chat_history(self.session_id, self.history)

    # -- routing -----------------------------------------------------------
    def try_tier1_instant_reply(self, user_text: str, cfg: dict | None = None) -> str | None:
        return try_tier1_instant_reply(user_text, cfg, session=self)

    def route_message(self, user_text: str, cfg: dict | None = None) -> tuple[int, str | None]:
        return route_message(user_text, cfg, session=self)

    def classify_chat_tier(self, user_text: str, cfg: dict | None = None) -> int:
        return classify_chat_tier(user_text, cfg, session=self)

    # -- streaming chat ----------------------------------------------------
    def stream_chat(self, user_text: str) -> Generator[str, None, None]:
        """3-Tier hybrid chat stream for this session (thread-safe)."""
        user_text = (user_text or "").strip()
        if not user_text:
            return

        with self._lock:
            cfg = config.get_agent_config()
            self.history.append({"role": "user", "content": user_text})
            self._persist()
            memory.log_activity("chat", user_text[:120])

            # Task-add phrases are created exactly once (by the Tier 1 block
            # below), so skip the pre-extractor that would duplicate the task.
            if _is_task_add_message(user_text):
                pass
            else:
                _auto_extract_chat_dates(user_text)
                _auto_extract_actual_activities(user_text)

            # ---- Route once: Tier 1 instant OR Tier 2/3 classification ----
            tier, instant = route_message(user_text, cfg, session=self)
            if instant is not None:
                self.history.append({"role": "assistant", "content": instant})
                self._persist()
                yield instant
                return

            client = self.client()

            # ---- Tier 2: fast normal chat (tools=None, last 4 messages) ----
            if tier == 2:
                fast_model = self.fast_model()
                stream = _client_chat(
                    client,
                    model=fast_model,
                    messages=[
                        {"role": "system", "content": build_tier2_prompt(cfg, user_text=user_text)},
                        *self.history[-4:],
                    ],
                    tools=None,
                    stream=True,
                    **_chat_kwargs(fast_model, tier=2),
                )
                visible_parts: list[str] = []
                think_filter = _ThinkStreamFilter()
                for chunk in stream:
                    text = (chunk.get("message") or {}).get("content") or ""
                    if text:
                        cleaned = think_filter.feed(text)
                        if cleaned:
                            visible_parts.append(cleaned)
                            yield cleaned
                tail = think_filter.flush()
                if tail:
                    visible_parts.append(tail)
                    yield tail
                self.history.append({"role": "assistant", "content": "".join(visible_parts)})
                self._persist()
                _maybe_auto_log_activity(user_text, [])
                return

            # ---- Tier 3: Full agentic pipeline ----
            while True:
                stream = _client_chat(
                    client,
                    model=_model(),
                    messages=[{"role": "system", "content": build_system_prompt(cfg, user_text=user_text)},
                              *self.history[-30:]],
                    tools=tool_schemas(),
                    stream=True,
                    **_chat_kwargs(_model(), tier=3),
                )
                content_parts: list[str] = []
                visible_parts: list[str] = []
                tool_calls: list[dict] = []
                think_filter = _ThinkStreamFilter()
                for chunk in stream:
                    message = chunk.get("message") or {}
                    text = message.get("content") or ""
                    if text:
                        content_parts.append(text)
                        cleaned = think_filter.feed(text)
                        if cleaned:
                            visible_parts.append(cleaned)
                            yield cleaned
                    tool_calls.extend(message.get("tool_calls") or [])
                tail = think_filter.flush()
                if tail:
                    visible_parts.append(tail)
                    yield tail

                if not tool_calls:
                    full = "".join(content_parts)
                    reply_clean = _strip_think(full)
                    self.history.append({"role": "assistant", "content": "".join(visible_parts)})
                    self._persist()
                    _maybe_auto_log_activity(user_text, [])
                    # Debounced, rate-limited background fact extraction on the fast model.
                    _schedule_fact_extraction(user_text, reply_clean, session=self)
                    return

                # ---- execute tools locally, feed results back, get the wrap-up ----
                self.history.append({"role": "assistant", "content": "".join(visible_parts),
                                     "tool_calls": tool_calls})
                called_names: list[str] = []
                for tc in tool_calls:
                    fn = tc.get("function", {})
                    fn_name = fn.get("name", "")
                    called_names.append(fn_name)
                    result = dispatch_tool(fn_name, fn.get("arguments"))
                    tool_msg: dict = {"role": "tool", "content": str(result)}
                    if fn_name:
                        tool_msg["tool_name"] = fn_name
                    self.history.append(tool_msg)

                _maybe_auto_log_activity(user_text, called_names)

                try:
                    res = _client_chat(
                        client,
                        model=_model(),
                        messages=[{"role": "system", "content": build_system_prompt(cfg, user_text=user_text)},
                                  *self.history[-30:]],
                        **_chat_kwargs(_model()),
                    )
                    reply = _strip_think((res.get("message") or {}).get("content", ""))
                    self.history.append({"role": "assistant", "content": reply})
                    self._persist()
                    if reply:
                        yield "\n" + reply
                    memory.log_activity("tool", json.dumps(
                        [tc.get("function", {}).get("name") for tc in tool_calls],
                        ensure_ascii=False))
                except Exception as exc:  # noqa: BLE001
                    yield f"\n(tools executed, but model follow-up failed: {exc})"
                return

    def run_chat_sync(self, user_text: str) -> list[str]:
        """Blocking helper for this session's synchronous consumers."""
        return ["".join(self.stream_chat(user_text))]


_default_session = ChatSession()

# Backwards-compatible module aliases used by tests and older callers.
# They point at the default session's live state so the public `agent.*` API
# keeps working without reintroducing private global mutation.
_history = _default_session.history
_SESSION_STATE = _default_session.state
_CURRENT = _default_session.current
_client: Client | None = None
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
        # Snapshot because the loop adds derived candidates to the set.
        for item in list(candidates):  # noqa: PERF101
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
    """Append an assistant message (e.g. proactive check-in) to the default session."""
    _default_session.record_assistant_message(text)


# ---------------------------------------------------------------------------
# Proactive Deadline Accountability & Motivation Coach (72h horizon)
# ---------------------------------------------------------------------------
_ACCOUNTABILITY_COOLDOWN_SEC = 45 * 60
# Neutral/leisure contexts get a longer cooldown so nudges do not spam.
_PASSIVE_ACCOUNTABILITY_COOLDOWN_SEC = 3 * 60 * 60
_PASSIVE_ACTIVITY_CATEGORIES = frozenset(("neutral", "leisure", "general", "casual"))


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
        hrs = max(1, round(hours_left))
        return f"in {hrs}h"
    days = max(1, round(hours_left / 24.0))
    return f"in {days} day" if days == 1 else f"in {days} days"


def _collect_deadline_items(
    hours: int = 72,
    now: datetime | None = None,
) -> tuple[list[dict], list[dict]]:
    """Return (upcoming, overdue) deadline items, keeping the two groups separate."""
    ref = now or datetime.now()
    upcoming: list[dict] = []
    overdue: list[dict] = []

    for ev in memory.upcoming_events(limit=20):
        iso = ev.get("date") or memory.resolve_relative_date(ev.get("when", ""), base_dt=ref)
        due_dt = _parse_deadline_dt(iso)
        if due_dt is None:
            continue
        hours_left = (due_dt - ref).total_seconds() / 3600.0
        item = {
            "kind": "exam/event",
            "title": ev.get("title", "Upcoming event"),
            "date": iso,
            "when": ev.get("when", iso),
            "hours_left": hours_left,
            "is_overdue": hours_left < 0,
        }
        if 0 <= hours_left <= hours:
            upcoming.append(item)
        elif -24.0 <= hours_left < 0:
            overdue.append(item)

    for task in memory.pending_tasks():
        iso = task.get("due_date") or ""
        due_dt = _parse_deadline_dt(iso)
        if due_dt is None:
            continue
        hours_left = (due_dt - ref).total_seconds() / 3600.0
        item = {
            "kind": "task",
            "title": task.get("title", "Pending task"),
            "date": iso,
            "when": iso,
            "hours_left": hours_left,
            "is_overdue": hours_left < 0,
        }
        if hours_left < 0:
            overdue.append(item)
        elif hours_left <= hours:
            upcoming.append(item)

    # Soonest upcoming first.  Tasks win ties over events for the same deadline.
    upcoming.sort(key=lambda item: (item["hours_left"], item["kind"] != "task"))
    # Closest overdue first, never before upcoming work.
    overdue.sort(key=lambda item: item["hours_left"], reverse=True)
    return upcoming, overdue


def get_urgent_deadlines(hours: int = 72, now: datetime | None = None) -> list[dict]:
    """Return only upcoming pending tasks/events due within `hours`, soonest first.

    Overdue pending tasks are kept in a separate bucket via
    :func:`get_overdue_deadlines` so ``urgent[0]`` is always the nearest
    upcoming deadline instead of the oldest overdue task.
    """
    upcoming, _ = _collect_deadline_items(hours=hours, now=now)
    return upcoming


def get_overdue_deadlines(now: datetime | None = None) -> list[dict]:
    """Return overdue pending tasks/events separately, most recent first."""
    _, overdue = _collect_deadline_items(now=now)
    return overdue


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
    cat = str(activity.get("category") or "neutral").strip().lower()

    # Rate-limit neutral/leisure nudges much more aggressively than distraction.
    if cat in _PASSIVE_ACTIVITY_CATEGORIES and last_nudge_ts:
        passive_cooldown = max(cooldown_seconds, _PASSIVE_ACCOUNTABILITY_COOLDOWN_SEC)
        if (ts - last_nudge_ts) < passive_cooldown:
            return False, None, activity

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
        model_name = _default_session.fast_model()
        kw = _chat_kwargs(model_name, tier=2)
        kw["options"] = {"num_ctx": 1024, "num_predict": 200, "temperature": 0.5, "repeat_penalty": 1.18}
        res = _client_chat(
            _default_session.client(),
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            **kw,
        )
        reply = _strip_think((res.get("message") or {}).get("content", ""))
        if reply:
            sentences = re.split(r"(?<=[.!?])\s+", reply.strip())
            return " ".join(sentences[:3]).strip()
    except Exception:  # noqa: BLE001, S110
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


def build_system_prompt(cfg: dict, user_text: str = "") -> str:
    """Warm, supportive companion prompt built from cached RAM snapshot (<2ms)."""
    snap = memory.get_context_snapshot()
    language = cfg.get("language", config.DEFAULT_LANGUAGE)
    today = datetime.now().strftime("%Y-%m-%d")

    facts = "; ".join(snap.get("facts", [])[-4:]) or "none"
    prefs = "; ".join(snap.get("preferences", [])[-2:]) or "none"

    pending = snap.get("pending_tasks", [])[:5]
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

    plan_entry = snap.get("daily_plan") or {}
    plan_line = ""
    if plan_entry.get("plan"):
        plan_line = f" | Today's plan: {plan_entry['plan'].replace(chr(10), ' / ')[:220]}"

    lang_rule = _language_directive(language, user_text)

    return (
        f"Aether: {cfg.get('user_name', 'the user')}'s 100% offline-first local AI companion built into their Ubuntu desktop app with full access to their Tasks, Workflow tracker (What to Do vs What I Did), Local Memory, Focus Timer, and Proactive Check-in daemon. NEVER claim you lack access to their personal tasks or cannot track their daily work. Always reply in clear, natural English.\n"
        f"{lang_rule}\n"
        "Reply in 1-3 warm sentences.\n"
        "MOTIVATION POLICY (STRICT): Give encouragement/motivation ONLY for study, exams, courses, "
        "assignments, labs, coding, and productive work. For casual/leisure activities (gaming, "
        "movies, going out, sleep, social media, chatting), react NEUTRALLY and briefly — NEVER "
        "hype, praise, or motivate those. Log activities via log_user_activity.\n"
        "1. Study/exam accountability: If user studied/prepared, affirm warmly and remind them of "
        "the next exam/task. If user only did leisure, confirm neutrally, then gently note the next "
        "productive task.\n"
        "2. Progression: If user finished a productive task, call complete_task/log_user_activity and "
        "point to the next one. If all done, ask about tomorrow.\n"
        f"Pending: {task_lines} | Events: {event_lines}{plan_line} | Facts: {facts} | Prefs: {prefs}"
    )


def get_history() -> list[dict]:
    """Return displayable user/assistant messages from the default session."""
    return _default_session.get_history()


def reset_history() -> None:
    _default_session.reset_history()


def set_host(host: str, language: str | None = None, fast_model: str | None = None) -> None:
    global _client
    _default_session.set_host(host, language=language, fast_model=fast_model)
    _client = _default_session._client


def set_fast_model(model_name: str) -> None:
    """Set the dedicated fast model (e.g. qwen2.5:1.5b) for Tier 2 casual chat."""
    _default_session.set_fast_model(model_name)


def _get_client() -> Client:
    global _client
    if _client is None:
        _client = Client(host=_CURRENT["host"], timeout=_CHAT_TIMEOUT_SEC)
    return _client


def _client_chat(client: Any, **kwargs: Any) -> Any:
    """Run client.chat with a bounded timeout for both real Ollama and test doubles.

    The real ollama.Client takes ``timeout`` on its httpx transport at client
    construction (already set in ``_get_client``/``set_host``), not on chat().
    Fake clients accepting ``**kwargs`` still receive the explicit timeout so
    tests and wrappers can verify every call is bounded.
    """
    timeout = kwargs.pop("timeout", _CHAT_TIMEOUT_SEC)
    try:
        params = inspect.signature(client.chat).parameters
        accepts_timeout = "timeout" in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        accepts_timeout = False
    if accepts_timeout:
        kwargs["timeout"] = timeout
    return client.chat(**kwargs)


def _model() -> str:
    return config.get_agent_config()["model"]


def _fast_model() -> str:
    return _default_session.fast_model()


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
# Hard request timeout so a hung Ollama call can never block a worker forever.
_CHAT_TIMEOUT_SEC = 45.0
# Background fact extraction: coalesce bursts and cap the extraction rate.
_FACT_EXTRACT_DEBOUNCE_SEC = 2.5
_FACT_EXTRACT_MIN_INTERVAL_SEC = 20.0
_FACT_EXTRACT_LOCK = threading.Lock()
_FACT_EXTRACT_TIMER: threading.Timer | None = None
_FACT_EXTRACT_LAST_RUN = 0.0
_FACT_EXTRACT_GENERATION = 0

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
    "schedule", "create", "sesh", "shesh", "finished", "korechi", "korsi",
    "finish",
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
    r"\b(?:new|notun|task|add|koro|kore|dao|deu|amar|kal|tomorrow|aj|today|ajke|ajker|porshu|poroshu|kalker|agomokal|e|te|please|pls|a|an|ache|ase|hobe|hbe|dite|korbo|korte|hoy|hoye|hoyeche|lagbe|dibo|dile|ai)\b"
)
_TASK_DATE_EXPR_RE = re.compile(r"\b(?:\d{1,2}\s+tarikh|\d{4}-\d{2}-\d{2})\b")
# Banglish time-of-day tokens: sokal/bikal/rat → AM/PM with optional N+ta/tai.
_BANGLESH_TIME_RE = re.compile(
    r"\b(sokal|dupur|bikal|sondha|rat)\s+(\d{1,2}(?::\d{2})?)\s*(?:ta|tai)\b",
    re.IGNORECASE,
)
# "1 tai" / "2 ta" (no sokal prefix) -> assume default AM hours or 24h inference.
_BANGLESH_SHORT_TIME_RE = re.compile(
    r"\b(\d{1,2}(?::\d{2})?)\s*(?:ta|tai)\b",
    re.IGNORECASE,
)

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


def _parse_banglish_time(text: str) -> str:
    """Extract HH:MM from Banglish/English time phrases; return '' when absent.

    Handles: 'sokal 1 tai' -> 01:00, 'dupur 1 ta' -> 13:00,
    'bikal/sondha/rat N ta' -> PM, '1 tai' -> 01:00,
    '9 pm' / '9:30 am' / 'at 5' style English.
    """
    s = (text or "").strip().lower()
    if not s:
        return ""

    def _fmt(num: int, minute: int) -> str:
        return f"{num:02d}:{minute:02d}"

    def _split(num: str) -> tuple[int, int]:
        if ":" in num:
            hh, mm = num.split(":", 1)
            return int(hh), int(mm)
        return int(num), 0

    m = _BANGLESH_TIME_RE.search(s)
    if m:
        part, num = m.group(1).lower(), m.group(2)
        hour, minute = _split(num)
        if part in ("dupur", "bikal", "sondha", "rat"):
            if hour < 12:
                hour += 12
        if not 0 <= hour <= 23 or not 0 <= minute <= 59:
            return ""
        return _fmt(hour, minute)

    m = _BANGLESH_SHORT_TIME_RE.search(s)
    if m:
        hour, minute = _split(m.group(1))
        if not 1 <= hour <= 12:
            return ""
        return _fmt(hour, minute)

    # English: "9 pm", "9:30 am", "5pm", "at 9"
    m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", s)
    if m:
        hour, minute, half = int(m.group(1)), int(m.group(2) or 0), m.group(3)
        if not 1 <= hour <= 12:
            return ""
        if half == "pm" and hour < 12:
            hour += 12
        elif half == "am" and hour == 12:
            hour = 0
        return _fmt(hour, minute)

    return ""


def _strip_time_words(title_src: str) -> str:
    """Remove time-of-day/filler tokens ('sokal', '1 tai', etc.) from a title."""
    out = _BANGLESH_TIME_RE.sub(" ", title_src or "")
    out = _BANGLESH_SHORT_TIME_RE.sub(" ", out)
    out = re.sub(r"\b(sokal|dupur|bikal|sondha|rat|bhor)\b", " ", out, flags=re.IGNORECASE)
    out = re.sub(r"\b(\d{1,2})(?::\d{2})?\s*(am|pm)\b", " ", out, flags=re.IGNORECASE)
    out = re.sub(r"\s+", " ", out).strip()
    return out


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
    if any(_has_phrase(s, t) for t in _TASK_ADD_TRIGGERS):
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


_PHRASE_RE_CACHE: dict[str, re.Pattern[str]] = {}


def _normalize_phrase(phrase: str) -> str:
    s = re.sub(r"[?!.,。~'\"`]+", " ", (phrase or "").lower())
    return re.sub(r"\s+", " ", s).strip()


def _phrase_re(phrase: str) -> re.Pattern[str]:
    """Compile a word-boundary regex for a phrase (no substring false hits)."""
    key = _normalize_phrase(phrase)
    pat = _PHRASE_RE_CACHE.get(key)
    if pat is None:
        parts = [re.escape(p) for p in key.split()]
        pat = re.compile(r"(?<!\w)" + r"\s+".join(parts) + r"(?!\w)")
        _PHRASE_RE_CACHE[key] = pat
    return pat


def _has_phrase(norm: str, phrase: str) -> bool:
    if not norm or not _normalize_phrase(phrase):
        return False
    return bool(_phrase_re(phrase).search(norm))


def _has_any_phrase(norm: str, phrases: tuple[str, ...] | list[str] | set[str]) -> bool:
    return any(_has_phrase(norm, p) for p in phrases)


def _fuzzy_match_group(norm: str, phrases: set[str], threshold: float = 0.84) -> bool:
    if not norm:
        return False
    if norm in phrases or _has_any_phrase(norm, phrases):
        return True
    if len(norm) < 3:
        return False
    for p in phrases:
        if abs(len(norm) - len(p)) <= 4 and SequenceMatcher(None, norm, p).ratio() >= threshold:
            return True
    return False


def _pick_variant(variants: list[str]) -> str:
    return _default_session.pick_variant(variants)


# ---------------------------------------------------------------------------
# Tier-1 intent phrase tables (word-boundary matched, never raw substrings).
# Ambiguous single words ("log", "special", "unique", "ability", "future",
# "upcoming", "voice", "sync", "native", "binary", "exam", "plan", "next",
# "task") are intentionally excluded and represented by specific phrases.
# ---------------------------------------------------------------------------
_TIER1_SELF_IDENTITY_PHRASES = (
    "tomar somporke", "nijer somporke", "tumi ke", "about you", "yourself",
    "who are you", "tell me about you", "tell me about yourself",
    "what can you do", "what can you do for me",
    "tomar kaj ki", "tomar kichu kaj", "kaj korte hobe", "kaj korte pari",
    "ababe koro", "abo koro", "abo koro na",
)

_TIER1_PENDING_PHRASES = (
    "my task", "my tasks", "pending task", "pending tasks", "task list",
    "list tasks", "show tasks", "show my tasks", "what are my tasks",
    "task ache", "tasks ache", "task ase", "tasks ase", "amar task", "amar tasks",
    "exam schedule", "exam date", "exam kobe", "exams kobe", "porikkha kobe",
    "porikkha", "show my exams", "list my exams",
    "amar ki kaj", "amar ki kaaj", "ki kaj ache", "ki kaj ase", "ki kaj",
    "kaj ache", "kaj ase", "amar ki kaj ache", "what should i do",
    "upcoming events", "upcoming exams", "next task", "next exam", "next class",
    "next deadline", "what's next", "whats next", "korte hobe", "baki ache",
    "amar kaj", "my plan", "amar plan",
    "আমার কাজ", "আমার কাজ কি", "আমার কাজ কি আছে", "কি কাজ", "কাজ আছে",
    "পরীক্ষা", "শেডিউল", "প্ল্যান", "বাকি", "করতে হবে",
)

_TIER1_DONE_PHRASES = (
    "sesh korsi", "ses korsi", "sesh korlam", "ki korlam",
    "sara din ki", "ajke ki korsi", "what did i do", "what have i done",
    "today log", "daily log", "activity log", "today's activity",
    "todays activity", "track record", "ajke ki", "sara din", "korte pari",
    "completed today", "done today", "show log", "show my log",
    "শেষ করলাম", "কি করলাম", "সারা দিন কি", "আজকে কি করলাম", "আজকের লগ",
    "গতিবিধি", "ট্র্যাক রেকর্ড", "লগ", "আজকে কি", "সারা দিন", "করতে পারি",
)

_TIER1_MEMORY_PHRASES = (
    "amar somporke", "about me", "my memory", "amar memory",
    "what do you know about me", "recall memory", "purber kaj",
    "আমার সম্পর্কে", "আমার মেমরি", "আমার পূর্বের কাজ",
)

_TIER1_OVERVIEW_PHRASES = (
    "sob kaj", "sob kisu", "full status", "total status", "full overview",
    "complete overview", "overview", "everything", "sobar kaj", "sobar status",
    "সব কাজ", "সব কিছু", "পূর্ণ স্ট্যাটাস", "সবকিছু", "ওভারভিউ",
    "টোটাল স্ট্যাটাস", "সবার",
)

_TIER1_ABOUT_PHRASES = (
    "about you", "about yourself", "who are you", "what are you",
    "what is aether", "tumi ke", "apni ke", "tumi ki", "aether ki",
    "aether kemon", "aether ki shob", "tell me about you",
    "tell me about yourself",
)

_TIER1_CANDO_PHRASES = (
    "what can you do", "what do you do", "tomar kaj ki", "tomar kichu kaj",
)

_TIER1_TRACK_PHRASES = (
    "track my daily work", "can you track my work", "track daily activity",
    "track daily work", "track my work", "track my", "track daily",
    "daily work", "daily workflow", "can you track", "daily activity tracking",
)

_TIER1_USP_PHRASES = (
    "usp", "usps", "why aether", "advantage of aether", "aether advantage",
    "benefit of aether", "benefits of aether", "aether features",
    "features of aether", "your features", "feature list", "what features",
    "your capabilities", "capabilities",
)

_TIER1_ROADMAP_PHRASES = (
    "roadmap", "future roadmap", "future plans", "future updates",
    "future features", "upcoming features", "upcoming updates",
    "upcoming roadmap", "what's coming", "whats coming", "ki ashbe",
    "next version", "next release", "updates roadmap", "future ideas",
    "voice wake word", "voice wake-word", "wake word", "voice assistant",
    "voice assistant feature", "voice control", "offline voice",
    "speech recognition", "speech to text", "speech-to-text",
    "pomodoro", "pomodoro timer", "pomodoro analytics",
    "productivity analytics", "weekly reports", "calendar sync",
    "cross device sync", "cross-device sync", "cross device",
    "sync features", "native binary", "compiled binary",
    "binary distribution", "native app",
)

_SELF_QUERY_GROUPS = (
    _TIER1_ABOUT_PHRASES,
    _TIER1_CANDO_PHRASES,
    _TIER1_TRACK_PHRASES,
    _TIER1_USP_PHRASES,
    _TIER1_ROADMAP_PHRASES,
)

# Expanded activity-query blacklist: a reply containing these tokens is a
# question/command/new intent, not an answer to "what are you doing now?".
_ACTIVITY_STOPWORDS = frozenset((
    "what", "when", "where", "which", "who", "why", "how", "list", "show",
    "tell", "help", "add", "delete", "remove", "complete", "open", "remember",
    "done", "finish", "finished", "sesh", "shesh", "korechi", "korsi",
    "schedule", "tasks", "kobe", "kothay", "kemon", "koto", "koyta", "ki",
    "bolo", "dekhaw", "dekhate",
    "কি", "কবে", "কোথায়", "কেমন", "কত", "বলো", "দেখাও", "তালিকা",
))

_ACTIVITY_SKIP_PHRASES = frozenset((
    "skip", "skip it", "skip koro", "skip please", "cancel", "cancel it",
    "cancel koro", "cancel please", "never mind", "nevermind", "leave it",
    "forget it", "no", "nope", "na", "na na", "na lagbe", "lagbe na",
    "bad dao", "bad dao na", "thak", "thak na", "no thanks", "no thank you",
    "nothing", "nothing much", "kisu na", "kichu na", "kisu nai", "kichu nai",
    "স্কিপ", "ক্যান্সেল", "বাদ দাও", "থাক", "থাক না", "না", "কিছু না",
))

# Candidate words that must never be persisted as a user's name.
_NAME_REJECT_WORDS = frozenset((
    "friend", "aether", "doing", "good", "fine", "here", "ready", "tired",
    "busy", "coding", "studying", "reading", "writing", "sleeping", "playing",
    "working", "eating", "drinking", "running", "walking", "listening",
    "watching", "thinking", "learning", "practicing", "gaming", "chatting",
    "talking", "sitting", "resting", "cooking", "cleaning", "exercising",
    "sleepy", "hungry", "thirsty", "happy", "sad", "bored", "stressed",
    "okay", "ok", "not", "feeling", "going", "coming", "back", "done",
    "finished", "searching", "browsing", "scrolling",
))

_NAME_CAPTURE_RE = re.compile(
    r"^\s*(?:amar\s+nam|amar\s+name|my\s+name\s+is|call\s+me(?:\s+like)?|আমার\s+নাম)\s+([A-Za-zঀ-৿][A-Za-zঀ-৿ .'-]{0,38}?)\s*[.!?।]*\s*$",
    re.IGNORECASE,
)


def _clear_pending_activity(session: ChatSession | None = None) -> None:
    (session or _default_session).clear_pending_activity()


def _classify_tier1_intent(norm: str) -> str | None:
    """Return pending/done/memory/overview for a normalized message, else None."""
    if not norm:
        return None
    if _has_any_phrase(norm, _TIER1_PENDING_PHRASES):
        return "pending"
    if _has_any_phrase(norm, _TIER1_DONE_PHRASES):
        return "done"
    if _has_any_phrase(norm, _TIER1_MEMORY_PHRASES):
        return "memory"
    if _has_any_phrase(norm, _TIER1_OVERVIEW_PHRASES):
        return "overview"
    return None


def _is_non_activity_message(raw: str, norm: str, words: list[str]) -> bool:
    """True when the message is a new intent/query/command, not activity reply."""
    if not norm:
        return True
    if raw.startswith(("/", "+")) or _NAME_CAPTURE_RE.match(raw):
        return True
    words_set = set(words)
    if words_set & _ACTIVITY_STOPWORDS:
        return True
    if raw.rstrip().endswith(("?", "？")):
        return True
    if any(_has_phrase(norm, t) for t in _TASK_ADD_TRIGGERS):
        return True
    if (
        any(t in words_set for t in ("kal", "tomorrow", "aj", "today", "ajke", "porshu", "kalker", "tarikh"))
        and any(t in words_set for t in _TASK_ADD_BARE)
    ):
        return True
    if _fuzzy_match_group(norm, _TIER1_SCHEDULE, threshold=0.82):
        return True
    if _has_any_phrase(norm, _TIER1_SELF_IDENTITY_PHRASES):
        return True
    if _classify_tier1_intent(norm) is not None:
        return True
    if any(_has_any_phrase(norm, group) for group in _SELF_QUERY_GROUPS):
        return True
    return _fuzzy_match_group(norm, _TIER1_GREETINGS) or _fuzzy_match_group(norm, _TIER1_REACTIONS)


def _consume_pending_activity(
    raw: str,
    norm: str,
    words: list[str],
    session: ChatSession | None = None,
) -> tuple[bool, str | None]:
    """Handle the awaiting-activity FSM turn.

    Returns (True, reply) if the FSM consumed the message, or (False, None) to
    let normal routing continue (expired state, skip/cancel, or a new intent).
    """
    sess = session or _default_session
    if sess.state.get("pending_state") != "awaiting_current_activity":
        return False, None
    try:
        armed_at = float(sess.state.get("pending_state_at") or 0.0)
    except (TypeError, ValueError):
        armed_at = 0.0
    age = time.monotonic() - armed_at
    if armed_at <= 0.0 or age > _ACTIVITY_FSM_TTL_SEC:
        _clear_pending_activity(sess)
        return False, None
    if not norm:
        return False, None

    low_raw = _normalize_phrase(raw)
    if (
        low_raw in _ACTIVITY_SKIP_PHRASES
        or norm in _ACTIVITY_SKIP_PHRASES
        or bool(set(low_raw.split()) & {"skip", "cancel", "স্কিপ", "ক্যান্সেল"})
    ):
        _clear_pending_activity(sess)
        return True, "Skipped — no activity was logged. What would you like to do next?"

    if _is_non_activity_message(raw, norm, words):
        _clear_pending_activity(sess)
        return False, None

    _clear_pending_activity(sess)
    label, cat = _normalize_activity_label(raw)
    memory.record_actual_activity(label, category=cat)
    if cat == "study":
        return True, f"Logged '{label}' under What I Did. Keep up the focus!"
    return True, f"Logged '{label}' under What I Did."


def _try_set_user_name_from_chat(user_text: str, cfg: dict | None = None) -> str | None:
    """Detect 'amar nam X' / 'my name is X', persist it, and return instant confirmation."""
    raw = (user_text or "").strip()
    if not raw or raw.startswith(("/", "+")):
        return None
    m = _NAME_CAPTURE_RE.match(raw)
    if not m:
        return None
    candidate = m.group(1).strip(" .,'\"-!?:")
    if not candidate:
        return None
    cand_low = candidate.lower()
    if cand_low in _NAME_REJECT_WORDS or cand_low.split()[0] in _NAME_REJECT_WORDS:
        return None
    # Title-case Latin names if all-lowercase
    if candidate.isascii() and candidate.islower():
        candidate = " ".join(w.capitalize() for w in candidate.split())
    saved = memory.set_user_name(candidate)
    if not saved:
        return None
    return f"Nice to meet you, {saved}! I've saved your name. How can I help today?"


# --- Slot-filling state machine -------------------------------------------------
# A pending task frame used when a task-add phrase lacks the exam/task name or a
# time: { "title": str|None, "category": str|None, "due_date": str|None, "due_time": str|None }
_SLOT_FILL_TTL_SEC = 240.0


def _arm_slot_filling(sess: ChatSession, frame: dict) -> None:
    with sess._lock:
        sess.state["pending_state"] = "slot_filling"
        sess.state["pending_state_at"] = time.monotonic()
        sess.state["slot_frame"] = frame


def _clear_slot_filling(sess: ChatSession) -> None:
    with sess._lock:
        sess.state["pending_state"] = None
        sess.state["pending_state_at"] = 0.0
        sess.state["slot_frame"] = None


def _strip_task_fillers(text: str) -> str:
    """Strip all trigger/filler words (word-boundary, case-insensitive)."""
    out = _TASK_FILLER_RE.sub(" ", text or "")
    out = _strip_time_words(out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def _fill_title(text: str) -> str:
    """Build a clean, capitalized task title from raw user text."""
    kept = _strip_task_fillers(text)
    kept = _TASK_DATE_EXPR_RE.sub(" ", kept)
    kept = re.sub(r"\s+", " ", kept).strip()
    if not kept:
        return ""
    return " ".join(w.capitalize() for w in kept.split())


def _missing_slots(frame: dict) -> list[str]:
    missing = []
    title = frame.get("title") or ""
    if not title.strip():
        missing.append("title")
    if not frame.get("due_date"):
        missing.append("due_date")
    if not frame.get("due_time"):
        missing.append("due_time")
    return missing


def _consume_slot_filling(raw: str, sess: ChatSession) -> str | None:
    """Handle a turn while pending_state == 'slot_filling'.

    Fills missing slots from the reply, saves the clean task once complete,
    otherwise asks for only the remaining missing fields.
    """
    frame = sess.state.get("slot_frame") or {}
    today = datetime.now().strftime("%Y-%m-%d")
    norm = re.sub(r"[?!.,।~]+", " ", raw.lower())
    norm = re.sub(r"\s+", " ", norm).strip()

    if not frame.get("title"):
        title = _fill_title(raw)
        if title:
            frame["title"] = title
    if not frame.get("due_date"):
        date = memory.resolve_relative_date(raw) or today
        frame["due_date"] = date
    if not frame.get("due_time"):
        due_time = _parse_banglish_time(raw)
        if due_time:
            frame["due_time"] = due_time

    missing = _missing_slots(frame)
    if missing:
        _arm_slot_filling(sess, frame)
        due_display = frame.get("due_date") or today
        if "title" in missing and "due_time" in missing:
            return f"Got it — {due_display}. Which exam is it, and what time?"
        if "title" in missing:
            return f"Got it — {due_display}. What is the exam name?"
        if "due_time" in missing:
            return f"Got it — '{frame['title']}' on {due_display}. What time?"
        if "due_date" in missing:
            return f"Got it — '{frame['title']}' at {frame.get('due_time')}. What date?"
        return f"Got it — {due_display}. Could you confirm the exam name and time?"

    # All slots complete — save and confirm.
    _clear_slot_filling(sess)
    task = memory.add_task(
        frame["title"], due_date=frame["due_date"], due_time=frame.get("due_time")
    )
    parts = [f"Added '{task['title']}' for {task['due_date']}"]
    if task.get("due_time"):
        parts.append(task["due_time"])
    parts.append(". Task saved.")
    return " ".join(parts)


def _is_ampm(raw: str) -> bool:
    return bool(re.search(r"\b\d{1,2}(?::\d{2})?\s*(am|pm)\b", raw.lower()))


def try_tier1_instant_reply(
    user_text: str,
    cfg: dict | None = None,
    session: ChatSession | None = None,
) -> str | None:
    """Return an instant (<5ms) reply for name capture, greetings, identity, schedule, or reactions."""
    sess = session or _default_session

    # --- Slot-filling FSM re-entry: if we're waiting for missing task fields ---
    if sess.state.get("pending_state") == "slot_filling":
        return _consume_slot_filling(user_text, sess)

    raw = (user_text or "").strip()
    if not raw or raw.startswith(("/", "+")):
        return None

    cfg = cfg or config.get_agent_config()

    norm = _normalize_tier1(raw)
    words = norm.split()

    # 2-step Planning -> Actual Activity Log FSM. Runs BEFORE name capture so
    # "I am coding" is logged as an activity and never saved as a name.
    consumed, fsm_reply = _consume_pending_activity(raw, norm, words, session=sess)
    if consumed:
        return fsm_reply

    name_ack = _try_set_user_name_from_chat(raw, cfg)
    if name_ack is not None:
        return name_ack

    if not norm:
        return None

    # Never intercept pure-mutation/action commands that require Tier 3 tools.
    # ("add" was removed here so the task-creation block below can intercept it.)
    if any(w in ("done", "complete", "finish", "finished", "sesh", "shesh",
                 "korechi", "korsi", "delete", "remove",
                 "remember", "open", "movie", "game", "khelsi", "deksi", "porsi", "studied")
               for w in words):
        return None

    # 0. Natural-language task creation (zero-LLM, persists to tasks.json)
    _has_task_trig = any(_has_phrase(norm, t) for t in _TASK_ADD_TRIGGERS)
    _has_date_tok = any(t in words for t in ("kal", "tomorrow", "aj", "today", "ajke", "porshu", "kalker", "ajke", "tarikh")) or "24 tarikh" in norm
    _has_bare_trig = any(t in words for t in _TASK_ADD_BARE)

    # For natural-language task phrases, allow >7 words (e.g. "amar exam 21 tarikh task e add koro").
    if not (_has_task_trig or (_has_date_tok and _has_bare_trig)) and len(words) > 7:
        return None

    if _has_task_trig or (_has_date_tok and _has_bare_trig):
        title_src = _TASK_FILLER_RE.sub(" ", norm)
        title_src = _TASK_DATE_EXPR_RE.sub(" ", title_src)

        # --- NEW: Extract and strip Banglish time-of-day (e.g. "sokal 1 tai" -> HH:MM) ---
        due_time = _parse_banglish_time(raw)
        # Strip any parsed time tokens from the title so they don't appear in the task name.
        title_src = _strip_time_words(title_src)

        title_src = re.sub(r"\s+", " ", title_src).strip()
        # Capitalize neatly so "exam" -> "Exam", "khela football" -> "Khela Football".
        title_src = " ".join(w.capitalize() for w in title_src.split())

        today_str = memory.resolve_relative_date(raw) or datetime.now().strftime("%Y-%m-%d")

        # --- SLOT-FILLING FSM ---
        # Enter slot-filling only when the title or time is genuinely missing/generic.
        title_is_generic = not title_src.strip() or title_src.strip().lower() in ("exam", "exams", "task", "tasks")
        if title_is_generic or not due_time:
            frame = {}
            frame["title"] = title_src.strip() if title_src.strip() else None
            frame["due_date"] = today_str
            frame["due_time"] = due_time
            _arm_slot_filling(session or _default_session, frame)
            return _consume_slot_filling(user_text, session or _default_session)

        # Title and time are both present — save directly.
        task = memory.add_task(title_src, due_date=today_str, due_time=due_time)
        # Arm the follow-up: ask what the user is doing right now.
        with sess._lock:
            sess.state["pending_state"] = "awaiting_current_activity"
            sess.state["pending_state_at"] = time.monotonic()
            sess.state["last_task"] = task
        # Motivation is reserved for study/exam/productive work only.
        if _is_leisure_task(title_src):
            return f"Added '{task['title']}' for {task['due_date']} {task.get('due_time', '')}. What are you doing right now?"
        if _is_study_task(title_src):
            return (
                f"Added '{task['title']}' for {task['due_date']} {task.get('due_time', '')}. "
                "What's your plan for it, and what are you doing right now?"
            )
        return (
            f"Added '{task['title']}' for {task['due_date']} {task.get('due_time', '')}. What are you doing right now?"
        )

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
    # Word-boundary phrase matching only: "biology" must never hit "log", and
    # ambiguous single words are replaced by explicit phrases.
    if _has_any_phrase(norm, _TIER1_SELF_IDENTITY_PHRASES):
        # Exact match for self-identity — return identity card immediately
        return AETHER_IDENTITY_CARD

    # UNIVERSAL WORK & MEMORY ROUTER (4 intents, instant <5ms)
    matched_intent = _classify_tier1_intent(norm)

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
            parts = ["Today's completed work & activity log:"]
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
                parts.append("\nUpcoming exams/events:")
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
    # Word-boundary phrase matching only; vague single words never trigger this.
    if any(_has_any_phrase(norm, group) for group in _SELF_QUERY_GROUPS):
        # Build a focused answer from AETHER_IDENTITY_CARD
        parts = []
        if _has_any_phrase(norm, _TIER1_ABOUT_PHRASES):
            parts.append("I'm Aether — your 100% offline local AI companion built into your Ubuntu desktop. I run on local Ollama LLMs with a native GTK/WebKit2 shell and top-bar tray daemon. No cloud, zero data leaks.")
        if _has_any_phrase(norm, _TIER1_CANDO_PHRASES):
            parts.append("I manage your tasks & exams with future dates, auto-sort them, roll over daily. I run a visual Workflow board (What to Do vs What I Did) that animates your planned vs actual activities. I remember your name, facts, exams, and daily logs locally. I run proactive check-ins with mini-popups, deadline nudges, and a 25-min focus timer. I understand English, Banglish, and Bengali — always reply in crisp English.")
        if _has_any_phrase(norm, _TIER1_TRACK_PHRASES):
            parts.append("YES — I track your daily work, tasks, exams, and workflow automatically. My Workflow board shows What to Do (planned tasks + exams) vs What I Did (completed tasks + logged activities like study, coding, gaming, breaks). It rolls over daily, keeps history, and the AI compares planned vs actual for insights.")
        if _has_any_phrase(norm, _TIER1_USP_PHRASES):
            parts.append("My USPs: 100% offline privacy (zero cloud, all data on your machine), zero subscription fees (free forever), sub-second hybrid speed (Tier 1 <5ms, Tier 2 <0.6s, Tier 3 full tools), proactive accountability (deadline nudges, distraction-aware coaching, 25-min focus timer) instead of passive waiting.")
        if _has_any_phrase(norm, _TIER1_ROADMAP_PHRASES):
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
        if _has_phrase(norm, "good night") or _has_phrase(norm, "শুভ রাত্রি"):
            return f"Good night, {name}! Rest well and recharge for tomorrow."
        if _has_phrase(norm, "assalamu alaikum") or _has_phrase(norm, "আসসালামু আলাইকুম"):
            return f"Wa alaikum assalam, {name}! How are you doing today?"
        if _has_phrase(norm, "subho sokal") or _has_phrase(norm, "শুভ সকাল") or _has_phrase(norm, "good morning"):
            hint_en = f" You have {pending_count} pending task(s) today." if pending_count else ""
            return f"Good morning, {name}!{hint_en} Ready to make today a great one?"

        hint_en = f" ({pending_count} task(s) on your list)" if pending_count else ""
        return sess.pick_variant([
            f"Hey {name}! Doing great — how's your day going?{hint_en}",
            f"Hi {name}! I'm right here and ready to help. What are you up to?",
            f"Doing awesome, {name}! How are things on your end?{hint_en}",
        ])

    # 4. Casual reactions
    if _fuzzy_match_group(norm, _TIER1_REACTIONS):
        return sess.pick_variant([
            f"Anytime, {name}! Let me know whenever you need anything.",
            "Got it! I'm right here whenever you want to jump back in.",
            f"Sounds good, {name}! Keep up the momentum.",
        ])

    return None


def route_message(
    user_text: str,
    cfg: dict | None = None,
    session: ChatSession | None = None,
) -> tuple[int, str | None]:
    """Route a message exactly once and return ``(tier, instant_reply)``.

    Tier-1 attempts (FSM, name capture, instant answers) run here once so
    callers never invoke both ``try_tier1_instant_reply`` and
    ``classify_chat_tier`` for the same message and duplicate side effects.
    """
    raw = (user_text or "").strip()
    if not raw:
        return 1, None
    if session is None:
        instant = try_tier1_instant_reply(raw, cfg)
    else:
        instant = try_tier1_instant_reply(raw, cfg, session=session)
    if instant is not None:
        return 1, instant
    if raw.startswith(("/", "+")):
        return 3, None
    norm = re.sub(r"[?!.,。~]+", " ", raw.lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    words = norm.split()
    if _has_any_phrase(norm, _TIER3_PHRASES):
        return 3, None
    if any(kw in words for kw in _TIER3_FORCE_KEYWORDS):
        return 3, None
    return 2, None


def classify_chat_tier(
    user_text: str,
    cfg: dict | None = None,
    session: ChatSession | None = None,
) -> int:
    """Classify a message into Tier 1 (instant), Tier 2 (fast LLM, tools=None), or Tier 3 (tools)."""
    return route_message(user_text, cfg, session=session)[0]


def build_tier2_prompt(cfg: dict, user_text: str = "") -> str:
    """Ultra-compact 2-short-line prompt for normal chat (no JSON dump, zero tools)."""
    # Inject compact live memory snapshot from memory.py
    snap = memory.get_context_snapshot()
    pending = snap.get("pending_tasks", [])
    events = snap.get("upcoming_events", [])
    today = datetime.now().strftime("%Y-%m-%d")
    completed_today = [t for t in memory.load_tasks() if t.get("status") == "completed" and t.get("due_date") == today]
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
    - timeout bounds each request (real Client applies it at transport level).
    """
    if tier == 2:
        opts = {"num_ctx": _TIER2_NUM_CTX, "num_predict": _TIER2_NUM_PREDICT, "temperature": 0.7}
    else:
        opts = {"num_ctx": _NUM_CTX}
    kw: dict = {"keep_alive": _KEEP_ALIVE, "options": opts, "timeout": _CHAT_TIMEOUT_SEC}
    if _supports_thinking(model):
        kw["think"] = False
    return kw


def _partial_tag_suffix_len(buf: str, tags: tuple[str, ...]) -> int:
    """Length of the longest suffix of `buf` that is a prefix of any tag."""
    low = buf.lower()
    max_len = min(len(low), max(len(t) for t in tags) - 1)
    for k in range(max_len, 0, -1):
        tail = low[-k:]
        if any(tag.startswith(tail) for tag in tags):
            return k
    return 0


class _ThinkStreamFilter:
    """Incremental think-tag stripper safe for tags split across chunks.

    Keeps only a small tail buffer (max tag length - 1) when a chunk ends with
    a possible partial tag, so streamed reasoning never leaks into display.
    """

    def __init__(self) -> None:
        self._buf = ""
        self._in_think = False
        self._started = False

    def _emit(self, out: list[str], piece: str) -> None:
        if not piece:
            return
        if not self._started:
            piece = piece.lstrip()
            if not piece:
                return
            self._started = True
        out.append(piece)

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buf += chunk
        out: list[str] = []
        while self._buf:
            low = self._buf.lower()
            if self._in_think:
                hits = [(low.find(t), t) for t in _THINK_CLOSE_TAGS if low.find(t) != -1]
                if hits:
                    idx, tag = min(hits)
                    self._buf = self._buf[idx + len(tag):].lstrip()
                    self._in_think = False
                    continue
                keep = _partial_tag_suffix_len(self._buf, _THINK_CLOSE_TAGS)
                self._buf = self._buf[-keep:] if keep else ""
                break
            hits = [(low.find(t), t) for t in _THINK_OPEN_TAGS if low.find(t) != -1]
            if hits:
                idx, tag = min(hits)
                self._emit(out, self._buf[:idx])
                self._buf = self._buf[idx + len(tag):]
                self._in_think = True
                continue
            keep = _partial_tag_suffix_len(self._buf, _THINK_OPEN_TAGS)
            if keep:
                self._emit(out, self._buf[:-keep])
                self._buf = self._buf[-keep:]
            else:
                self._emit(out, self._buf)
                self._buf = ""
            break
        return "".join(out)

    def flush(self) -> str:
        """Emit any buffered plain text at end-of-stream (drop open think)."""
        self._in_think = False
        rest = self._buf
        self._buf = ""
        if not rest:
            return ""
        if not self._started:
            rest = rest.lstrip()
            if rest:
                self._started = True
        return rest


def _strip_think(text: str, strip_edges: bool = True) -> str:
    """Remove  thinking...</think> and [think]...[/think] reasoning blocks."""
    if not text:
        return text
    cleaned = _THINK_BLOCK_RE.sub("", text)
    # Truncated output: drop from an unclosed opening think tag to the end.
    unclosed = _THINK_UNCLOSED_RE.search(cleaned)
    if unclosed:
        cleaned = cleaned[:unclosed.start()]
    # Remove stray unmatched closing tags.
    cleaned = _THINK_STRAY_CLOSE_RE.sub("", cleaned)
    return cleaned.strip() if strip_edges else cleaned


def _fn(name: str, desc: str, props: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props,
                       "required": required}}}


# Slim tool set: only the everyday-productivity tools are advertised to the
# model. Fewer, shorter schemas = fewer tokens to process on CPU every call.
# (os_tools.execute() still handles the full registry, so any tool that slips
# in from chat history keeps working.)
def tool_schemas() -> list[dict]:
    return [
        _fn("add_task", "Add a task. due_date is YYYY-MM-DD (defaults to today).",
            {"title": {"type": "string"},
             "due_date": {"type": "string"},
             "notes": {"type": "string"}}, ["title"]),
        _fn("complete_task", "Mark a task done, by its id or a title keyword.",
            {"task_id_or_keyword": {"type": "string"}}, ["task_id_or_keyword"]),
        _fn("list_tasks", "List tasks: pending, completed, or all.",
            {"filter_type": {"type": "string"}}, []),
        _fn("add_event", "Schedule an exam, class, or event with title and date/time.",
            {"title": {"type": "string"},
             "when": {"type": "string"}}, ["title", "when"]),
        _fn("list_events", "List upcoming exams, classes, and scheduled events.",
            {}, []),
        _fn("log_user_activity", "Log what the user recently did (e.g. watched movie, played game, studied).",
            {"activity": {"type": "string"},
             "category": {"type": "string"}}, ["activity"]),
        _fn("remember_fact", "Store a durable fact or preference about the user.",
            {"fact": {"type": "string"},
             "kind": {"type": "string"}}, ["fact"]),
    ]


def dispatch_tool(name: str, args: dict | str) -> str:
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
        model_name = _default_session.fast_model()
        kw = _chat_kwargs(model_name, tier=2)
        kw["options"] = {"num_ctx": 1024, "num_predict": 320, "temperature": 0.4, "repeat_penalty": 1.18}
        res = _client_chat(
            _default_session.client(),
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            **kw,
        )
        reply = _strip_think((res.get("message") or {}).get("content", ""))
        if reply:
            sentences = re.split(r"(?<=[.!?])\s+", reply.strip())
            return " ".join(sentences[:3]).strip()
    except Exception:  # noqa: BLE001, S110
        pass

    done_count = sum(1 for n in planned if n.get("status") == "completed")
    detours = [n["label"] for n in actual if not n.get("matched_plan")]
    base = f"You completed {done_count} of {len(planned)} planned item(s) today."
    if detours:
        base += f" Unplanned detours: {', '.join(detours[:3])} — time to focus on the next priority!"
    return base


# ---------------------------------------------------------------------------
# Daily planner (Phase 1): LLM-drafted, template fallback (offline-first)
# ---------------------------------------------------------------------------

_PLANNER_PRIORITY_RANK = {"high": 0, "medium": 1, "low": 2}


def _collect_daily_plan_inputs(date_str: str) -> dict:
    """Gather local data for a day's plan. No LLM involved — pure reads."""
    yesterday = (datetime.strptime(date_str, "%Y-%m-%d") - timedelta(days=1)).date().isoformat()
    return {
        "date": date_str,
        "rollover": memory.rollover_tasks(),
        "pending": memory.pending_tasks(),
        "events": memory.upcoming_events(7),
        "dated_plans": [
            p for p in memory.load_profile().get("plans", [])
            if p.get("date") == date_str
        ],
        "yesterday_done": memory.completed_task_titles(yesterday),
        "preferences": memory.load_profile().get("preferences", []),
    }


def _template_daily_plan(data: dict) -> str:
    """Deterministic offline fallback plan (no model required)."""
    today = data["date"]
    focus = list(data["rollover"])
    rollover_ids = {t.get("id") for t in data["rollover"]}
    for t in data["pending"]:
        if t.get("id") not in rollover_ids:
            focus.append(t)
    focus.sort(
        key=lambda t: (
            _PLANNER_PRIORITY_RANK.get(t.get("priority") or "medium", 1),
            t.get("due_date") or "9999-99-99",
        )
    )
    top = focus[:5]
    if not top and not data["events"] and not data["dated_plans"]:
        return "Light day — nothing scheduled. Add a task with /add or tell me what to plan."
    lines = [f"Today ({today}):"]
    for i, t in enumerate(top, 1):
        due = t.get("due_date") or ""
        if due and due < today:
            due_txt = f" (overdue, was due {due})"
        elif due:
            due_txt = f" (due {due})"
        else:
            due_txt = ""
        pri = " [high]" if t.get("priority") == "high" else ""
        lines.append(f"{i}. {t.get('title')}{pri}{due_txt}")
    if data["dated_plans"]:
        lines.append("Planned: " + ", ".join(p.get("title", "") for p in data["dated_plans"][:3]))
    if data["events"]:
        lines.append("Events: " + ", ".join(e.get("title", "") for e in data["events"][:3]))
    if data["yesterday_done"]:
        lines.append("Yesterday you completed: " + ", ".join(data["yesterday_done"][:3]))
    return "\n".join(lines)


def _llm_daily_plan(data: dict) -> str | None:
    """Ask the local model for the day's plan. Returns None on any failure."""
    user_name = memory.get_user_name() or "Friend"
    dated = data["date"]

    def fmt_task(t: dict) -> str:
        return (
            f"- {t.get('title')} (due {t.get('due_date') or 'no date'}, "
            f"priority {t.get('priority') or 'medium'})"
        )

    rollover_ids = {t.get("id") for t in data["rollover"]}
    other_pending = [t for t in data["pending"] if t.get("id") not in rollover_ids]
    parts = [
        f"You are the daily planner for {user_name}. Draft today's plan for {dated}."
    ]
    if data["rollover"]:
        parts.append("Overdue (carry-over):\n" + "\n".join(fmt_task(t) for t in data["rollover"][:6]))
    if other_pending:
        parts.append("Other pending:\n" + "\n".join(fmt_task(t) for t in other_pending[:6]))
    if data["dated_plans"]:
        parts.append("User's plans for today: " + ", ".join(p.get("title", "") for p in data["dated_plans"][:5]))
    if data["events"]:
        parts.append("Events: " + ", ".join(f"{e.get('title')} ({e.get('when', 'upcoming')})" for e in data["events"][:5]))
    if data["yesterday_done"]:
        parts.append("Completed yesterday: " + ", ".join(data["yesterday_done"][:5]))
    if data["preferences"]:
        parts.append("Preferences: " + "; ".join(data["preferences"][:3]))
    parts.append(
        "Reply with a short plain-text daily plan: one summary line, then at most 5 numbered focus items "
        "(most important first; flag overdue items), optionally one 'Also' line for events. "
        "No markdown, no headings, no extra commentary. If nothing is truly scheduled, "
        "say exactly: Light day — nothing scheduled."
    )
    prompt = "\n".join(parts)
    try:
        model_name = _default_session.fast_model()
        kw = _chat_kwargs(model_name, tier=2)
        kw["options"] = {"num_ctx": 1536, "num_predict": 384, "temperature": 0.4, "repeat_penalty": 1.18}
        res = _client_chat(
            _default_session.client(),
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            **kw,
        )
        return _strip_think((res.get("message") or {}).get("content", "")).strip() or None
    except Exception:  # noqa: BLE001 - offline / model missing / timeout
        return None


def generate_daily_plan(date_str: str | None = None, force: bool = False) -> dict:
    """Draft (or return the cached) daily plan for a date.

    Offline-first: when the local model is unreachable, a deterministic
    template plan is used instead. The result is persisted so it survives
    restarts and can be regenerated on demand (`force=True`).
    """
    dated = date_str or datetime.now().strftime("%Y-%m-%d")
    cached = memory.load_daily_plan(dated)
    if cached and not force:
        return cached

    data = _collect_daily_plan_inputs(dated)
    plan_text = _llm_daily_plan(data) if (data["pending"] or data["events"] or data["dated_plans"]) else None
    source = "llm" if plan_text else "template"
    if not plan_text:
        plan_text = _template_daily_plan(data)

    items: list[str] = []
    seen: set[str] = set()
    for t in data["rollover"] + data["pending"]:
        key = str(t.get("id"))
        if key not in seen:
            seen.add(key)
            items.append(t.get("title") or "")
        if len(items) >= 5:
            break

    result = {
        "date": dated,
        "plan": plan_text,
        "items": items,
        "source": source,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    memory.save_daily_plan(dated, result)
    return result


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
def _schedule_fact_extraction(
    user_text: str,
    assistant_reply: str,
    session: ChatSession | None = None,
) -> None:
    """Debounce rapid replies and rate-limit background fact extraction."""
    global _FACT_EXTRACT_TIMER, _FACT_EXTRACT_GENERATION
    if not (user_text or "").strip() or not (assistant_reply or "").strip():
        return
    host = (session or _default_session).host()
    fast = (session or _default_session).fast_model()
    with _FACT_EXTRACT_LOCK:
        if _FACT_EXTRACT_TIMER is not None:
            _FACT_EXTRACT_TIMER.cancel()
        _FACT_EXTRACT_GENERATION += 1
        generation = _FACT_EXTRACT_GENERATION
        now = time.monotonic()
        delay = _FACT_EXTRACT_DEBOUNCE_SEC
        if _FACT_EXTRACT_LAST_RUN > 0.0:
            remaining = _FACT_EXTRACT_MIN_INTERVAL_SEC - (now - _FACT_EXTRACT_LAST_RUN)
            delay = max(delay, remaining)
        timer = threading.Timer(
            delay,
            _run_fact_extraction,
            args=(
                generation,
                user_text,
                assistant_reply,
                host,
                fast,
            ),
        )
        timer.daemon = True
        _FACT_EXTRACT_TIMER = timer
        timer.start()


def _run_fact_extraction(
    generation: int,
    user_text: str,
    assistant_reply: str,
    host: str,
    model: str,
) -> None:
    global _FACT_EXTRACT_TIMER, _FACT_EXTRACT_LAST_RUN
    with _FACT_EXTRACT_LOCK:
        if generation != _FACT_EXTRACT_GENERATION:
            return
        now = time.monotonic()
        if _FACT_EXTRACT_LAST_RUN > 0.0:
            remaining = _FACT_EXTRACT_MIN_INTERVAL_SEC - (now - _FACT_EXTRACT_LAST_RUN)
            if remaining > 0.0:
                timer = threading.Timer(
                    remaining,
                    _run_fact_extraction,
                    args=(generation, user_text, assistant_reply, host, model),
                )
                timer.daemon = True
                _FACT_EXTRACT_TIMER = timer
                timer.start()
                return
        _FACT_EXTRACT_TIMER = None
        _FACT_EXTRACT_LAST_RUN = now
    try:
        facts = memory.extract_facts(user_text, assistant_reply, host, model)
        if facts:
            memory.log_activity("memory", f"learned {len(facts)} fact(s)")
    except Exception:  # noqa: BLE001, S110
        pass


def is_casual_greeting(user_text: str) -> bool:
    """Backward-compatible helper: True when message routes to Tier 1 or Tier 2."""
    return classify_chat_tier(user_text) in (1, 2)


def stream_chat(user_text: str, session: ChatSession | None = None) -> Generator[str, None, None]:
    """3-Tier hybrid chat stream:
    Tier 1: Zero-LLM instant reply (<5ms) for greetings, identity, schedule checks, reactions.
    Tier 2: Universal fast-chat lane (<0.6s, zero tools, num_ctx=512, num_predict=140).
    Tier 3: Full agentic pipeline with memory snapshot & tool execution.
    """
    yield from (session or _default_session).stream_chat(user_text)



def nudge_triggers() -> list[str]:
    """Local (LLM-free) eligibility checks for a daily nudge.

    Returns a list of trigger names that the LLM nudge engine can act on.
    """
    triggers: list[str] = []
    # Overdue tasks: any task past its due date
    from . import db
    overdue = db.get_overdue_deadlines()
    if overdue:
        triggers.append("overdue")
    # Plan adherence: daily plan exists with pending items and no completions lately
    plan = memory.load_daily_plan(datetime.now().strftime("%Y-%m-%d"))
    if plan and plan.get("plan"):
        # Check if any pending tasks have no recent completion lately
        # A simplifying assumption: if no task-complete log entry exists since
        # the plan was created, treat it as "plan-idle".
        # We approximate by checking if there's any task-complete in the last
        # 60 minutes from the activity log.
        import time as _time
        cutoff = _time.time() - 60 * 60  # 60 minutes ago
        logs = memory._read_json(memory.LOGS_FILE, {})
        recent_entries = logs.get(_time.strftime("%Y-%m-%d"), [])
        has_recent_complete = any(
            isinstance(e, dict) and e.get("event") == "task-complete"
            and e.get("ts", "0") >= cutoff
            for e in recent_entries
        )
        if plan and plan.get("plan") and not has_recent_complete:
            triggers.append("plan-idle")
    return triggers


def decide_nudge(reason: str) -> str | None:
    """Return a nudge text for the given reason, or None if no nudge needed."""
    if reason == "overdue":
        overdue = db.get_overdue_deadlines()
        if overdue:
            title = overdue[0].get("title", "a task")
            return f"You have an overdue task: {title}. Complete one soon!"
    if reason == "plan-idle":
        plan = memory.load_daily_plan(datetime.now().strftime("%Y-%m-%d"))
        if plan and plan.get("plan"):
            top_items = ", ".join(plan.get("items", [])[:2])
            return f"Your plan for today includes {top_items}. Would you review them?"
    return None


def run_chat_sync(user_text: str) -> list[str]:
    """Blocking helper for the --no-tui REPL fallback."""
    return ["".join(stream_chat(user_text))]
