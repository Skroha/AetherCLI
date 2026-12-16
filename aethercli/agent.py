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
from datetime import datetime
from typing import Generator

from ollama import Client

from . import config, memory, os_tools

_think_re = re.compile(r"(?s)^.*?\[/?think\]\s*", re.IGNORECASE)
_bn_script_re = re.compile(r"[\u0980-\u09FF]")
_word_re = re.compile(r"[a-zA-Z]+")

_history: list[dict] = []
_client: Client | None = None
_CURRENT: dict = {"host": config.DEFAULT_HOST, "language": config.DEFAULT_LANGUAGE}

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
    "kaaj", "kaj", "bashay", "basay",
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
_DISMISSAL_PREFIXES = ("ok ", "okay ", "accha ", "achha ", "thik ache ", "well ", "hey ", "aether ", "আচ্ছা ", "ঠিক আছে ")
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
    """Friendly goodbye message shown before auto-exit."""
    mins = config.load().get("checkin_minutes", 30) if checkin_minutes is None else checkin_minutes
    if lang == "bn":
        if mins and mins > 0:
            return f"ঠিক আছে, আমি এখন যাচ্ছি। {mins} মিনিট পর আবার খবর নেব! ভালো থেকো।"
        return "ঠিক আছে, আমি এখন যাচ্ছি। প্রয়োজন হলে আবার ডেকো, ভালো থেকো!"
    if mins and mins > 0:
        return f"Okay, heading out! I'll check back in {mins} minutes."
    return "Okay, heading out! Catch you later."


def build_checkin_message(cfg: dict | None = None) -> str:
    """Build a friendly, context-aware proactive check-in message."""
    cfg = cfg or config.get_agent_config()
    name = cfg.get("user_name") or "Friend"
    lang = cfg.get("language", config.DEFAULT_LANGUAGE)
    mins = cfg.get("checkin_minutes", config.DEFAULT_CHECKIN_MINUTES)

    next_task = memory.next_pending_task()
    events = memory.upcoming_events(limit=1)
    next_ev = events[0] if events else None

    use_bn = lang in ("Auto", "Banglish", "Both")
    if use_bn:
        parts = [f"কি খবর {name}? গত {mins} মিনিটে কি করলে? পড়াশোনা/কাজ কতদূর হলো?"]
        if next_ev:
            parts.append(f"(মনে করিয়ে দিই — সামনে '{next_ev['title']}' আছে: {next_ev['when']})")
        elif next_task:
            parts.append(f"(পেন্ডিং কাজ: '{next_task['title']}' — due {next_task.get('due_date', 'today')})")
        return " ".join(parts)

    parts = [f"Hey {name}! What have you been up to the last {mins} minutes? How's everything going?"]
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
# persona
# ---------------------------------------------------------------------------
def _language_directive(language: str, user_text: str) -> str:
    if language == "Auto":
        detected = detect_user_language(user_text)
        if detected in ("Bangla", "Banglish"):
            return (
                "LANGUAGE RULE (STRICT): The user wrote in Banglish/Bangla. "
                "Reply ONLY in natural, warm Bengali script (বাংলা বর্ণমালায়, e.g. 'ও আচ্ছা, ...'). "
                "Do NOT reply in English or Romanized Banglish."
            )
        return (
            "LANGUAGE RULE (STRICT): The user wrote in English. "
            "Reply ONLY in natural, warm, friendly English."
        )
    if language == "English":
        return "LANGUAGE RULE: Reply ONLY in natural, friendly English."
    if language == "Banglish":
        return "LANGUAGE RULE: Reply in friendly Banglish (Bengali in English letters) or Bangla."
    return (
        "LANGUAGE RULE: Mirror the user's language (if Banglish/Bangla reply in Bangla; "
        "if English reply in English)."
    )


def build_system_prompt(cfg: dict, user_text: str = "") -> str:
    """Warm, supportive companion prompt built from cached RAM snapshot (<2ms)."""
    snap = memory.get_context_snapshot()
    language = cfg.get("language", config.DEFAULT_LANGUAGE)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M (%A)")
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

    recent = snap.get("recent_activities", [])[-4:]
    activity_lines = "; ".join(
        f"{a.get('ts', '')[11:16]} {a.get('activity', '')}" for a in recent
    ) or "none"

    lang_rule = _language_directive(language, user_text)

    return (
        f"Aether: warm offline friend for {cfg.get('user_name', 'the user')} ({now_str}). Never claim internet.\n"
        f"{lang_rule}\n"
        "Understand Banglish, Bangla, English. Reply in 1-3 warm sentences.\n"
        "1. Accountability: If user watched movie/played game/chilled, react warmly first, then gently remind them of upcoming exam/task and call log_user_activity.\n"
        "2. Progression: If user finished a task/ready to work, call complete_task/log_user_activity and tell them the next task. If all done, ask about tomorrow.\n"
        f"Pending: {task_lines} | Events: {event_lines}\n"
        f"Recent: {activity_lines} | Facts: {facts} | Prefs: {prefs}"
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


def set_host(host: str, language: str | None = None) -> None:
    global _client
    _CURRENT["host"] = host
    if language:
        _CURRENT["language"] = language
    _client = Client(host=host)


def _get_client() -> Client:
    global _client
    if _client is None:
        _client = Client(host=_CURRENT["host"])
    return _client


def _model() -> str:
    return config.get_agent_config()["model"]


# Model families that expose a hidden reasoning ("think") block. Only these
# receive a top-level `think=False` so the slow chain-of-thought is skipped;
# every other model is sent the field never, so plain models (e.g. qwen2.5:3b)
# are never given a kwarg they don't understand.
_THINKING_FAMILIES = ("qwen3", "qwq", "deepseek-r1", "kimi", "gpt-oss", "llama4")
# Small context + long keep-alive: Ollama processes far fewer tokens on CPU and
# the model stays warm in RAM between messages, so replies start immediately.
_KEEP_ALIVE = "30m"
_NUM_CTX = 1536

_CASUAL_PHRASES = {
    "hi", "hii", "hiii", "hello", "hellow", "helo", "hey", "yo", "sup",
    "good morning", "good afternoon", "good evening", "good night",
    "how are you", "how r u", "how are u", "whats up", "what's up",
    "hi how are you", "hello how are you", "hellow how are you", "hey how are you",
    "ki khobor", "ki koro", "kemon acho", "kemon achen", "kemon aso",
    "ki obostha", "valoni", "bhalo acho", "valo acho", "assalamualaikum", "salam",
    "হ্যালো", "কেমন আছো", "কেমন আছেন", "কি খবর", "কি করো", "কি অবস্থা",
}
_ACTION_KEYWORDS = (
    "task", "tasks", "todo", "add", "done", "complete", "finish", "finished", "delete",
    "event", "events", "exam", "exams", "class", "classes", "schedule", "remind",
    "remember", "fact", "timer", "open", "file", "app", "movie", "movies", "film",
    "game", "games", "gaming", "study", "studied", "studying", "chill", "chilling",
    "coding", "work", "worked", "plan", "tomorrow", "today", "next", "pending",
    "due", "deadline", "homework", "assignment", "project",
    "porikkha", "porikha", "porashona", "kaj", "kaaj", "deksi", "dekhsi", "khelsi",
    "khelchi", "porsi", "porchi", "kalker", "ajker",
)


def is_casual_greeting(user_text: str) -> bool:
    """True for short casual greetings/chat that need no tool schemas or heavy context."""
    raw = (user_text or "").strip()
    if not raw or raw.startswith(("/", "+")):
        return False
    norm = re.sub(r"[?!.,।~]+", " ", raw.lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    words = norm.split()
    if not norm or len(words) > 8:
        return False
    if any(kw in words for kw in _ACTION_KEYWORDS):
        return False
    if norm in _CASUAL_PHRASES:
        return True
    stripped = re.sub(r"\b(aether|bro|dude|friend|bondhu)\b", "", norm).strip()
    stripped = re.sub(r"\s+", " ", stripped)
    if stripped in _CASUAL_PHRASES:
        return True
    # Short non-task casual remarks (e.g. "vachi ekhon aktu pore ghumiye jabo")
    return len(words) <= 8


def build_casual_prompt(cfg: dict, user_text: str = "") -> str:
    """Ultra-short conversational prompt for instant (<1s) greeting replies."""
    lang_rule = _language_directive(cfg.get("language", config.DEFAULT_LANGUAGE), user_text)
    name = cfg.get("user_name") or config.DEFAULT_USER_NAME
    return (
        f"You are Aether, {name}'s warm AI friend. {lang_rule} "
        "Reply warmly and naturally in 1-2 short sentences."
    )


def _supports_thinking(model: str) -> bool:
    m = (model or "").lower()
    return any(m.startswith(f) for f in _THINKING_FAMILIES)


def _chat_kwargs(model: str) -> dict:
    """Common client.chat() kwargs tuned for fast, warm responses.

    - keep_alive keeps the model resident in RAM between calls -> no
      cold-start delay on the next message.
    - options.num_ctx bounds the context so latency and memory stay predictable.
    - think=False (a *top-level* kwarg in ollama 0.6.x, not inside options)
      disables qwen3-style hidden reasoning, cutting response time several-fold.
      Sent only for thinking-capable families so non-thinking models are safe.
    """
    kw = {"keep_alive": _KEEP_ALIVE, "options": {"num_ctx": _NUM_CTX}}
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
    ("leisure", ("movie", "film", "series", "anime", "youtube", "netflix", "মুভি", "নাটক", "সিনেমা")),
    ("gaming", ("game", "gaming", "valorant", "pubg", "fifa", "chess", "khelsi", "khelchi", "khelam", "গেম")),
    ("study", ("study", "studied", "studying", "read", "reading", "porsi", "porchi", "porlam", "porashona", "পড়া", "পড়ছি")),
    ("work", ("coding", "coded", "project", "work", "worked", "korsi", "kaaj", "kaj", "কাজ")),
    ("rest", ("chill", "chilling", "relax", "rest", "sleep", "nap", "ghum", "ঘুম")),
)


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
def stream_chat(user_text: str) -> Generator[str, None, None]:
    """Yield display-ready text chunks for one user turn (tool loop included).

    The ollama-python stream iterator is synchronous, so consume this inside a
    Textual thread worker to keep the UI responsive.
    """
    user_text = (user_text or "").strip()
    if not user_text:
        return

    cfg = config.get_agent_config()
    client = _get_client()
    _history.append({"role": "user", "content": user_text})
    memory.log_activity("chat", user_text[:120])

    # Instant fast-path for short casual greetings (skips heavy tool schemas & fact extraction)
    if is_casual_greeting(user_text):
        model_name = _model()
        stream = client.chat(
            model=model_name,
            messages=[
                {"role": "system", "content": build_casual_prompt(cfg, user_text=user_text)},
                *_history[-6:],
            ],
            stream=True,
            **_chat_kwargs(model_name),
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
        return

    while True:
        # ollama-python's Client.chat() accepts stream=True; there is no
        # .stream sub-attribute (that was the old API). _chat_kwargs() carries
        # keep_alive + num_ctx and think=False (thinking models only).
        stream = client.chat(
            model=_model(),
            messages=[{"role": "system", "content": build_system_prompt(cfg, user_text=user_text)},
                      *_history[-30:]],
            tools=tool_schemas(),
            stream=True,
            **_chat_kwargs(_model()),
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
            tool_msg: dict = {"role": "tool", "content": str(result)}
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
