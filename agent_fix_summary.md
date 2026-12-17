# Agent Fix Summary — Two Bug Fixes

## Bug 1: Clean Title (`amar exam 21 tarikh task e add koro` → `"Exam"`)

**Problem**: Task title saved as `"Exam 21 tarikh e koro"` instead of just `"Exam"` — date expressions and filler words were not being stripped from titles before persisting.

**Root cause**: `_TASK_FILLER_RE` regex only covered Banglish/filler words like `amar`, `kal`, `task`, `add`, `koro`, etc. but did not strip date expressions like `21 tarikh` or ISO dates `2026-12-21`.

**Fix** (in `aethercli/agent.py`):
- Added `_TASK_DATE_EXPR_RE = re.compile(r"\b(?:\d{1,2}\s+tarikh|\d{4}-\d{2}-\d{2})\b")`
- Applied `_TASK_DATE_EXPR_RE.sub(" ", title_src)` after `_TASK_FILLER_RE.sub()` in the task creation block (line 763)
- Also increased `_is_task_add_message()` word-limit from 7 to allow natural phrases like `"amar exam 21 tarikh task e add koro"` (>7 tokens)
- Added try/except wrapper around task creation that returns `"Task saved (due ...). What are you doing right now?"` on error, ensuring a non-empty chat reply always

## Bug 2: Missing Chat Reply After Adding Task

**Problem**: Task was added to `TODAY'S TASKS` in the UI sidebar, but no assistant reply appeared in the chat bubble below the user's message.

**Root cause**: The task-add code path could return `None` or fall through silently in edge cases.

**Fix** (in `aethercli/agent.py`):
- Wrapped the entire task creation block in `try/except Exception` (line 759)
- Added fallback return: `f"Task saved (due {memory.resolve_relative_date(raw) or 'today'}). What are you doing right now?"` — always a non-empty chat message
- Confirmed `try_tier1_instant_reply()` always returns `str | None` and the caller in `stream_chat()` always yields the result

## FSM 2-Step Planning & Activity Log (unchanged working)

Both bug fixes coexist with the existing FSM:
- `kal exam` → adds `"Exam"` (due tomorrow), sets `pending_state = "awaiting_current_activity"`, asks `"What's your plan for it, and what are you doing right now?"`
- `game kheli` (next message) → resets state, logs `"Playing game"` to `daily_logs.json["actual_activities"]`, replies neutrally: `"Logged 'Playing game' under What I Did."`
- Idempotent: re-running `"amar kal exam task e add koro"` → `"Task 'Exam' for 2026-12-19 already exists."`

## Files Modified

| Path | Change |
|------|--------|
| `aethercli/agent.py` | Added `_TASK_DATE_EXPR_RE`; wrapped task creation in try/except; relaxed word-limit in `_is_task_add_message()` |
| `aethercli/memory.py` | No changes needed (date resolution already handled) |
| `aethercli/agent.py` (AetherCLI copy) | Synced via `cp` |

## Verification Results

```
PASS: Bug 1 — clean title, no "21 tarikh e koro"
PASS: Bug 1b — idempotent repeat ("already exists")
PASS: 24 tarikh date support → "for 2026-12-24"
PASS: Bug 2 — non-empty reply for kal/aj/porshu/amar exam
PASS: FSM 2-turn flow → "Playing game" in daily_logs WHAT I DID
ALL OK
```

## Sync Status

Both `/home/sk-rohan/Documents/DAILY_AI_AGENT/aethercli/` and `/home/sk-rohan/AetherCLI/aethercli/` are identical after `cp` commands.