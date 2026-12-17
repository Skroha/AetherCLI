# Agent Fix Summary — Two Bug Fixes

## Bug 1: Clean Title (`amar exam 21 tarikh task e add koro`)
- **Before**: Saved `"Exam 21 tarikh e koro"` 
- **After**: Saves just `"Exam"` (due 2026-12-21) — date expressions and filler words stripped
- Fix: Added `_TASK_DATE_EXPR_RE` regex; wrapped task creation in try/except; relaxed `_is_task_add_message()` word-limit

## Bug 2: Missing Chat Reply After Adding Task
- **Before**: Task added to sidebar, no chat bubble reply
- **After**: Always returns non-empty string like `"Added 'Exam' for 2026-12-21. What's your plan for it, and what are you doing right now?"` with try/except fallback

## FSM 2-Step Planning & Activity Log
- `kal exam` → adds task + asks follow-up → `game kheli` → logs `"Playing game"` neutrally to `daily_logs.json["WHAT I DID"]` → idempotent on repeat

## Verification
All checks pass — clean title extraction, 24 tarikh date support, idempotency, non-empty replies, full FSM 2-turn flow.

## Sync Status
Both `/home/sk-rohan/Documents/DAILY_AI_AGENT/` and `/home/sk-rohan/AetherCLI/` are identical.