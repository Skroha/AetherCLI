"""Chat routes (including slash commands, dismissal and SSE streaming)."""
from __future__ import annotations

import json
from typing import Any

from .. import agent, memory
from .base import optional_text


def post(handler: Any, runtime: Any, path: str, data: dict[str, Any]) -> bool:
    if path == "/api/dismiss":
        lang = optional_text(data, "lang") or "en"
        raw_text = optional_text(data, "text") or "button"
        goodbye = runtime.dismiss_to_tray(lang=lang, raw_text=raw_text)
        handler._send_json({"ok": True, "goodbye": goodbye})
        return True

    if path == "/api/chat":
        user_text = optional_text(data, "message")
        handler._response_started = True
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.close_connection = True

        def emit(payload: dict[str, Any]) -> None:
            try:
                line = f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()
                handler.wfile.write(line)
                handler.wfile.flush()
            except OSError:
                pass

        done_sent = False
        try:
            if not user_text:
                return

            handled, command_reply = runtime.handle_slash_command(user_text)
            if handled:
                emit({"type": "command", "content": command_reply})
                return

            dismissal, dismissal_lang = agent.detect_dismissal(user_text)
            if dismissal:
                goodbye = runtime.dismiss_to_tray(lang=dismissal_lang, raw_text=user_text)
                emit({"type": "dismiss", "content": goodbye})
                emit({"type": "done", "done": True})
                done_sent = True
                return

            try:
                for chunk in agent.stream_chat(user_text):
                    if chunk:
                        emit({"type": "chunk", "content": chunk})
            except Exception as exc:  # noqa: BLE001
                emit({"type": "error", "content": f"Ollama error: {exc}"})
        finally:
            if not done_sent:
                try:
                    state_payload = runtime.build_state()
                    emit({"type": "done", "done": True, "state": state_payload})
                except Exception:  # noqa: BLE001
                    emit({"type": "done", "done": True})
        return True

    if path == "/api/search":
        q = optional_text(data, "q")
        results = memory.task_fts_search(q or "", limit=10)
        handler._send_json({"results": results, "query": q})
        return True

    return False
