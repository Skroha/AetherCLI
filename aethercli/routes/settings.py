"""Settings, setup and model-management routes."""
from __future__ import annotations

from typing import Any

from .. import agent, config, memory, os_tools
from .base import RequestError, optional_text, parse_int_field


def get(handler: Any, runtime: Any, path: str, query: str) -> bool:
    if path == "/api/pull-status":
        handler._send_json(
            {
                **runtime.get_pull_status(),
                "setup_state": runtime.get_setup_state(),
            }
        )
        return True
    if path == "/api/search":
        from urllib.parse import parse_qs

        q = parse_qs(query).get("q", [""])[0]
        handler._send_json(memory.fast_search(q))
        return True
    return False


def post(handler: Any, runtime: Any, path: str, data: dict[str, Any]) -> bool:
    if path == "/api/settings":
        cfg = config.load()
        new_checkin: int | None = None
        if "checkin_minutes" in data:
            new_checkin = parse_int_field(
                data["checkin_minutes"],
                "checkin_minutes",
                minimum=0,
                maximum=1440,
            )
            cfg["checkin_minutes"] = new_checkin
        model = optional_text(data, "model")
        if model:
            cfg["model"] = model
        language = optional_text(data, "language")
        if language:
            cfg["language"] = language
        user_name = optional_text(data, "user_name")
        if user_name:
            cfg["user_name"] = user_name
            profile = memory.load_profile()
            profile["name"] = user_name
            memory.save_profile(profile)
        autostart_value: bool | None = None
        if "autostart" in data:
            raw_autostart = data["autostart"]
            if not isinstance(raw_autostart, bool):
                raise RequestError(400, "autostart must be a boolean")
            autostart_value = raw_autostart
        cfg["onboarded"] = True
        config.save(cfg)
        if autostart_value is not None:
            os_tools.set_autostart(autostart_value)
        agent.set_host(cfg.get("host", config.DEFAULT_HOST), cfg.get("language"))
        if new_checkin is not None:
            runtime.sync_timer(new_checkin)
        handler._send_json({"ok": True, "state": runtime.build_state()})
        return True

    if path == "/api/models/pull":
        started = runtime.start_fast_model_pull()
        handler._send_json({"ok": True, "started": started, "pull_status": runtime.get_pull_status()})
        return True

    if path == "/api/models/dismiss-prompt":
        status = runtime.dismiss_pull_prompt()
        handler._send_json({"ok": True, "pull_status": status})
        return True

    if path == "/api/setup/allow":
        status = runtime.allow_setup()
        handler._send_json({"ok": True, "setup_state": status})
        return True

    if path == "/api/setup/skip":
        status = runtime.skip_setup()
        handler._send_json({"ok": True, "setup_state": status})
        return True

    if path == "/api/setup/retry":
        status = runtime.retry_setup()
        handler._send_json({"ok": True, "setup_state": status})
        return True

    if path == "/api/setup":
        handler._send_json({"ok": True, "setup_state": runtime.get_setup_state()})
        return True

    return False
