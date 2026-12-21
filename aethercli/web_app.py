"""Backwards-compatible facade for the split Aether web server modules.

The implementation now lives in:
- ``aethercli.runtime`` — server bootstrap, authentication, state handling
- ``aethercli.routes`` — HTTP route modules (tasks, chat, workflow, settings, focus)
- ``aethercli.desktop`` — native shell and browser launching

This module keeps the public names stable so existing callers and tests keep
working without modification.
"""
from __future__ import annotations

from . import desktop, runtime
from .desktop import (
    ensure_desktop_assets,
    launch_desktop_app,
    run_daemon,
)
from .runtime import (
    DAEMON_PID_FILE,
    ICON_PATH,
    INDEX_HTML,
    MAX_REQUEST_BODY_BYTES,
    MODEL_REFRESH_INTERVAL_SEC,
    MODEL_REFRESH_TIMEOUT_SEC,
    UI_STATE_FILE,
    AppRuntime,
    active_ui_session,
    active_ui_url,
    auth_headers,
    create_server,
    generate_session_token,
    get_daemon_pid,
    make_handler,
)

__all__ = [
    "DAEMON_PID_FILE",
    "ICON_PATH",
    "INDEX_HTML",
    "MAX_REQUEST_BODY_BYTES",
    "MODEL_REFRESH_INTERVAL_SEC",
    "MODEL_REFRESH_TIMEOUT_SEC",
    "UI_STATE_FILE",
    "AppRuntime",
    "active_ui_session",
    "active_ui_url",
    "auth_headers",
    "create_server",
    "desktop",
    "ensure_desktop_assets",
    "generate_session_token",
    "get_daemon_pid",
    "launch_desktop_app",
    "make_handler",
    "run_daemon",
    "runtime",
]
