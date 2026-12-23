"""Performance/safety regression tests: cached state, timeouts, heartbeat backoff."""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ollama
import pytest

from aethercli import agent, config, db, memory, runtime, web_app


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    """Point config/memory at tmp_path so real ~/.aether-cli is never touched."""
    data_dir = tmp_path / ".aether-cli"
    monkeypatch.setattr(config, "CONFIG_DIR", data_dir)
    monkeypatch.setattr(config, "CONFIG_FILE", data_dir / "config.json")
    monkeypatch.setattr(config, "_HARDENED_DIRS", set())
    monkeypatch.setattr(config, "_CONFIG_CACHE", None)
    monkeypatch.setattr(web_app, "UI_STATE_FILE", data_dir / "ui.json")
    monkeypatch.setattr(web_app, "DAEMON_PID_FILE", data_dir / "daemon.pid")
    monkeypatch.setattr(memory, "DATA_DIR", data_dir)
    monkeypatch.setattr(memory, "TASKS_FILE", data_dir / "tasks.json")
    monkeypatch.setattr(memory, "PROFILE_FILE", data_dir / "profile.json")
    monkeypatch.setattr(memory, "LOGS_FILE", data_dir / "daily_logs.json")
    monkeypatch.setattr(memory, "EVENTS_FILE", data_dir / "events.json")
    monkeypatch.setattr(memory, "ACTIVITY_FILE", data_dir / "activity_log.json")
    monkeypatch.setattr(memory, "_INIT_DIR", None)
    monkeypatch.setattr(db, "DB_FILE", data_dir / "aether.db")
    memory.invalidate_cache()
    memory.init_manager()
    db.init_db()
    yield data_dir
    memory.invalidate_cache()


def _make_runtime(monkeypatch, installed=None):
    cfg = config.load()
    models = list(installed or [])

    def fake_resolve(current_cfg=None, timeout=2.5):
        return (dict(current_cfg or cfg), list(models), False)

    monkeypatch.setattr(config, "resolve_runtime_model", fake_resolve)
    monkeypatch.setattr(
        runtime.ollama_setup,
        "detect",
        lambda host=None: {"ready": True, "setup_model": config.FAST_MODEL},
    )
    monkeypatch.setattr(runtime.agent, "set_host", lambda *args, **kwargs: None)
    return runtime.AppRuntime(initial_checkin=False, auto_bootstrap=False)


def _stop_runtime(runtime):
    runtime.shutdown_event.set()
    thread = runtime._models_refresh_thread
    if thread is not None:
        thread.join(timeout=1.0)


def test_build_state_is_fast_when_ollama_is_offline(isolated_home, monkeypatch):
    fetches = []

    def offline_fetch(*args, **kwargs):
        fetches.append((args, kwargs))
        time.sleep(1.0)
        raise OSError("ollama offline")

    monkeypatch.setattr(config, "fetch_installed_models", offline_fetch)
    app_runtime = _make_runtime(monkeypatch, installed=[])
    try:
        started = time.perf_counter()
        state = app_runtime.build_state()
        elapsed = time.perf_counter() - started

        assert elapsed < 0.25, f"build_state took {elapsed:.3f}s with offline Ollama"
        assert fetches == []
        assert state["config"]["models"] == [state["config"]["model"]]

        for _ in range(10):
            app_runtime.build_state()
        assert fetches == []
    finally:
        _stop_runtime(app_runtime)


def test_models_cache_refreshes_in_background(isolated_home, monkeypatch):
    fetches = []

    def cached_fetch(host, timeout=2.5):
        fetches.append((host, timeout))
        return ["qwen2.5:1.5b", "llama3.2:1b"]

    monkeypatch.setattr(config, "fetch_installed_models", cached_fetch)
    monkeypatch.setattr(runtime, "MODEL_REFRESH_INTERVAL_SEC", 0.02)
    app_runtime = _make_runtime(monkeypatch, installed=[])
    try:
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and not app_runtime._installed_models:
            time.sleep(0.01)

        assert app_runtime._installed_models == ["qwen2.5:1.5b", "llama3.2:1b"]
        assert fetches
        assert fetches[0][1] == web_app.MODEL_REFRESH_TIMEOUT_SEC
        state = app_runtime.build_state()
        assert "qwen2.5:1.5b" in state["config"]["models"]
    finally:
        _stop_runtime(app_runtime)


def test_config_load_uses_mtime_cache_and_invalidates(isolated_home, monkeypatch):
    config.atomic_write_json(
        config.CONFIG_FILE,
        {
            "host": config.DEFAULT_HOST,
            "model": config.DEFAULT_MODEL,
            "user_name": "Cached",
            "language": "English",
            "onboarded": True,
        },
    )
    reads = []
    real_read_text = Path.read_text

    def counting_read_text(self, *args, **kwargs):
        if self == config.CONFIG_FILE:
            reads.append(str(self))
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counting_read_text)
    monkeypatch.setattr(config, "_CONFIG_CACHE", None)

    first = config.load()
    second = config.load()

    assert len(reads) == 1
    assert first == second
    assert first is not second  # cached copies cannot poison each other
    first["user_name"] = "Mutated"
    assert config.load()["user_name"] == "Cached"

    updated = dict(second)
    updated["user_name"] = "Changed"
    config.atomic_write_json(config.CONFIG_FILE, updated)
    st = config.CONFIG_FILE.stat()
    os.utime(config.CONFIG_FILE, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

    third = config.load()
    assert len(reads) == 2
    assert third["user_name"] == "Changed"


def test_heartbeat_backs_off_from_active_to_idle_and_caps_errors():
    html = web_app.INDEX_HTML.read_text(encoding="utf-8")
    start = html.rfind("Heartbeat delivers")
    end = html.rfind("loadInitial();")
    assert start > 0 and end > start
    section = html[start:end]
    assert 'postJson("/api/heartbeat", {})' in section
    assert "HEARTBEAT_ACTIVE_MS = 1500" in section
    idle_match = re.search(r"HEARTBEAT_IDLE_MS\s*=\s*(\d+)", section)
    assert idle_match and 5000 <= int(idle_match.group(1)) <= 10000
    assert "HEARTBEAT_MAX_MS = 30000" in section
    assert "HEARTBEAT_IDLE_TICKS = 4" in section
    assert "heartbeatIdleTicks >= HEARTBEAT_IDLE_TICKS" in section
    assert "heartbeatDelayMs = HEARTBEAT_ACTIVE_MS" in section
    assert "heartbeatDelayMs * 2" in section
    assert "setTimeout(heartbeatTick" in section
    assert "visibilitychange" in section


def test_chat_calls_carry_timeout_and_real_client_gets_transport_timeout(monkeypatch):
    # _chat_kwargs no longer takes tier parameter in LLM-first
    kwargs = agent._chat_kwargs("qwen2.5:3b")
    assert 30.0 <= kwargs["timeout"] <= 60.0

    captured = {}

    def fake_client_ctor(host=None, **kwargs):
        captured["host"] = host
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(agent, "Client", fake_client_ctor)
    monkeypatch.setattr(agent, "_client", None)
    agent._get_client()
    assert 30.0 <= captured["timeout"] <= 60.0

    chat_calls = []

    class FakeOllamaChat:
        def chat(self, **kwargs):
            chat_calls.append(kwargs)
            return {"message": {"content": "Hello!"}}

    fake = FakeOllamaChat()
    agent._client_chat(fake, model="fast", messages=[], timeout=agent._CHAT_TIMEOUT_SEC)
    assert chat_calls[-1]["timeout"] == agent._CHAT_TIMEOUT_SEC

    class StrictChat:
        def chat(self, model, messages):
            return {"model": model, "messages": messages}

    result = agent._client_chat(StrictChat(), model="m", messages=[], timeout=45.0)
    assert result["model"] == "m"


def test_background_fact_extraction_uses_main_model_with_debounce_and_rate_limit(
    isolated_home, monkeypatch
):
    """In LLM-first, fact extraction uses the main model (no fast model)."""
    calls = []
    logs = []

    def fake_extract(user_message, assistant_reply, host, model):
        calls.append((user_message, assistant_reply, host, model))
        return ["fact"]

    monkeypatch.setattr(memory, "extract_facts", fake_extract)
    monkeypatch.setattr(memory, "log_activity", lambda event, detail="": logs.append((event, detail)))
    monkeypatch.setitem(agent._CURRENT, "host", "http://test-host")
    monkeypatch.setattr(agent, "_FACT_EXTRACT_DEBOUNCE_SEC", 0.04)
    monkeypatch.setattr(agent, "_FACT_EXTRACT_MIN_INTERVAL_SEC", 0.4)
    monkeypatch.setattr(agent, "_FACT_EXTRACT_TIMER", None)
    monkeypatch.setattr(agent, "_FACT_EXTRACT_LAST_RUN", 0.0)
    monkeypatch.setattr(agent, "_FACT_EXTRACT_GENERATION", 0)

    def wait_for_count(expected: int, timeout: float = 1.5) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if len(calls) >= expected:
                return True
            time.sleep(0.01)
        return len(calls) >= expected

    try:
        agent._schedule_fact_extraction("first user", "first reply")
        agent._schedule_fact_extraction("second user", "second reply")
        assert wait_for_count(1)
        # In LLM-first, model is the main model (qwen2.5:3b by default), not fast-test
        assert calls[0][0] == "second user"
        assert calls[0][2] == "http://test-host"
        assert logs == [("memory", "learned 1 fact(s)")]

        agent._schedule_fact_extraction("third user", "third reply")
        time.sleep(0.08)
        assert len(calls) == 1  # rate-limited until min interval elapses
        assert wait_for_count(2)
        assert calls[1][0] == "third user"
    finally:
        timer = agent._FACT_EXTRACT_TIMER
        if timer is not None:
            timer.cancel()


def test_fact_extract_client_has_bounded_timeout(isolated_home, monkeypatch):
    captured = {}

    class FakeOllamaClient:
        def __init__(self, host=None, **kwargs):
            captured["host"] = host
            captured.update(kwargs)

        def chat(self, **kwargs):
            return {"message": {"content": "[]"}}

    monkeypatch.setattr(ollama, "Client", FakeOllamaClient)
    result = memory.extract_facts("user", "reply", "http://localhost:11434", "fast-model")
    assert result == []
    assert 30.0 <= captured["timeout"] <= 60.0
