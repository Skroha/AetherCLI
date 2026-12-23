"""Golden-corpus tests for LLM-first routing and basic memory isolation."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from aethercli import agent, config, db, memory


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    """Point config/memory at a throwaway directory, never ~/.aether-cli."""
    data_dir = tmp_path / ".aether-cli"
    monkeypatch.setattr(config, "CONFIG_DIR", data_dir)
    monkeypatch.setattr(config, "CONFIG_FILE", data_dir / "config.json")
    monkeypatch.setattr(config, "_HARDENED_DIRS", set())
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

    assert str(config.CONFIG_DIR).startswith(str(tmp_path))
    assert str(memory.TASKS_FILE).startswith(str(tmp_path))
    yield data_dir
    memory.invalidate_cache()


def test_i_am_coding_is_not_saved_as_name(isolated_home):
    """LLM-first: 'i am coding' should NOT be captured as a user name."""
    cfg = config.get_agent_config()

    # In LLM-first, try_tier1_instant_reply returns None (no keyword routing)
    reply = agent.try_tier1_instant_reply("i am coding", cfg)

    assert memory.get_user_name() == ""
    assert memory.load_profile().get("name", "") == ""
    assert config.load().get("user_name", "") == ""
    assert "nice to meet you" not in (reply or "").lower()


def test_biology_sentence_does_not_show_activity_log(isolated_home):
    """LLM-first: biology sentence doesn't trigger activity log via keyword matching."""
    cfg = config.get_agent_config()

    reply = agent.try_tier1_instant_reply("I have a biology test soon", cfg)

    # Tier-1 instant reply returns None in LLM-first (let LLM handle it)
    assert reply is None
    assert memory.get_actual_activities() == []
    assert memory.load_activity_log() == []


def test_strip_think_keeps_only_final_answer(isolated_home):
    raw = "\x3cthink\x3ereasoning\x3c/think\x3eHello!"
    cleaned = agent._strip_think(raw)

    assert cleaned == "Hello!"


def test_route_message_always_tier3_in_llm_first(isolated_home):
    """In LLM-first architecture, all messages route to Tier 3 (LLM with tools)."""
    cfg = config.get_agent_config()

    # All messages now route to Tier 3
    for phrase in ("hello", "what are my tasks", "add task exam tomorrow", "amar nam Rahim"):
        tier, instant = agent.route_message(phrase, cfg)
        assert tier == 3
        assert instant is None


def test_classify_chat_tier_always_tier3(isolated_home):
    """classify_chat_tier returns 3 for all messages in LLM-first."""
    cfg = config.get_agent_config()

    assert agent.classify_chat_tier("hello", cfg) == 3
    assert agent.classify_chat_tier("add task buy milk", cfg) == 3
    assert agent.classify_chat_tier("what are my tasks", cfg) == 3


def test_session_state_isolation(isolated_home):
    """Each ChatSession has isolated state."""
    sess1 = agent.ChatSession(session_id="sess1", persist_history=False)
    sess2 = agent.ChatSession(session_id="sess2", persist_history=False)

    sess1.history.append({"role": "user", "content": "hello from sess1"})
    sess2.history.append({"role": "user", "content": "hello from sess2"})

    assert len(sess1.get_history()) == 1
    assert len(sess2.get_history()) == 1
    assert sess1.get_history()[0]["content"] == "hello from sess1"
    assert sess2.get_history()[0]["content"] == "hello from sess2"


def test_build_system_prompt_includes_live_context(isolated_home):
    """System prompt includes live context snapshot."""
    cfg = config.get_agent_config()
    memory.add_task("Test task", due_date="2026-12-25")

    prompt = agent.build_system_prompt(cfg)

    assert "Aether" in prompt
    assert "Test task" in prompt
    assert "LANGUAGE RULE" in prompt
    assert "MOTIVATION POLICY" in prompt


def test_tool_schemas_contains_expected_tools(isolated_home):
    """Tool schemas include the 6 core productivity tools."""
    schemas = agent.tool_schemas()
    tool_names = {s["function"]["name"] for s in schemas}

    expected = {"add_task", "complete_task", "list_tasks", "add_event", "list_events", "log_user_activity", "remember_fact"}
    assert tool_names == expected
