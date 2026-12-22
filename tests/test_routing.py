"""Golden-corpus tests for Tier-1 routing and basic memory isolation."""

from __future__ import annotations

import sys
from datetime import datetime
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


@pytest.fixture(autouse=True)
def reset_tier1_state():
    agent._SESSION_STATE.update(
        {"pending_state": None, "pending_state_at": 0.0, "last_task": None}
    )
    yield
    agent._SESSION_STATE.update(
        {"pending_state": None, "pending_state_at": 0.0, "last_task": None}
    )


def test_i_am_coding_is_not_saved_as_name(isolated_home):
    cfg = config.get_agent_config()

    reply = agent.try_tier1_instant_reply("i am coding", cfg)

    assert memory.get_user_name() == ""
    assert memory.load_profile().get("name", "") == ""
    assert config.load().get("user_name", "") == ""
    assert "nice to meet you" not in (reply or "").lower()


def test_biology_sentence_does_not_show_activity_log(isolated_home):
    cfg = config.get_agent_config()

    reply = agent.try_tier1_instant_reply("I have a biology test soon", cfg)

    assert reply is None or "activity log" not in reply.lower()
    assert memory.get_actual_activities() == []
    assert memory.load_activity_log() == []


def test_strip_think_keeps_only_final_answer(isolated_home):
    raw = "\x3cthink\x3ereasoning\x3c/think\x3eHello!"
    cleaned = agent._strip_think(raw)

    assert cleaned == "Hello!"


def test_add_task_then_what_are_my_tasks_lists_task(isolated_home):
    cfg = config.get_agent_config()
    # "amar kal exam add koro" — exam name is generic ("Exam"), time missing,
    # so FSM asks for time.
    add_reply = agent.try_tier1_instant_reply("amar kal exam add koro", cfg)

    assert add_reply is not None
    # Slot-filling asks for the time (title already resolved to "Exam").
    assert "What time?" in add_reply or "What time" in add_reply
    tasks = memory.load_tasks()
    assert len(tasks) == 0

    # Now the user replies with the time.
    add_reply2 = agent.try_tier1_instant_reply("sokal 1 tai", cfg)
    assert add_reply2 is not None
    assert "Added" in add_reply2
    tasks = memory.load_tasks()
    assert [task["title"] for task in tasks] == ["Exam"]
    assert tasks[0]["due_date"] == "2026-12-23"  # tomorrow from 2026-12-22
    assert tasks[0]["due_time"] == "01:00"       # sokal 1 tai -> 01:00

    # Now the task is saved; listing should show it.
    list_reply = agent.try_tier1_instant_reply("what are my tasks", cfg)
    assert list_reply is not None
    assert "Exam" in list_reply
    assert "pending task" in list_reply.lower()
    assert "no pending tasks" not in list_reply.lower()


def test_a6_a7_banglish_task_cleanup_today_default_and_complete_routing(isolated_home):
    cfg = config.get_agent_config()

    # "amar kal exam ache" — exam name present ("Exam"), but time missing,
    # so FSM asks for the time before saving.
    exam_reply = agent.try_tier1_instant_reply("amar kal exam ache", cfg)

    assert exam_reply is not None
    # Slot-filling should ask for the time.
    assert "what time" in exam_reply.lower()
    tasks = memory.load_tasks()
    assert len(tasks) == 0

    # Now the user replies with the time.
    exam_reply2 = agent.try_tier1_instant_reply("sokal 1 tai", cfg)
    assert exam_reply2 is not None
    # Now reply with "sokal 2 ta" for Buy Milk
    milk_reply = agent.try_tier1_instant_reply("add task buy milk", cfg)
    assert milk_reply is not None
    # buy milk: title present but time missing -> slot-filling asks for time.
    assert "What time?" in milk_reply
    milk_tasks = [task for task in memory.load_tasks() if task["title"] == "Buy Milk"]
    assert len(milk_tasks) == 0

    # Now supply the time for Buy Milk.
    milk_reply2 = agent.try_tier1_instant_reply("sokal 2 ta", cfg)
    assert milk_reply2 is not None
    assert "Added 'Buy Milk'" in milk_reply2

    for phrase in ("amar assignment sesh korsi", "assignment done"):
        tier, instant = agent.route_message(phrase, cfg)
        assert (tier, instant) == (3, None)


def test_route_message_runs_tier1_once_without_duplicate_side_effects(isolated_home, monkeypatch):
    cfg = config.get_agent_config()
    try_calls = []
    save_calls = []
    real_try = agent.try_tier1_instant_reply
    real_save = memory.set_user_name

    def spy_try(user_text, cfg_arg=None):
        try_calls.append(user_text)
        return real_try(user_text, cfg_arg)

    def spy_save(name):
        save_calls.append(name)
        return real_save(name)

    monkeypatch.setattr(agent, "try_tier1_instant_reply", spy_try)
    monkeypatch.setattr(memory, "set_user_name", spy_save)

    tier, reply = agent.route_message("amar nam Rahim", cfg)

    assert tier == 1
    assert reply is not None and "Rahim" in reply
    assert try_calls == ["amar nam Rahim"]
    assert save_calls == ["Rahim"]

    try_calls.clear()
    assert agent.classify_chat_tier("hello", cfg) == 1
    assert try_calls == ["hello"]
