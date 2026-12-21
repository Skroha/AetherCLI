"""Memory safety tests: empty keys, atomic writes, corruption recovery, permissions."""

from __future__ import annotations

import json
import stat
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from aethercli import config, db, memory


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    """Point config/memory at tmp_path so real ~/.aether-cli is never touched."""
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


def _mode(path):
    return stat.S_IMODE(path.stat().st_mode)


def test_delete_task_empty_key_is_rejected_without_deleting(isolated_home):
    memory.add_task("Keep me", due_date="2099-01-01")
    before = memory.load_tasks()

    result = memory.delete_task("")

    assert "required" in result.lower()
    assert memory.load_tasks() == before

    result_blank = memory.delete_task("   ")
    assert "required" in result_blank.lower()
    assert memory.load_tasks() == before


def test_complete_task_empty_key_is_rejected_without_completing(isolated_home):
    memory.add_task("Still pending", due_date="2099-01-01")

    result = memory.complete_task("")

    assert "required" in result.lower()
    tasks = memory.load_tasks()
    assert len(tasks) == 1
    assert tasks[0]["status"] == "pending"

    result_blank = memory.complete_task("   ")
    assert "required" in result_blank.lower()
    assert memory.load_tasks()[0]["status"] == "pending"


def test_atomic_write_preserves_original_on_failure_and_cleans_temp(isolated_home, monkeypatch):
    target = isolated_home / "atomic.json"

    config.atomic_write_json(target, {"version": 1})

    assert json.loads(target.read_text(encoding="utf-8")) == {"version": 1}
    assert _mode(target) == 0o600
    assert not list(isolated_home.glob(f".{target.name}.*.tmp"))

    def fail_replace(_src, _dst):
        raise OSError("simulated replace failure")

    with monkeypatch.context() as patch:
        patch.setattr(config.os, "replace", fail_replace)
        with pytest.raises(OSError):
            config.atomic_write_json(target, {"version": 2})

    assert json.loads(target.read_text(encoding="utf-8")) == {"version": 1}
    assert _mode(target) == 0o600
    assert not list(isolated_home.glob(f".{target.name}.*.tmp"))


def test_corrupt_json_is_quarantined_and_restored_from_bak(isolated_home):
    memory.add_task("First task", due_date="2099-01-01")
    memory.add_task("Second task", due_date="2099-01-02")

    bak = config.backup_path(memory.TASKS_FILE)
    corrupt = config.corrupt_path(memory.TASKS_FILE)
    assert bak.exists()
    assert _mode(bak) == 0o600

    corrupt_content = "{not valid json"
    config.atomic_write_text(memory.TASKS_FILE, corrupt_content)
    memory.invalidate_cache()

    # SQLite is now the source of truth for tasks: corrupting the vestigial
    # JSON file must not lose task data.
    recovered = memory.load_tasks()
    assert [task["title"] for task in recovered] == ["First task", "Second task"]

    # The config-level quarantine + .bak restore path still works on the
    # vestigial file itself.
    config.recover_json_file(memory.TASKS_FILE)
    corrupt = config.corrupt_path(memory.TASKS_FILE)
    assert corrupt.exists()
    assert corrupt.read_text(encoding="utf-8") == corrupt_content
    assert _mode(corrupt) == 0o600
    assert json.loads(memory.TASKS_FILE.read_text(encoding="utf-8")) == json.loads(bak.read_text(encoding="utf-8"))
    assert _mode(memory.TASKS_FILE) == 0o600


def test_corrupt_json_without_backup_is_quarantined(isolated_home):
    orphan = isolated_home / "orphan.json"
    config.atomic_write_text(orphan, "{broken")

    assert config.recover_json_file(orphan) is None

    assert not orphan.exists()
    corrupt = config.corrupt_path(orphan)
    assert corrupt.exists()
    assert corrupt.read_text(encoding="utf-8") == "{broken"
    assert _mode(corrupt) == 0o600


def test_private_directory_is_0700_and_files_are_0600(isolated_home):
    config.save(config.load())
    memory.add_task("Permission check", due_date="2099-01-01")
    memory.add_task("Second task", due_date="2099-01-02")

    assert _mode(config.CONFIG_DIR) == 0o700
    private_files = [
        config.CONFIG_FILE,
        memory.TASKS_FILE,
        memory.PROFILE_FILE,
        memory.LOGS_FILE,
        memory.EVENTS_FILE,
        memory.ACTIVITY_FILE,
        config.backup_path(memory.TASKS_FILE),
    ]
    for path in private_files:
        assert path.exists(), path
        assert _mode(path) == 0o600, path


def test_completion_is_durable_and_recurring_is_guarded(isolated_home):
    """Phase 0b: completed_at persists; stale recurring templates are guarded."""
    t = memory.add_task("Durability check", due_date="2099-01-01")
    assert len(t["id"]) == 8  # normalized short ids
    assert len(memory.pending_tasks()) == 1

    assert memory.complete_task("Durability check").startswith("Task")
    assert db.get_task_by_id(t["id"])["status"] == "completed"
    assert db.get_task_by_id(t["id"])["completed_at"]
    assert memory.pending_tasks() == []
    assert len(memory.get_context_snapshot()["pending_tasks"]) == 0

    assert "pending" in memory.toggle_task(t["id"])
    assert db.get_task_by_id(t["id"])["status"] == "pending"
    assert db.get_task_by_id(t["id"])["completed_at"] is None

    # A long-stale daily template rolls forward in place to its first future
    # occurrence; a second run is a no-op (no cascade of backdated copies).
    old = db.add_task("Old daily", "2000-01-01", None, recurring="daily")
    advanced = db.generate_recurring_tasks()
    assert len(advanced) == 1
    assert advanced[0]["id"] == old["id"]
    assert advanced[0]["due_date"] >= "2026-01-01"
    assert db.generate_recurring_tasks() == []
    assert len(db.get_all_tasks()) == 2


def test_daily_plans_persist_and_roundtrip(isolated_home):
    assert memory.load_daily_plan("1999-01-01") is None
    memory.save_daily_plan(
        "2026-12-21", {"plan": "1. Focus", "items": ["Focus"], "source": "template"}
    )
    got = memory.load_daily_plan("2026-12-21")
    assert got["plan"] == "1. Focus"
    assert got["source"] == "template"
    assert memory.load_daily_plan("1999-01-01") is None
    assert "daily_plan" in memory.get_context_snapshot()


def test_add_dated_plan_stores_in_profile_and_dedupes(isolated_home):
    plan = memory.add_dated_plan("Exam prep", "2026-12-22")
    assert plan and plan["title"] == "Exam prep"
    assert memory.add_dated_plan("", "2026-12-22") is None
    assert len(memory.load_profile().get("plans", [])) == 1
    # Case-insensitive duplicate on the same date is not stored twice.
    memory.add_dated_plan("exam prep", "2026-12-22")
    assert len(memory.load_profile().get("plans", [])) == 1
    memory.add_dated_plan("Lab report", "2026-12-22")
    assert len(memory.load_profile().get("plans", [])) == 2


def test_completed_task_titles_reads_logs(isolated_home):
    today = datetime.now().strftime("%Y-%m-%d")
    memory.log_activity("task-complete", "Study math")
    memory.log_activity("pomodoro-start", "focus")
    assert memory.completed_task_titles(today) == ["Study math"]
    assert memory.completed_task_titles("1999-01-01") == []
