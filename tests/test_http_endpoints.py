"""End-to-end checks for the split local HTTP server."""
from __future__ import annotations

import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aethercli import config, db, memory, runtime


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    data_dir = tmp_path / ".aether-cli"
    monkeypatch.setattr(config, "CONFIG_DIR", data_dir)
    monkeypatch.setattr(config, "CONFIG_FILE", data_dir / "config.json")
    monkeypatch.setattr(config, "_HARDENED_DIRS", set())
    monkeypatch.setattr(config, "_CONFIG_CACHE", None)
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


@pytest.fixture
def running_server(isolated_home, monkeypatch):
    cfg = config.load()

    def fake_resolve(current_cfg=None, timeout=2.5):
        return (dict(current_cfg or cfg), [], False)

    monkeypatch.setattr(config, "resolve_runtime_model", fake_resolve)
    monkeypatch.setattr(
        runtime.ollama_setup,
        "detect",
        lambda host=None: {"ready": True, "setup_model": config.FAST_MODEL},
    )
    monkeypatch.setattr(runtime.agent, "set_host", lambda *args, **kwargs: None)
    monkeypatch.setattr(config, "fetch_installed_models", lambda *args, **kwargs: [])

    app_runtime = runtime.AppRuntime(initial_checkin=False, auto_bootstrap=False)
    server: ThreadingHTTPServer = runtime.create_server(app_runtime)
    host, port = server.server_address
    base_url = f"http://{host}:{port}"
    token = app_runtime.auth_token

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield {
            "base_url": base_url,
            "token": token,
            "runtime": app_runtime,
        }
    finally:
        app_runtime.shutdown_event.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=1.0)


def _headers(token: str, *, json_body: bool = False) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {token}"}
    if json_body:
        headers["Content-Type"] = "application/json"
    return headers


def test_state_endpoint_is_reachable(running_server):
    resp = requests.get(
        f"{running_server['base_url']}/api/state",
        headers=_headers(running_server["token"]),
        timeout=2.0,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "config" in body
    assert "tasks" in body
    assert "workflow" in body


def test_tasks_endpoint_adds_task(running_server):
    base = running_server["base_url"]
    token = running_server["token"]

    add_resp = requests.post(
        f"{base}/api/tasks",
        json={"title": "HTTP endpoint smoke test"},
        headers=_headers(token, json_body=True),
        timeout=2.0,
    )
    assert add_resp.status_code == 200
    task_payload = add_resp.json()
    assert task_payload["task"]["title"] == "HTTP endpoint smoke test"
    assert task_payload["state"]["tasks"]


def test_settings_endpoint_updates_checkin(running_server):
    base = running_server["base_url"]
    token = running_server["token"]

    resp = requests.post(
        f"{base}/api/settings",
        json={"checkin_minutes": 42},
        headers=_headers(token, json_body=True),
        timeout=2.0,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert body["state"]["config"]["checkin_minutes"] == 42


def test_unauthorized_request_is_rejected(running_server):
    base = running_server["base_url"]
    resp = requests.get(f"{base}/api/state", timeout=2.0)
    assert resp.status_code == 401
    assert "error" in resp.json()


def test_plan_endpoint_serves_cached_and_template_fallback(running_server, monkeypatch):
    base = running_server["base_url"]
    token = running_server["token"]
    rt = running_server["runtime"]

    # Let the startup plan thread settle so its "Light day" write can't race.
    while rt._plan_thread_running:
        time.sleep(0.01)

    # GET is cache-only: no LLM involved, 200 either way.
    get1 = requests.get(f"{base}/api/plan", headers=_headers(token), timeout=2.0)
    assert get1.status_code == 200
    assert "date" in get1.json()

    # Seed work, then regenerate with the LLM path disabled: the
    # offline template fallback must win and include the new task.
    requests.post(
        f"{base}/api/tasks",
        json={"title": "Plan input task"},
        headers=_headers(token, json_body=True),
        timeout=2.0,
    )

    def boom(*args, **kwargs):
        raise RuntimeError("no LLM in tests")

    monkeypatch.setattr(runtime.agent, "_client_chat", boom)
    post = requests.post(
        f"{base}/api/plan",
        json={"regenerate": True},
        headers=_headers(token, json_body=True),
        timeout=2.0,
    )
    assert post.status_code == 200
    plan = post.json()["plan"]
    assert plan["source"] == "template"
    assert "Plan input task" in plan["plan"]
    assert plan["items"]

    # The regenerated plan is now persisted: GET returns it with no LLM.
    get2 = requests.get(f"{base}/api/plan", headers=_headers(token), timeout=2.0)
    assert get2.json()["plan"]["source"] == "template"
