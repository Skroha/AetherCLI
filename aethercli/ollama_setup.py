"""First-run Ollama & small-model setup.

Detects whether the local Ollama server and a lightweight model are ready, and
(after explicit user permission) installs/starts Ollama and pulls the model in
the background with live progress. 100% offline-first: the UI never blocks on
any of it, and no download starts without the user granting permission.
"""
from __future__ import annotations

import json
import threading
import urllib.request

from . import config

# Default lightweight model to provision on first run (~1.9 GB).
SETUP_MODEL = config.DEFAULT_MODEL  # "qwen2.5:3b"
SETUP_MODEL_SIZE_LABEL = "1.9 GB"

# Ollama's official one-line installer (requires sudo on Linux).
INSTALL_COMMAND = "curl -fsSL https://ollama.com/install.sh | sh"


def _setup_dismissed() -> bool:
    try:
        return bool(config.load().get("setup_dismissed"))
    except Exception:  # noqa: BLE001
        return False


def _set_dismissed(value: bool) -> None:
    cfg = config.load()
    cfg["setup_dismissed"] = bool(value)
    config.save(cfg)


def detect(host: str | None = None, timeout: float = 1.0) -> dict:
    """Snapshot local-AI readiness. Never installs or downloads anything."""
    target = (host or config.DEFAULT_HOST).rstrip("/")
    binary = config._find_ollama_binary()
    server_online = config.is_ollama_online(target, timeout=timeout)
    installed = config.fetch_installed_models(target, timeout=1.5) if server_online else []
    model_present = bool(installed)
    dismissed = _setup_dismissed()
    ready = model_present and server_online
    # Prompt only on a true first run (no model) that the user hasn't dismissed.
    needs_permission = (not model_present) and not dismissed
    return {
        "host": target,
        "ollama_installed": bool(binary),
        "ollama_bin": binary or "",
        "server_running": bool(server_online),
        "model_present": model_present,
        "setup_model": SETUP_MODEL,
        "setup_model_size": SETUP_MODEL_SIZE_LABEL,
        "install_command": INSTALL_COMMAND,
        "ready": ready,
        "needs_permission": needs_permission,
        "dismissed": dismissed,
    }


def ensure_ollama_ready(host: str | None = None, wait_seconds: float = 5.0) -> dict:
    """Best-effort: confirm the Ollama server is up, starting it if needed.

    If the binary is missing we cannot auto-install on Linux (needs sudo), so we
    surface the command for the user to run, rather than blocking.
    """
    target = (host or config.DEFAULT_HOST).rstrip("/")
    if not config._find_ollama_binary():
        return {
            "ok": False,
            "stage": "install",
            "needs_sudo": True,
            "command": INSTALL_COMMAND,
            "detail": "Ollama isn't installed. Run the command shown in a terminal (it will ask for your password), then click Retry.",
        }
    if not config.is_ollama_online(target, timeout=0.8):
        started = config.ensure_ollama_running(target, wait_seconds=wait_seconds)
    else:
        started = True
    online = bool(started) or config.is_ollama_online(target, timeout=0.8)
    return {
        "ok": online,
        "stage": "serve",
        "server_running": online,
        "detail": "Ollama server is running." if online
                  else "Couldn't reach the Ollama server. Make sure Ollama is running, then Retry.",
    }


def _activate_model(model: str, host: str) -> None:
    """Point the runtime + saved preference at the freshly downloaded model."""
    from . import agent

    agent.set_fast_model(model)
    cfg = config.load()
    cfg["model"] = model
    cfg.setdefault("host", host)
    config.save(cfg)
    agent.set_host(cfg.get("host", config.DEFAULT_HOST), cfg.get("language"), fast_model=model)


def run_setup(host: str, model: str, on_progress) -> dict:
    """Run install->serve->pull. Call this from a background thread.

    `on_progress(percent:int, status:str)` is invoked as work advances; status
    is "downloading"/"done"/"error: ...". Returns a result dict.
    """
    target = (host or config.DEFAULT_HOST).rstrip("/")

    ready = ensure_ollama_ready(target)
    if not ready.get("ok"):
        on_progress(0, f"error: {ready.get('detail', 'Ollama not ready.')}")
        return {"ok": False, "stage": ready.get("stage", "install"), **ready}

    url = f"{target}/api/pull"
    payload = json.dumps({"name": model, "stream": True}).encode("utf-8")
    req = urllib.request.Request(url, data=payload,
                                 headers={"Content-Type": "application/json"}, method="POST")
    on_progress(0, "downloading")
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    evt = json.loads(line)
                except json.JSONDecodeError:
                    continue
                total = int(evt.get("total") or 0)
                done = int(evt.get("completed") or 0)
                status = str(evt.get("status") or "downloading")
                pct = int(done * 100 / total) if total else 0
                on_progress(max(0, min(100, pct)), "done" if status in ("success", "") else status)

        refreshed = config.fetch_installed_models(target, timeout=2.0)
        if config.has_model_installed(refreshed, model):
            _activate_model(model, target)
            _set_dismissed(False)
            on_progress(100, "done")
            return {"ok": True, "model": model, "stage": "done"}
        on_progress(100, "error: model not verified after pull.")
        return {"ok": False, "stage": "verify", "detail": "Pull finished but the model was not found."}
    except Exception as exc:  # noqa: BLE001
        on_progress(0, f"error: {exc}")
        return {"ok": False, "stage": "pull", "detail": str(exc)}


def start_background(host: str, model: str, on_progress) -> None:
    """Fire `run_setup` in a daemon thread (non-blocking for the UI)."""
    threading.Thread(target=lambda: run_setup(host, model, on_progress),
                     daemon=True).start()
