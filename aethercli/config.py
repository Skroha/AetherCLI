"""Configuration store for AetherCLI.

Everything lives in ~/.aether-cli/ so the app folder stays fully portable.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

CONFIG_DIR = Path.home() / ".aether-cli"
CONFIG_FILE = CONFIG_DIR / "config.json"
DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_USER_NAME = "Rohan"
DEFAULT_LANGUAGE = "Auto"
DEFAULT_CHECKIN_MINUTES = 30

# Preferred lightweight/fast local models in priority order for auto-detection.
PREFERRED_MODELS = (
    "qwen2.5:3b",
    "qwen3:8b",
    "llama3.2",
    "qwen2.5",
    "qwen3",
    "llama3.1",
    "mistral",
)

# Models that reliably support Ollama tool-calling — highlighted in onboarding.
RECOMMENDED_MODELS = ("qwen2.5:3b", "qwen3", "llama3.2", "llama3.1", "mistral")


def ensure_dirs() -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)


def is_configured() -> bool:
    """True once onboarding has completed at least once."""
    if not CONFIG_FILE.exists():
        return False
    try:
        return bool(json.loads(CONFIG_FILE.read_text()).get("onboarded"))
    except json.JSONDecodeError:
        return False


def _normalize_checkin(value: object) -> int:
    if value is False or value is None:
        return 0
    try:
        mins = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return DEFAULT_CHECKIN_MINUTES
    return max(0, mins)


def load() -> dict:
    ensure_dirs()
    if CONFIG_FILE.exists():
        try:
            data = json.loads(CONFIG_FILE.read_text())
            if isinstance(data, dict) and data:
                data.setdefault("host", DEFAULT_HOST)
                data.setdefault("model", DEFAULT_MODEL)
                data.setdefault("user_name", "")
                data.setdefault("language", DEFAULT_LANGUAGE)
                data.setdefault("autostart", False)
                if "checkin_minutes" not in data:
                    data["checkin_minutes"] = DEFAULT_CHECKIN_MINUTES
                else:
                    data["checkin_minutes"] = _normalize_checkin(data["checkin_minutes"])
                return data
        except json.JSONDecodeError:
            pass
    return {
        "host": DEFAULT_HOST,
        "model": DEFAULT_MODEL,
        "user_name": "",
        "language": DEFAULT_LANGUAGE,
        "autostart": False,
        "checkin_minutes": DEFAULT_CHECKIN_MINUTES,
    }


def save(cfg: dict) -> None:
    ensure_dirs()
    cfg["autostart"] = bool(cfg.get("autostart", False))
    if "checkin_minutes" in cfg:
        cfg["checkin_minutes"] = _normalize_checkin(cfg["checkin_minutes"])
    else:
        cfg["checkin_minutes"] = DEFAULT_CHECKIN_MINUTES
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))


def set_checkin_minutes(minutes: int) -> int:
    """Persist check-in interval in minutes (0 disables proactive check-ins)."""
    cfg = load()
    val = _normalize_checkin(minutes)
    cfg["checkin_minutes"] = val
    save(cfg)
    return val


def get_agent_config() -> dict:
    """Return what agent.py needs: host, model, user_name, language, checkin_minutes."""
    cfg = load()
    raw_name = (cfg.get("user_name") or "").strip()
    user_name = DEFAULT_USER_NAME if raw_name in ("", "Friend", "Aether") else raw_name
    return {
        "host": cfg.get("host", DEFAULT_HOST),
        "model": cfg.get("model", DEFAULT_MODEL),
        "user_name": user_name,
        "language": cfg.get("language", DEFAULT_LANGUAGE),
        "checkin_minutes": cfg.get("checkin_minutes", DEFAULT_CHECKIN_MINUTES),
    }


# ---------------------------------------------------------------------------
# Portable local Ollama model detection
# ---------------------------------------------------------------------------
def fetch_installed_models(host: str | None = None, timeout: float = 2.5) -> list[str]:
    """Query local Ollama `/api/tags` and return installed model names."""
    base = (host or DEFAULT_HOST).rstrip("/")
    url = f"{base}/api/tags"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = payload.get("models") or []
        names: list[str] = []
        for item in models:
            if isinstance(item, dict):
                name = (item.get("name") or item.get("model") or "").strip()
                if name and name not in names:
                    names.append(name)
        return names
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError):
        return []


def _model_rank(name: str) -> tuple[int, int]:
    low = name.lower()
    for idx, pref in enumerate(PREFERRED_MODELS):
        p = pref.lower()
        if low == p:
            return (0, idx)
        if low.startswith(p):
            return (1, idx)
    return (2, 0)


def order_models(installed: list[str]) -> list[str]:
    """Sort installed models so fast, recommended models appear first."""
    return sorted(installed, key=_model_rank)


def pick_best_model(installed: list[str]) -> str | None:
    """Choose the best available local model from `installed`."""
    if not installed:
        return None
    return order_models(installed)[0]


def resolve_runtime_model(cfg: dict | None = None, timeout: float = 2.5) -> tuple[dict, list[str], bool]:
    """Ensure `cfg['model']` points to an installed local Ollama model when available.

    Returns (updated_cfg, installed_models, changed).
    """
    current_cfg = dict(cfg) if cfg is not None else load()
    host = current_cfg.get("host", DEFAULT_HOST)
    installed = fetch_installed_models(host, timeout=timeout)
    if not installed:
        return current_cfg, [], False

    current_model = (current_cfg.get("model") or "").strip()
    onboarded = bool(current_cfg.get("onboarded"))
    best = pick_best_model(installed)
    changed = False

    if best and (not current_model or current_model not in installed):
        current_cfg["model"] = best
        changed = True
    elif best and not onboarded and current_model != best:
        current_cfg["model"] = best
        changed = True

    if changed:
        save(current_cfg)

    return current_cfg, installed, changed
