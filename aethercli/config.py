"""Configuration store for AetherCLI.

Everything lives in ~/.aether-cli/ so the app folder stays fully portable.
"""
from __future__ import annotations

import copy
import json
import os
import platform
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

CONFIG_DIR = Path.home() / ".aether-cli"
CONFIG_FILE = CONFIG_DIR / "config.json"
DEFAULT_HOST = "http://localhost:11434"
FAST_MODEL = "qwen2.5:1.5b"
DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_USER_NAME = ""
DEFAULT_LANGUAGE = "Auto"
DEFAULT_CHECKIN_MINUTES = 30

# Preferred lightweight/fast local models in priority order for auto-detection.
PREFERRED_MODELS = (
    "qwen2.5:3b",
    "qwen2.5:1.5b",
    "llama3.2:1b",
    "llama3.2",
    "qwen3:8b",
    "qwen2.5",
    "qwen3",
    "llama3.1",
    "mistral",
)

# Models that reliably support Ollama tool-calling — highlighted in onboarding.
RECOMMENDED_MODELS = ("qwen2.5:3b", "qwen2.5:1.5b", "qwen3", "llama3.2", "llama3.1", "mistral")


DIR_MODE = 0o700
FILE_MODE = 0o600
# Only these private files inside CONFIG_DIR are permission-hardened to 0600.
_PRIVATE_FILE_SUFFIXES = (".json", ".json.bak", ".json.corrupt", ".pid")
_HARDENED_DIRS: set[str] = set()

# mtime/size-keyed cache so config.load() does not hit disk/JSON parse on every request.
_CONFIG_CACHE_LOCK = threading.RLock()
_CONFIG_CACHE: tuple[tuple[str, int, int], dict] | None = None


def _config_stat_key(path: Path) -> tuple[str, int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (str(path), st.st_mtime_ns, st.st_size)


def _invalidate_config_cache() -> None:
    global _CONFIG_CACHE
    with _CONFIG_CACHE_LOCK:
        _CONFIG_CACHE = None


def _cache_config(data: dict, key: tuple[str, int, int] | None) -> None:
    global _CONFIG_CACHE
    if key is None:
        _invalidate_config_cache()
        return
    with _CONFIG_CACHE_LOCK:
        _CONFIG_CACHE = (key, copy.deepcopy(data))


def _chmod_quiet(path: Path, mode: int) -> None:
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def ensure_dirs() -> None:
    """Create the private data directory (0700) and harden its private files (0600)."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    _chmod_quiet(CONFIG_DIR, DIR_MODE)
    key = str(CONFIG_DIR)
    if key in _HARDENED_DIRS:
        return
    try:
        entries = list(CONFIG_DIR.iterdir())
    except OSError:
        entries = []
    for entry in entries:
        if entry.is_file() and entry.name.endswith(_PRIVATE_FILE_SUFFIXES):
            _chmod_quiet(entry, FILE_MODE)
    _HARDENED_DIRS.add(key)


# ---------------------------------------------------------------------------
# Atomic JSON persistence helpers (private 0600 files + corruption recovery)
# ---------------------------------------------------------------------------
def _fsync_dir(directory: Path) -> None:
    """Best-effort fsync of the parent directory so a rename is durable."""
    try:
        fd = os.open(str(directory), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_text(path: Path, text: str) -> None:
    """Write text via temp file + fsync + os.replace, with 0600 permissions."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, FILE_MODE)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    _chmod_quiet(path, FILE_MODE)
    _fsync_dir(path.parent)


def atomic_write_json(path: Path, data: object, indent: int = 2) -> None:
    atomic_write_text(path, json.dumps(data, indent=indent, ensure_ascii=False))


def backup_path(path: Path) -> Path:
    return path.with_name(path.name + ".bak")


def corrupt_path(path: Path) -> Path:
    return path.with_name(path.name + ".corrupt")


def backup_if_valid(path: Path) -> None:
    """Keep the last valid copy as <name>.bak; quarantine corrupt content as .corrupt.

    Called right before overwriting a file so .bak always holds parseable JSON.
    """
    path = Path(path)
    if not path.exists():
        return
    try:
        raw = path.read_text(encoding="utf-8")
        json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        try:
            os.replace(path, corrupt_path(path))
        except OSError:
            pass
        return
    try:
        atomic_write_text(backup_path(path), raw)
    except OSError:
        pass


def recover_json_file(path: Path) -> object | None:
    """Quarantine a corrupt JSON file as <name>.corrupt, then restore from .bak if valid.

    Returns the restored data, or None when no valid backup exists.
    """
    path = Path(path)
    if path.exists():
        try:
            os.replace(path, corrupt_path(path))
        except OSError:
            pass
    bak = backup_path(path)
    try:
        raw = bak.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    try:
        atomic_write_text(path, raw)
        _chmod_quiet(bak, FILE_MODE)
    except OSError:
        return None
    return data


def is_configured() -> bool:
    """True once onboarding has completed at least once."""
    if not CONFIG_FILE.exists():
        return False
    try:
        data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        return bool(data.get("onboarded")) if isinstance(data, dict) else False
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False


def _normalize_checkin(value: object) -> int:
    if value is False or value is None:
        return 0
    try:
        mins = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return DEFAULT_CHECKIN_MINUTES
    return max(0, mins)


def _with_config_defaults(data: dict) -> dict:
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


def load() -> dict:
    ensure_dirs()
    path = CONFIG_FILE
    key = _config_stat_key(path)
    if key is not None:
        with _CONFIG_CACHE_LOCK:
            cached = _CONFIG_CACHE
            if cached is not None and cached[0] == key:
                return copy.deepcopy(cached[1])

    if key is not None:
        try:
            data: object = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            # Corrupt config: quarantine as config.json.corrupt, restore from .bak if valid.
            data = recover_json_file(path)
            key = _config_stat_key(path)
        except OSError:
            data = None
        if isinstance(data, dict) and data:
            normalized = _with_config_defaults(data)
            _cache_config(normalized, key)
            return normalized

    return _with_config_defaults({})


def save(cfg: dict) -> None:
    ensure_dirs()
    cfg["autostart"] = bool(cfg.get("autostart", False))
    if "checkin_minutes" in cfg:
        cfg["checkin_minutes"] = _normalize_checkin(cfg["checkin_minutes"])
    else:
        cfg["checkin_minutes"] = DEFAULT_CHECKIN_MINUTES
    backup_if_valid(CONFIG_FILE)
    atomic_write_json(CONFIG_FILE, cfg)
    _invalidate_config_cache()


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
    user_name = "" if raw_name in ("Friend", "Aether") else raw_name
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
def is_ollama_online(host: str | None = None, timeout: float = 0.8) -> bool:
    """Return True when the Ollama HTTP API responds on /api/tags."""
    base = (host or DEFAULT_HOST).rstrip("/")
    try:
        req = urllib.request.Request(f"{base}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 200
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False


def _find_ollama_binary() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    for candidate in ("/usr/local/bin/ollama", "/usr/bin/ollama", str(Path.home() / ".local" / "bin" / "ollama")):
        if Path(candidate).exists():
            return candidate
    return None


def ensure_ollama_running(host: str | None = None, wait_seconds: float = 4.0) -> bool:
    """Silently start `ollama serve` in the background if localhost Ollama is offline."""
    target = (host or DEFAULT_HOST).strip()
    if is_ollama_online(target, timeout=0.8):
        return True
    if not any(h in target for h in ("localhost", "127.0.0.1", "0.0.0.0")):
        return False

    ollama_bin = _find_ollama_binary()
    if not ollama_bin:
        return False

    kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if platform.system() == "Windows":
        kwargs["creationflags"] = 0x00000008 | 0x00000200
    else:
        kwargs["start_new_session"] = True

    try:
        subprocess.Popen([ollama_bin, "serve"], **kwargs)
    except OSError:
        return False

    deadline = time.monotonic() + max(0.5, wait_seconds)
    while time.monotonic() < deadline:
        if is_ollama_online(target, timeout=0.5):
            return True
        time.sleep(0.25)
    return False


def has_model_installed(installed: list[str], model_name: str = FAST_MODEL) -> bool:
    target = model_name.lower()
    return any(m.lower() == target or m.lower().startswith(f"{target}-") for m in installed)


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

    if best and (
        not current_model
        or current_model not in installed
        or (not onboarded and current_model != best)
    ):
        current_cfg["model"] = best
        changed = True

    if changed:
        save(current_cfg)

    return current_cfg, installed, changed
