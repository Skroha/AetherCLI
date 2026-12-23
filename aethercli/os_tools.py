"""Cross-platform OS navigation & system control for AetherCLI.

Every function here is exposed to the Ollama model as a tool. Behavior adapts
automatically to Linux (notify-send / xdg-open / autostart .desktop) and
Windows (PowerShell toast / os.startfile / Startup folder batch).
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import memory

IS_LINUX = platform.system() == "Linux"
IS_WINDOWS = platform.system() == "Windows"

# friendly name -> candidate launchers (first found wins)
APP_MAP = {
    "vivaldi": ["vivaldi-stable", "vivaldi"],
    "chrome": ["google-chrome", "google-chrome-stable", "chrome"],
    "firefox": ["firefox", "firefox-bin"],
    "code": ["code", "codium"],
    "vscode": ["code", "codium"],
    "intellij": ["intellij-idea-ultimate", "idea", "IntelliJ IDEA Ultimate"],
    "idea": ["intellij-idea-ultimate", "idea", "IntelliJ IDEA Ultimate"],
    "intellij-idea-ultimate": ["intellij-idea-ultimate", "idea", "IntelliJ IDEA Ultimate"],
    "pycharm": ["pycharm64", "pycharm", "PyCharm"],
    "files": ["nautilus", "nemo", "thunar", "dolphin"],
    "nautilus": ["nautilus", "nemo"],
    "terminal": ["gnome-terminal", "xfce4-terminal", "konsole", "xterm"],
    "settings": ["gnome-control-center", "system-settings"],
}

SEARCH_DIRS = [
    Path.home() / "Documents",
    Path.home() / "Downloads",
    Path.home() / "Desktop",
    Path.home() / "Projects",
    Path.home() / "Music",
    Path.home() / "Videos",
]

_SAFE_APP_NAME_RE = re.compile(r"^[A-Za-z0-9._+\-]+$")
_SKIP_SEARCH_DIRS = {".git", "node_modules", "venv", ".venv", "__pycache__"}
_WINDOWS_APP_ALIASES = {
    "vivaldi": "Vivaldi",
    "chrome": "chrome",
    "firefox": "firefox",
    "code": "code",
    "vscode": "code",
    "idea": "idea64",
    "intellij": "idea64",
    "intellij-idea-ultimate": "idea64",
    "pycharm": "pycharm64",
    "files": "explorer",
    "terminal": "wt",
}


# ---------------------------------------------------------------------------
# app launching
# ---------------------------------------------------------------------------
def _find_launcher(app_name: str) -> str | None:
    keys = APP_MAP.get(app_name.lower(), [app_name])
    for candidate in keys:
        found = shutil.which(candidate)
        if found:
            return found
    extra = [Path.home() / ".local" / "bin", Path("/snap/bin"),
             Path("/opt") / "JetBrains", Path.home() / "Applications"]
    for base in extra:
        if not base.exists():
            continue
        for candidate in keys:
            direct = base / candidate
            if direct.exists():
                return str(direct)
        # JetBrains apps ship bin/<name>.sh one level down
        for sub in base.iterdir():
            if sub.is_dir():
                for candidate in keys:
                    match = sub / "bin" / f"{candidate}.sh"
                    if match.exists():
                        return str(match)
    return None


def open_app(app_name: str) -> str:
    """Smart cross-platform launcher for browsers, IDEs, file managers, terminals."""
    name = (app_name or "").strip()
    if not name:
        return "No application name given."

    if IS_WINDOWS:
        aliases = {
            "vivaldi": "Vivaldi", "chrome": "chrome", "firefox": "firefox",
            "code": "code", "vscode": "code", "idea": "idea64", "intellij": "idea64",
            "intellij-idea-ultimate": "idea64", "pycharm": "pycharm64",
            "files": "explorer", "terminal": "wt",
        }
        target = aliases.get(name.lower(), name)
        try:
            os.startfile(target)  # type: ignore[attr-defined]
            return f"Opened {target}."
        except Exception as exc:  # noqa: BLE001
            return f"Could not open '{name}' on Windows: {exc}"

    exe = _find_launcher(name)
    if exe is None:
        return f"Could not find a launcher for '{name}' " \
               f"(tried: {', '.join(APP_MAP.get(name.lower(), [name]))})."
    try:
        subprocess.Popen([exe], start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        memory.log_activity("open-app", name)
        return f"Opened '{name}' via {Path(exe).name}."
    except Exception as exc:  # noqa: BLE001
        return f"Failed to open '{name}': {exc}"


def find_and_open_file(path_or_keyword: str) -> str:
    """Search common user folders and open the first match with OS defaults."""
    key = (path_or_keyword or "").strip()
    if not key:
        return "No path or keyword given."
    direct = Path(key).expanduser()
    target: Path | None = direct if direct.exists() else None
    if target is None:
        for base in SEARCH_DIRS:
            if not base.exists():
                continue
            matches = sorted(base.rglob(f"*{key}*"))
            if matches:
                target = matches[0]
                break
    if target is None:
        searched = ", ".join(str(b) for b in SEARCH_DIRS if b.exists())
        return (f"No file matched '{key}' in: {searched or '(no standard folders found)'}.")

    if IS_WINDOWS:
        os.startfile(str(target))  # type: ignore[attr-defined]
    else:
        opener = "xdg-open" if target.is_file() else \
            ("nautilus" if shutil.which("nautilus") else "xdg-open")
        subprocess.Popen([opener, str(target)], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    memory.log_activity("open-file", str(target))
    return f"Opened {target}."


def _open_local_path(target: Path) -> dict[str, Any]:
    """Open an existing local file or directory with the OS default handler."""
    resolved = target.resolve()
    try:
        if IS_WINDOWS:
            os.startfile(str(resolved))  # type: ignore[attr-defined]
        elif platform.system() == "Darwin":
            opener = shutil.which("open")
            if not opener:
                return {"status": "error", "reason": "'open' command not available."}
            subprocess.Popen(
                [opener, str(resolved)],
                start_new_session=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                shell=False,
            )
        else:
            if resolved.is_file():
                opener = shutil.which("xdg-open")
            else:
                opener = shutil.which("xdg-open") or shutil.which("nautilus")
            if not opener:
                return {"status": "error", "reason": "xdg-open is not available on this system."}
            subprocess.Popen(
                [opener, str(resolved)],
                start_new_session=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                shell=False,
            )
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "reason": f"Failed to open '{resolved}': {exc}"}

    try:
        memory.log_activity("open-file", str(resolved))
    except Exception:  # noqa: BLE001
        pass
    return {"status": "ok", "opened": str(resolved)}


def _launch_app_safe(name: str) -> dict[str, Any]:
    """Launch a resolved desktop application without invoking a shell."""
    low = name.lower()
    if IS_WINDOWS:
        alias = _WINDOWS_APP_ALIASES.get(low)
        exe = alias or shutil.which(name)
        if not exe:
            return {"status": "error", "reason": f"Could not find application '{name}'."}
        try:
            os.startfile(exe)  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001
            return {"status": "error", "reason": f"Failed to open '{name}': {exc}"}
        try:
            memory.log_activity("open-app", name)
        except Exception:  # noqa: BLE001
            pass
        return {"status": "ok", "opened": str(exe)}

    exe = _find_launcher(name)
    if not exe:
        return {"status": "error", "reason": f"Could not find launcher for '{name}'."}
    try:
        subprocess.Popen(
            [exe],
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            shell=False,
        )
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "reason": f"Failed to open '{name}': {exc}"}
    try:
        memory.log_activity("open-app", name)
    except Exception:  # noqa: BLE001
        pass
    return {"status": "ok", "opened": str(exe)}


def _search_user_files(key: str, max_depth: int = 4) -> Path | None:
    """Case-insensitive bounded search across standard user folders."""
    needle = key.lower()
    partial_match: Path | None = None
    for base in SEARCH_DIRS:
        if not base.exists() or not base.is_dir():
            continue
        direct = base / key
        if direct.exists():
            return direct
        base_depth = len(base.parts)
        try:
            for root, dirs, files in os.walk(base):
                root_path = Path(root)
                depth = len(root_path.parts) - base_depth
                if depth >= max_depth:
                    dirs[:] = []
                else:
                    dirs[:] = sorted(
                        d for d in dirs if not d.startswith(".") and d not in _SKIP_SEARCH_DIRS
                    )
                for entry_name in sorted(files) + sorted(dirs):
                    low = entry_name.lower()
                    if low == needle or Path(entry_name).stem.lower() == needle:
                        return root_path / entry_name
                    if partial_match is None and needle in low:
                        partial_match = root_path / entry_name
        except OSError:
            continue
    return partial_match


def open_file_or_app(target: str) -> dict[str, Any]:
    """Safely resolve and open a local file/directory or desktop app."""
    if not isinstance(target, str):
        return {"status": "error", "reason": "target must be a string."}
    key = target.strip()
    if not key:
        return {"status": "error", "reason": "No file or application target provided."}
    if any(ch in key for ch in ("\x00", "\n", "\r")):
        return {"status": "error", "reason": "Invalid control characters in target."}

    try:
        looks_like_path = (
            key.startswith(("~", "/", "./", "../"))
            or "/" in key
            or "\\" in key
            or (len(key) >= 2 and key[1] == ":" and key[0].isalpha())
        )
        if looks_like_path:
            candidate = Path(key).expanduser()
            if candidate.exists():
                return _open_local_path(candidate)
            return {"status": "error", "reason": f"Path not found: {key}"}

        if key.lower() in APP_MAP:
            return _launch_app_safe(key)

        found_file = _search_user_files(key)
        if found_file is not None:
            return _open_local_path(found_file)

        if _SAFE_APP_NAME_RE.fullmatch(key):
            return _launch_app_safe(key)

        return {"status": "error", "reason": f"Could not find file or app matching '{key}'."}
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "reason": str(exc)}


def update_study_progress(
    subject: str,
    completed_topics: Any = None,
    remaining_topics: Any = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Upsert a subject's study progress in aether.db and return the updated row."""
    if not isinstance(subject, str) or not subject.strip():
        return {"status": "error", "reason": "subject is required."}
    try:
        progress = memory.upsert_study_progress(
            subject=subject,
            completed_topics=completed_topics,
            remaining_topics=remaining_topics,
            notes=notes,
        )
        return {"status": "ok", "progress": progress}
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "reason": str(exc)}


# ---------------------------------------------------------------------------
# notifications & window focus
# ---------------------------------------------------------------------------
def send_desktop_notification(title: str, body: str = "") -> str:
    title = (title or "AetherCLI").strip()
    body = (body or "").strip()
    memory.log_activity("notify", title)
    if IS_LINUX:
        if not shutil.which("notify-send"):
            return "notify-send not installed — run: sudo apt install libnotify-bin"
        cmd = ["notify-send", "-a", "AetherCLI", title]
        if body:
            cmd.append(body)
        subprocess.run(cmd, check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return f"Notification sent: {title}"
    if IS_WINDOWS:
        safe_t = title.replace('"', "").replace("'", "")
        safe_b = body.replace('"', "").replace("'", "")
        script = (
            "[void][System.Reflection.Assembly]::LoadWithPartialName('System.Windows.Forms');\n"
            "$n = New-Object System.Windows.Forms.NotifyIcon;\n"
            f'$n.Text = "{safe_t}"; $n.Visible = $true;\n'
            f'$n.BalloonTipTitle = "{safe_t}"; $n.BalloonTipText = "{safe_b}";\n'
            "$n.ShowBalloonTip(6000); Start-Sleep -Seconds 7; $n.Dispose();\n"
        )
        subprocess.run(["powershell", "-NoProfile", "-WindowStyle", "Hidden",
                        "-Command", script], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return f"Notification queued: {title}"
    if platform.system() == "Darwin" and shutil.which("osascript"):
        safe_t = title.replace('"', '\\"')
        safe_b = body.replace('"', '\\"')
        subprocess.run(
            ["osascript", "-e", f'display notification "{safe_b}" with title "{safe_t}"'],
            check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        return f"Notification sent: {title}"
    return f"(no desktop notification backend on {platform.system()}) {title}: {body}"


def focus_terminal_window(title_hint: str = "AetherCLI") -> str:
    """Best-effort bring/focus the AetherCLI terminal window to the front."""
    try:
        if IS_LINUX:
            if shutil.which("wmctrl"):
                for target in (title_hint, "gnome-terminal", "konsole", "xfce4-terminal"):
                    res = subprocess.run(
                        ["wmctrl", "-a", target],
                        check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                    if res.returncode == 0:
                        return f"Focused window via wmctrl ({target})."
            if shutil.which("xdotool"):
                for flag, pat in (("--name", title_hint), ("--class", "gnome-terminal")):
                    out = subprocess.run(
                        ["xdotool", "search", flag, pat, "windowactivate"],
                        check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                    if out.returncode == 0:
                        return f"Focused window via xdotool ({pat})."
            return "No window-focus tool (wmctrl/xdotool) available."
        if IS_WINDOWS:
            safe = title_hint.replace('"', "").replace("'", "")
            script = (
                "$ws = New-Object -ComObject WScript.Shell; "
                f"[void]$ws.AppActivate('{safe}')"
            )
            subprocess.run(
                ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", script],
                check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            return "Focused terminal via WScript.Shell."
        if platform.system() == "Darwin" and shutil.which("osascript"):
            subprocess.run(
                ["osascript", "-e", 'tell application "Terminal" to activate'],
                check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            return "Focused Terminal.app."
    except Exception as exc:  # noqa: BLE001
        return f"Focus skipped: {exc}"
    return f"Focus not supported on {platform.system()}."


def trigger_checkin_alert(title: str, body: str = "") -> str:
    """Send desktop notification and bring the terminal window forward."""
    notif = send_desktop_notification(title, body)
    focus = focus_terminal_window("AetherCLI")
    return f"{notif} | {focus}"


_DISTRACTION_TOKENS = (
    "youtube", "facebook", "instagram", "netflix", "steam", "reddit",
    "tiktok", "twitch", "prime video", "hotstar", "spotify", "discord",
    "valorant", "dota", "cs2", "minecraft", "game", "gaming", "reels",
)
_STUDY_TOKENS = (
    "visual studio code", "vscode", "code", "intellij", "pycharm", "eclipse",
    "terminal", "bash", "zsh", "pdf", "evince", "okular", "obsidian",
    "notion", "libreoffice", "jupyter", "colab", "documentation", "docs",
    "python", "java", "database", "sql",
)


def classify_window_title(title: str) -> str:
    """Classify a window title or process name into distraction, study, or neutral."""
    low = (title or "").strip().lower()
    if not low:
        return "neutral"
    if any(tok in low for tok in _DISTRACTION_TOKENS):
        return "distraction"
    if any(tok in low for tok in _STUDY_TOKENS):
        return "study"
    return "neutral"


def _scan_proc_foreground() -> str:
    """Fallback /proc scan for recognizable study or distraction GUI apps."""
    if not IS_LINUX:
        return ""
    proc_dir = Path("/proc")
    if not proc_dir.exists():
        return ""
    found_study = ""
    try:
        for entry in proc_dir.iterdir():
            if not entry.name.isdigit():
                continue
            comm_file = entry / "comm"
            if not comm_file.exists():
                continue
            try:
                name = comm_file.read_text(encoding="utf-8", errors="ignore").strip()
            except OSError:
                continue
            cat = classify_window_title(name)
            if cat == "distraction":
                return name
            if cat == "study" and not found_study:
                found_study = name
    except OSError:
        return ""
    return found_study


def get_active_activity_context() -> dict[str, str]:
    """100% offline active-window / foreground-app classifier for Ubuntu Linux."""
    title = ""
    source = "none"

    if IS_LINUX:
        if shutil.which("xdotool"):
            try:
                res = subprocess.run(
                    ["xdotool", "getactivewindow", "getwindowname"],
                    capture_output=True, text=True, timeout=1.0, check=False,
                )
                if res.returncode == 0 and res.stdout.strip():
                    title = res.stdout.strip()
                    source = "xdotool"
            except (subprocess.SubprocessError, OSError):
                pass

        if not title and shutil.which("wmctrl"):
            try:
                res = subprocess.run(
                    ["wmctrl", "-lp"],
                    capture_output=True, text=True, timeout=1.0, check=False,
                )
                if res.returncode == 0 and res.stdout.strip():
                    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
                    if lines:
                        parts = lines[-1].split(None, 4)
                        title = parts[4] if len(parts) >= 5 else lines[-1]
                        source = "wmctrl"
            except (subprocess.SubprocessError, OSError):
                pass

        if not title:
            proc_hit = _scan_proc_foreground()
            if proc_hit:
                title = proc_hit
                source = "proc"

    category = classify_window_title(title)
    return {
        "category": category,
        "title": title[:120],
        "source": source,
    }


# ---------------------------------------------------------------------------
# autostart
# ---------------------------------------------------------------------------
def _linux_desktop_path() -> Path:
    return Path.home() / ".config" / "autostart" / "aethercli.desktop"


def _python_launch_command() -> str:
    for candidate in (sys.executable,
                      shutil.which("python3"),
                      str(Path.home() / "AetherCLI" / "venv" / "bin" / "python")):
        if candidate and Path(candidate).exists():
            return candidate
    return "python3"


def _main_script_path() -> str:
    local_main = Path(__file__).resolve().parent.parent / "main.py"
    if local_main.exists():
        return str(local_main)
    return str(Path.home() / "AetherCLI" / "main.py")


def set_autostart(enabled: bool) -> str:
    """Enable/disable auto-popup on boot for this platform."""
    if IS_LINUX:
        target = _linux_desktop_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        if enabled:
            py = _python_launch_command()
            main = _main_script_path()
            icon = str(Path.home() / ".local" / "share" / "icons" / "aethercli.svg")
            target.write_text(
                "[Desktop Entry]\n"
                "Type=Application\n"
                "Name=Aether\n"
                "Comment=Local AI Personal Companion & Task Manager\n"
                f'Exec="{py}" "{main}"\n'
                f"Icon={icon}\n"
                "Terminal=false\n"
                "StartupNotify=false\n"
                "StartupWMClass=Aether\n"
                "Categories=Utility;Office;\n"
            )
            target.chmod(0o755)
            memory.log_activity("autostart", "enabled")
            return f"Autostart enabled: {target}"
        if target.exists():
            target.unlink()
        memory.log_activity("autostart", "disabled")
        return "Autostart disabled."

    if IS_WINDOWS:
        startup = Path(os.environ.get(
            "STARTUP",
            str(Path.home() / "AppData" / "Roaming" / "Microsoft" / "Windows"
                / "Start Menu" / "Programs" / "Startup")))
        bat = startup / "aethercli.cmd"
        py = _python_launch_command()
        main = _main_script_path()
        if enabled:
            startup.mkdir(parents=True, exist_ok=True)
            bat.write_text(
                "@echo off\r\n"
                "title Aether\r\n"
                f'start "" /b "{py}" "{main}"\r\n'
            )
            memory.log_activity("autostart", "enabled (windows)")
            return f"Autostart enabled: {bat}"
        if bat.exists():
            bat.unlink()
        memory.log_activity("autostart", "disabled (windows)")
        return "Autostart disabled."

    return f"Autostart not supported on {platform.system()}."


def autostart_status() -> dict:
    if IS_LINUX:
        return {"platform": "linux", "enabled": _linux_desktop_path().exists(),
                "path": str(_linux_desktop_path())}
    if IS_WINDOWS:
        bat = Path(os.environ.get("STARTUP", str(Path.home()))) / "aethercli.cmd"
        return {"platform": "windows", "enabled": bat.exists(), "path": str(bat)}
    return {"platform": platform.system().lower(), "enabled": False, "path": ""}


# ---------------------------------------------------------------------------
# tool registry (schemas + dispatch for the model)
# ---------------------------------------------------------------------------
def _fn(name: str, description: str, props: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": props,
                       "required": required}}}


def schemas() -> list[dict]:
    """Canonical 10-tool Guardian schema registry."""
    return [
        _fn(
            "add_task",
            "Add a new task. due_date is YYYY-MM-DD (defaults to today).",
            {
                "title": {"type": "string", "description": "Short task title."},
                "due_date": {"type": "string", "description": "YYYY-MM-DD or relative date (e.g. tomorrow)."},
                "notes": {"type": "string", "description": "Optional details or syllabus notes."},
            },
            ["title"],
        ),
        _fn(
            "update_task",
            "Update an existing task by 8-char id or title keyword.",
            {
                "task_id_or_keyword": {"type": "string", "description": "Task id or keyword matching title."},
                "title": {"type": "string", "description": "New task title."},
                "due_date": {"type": "string", "description": "New due date (YYYY-MM-DD or relative)."},
                "notes": {"type": "string", "description": "Updated notes."},
                "status": {"type": "string", "description": "pending or completed."},
            },
            ["task_id_or_keyword"],
        ),
        _fn(
            "complete_task",
            "Mark a task completed by 8-char id or title keyword.",
            {
                "task_id_or_keyword": {"type": "string", "description": "Task id or keyword matching title."},
            },
            ["task_id_or_keyword"],
        ),
        _fn(
            "delete_task",
            "Delete a task by 8-char id or title keyword.",
            {
                "task_id_or_keyword": {"type": "string", "description": "Task id or keyword matching title."},
            },
            ["task_id_or_keyword"],
        ),
        _fn(
            "list_tasks",
            "List tasks. filter_type: pending, completed, or all.",
            {
                "filter_type": {"type": "string", "description": "pending (default), completed, or all."},
            },
            [],
        ),
        _fn(
            "add_event",
            "Schedule an upcoming exam, class, or event with title and date/time.",
            {
                "title": {"type": "string", "description": "Exam, class, or event title."},
                "when": {"type": "string", "description": "Date and optional time (e.g. 2026-12-24 09:00 or tomorrow 9am)."},
                "notes": {"type": "string", "description": "Optional syllabus or venue notes."},
            },
            ["title", "when"],
        ),
        _fn(
            "log_user_activity",
            "Log what the user recently did (e.g. watched movie, played game, studied).",
            {
                "activity": {"type": "string", "description": "Short description of the activity."},
                "category": {"type": "string", "description": "study, work, gaming, leisure, rest, social, or general."},
            },
            ["activity"],
        ),
        _fn(
            "remember_fact",
            "Store a durable fact or preference about the user.",
            {
                "fact": {"type": "string", "description": "Concise fact or preference to remember."},
                "kind": {"type": "string", "description": "fact (default) or preference."},
            },
            ["fact"],
        ),
        _fn(
            "open_file_or_app",
            "Safely open a local file (absolute path or searched in ~/Documents, ~/Downloads, ~/Desktop, ~/Projects) or a desktop app.",
            {
                "target": {"type": "string", "description": "File path, filename/keyword, or app name (e.g. code, vivaldi, notes.pdf)."},
            },
            ["target"],
        ),
        _fn(
            "update_study_progress",
            "Create or update study progress for a subject in SQLite (completed/remaining topics and notes).",
            {
                "subject": {"type": "string", "description": "Subject name (case-insensitive unique)."},
                "completed_topics": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Topics already completed for this subject.",
                },
                "remaining_topics": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Topics still left to study for this subject.",
                },
                "notes": {"type": "string", "description": "Optional study plan or progress notes."},
            },
            ["subject"],
        ),
    ]


def execute(name: str, args: dict | str) -> dict[str, Any]:
    """Crash-proof tool dispatcher returning structured status dicts."""
    tool_name = (name or "").strip()
    try:
        if isinstance(args, str):
            raw = args.strip()
            if not raw:
                parsed_args: dict[str, Any] = {}
            else:
                loaded = json.loads(raw)
                if not isinstance(loaded, dict):
                    return {
                        "status": "error",
                        "tool": tool_name,
                        "reason": "Tool arguments must be a JSON object.",
                    }
                parsed_args = loaded
        elif args is None:
            parsed_args = {}
        elif isinstance(args, dict):
            parsed_args = args
        else:
            return {
                "status": "error",
                "tool": tool_name,
                "reason": "Tool arguments must be a dict or JSON string.",
            }

        if tool_name == "add_task":
            title = str(parsed_args.get("title") or "").strip()
            if not title:
                return {"status": "error", "tool": tool_name, "reason": "title is required."}
            task = memory.add_task(
                title,
                parsed_args.get("due_date") or None,
                parsed_args.get("notes") or "",
            )
            return {"status": "ok", "tool": tool_name, "task": task}

        if tool_name == "update_task":
            key = str(parsed_args.get("task_id_or_keyword") or "").strip()
            if not key:
                return {
                    "status": "error",
                    "tool": tool_name,
                    "reason": "task_id_or_keyword is required.",
                }
            updated = memory.update_task(
                key,
                title=parsed_args.get("title"),
                due_date=parsed_args.get("due_date"),
                notes=parsed_args.get("notes"),
                status=parsed_args.get("status"),
            )
            if updated is None:
                return {
                    "status": "error",
                    "tool": tool_name,
                    "reason": f"No task matched '{key}'.",
                }
            return {"status": "ok", "tool": tool_name, "task": updated}

        if tool_name == "complete_task":
            key = str(parsed_args.get("task_id_or_keyword") or "").strip()
            if not key:
                return {
                    "status": "error",
                    "tool": tool_name,
                    "reason": "task_id_or_keyword is required.",
                }
            msg = memory.complete_task(key)
            status = "ok" if msg.startswith("Task ") else "error"
            return {"status": status, "tool": tool_name, "message": msg}

        if tool_name == "delete_task":
            key = str(parsed_args.get("task_id_or_keyword") or "").strip()
            if not key:
                return {
                    "status": "error",
                    "tool": tool_name,
                    "reason": "task_id_or_keyword is required.",
                }
            msg = memory.delete_task(key)
            status = "ok" if msg.startswith("Deleted ") else "error"
            return {"status": status, "tool": tool_name, "message": msg}

        if tool_name == "list_tasks":
            filter_type = str(parsed_args.get("filter_type") or "pending").strip() or "pending"
            return {
                "status": "ok",
                "tool": tool_name,
                "tasks": memory.list_tasks(filter_type),
            }

        if tool_name == "add_event":
            title = str(parsed_args.get("title") or "").strip()
            if not title:
                return {"status": "error", "tool": tool_name, "reason": "title is required."}
            ev = memory.add_event(
                title,
                str(parsed_args.get("when") or "upcoming"),
                str(parsed_args.get("notes") or ""),
            )
            return {"status": "ok", "tool": tool_name, "event": ev}

        if tool_name == "log_user_activity":
            activity = str(parsed_args.get("activity") or "").strip()
            if not activity:
                return {"status": "error", "tool": tool_name, "reason": "activity is required."}
            act = memory.record_user_activity(
                activity,
                str(parsed_args.get("category") or "general"),
            )
            return {"status": "ok", "tool": tool_name, "activity": act}

        if tool_name == "remember_fact":
            fact = str(parsed_args.get("fact") or "").strip()
            if not fact:
                return {"status": "error", "tool": tool_name, "reason": "fact is required."}
            if parsed_args.get("kind") == "preference":
                profile = memory.load_profile()
                if fact not in profile["preferences"]:
                    profile["preferences"].append(fact)
                    memory.save_profile(profile)
                return {"status": "ok", "tool": tool_name, "preference": fact}
            msg = memory.add_fact(fact)
            return {"status": "ok", "tool": tool_name, "message": msg}

        if tool_name == "open_file_or_app":
            res = open_file_or_app(str(parsed_args.get("target") or ""))
            res.setdefault("tool", tool_name)
            return res

        if tool_name == "update_study_progress":
            res = update_study_progress(
                subject=parsed_args.get("subject", ""),
                completed_topics=parsed_args.get("completed_topics"),
                remaining_topics=parsed_args.get("remaining_topics"),
                notes=parsed_args.get("notes"),
            )
            res.setdefault("tool", tool_name)
            return res

        # Legacy internal fallbacks (not advertised in schemas())
        if tool_name == "list_events":
            return {"status": "ok", "tool": tool_name, "events": memory.list_events()}
        if tool_name == "open_app":
            return {"status": "ok", "tool": tool_name, "message": open_app(str(parsed_args.get("app_name") or ""))}
        if tool_name == "find_and_open_file":
            return {
                "status": "ok",
                "tool": tool_name,
                "message": find_and_open_file(str(parsed_args.get("path_or_keyword") or "")),
            }
        if tool_name == "send_desktop_notification":
            return {
                "status": "ok",
                "tool": tool_name,
                "message": send_desktop_notification(
                    str(parsed_args.get("title") or "Reminder"),
                    str(parsed_args.get("body") or ""),
                ),
            }

        return {"status": "error", "tool": tool_name, "reason": f"Unknown tool '{tool_name}'."}
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "tool": tool_name, "reason": str(exc)}
