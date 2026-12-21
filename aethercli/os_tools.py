"""Cross-platform OS navigation & system control for AetherCLI.

Every function here is exposed to the Ollama model as a tool. Behavior adapts
automatically to Linux (notify-send / xdg-open / autostart .desktop) and
Windows (PowerShell toast / os.startfile / Startup folder batch).
"""
from __future__ import annotations

import glob
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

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
    Path.home() / "Projects",
    Path.home() / "Documents",
    Path.home() / "Downloads",
    Path.home() / "Desktop",
    Path.home() / "Music",
    Path.home() / "Videos",
]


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


# B4: keyword-search bounds — max directory levels below a search dir and the
# max number of matches considered before a dir is deemed searched.
_SEARCH_MAX_DEPTH = 12
_SEARCH_MAX_RESULTS = 50


def _resolve_within_search_dirs(path: Path) -> Path | None:
    """Return the fully resolved path only if it lives inside SEARCH_DIRS.

    resolve() first, so `..` traversal and symlinks pointing outside the
    allowed folders are rejected — not just their surface form.
    """
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    for base in SEARCH_DIRS:
        try:
            base_resolved = base.resolve()
        except (OSError, RuntimeError, ValueError):
            continue
        if resolved.is_relative_to(base_resolved):
            return resolved
    return None


def find_and_open_file(path_or_keyword: str) -> str:
    """Search common user folders and open the first match with OS defaults.

    Security (B4): a direct path is opened only when it resolve()s inside
    SEARCH_DIRS (never ~/.ssh etc.); keyword search escapes glob
    metacharacters, is depth- and result-limited, and skips symlinks.
    """
    key = (path_or_keyword or "").strip()
    if not key:
        return "No path or keyword given."

    direct = Path(key).expanduser()
    target: Path | None = _resolve_within_search_dirs(direct) if direct.exists() else None

    if target is None:
        # Escape glob metacharacters so keys like "*.py[a" stay literal and
        # can neither crash the glob engine nor hang the scan.
        literal = f"*{glob.escape(key)}*"
        for base in SEARCH_DIRS:
            if not base.is_dir():
                continue
            found: list[Path] = []
            for match in base.rglob(literal):
                try:
                    if len(match.relative_to(base).parts) - 1 > _SEARCH_MAX_DEPTH:
                        continue
                except ValueError:
                    continue
                if match.is_symlink():
                    continue
                found.append(match)
                if len(found) >= _SEARCH_MAX_RESULTS:
                    break
            if found:
                target = min(found)
                break

    if target is None:
        searched = ", ".join(str(b) for b in SEARCH_DIRS if b.exists())
        path_like = any(sep in key for sep in {os.sep, "/"})
        if path_like:
            return f"Blocked: '{key}' is outside the allowed folders ({searched})."
        return f"No file matched '{key}' in: {searched or '(no standard folders found)'}."

    if IS_WINDOWS:
        os.startfile(str(target))  # type: ignore[attr-defined]
    else:
        opener = "xdg-open" if target.is_file() else \
            ("nautilus" if shutil.which("nautilus") else "xdg-open")
        subprocess.Popen([opener, str(target)], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    memory.log_activity("open-file", str(target))
    return f"Opened {target}."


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
        # B5: pass LLM-generated text through environment variables so
        # PowerShell never parses it — $(...), backticks and quote tricks
        # cannot inject commands into the notification script.
        env = {
            **os.environ,
            "AETHER_NOTIF_TITLE": (title or "AetherCLI")[:512],
            "AETHER_NOTIF_BODY": body[:512],
        }
        script = (
            "[void][System.Reflection.Assembly]::LoadWithPartialName('System.Windows.Forms');\n"
            "$n = New-Object System.Windows.Forms.NotifyIcon;\n"
            "$n.Text = $env:AETHER_NOTIF_TITLE;\n"
            "$n.Visible = $true;\n"
            "$n.BalloonTipTitle = $env:AETHER_NOTIF_TITLE;\n"
            "$n.BalloonTipText = $env:AETHER_NOTIF_BODY;\n"
            "$n.ShowBalloonTip(6000); Start-Sleep -Seconds 7; $n.Dispose();\n"
        )
        subprocess.run(["powershell", "-NoProfile", "-WindowStyle", "Hidden",
                        "-Command", script], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       env=env)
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


def _windows_startup_dir() -> Path:
    """Real per-user Windows Startup folder (shell:startup), via %APPDATA%."""
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"
    return (Path.home() / "AppData" / "Roaming" / "Microsoft" / "Windows"
            / "Start Menu" / "Programs" / "Startup")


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
                f'Exec="{py}" "{main}" --daemon\n'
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
        startup = _windows_startup_dir()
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
        bat = _windows_startup_dir() / "aethercli.cmd"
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
    return [
        _fn("add_task", "Add a new task. due_date is YYYY-MM-DD, defaults to today.",
            {"title": {"type": "string"},
             "due_date": {"type": "string"},
             "notes": {"type": "string"}}, ["title"]),
        _fn("complete_task", "Mark a task completed, by 8-char id or title keyword.",
            {"task_id_or_keyword": {"type": "string"}}, ["task_id_or_keyword"]),
        _fn("delete_task", "Delete a task, by 8-char id or title keyword.",
            {"task_id_or_keyword": {"type": "string"}}, ["task_id_or_keyword"]),
        _fn("list_tasks", "List tasks. filter_type: pending, completed, or all.",
            {"filter_type": {"type": "string"}}, []),
        _fn("remember_fact",
            "Store a durable fact or preference about the user in the profile.",
            {"fact": {"type": "string"},
             "kind": {"type": "string",
                      "description": "fact (default) or preference"}}, ["fact"]),
        _fn("add_event",
            "Schedule an upcoming exam, class, or event with title and date/time.",
            {"title": {"type": "string"},
             "when": {"type": "string"},
             "notes": {"type": "string"}}, ["title"]),
        _fn("list_events",
            "List upcoming exams, classes, and scheduled events.",
            {}, []),
        _fn("log_user_activity",
            "Log what the user recently did (e.g. watched movie, played game, studied).",
            {"activity": {"type": "string"},
             "category": {"type": "string"}}, ["activity"]),
        _fn("open_app",
            "Open an application: vivaldi, chrome, firefox, code, idea/intellij, "
            "pycharm, files, terminal.",
            {"app_name": {"type": "string"}}, ["app_name"]),
        _fn("find_and_open_file",
            "Open a path, or search ~/Projects, ~/Documents, ~/Downloads, "
            "~/Desktop by keyword and open the first match.",
            {"path_or_keyword": {"type": "string"}}, ["path_or_keyword"]),
        _fn("send_desktop_notification",
            "Show a desktop notification (title + short body).",
            {"title": {"type": "string"}, "body": {"type": "string"}}, ["title"]),
    ]


def execute(name: str, args: dict | str) -> str:
    import json as _json
    if isinstance(args, str):
        try:
            args = _json.loads(args or "{}")
        except _json.JSONDecodeError:
            args = {}
    args = args or {}

    if name == "add_task":
        task = memory.add_task(args.get("title", "Untitled"),
                               args.get("due_date") or None,
                               args.get("notes") or "")
        return f"Task '{task['title']}' added (id {task['id']}, " \
               f"due {task['due_date']})."
    if name in ("complete_task", "delete_task"):
        handler = memory.complete_task if name == "complete_task" else memory.delete_task
        return handler(args.get("task_id_or_keyword", ""))
    if name == "list_tasks":
        return memory.list_tasks(args.get("filter_type", "pending"))
    if name == "remember_fact":
        fact = (args.get("fact") or "").strip()
        if not fact:
            return "No fact provided."
        if args.get("kind") == "preference":
            profile = memory.load_profile()
            if fact not in profile["preferences"]:
                profile["preferences"].append(fact)
                memory.save_profile(profile)
            return f"Preference stored: {fact}"
        return memory.add_fact(fact)
    if name == "add_event":
        ev = memory.add_event(
            args.get("title", "Untitled Event"),
            args.get("when", "upcoming"),
            args.get("notes", ""),
        )
        return f"Event '{ev['title']}' scheduled for {ev['when']} (id {ev['id']})."
    if name == "list_events":
        return memory.list_events()
    if name == "log_user_activity":
        act = memory.record_user_activity(
            args.get("activity", ""),
            args.get("category", "general"),
        )
        return f"Logged activity: {act.get('activity', '')}"
    if name == "open_app":
        return open_app(args.get("app_name", ""))
    if name == "find_and_open_file":
        return find_and_open_file(args.get("path_or_keyword", ""))
    if name == "send_desktop_notification":
        return send_desktop_notification(args.get("title", "Reminder"),
                                         args.get("body", ""))
    return f"Unknown tool '{name}'."
