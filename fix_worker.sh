#!/usr/bin/env bash
# fix_worker.sh — fix the Textual 8.x WorkerError on chat submit, in both trees.
#
# The bug: ChatPane._on_submit defines a *synchronous* `runner()` and calls
#   self.app.run_worker(runner, exclusive=True, group="agent")
# In Textual 8.2.8 a sync callable passed to run_worker without thread=True is
# treated as an async worker, which raises:
#   WorkerError: Request to run a non-async function as an async worker
#
# The fix: add thread=True so the sync runner executes in a worker thread. The
# runner already routes every UI update through self.app.call_from_thread(...),
# which is exactly what's required once it runs off the main event-loop thread.
#
# This script rewrites aethercli/app.py wholesale from an embedded, verified
# copy (no sed / regex patching), syncs both trees, runs a headless run_test()
# chat-submit check, then launches. Idempotent / safe to re-run.

set -u

DAILY_AI_AGENT="$HOME/Documents/DAILY_AI_AGENT"
AETHERCLI="$HOME/AetherCLI"
PYV="${AETHERCLI}/venv/bin/python"

if [[ ! -x "$PYV" ]]; then
  echo "ERROR: $PYV not found / not executable. Point PYV at the venv python."
  exit 1
fi

# ---------------------------------------------------------------------------
# 1) Write the fixed, verified app.py into the primary tree (byte-for-byte).
# ---------------------------------------------------------------------------
echo "==> Writing fixed aethercli/app.py into $DAILY_AI_AGENT"
mkdir -p "$DAILY_AI_AGENT/aethercli"
cat > "$DAILY_AI_AGENT/aethercli/app.py" <<"APP_PY_EOF"
"""AetherCLI TUI — split-pane dashboard built on Textual.

Left sidebar: live task checklist + user-memory panel.
Center: streaming AI chat with markdown rendering.
Top/bottom bars: Ollama status, OS indicator, autostart state, shortcut hints.

Target runtime: Textual 8.x. All widget APIs below use the 8.2.8 surface
(RadioSet built from RadioButton children, ListView.index / highlighted_child,
DataTable.cursor_row, mount + remove instead of Widget.replace).
"""
from __future__ import annotations

import platform

from textual import on
from textual.app import App, ComposeResult
from textual.containers import Container, Horizontal, Vertical
from textual.message import Message
from textual.screen import ModalScreen, Screen
from textual.widgets import (Button, DataTable, Footer, Input, Label,
                             ListView, ListItem, Markdown, RadioSet,
                             RadioButton, Static)
from textual.widget import Widget

from ollama import Client

from . import agent, config, memory, os_tools

# Language options, in fixed display order. Radio sets are built in this order
# and read back by index, so the list must stay stable.
LANG_LABELS = ("English", "Banglish", "Both")


def _model_label(name: str) -> str:
    for key in config.RECOMMENDED_MODELS:
        if name.startswith(key):
            return f"{name}  ★ recommended"
    return name


def _radio_set(widget_id: str, labels: list[str], preselect: str | None = None) -> RadioSet:
    """Build a RadioSet from plain labels, optionally pre-selecting one."""
    buttons = [RadioButton(lbl, value=(lbl == preselect)) for lbl in labels]
    return RadioSet(*buttons, id=widget_id)


# ===========================================================================
# Sidebar widgets
# ===========================================================================
class SidebarAction(Message):
    def __init__(self, detail: str) -> None:
        super().__init__()
        self.detail = detail


class TaskWidget(Widget):
    """Sidebar checklist of today's tasks + carry-over items."""

    DEFAULT_CSS = """
    TaskWidget {
        height: 1fr;
        border: round $primary;
        padding: 0 1;
    }
    TaskWidget > Label { margin-bottom: 1; color: $accent; text-style: bold; }
    #task-table { height: 1fr; }
    .task-hint { margin-top: 1; }
    """

    BINDINGS = [
        ("space", "toggle_selected", "Toggle"),
        ("delete", "delete_selected", "Delete"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._rows: list[dict] = []
        self._table = DataTable(id="task-table", zebra_stripes=True,
                                 cursor_type="row")
        self._table.add_columns("✓", "ID", "Title", "Due")

    def compose(self) -> ComposeResult:
        yield Label("TODAY'S TASKS & CARRY-OVER")
        yield self._table
        yield Label("[dim]Space: toggle · Del: delete · click row to toggle[/dim]",
                    classes="task-hint")

    # ------------------------------------------------------------------
    def refresh_data(self, tasks: list[dict] | None = None) -> None:
        """Rebuild the table body. Named refresh_data() (not refresh()) so it
        does not shadow Textual's Widget.refresh(*regions, ...) layout pass."""
        self._rows = tasks if tasks is not None else memory.load_tasks()
        self._table.clear()
        today = memory.load_profile().get("last_rollover_date", "")
        for task in self._rows:
            mark = "✓" if task.get("status") == "completed" else " "
            due = task.get("due_date", "-")
            carry = ("  ⤴ carry" if (task.get("status") == "pending"
                                     and due and due <= today and today) else "")
            self._table.add_row(mark, task.get("id", ""),
                                task.get("title", ""), due + carry)

    def _selected_index(self) -> int | None:
        if self._table.row_count == 0:
            return None
        return self._table.cursor_row

    def toggle_task(self, task_id: str) -> None:
        result = memory.toggle_task(task_id)
        self.refresh_data()
        self.post_message(SidebarAction(result))

    def delete_task(self, task_id: str) -> None:
        result = memory.delete_task(task_id)
        self.refresh_data()
        self.post_message(SidebarAction(result))

    def action_toggle_selected(self) -> None:
        idx = self._selected_index()
        if idx is not None and idx < len(self._rows):
            self.toggle_task(self._rows[idx].get("id", ""))

    def action_delete_selected(self) -> None:
        idx = self._selected_index()
        if idx is not None and idx < len(self._rows):
            self.delete_task(self._rows[idx].get("id", ""))


class MemoryWidget(Widget):
    """User memory facts summary (self-learning profile)."""

    DEFAULT_CSS = """
    MemoryWidget {
        height: auto;
        max-height: 12;
        border: round $secondary;
        padding: 0 1;
    }
    """

    def compose(self) -> ComposeResult:
        yield Label("USER MEMORY")
        yield Static("", id="memory-body")

    def refresh_data(self) -> None:
        """Refresh the memory panel. Named refresh_data() so it does not
        shadow Textual's Widget.refresh(*regions, ...) layout pass."""
        profile = memory.load_profile()
        cfg = config.load()
        facts = profile.get("facts", [])
        prefs = profile.get("preferences", [])
        lines = [
            f"[bold]Name:[/bold] {cfg.get('user_name') or profile.get('name') or '—'}"
            f"   [dim]Lang: {cfg.get('language', 'Both')}[/dim]",
            f"[bold]Facts ({len(facts)}):[/bold] "
            + ("; ".join(facts[-4:]) if facts else "[dim]none yet — just tell me things[/dim]"),
        ]
        if prefs:
            lines.append(f"[bold]Preferences:[/bold] " + "; ".join(prefs[-2:]))
        self.query_one("#memory-body", Static).update("\n".join(lines))


# ===========================================================================
# Chat pane
# ===========================================================================
class ChatPane(Widget):
    """Center pane: streaming AI chat with markdown rendering."""

    DEFAULT_CSS = """
    ChatPane {
        width: 1fr;
        height: 1fr;
    }
    #messages {
        height: 1fr;
        border: round $primary;
        padding: 1;
    }
    .msg-user {
        width: 100%;
        background: $accent 20%;
        padding: 0 1;
        margin-bottom: 1;
    }
    .msg-assistant {
        width: 100%;
        padding: 0 1;
        margin-bottom: 1;
    }
    #chat-input { margin-top: 1; }
    """

    def __init__(self, *children, **kwargs) -> None:
        super().__init__(*children, **kwargs)
        self._busy = False
        self._stream_widget: Static | None = None

    def compose(self) -> ComposeResult:
        with Vertical(id="messages"):
            yield Static(
                "[bold]Aether[/bold] — offline manager ready. "
                "Ask for tasks, apps, files, notifications or shell-safe commands.")
        yield Input(placeholder="Ask the manager… (Enter to send · Ctrl+Q quits)",
                    id="chat-input")

    # ------------------------------------------------------------------
    def _push_user(self, text: str) -> None:
        self.query_one("#messages").mount(
            Static(f"[bold blue]You >[/bold blue]  {text}", classes="msg-user"))

    def _new_assistant_block(self) -> Static:
        widget = Static("[dim]thinking…[/dim]", classes="msg-assistant")
        self.query_one("#messages").mount(widget)
        widget.scroll_end()
        return widget

    @on(Input.Submitted, "#chat-input")
    def _on_submit(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        if not text or self._busy:
            return
        event.input.value = ""
        self._busy = True
        self._push_user(text)
        self._stream_widget = self._new_assistant_block()

        def runner() -> None:
            parts: list[str] = []
            try:
                for chunk in agent.stream_chat(text):
                    parts.append(chunk)
                    self.app.call_from_thread(self._on_chunk, "".join(parts))
            except Exception as exc:  # noqa: BLE001
                parts.append(f"\n[Ollama error] {exc}\n")
            self.app.call_from_thread(self._on_chunk, "".join(parts), True)
            self.app.call_from_thread(self._set_not_busy)

        # Textual 8.x: a sync callable must run as a thread worker, otherwise
        # run_worker raises WorkerError ("non-async function as an async worker").
        # UI updates inside runner use call_from_thread because it now runs off
        # the main (event-loop) thread.
        self.app.run_worker(runner, exclusive=True, group="agent", thread=True)

    def _set_not_busy(self) -> None:
        self._busy = False

    def _on_chunk(self, text: str, final: bool = False) -> None:
        if self._stream_widget is None:
            self._stream_widget = self._new_assistant_block()
        if text.strip():
            self._stream_widget.update(f"[bold green]Aether >[/bold green]  {text}")
        self._stream_widget.scroll_end()
        if final and text.strip():
            box = self.query_one("#messages")
            md = Markdown(text, classes="msg-assistant")
            # Textual 8.x has no Widget.replace(); mount the new block, drop the
            # streaming placeholder, keep the final markdown in place.
            box.mount(md)
            self._stream_widget.remove()
            self._stream_widget = None
            md.scroll_end()

    def say(self, text: str) -> None:
        """Append a system-style message (used by toolbar actions)."""
        self.query_one("#messages").mount(Static(text, classes="msg-user"))

    def clear_history(self) -> None:
        agent.reset_history()
        box = self.query_one("#messages")
        for child in list(box.children):
            if isinstance(child, (Static, Markdown)):
                child.remove()
        box.mount(Static("[bold]Aether[/bold] — history cleared.",
                         classes="msg-assistant"))


# ===========================================================================
# Modals
# ===========================================================================
class OnboardingScreen(ModalScreen):
    """First-run wizard: detect Ollama, pick model, name, language style."""

    BINDINGS = [("escape", "abort", "Cancel")]

    DEFAULT_CSS = """
    OnboardingScreen { align: center middle; }
    #ob-box {
        width: 76;
        height: auto;
        border: heavy $primary;
        padding: 2 3;
        background: $surface;
    }
    #ob-box > Label { margin-bottom: 1; }
    #model-list { height: 8; margin-bottom: 1; }
    .ob-row { width: 100%; margin-bottom: 1; }
    #ob-name { height: 3; }
    #ob-continue { width: 100%; margin-top: 1; }
    """

    def __init__(self) -> None:
        super().__init__()
        self._model_names: list[str] = []

    def compose(self) -> ComposeResult:
        with Container(id="ob-box"):
            yield Label("[bold]Welcome to AetherCLI[/bold] — your local AI personal manager.\n"
                        "Set up in 30 seconds. Everything stays on this machine.")
            host = config.load().get("host", config.DEFAULT_HOST)
            with Horizontal(classes="ob-row"):
                yield Label(f"Ollama @ {host}:")
                yield Static("[yellow]detecting…[/yellow]", id="ob-host-status")
            yield Label("Pick a model:")
            yield ListView(id="model-list")
            with Horizontal(classes="ob-row"):
                yield Label("Language style:")
                yield _radio_set("ob-lang", list(LANG_LABELS), preselect="Both")
            with Horizontal(classes="ob-row"):
                yield Label("Your name:")
                yield Input(placeholder="e.g. Sk", id="ob-name")
            yield Button("Finish setup", id="ob-continue", variant="success")

    def on_mount(self) -> None:
        self._detect_models()

    def _detect_models(self) -> None:
        status = self.query_one("#ob-host-status", Static)
        host = config.load().get("host", config.DEFAULT_HOST)
        model_list = self.query_one("#model-list", ListView)
        names: list[str] = []
        try:
            resp = Client(host=host).list()
            names = [m.get("name", "") for m in resp.get("models", [])]
            if names:
                status.update("[green]Connected ✓[/green]")
            else:
                status.update("[yellow]Ollama is up, but no models. Run: "
                               "ollama pull qwen3:8b[/yellow]")
        except Exception:  # noqa: BLE001
            status.update(f"[red]Ollama not reachable at {host} — start it "
                          "(ollama serve) and relaunch.[/red]")
        ordered = sorted(names, key=lambda n: 0 if any(
            n.startswith(k) for k in config.RECOMMENDED_MODELS) else 1)
        fallback = [config.DEFAULT_MODEL] if not ordered else ordered
        self._model_names = list(fallback)
        model_list.clear()
        for name in fallback:
            model_list.append(ListItem(Label(_model_label(name))))
        model_list.index = 0

    def _selected_model(self) -> str:
        idx = self.query_one("#model-list", ListView).index
        if idx is None or idx >= len(self._model_names):
            return config.DEFAULT_MODEL
        return self._model_names[idx]

    @on(Button.Pressed, "#ob-continue")
    def _finish(self) -> None:
        model = self._selected_model()
        name = self.query_one("#ob-name", Input).value.strip() or "Friend"
        pi = self.query_one("#ob-lang", RadioSet).pressed_index
        language = LANG_LABELS[pi] if 0 <= pi < len(LANG_LABELS) else "Both"

        cfg = config.load()
        cfg.update({"model": model, "user_name": name, "language": language,
                    "onboarded": True})
        config.save(cfg)
        memory.save_profile({**memory.load_profile(), "name": name})
        memory.log_activity("onboarding", f"model={model} name={name} lang={language}")
        agent.set_host(cfg.get("host", config.DEFAULT_HOST), language)

        ws = self.app.workspace
        ws.refresh_task_panels()
        ws.say(f"[bold]Setup complete[/bold] — {model} active. Hi {name}, "
               "I'll keep your tasks and facts here. What's first?")
        self.dismiss()

    def action_abort(self) -> None:
        self.app.exit()


class ModelModal(ModalScreen):
    """Ctrl+M — switch the active Ollama model."""

    BINDINGS = [("escape", "dismiss", "Cancel")]

    DEFAULT_CSS = """
    ModelModal { align: center middle; }
    #mm-box {
        width: 60;
        height: auto;
        border: heavy $accent;
        padding: 1 2;
        background: $surface;
    }
    #mm-save { width: 100%; margin-top: 1; }
    """

    def __init__(self) -> None:
        super().__init__()
        self._names: list[str] = []

    def compose(self) -> ComposeResult:
        with Container(id="mm-box"):
            yield Label("[bold]Switch model[/bold]")
            yield RadioSet(id="model-options")
            yield Button("Save & use", id="mm-save", variant="success")

    async def on_mount(self) -> None:
        cfg = config.load()
        names: list[str] = []
        try:
            names = [m.get("name", "")
                     for m in Client(host=cfg.get("host", config.DEFAULT_HOST))
                     .list().get("models", [])]
        except Exception:  # noqa: BLE001
            names = []
        if cfg.get("model") and cfg.get("model") not in names:
            names.insert(0, cfg.get("model"))
        if not names:
            names = [config.DEFAULT_MODEL]
        self._names = names

        # 8.x RadioSets build their buttons from their children; populate the
        # (empty) set post-mount, then force the current model to read selected.
        rs = self.query_one("#model-options", RadioSet)
        await rs.mount(*[RadioButton(n) for n in names])
        current = cfg.get("model")
        pick = names.index(current) if current in names else 0
        rs.children[pick].value = True

    @on(Button.Pressed, "#mm-save")
    def _save(self) -> None:
        cfg = config.load()
        pi = self.query_one("#model-options", RadioSet).pressed_index
        cfg["model"] = (self._names[pi] if 0 <= pi < len(self._names)
                        else config.DEFAULT_MODEL)
        config.save(cfg)
        agent.set_host(cfg.get("host", config.DEFAULT_HOST), cfg.get("language"))
        self.app.workspace.say(f"[bold]Model switched[/bold] to {cfg['model']}.")
        self.app.workspace._refresh_status()
        self.dismiss()


# ===========================================================================
# Workspace screen
# ===========================================================================
class WorkspaceScreen(Screen):
    BINDINGS = [
        ("ctrl+q", "quit", "Quit"),
        ("ctrl+t", "toggle_autostart", "Autostart"),
        ("ctrl+m", "switch_model", "Model"),
    ]

    DEFAULT_CSS = """
    WorkspaceScreen { layout: vertical; }
    #status-bar {
        height: 1;
        background: $boost;
        text-style: bold;
        padding: 0 1;
    }
    #main-row { height: 1fr; }
    #sidebar {
        width: 42;
        height: 1fr;
        layout: vertical;
    }
    """

    def __init__(self) -> None:
        super().__init__()
        self._status = Static("", id="status-bar")

    def compose(self) -> ComposeResult:
        yield self._status
        with Horizontal(id="main-row"):
            with Vertical(id="sidebar"):
                yield TaskWidget()
                yield MemoryWidget()
            yield ChatPane()
        yield Footer()

    def on_mount(self) -> None:
        memory.init_manager()
        carry = memory.rollover_tasks()
        self._refresh_status()
        self.refresh_task_panels()
        if carry:
            titles = ", ".join(t.get("title", "?") for t in carry[:5])
            self.query_one(ChatPane).say(
                f"[bold red]⤴ Carry-over detected:[/bold red] {len(carry)} unfinished "
                f"task(s): {titles}. Want to knock any out today?")

    def _refresh_status(self) -> None:
        cfg = config.get_agent_config()
        st = os_tools.autostart_status()
        self._status.update(
            f"[green]● Ollama:[/green] {cfg['model']} @ {cfg['host']}   "
            f"[cyan]OS: {platform.system()}[/cyan]   "
            f"[magenta]Autostart: {'on' if st['enabled'] else 'off'}[/magenta]   "
            f"[dim]Ctrl+T autostart · Ctrl+M model · Ctrl+Q quit[/dim]")

    def refresh_task_panels(self) -> None:
        self.query_one(TaskWidget).refresh_data()
        self.query_one(MemoryWidget).refresh_data()

    # ------------------------------------------------------------------
    def action_quit(self) -> None:
        memory.log_activity("session-end", "")
        self.app.exit()

    def action_toggle_autostart(self) -> None:
        st = os_tools.autostart_status()
        result = os_tools.set_autostart(not st["enabled"])
        self.query_one(ChatPane).say(f"[bold]Autostart:[/bold] {result}")
        self._refresh_status()

    def action_switch_model(self) -> None:
        self.app.push_screen(ModelModal())

    def on_sidebar_action(self, event: SidebarAction) -> None:
        self.query_one(ChatPane).say(f"[dim]{event.detail}[/dim]")


# ===========================================================================
# App
# ===========================================================================
class AetherApp(App):
    TITLE = "AetherCLI"
    SUB_TITLE = "Local AI Personal Manager & OS Navigator"

    def __init__(self) -> None:
        # No screen= here: passing a Screen instance to App.__init__ misbehaves
        # in Textual 8.x (blank/black first screen). We mount it in on_mount.
        self.workspace: WorkspaceScreen | None = None
        super().__init__()

    def compose(self) -> ComposeResult:
        # The App itself renders nothing; the WorkspaceScreen is pushed below.
        return iter(())

    def on_mount(self) -> None:
        # Build and mount the primary screen explicitly.
        self.workspace = WorkspaceScreen()
        self.push_screen(self.workspace)

        # First launch: if onboarding hasn't completed, show the wizard on top.
        if not config.is_configured():
            self.push_screen(OnboardingScreen())
        # Seed the agent client with the configured host.
        cfg = config.get_agent_config()
        agent.set_host(cfg.get("host", config.DEFAULT_HOST), cfg.get("language"))

    def on_screen_popped(self, event) -> None:
        screen = getattr(event, "screen", None)
        if isinstance(screen, (OnboardingScreen, ModelModal)):
            self.workspace._refresh_status()
            self.workspace.refresh_task_panels()
            cfg = config.get_agent_config()
            agent.set_host(cfg.get("host", config.DEFAULT_HOST), cfg.get("language"))


def main() -> None:
    AetherApp().run()


if __name__ == "__main__":
    main()
APP_PY_EOF


# ---------------------------------------------------------------------------
# 2) Sync to both trees so AetherCLI mirrors DAILY_AI_AGENT exactly.
# ---------------------------------------------------------------------------
echo "==> Syncing aethercli/ + main.py into $AETHERCLI"
mkdir -p "$AETHERCLI/aethercli"
cp -f "$DAILY_AI_AGENT/aethercli/"*.py "$AETHERCLI/aethercli/"
cp -f "$DAILY_AI_AGENT/main.py" "$AETHERCLI/main.py"

# Save a backup of the post-fix app.py (first run only).
if [[ ! -f "$AETHERCLI/aethercli/app.py.workerfix.bak" ]]; then
  cp -f "$DAILY_AI_AGENT/aethercli/app.py" "$AETHERCLI/aethercli/app.py.workerfix.bak"
fi

# ---------------------------------------------------------------------------
# 3) Syntax + fix sanity on both copies.
# ---------------------------------------------------------------------------
echo "==> py_compile both copies"
"$PYV" -m py_compile "$DAILY_AI_AGENT/aethercli/app.py"
"$PYV" -m py_compile "$AETHERCLI/aethercli/app.py"

if grep -qF "run_worker(runner, exclusive=True, group=\"agent\", thread=True)" \
     "$DAILY_AI_AGENT/aethercli/app.py"; then
  echo "  thread=True present in clean app.py (OK)"
else
  echo "  WARN: thread=True not found — re-check the embedded app.py"; exit 2
fi

# ---------------------------------------------------------------------------
# 4) Headless chat-submit check against BOTH trees.
#    Mocks agent.stream_chat (no Ollama needed) and asserts that submitting a
#    message streams to completion WITHOUT a WorkerError. Also proves the
#    pre-fix path (thread dropped) still reproduces the exact WorkerError.
# ---------------------------------------------------------------------------
worker_check() {
  local root="$1"
  echo "==> Headless chat-submit check: $root"
  "$PYV" - "$root" <<'WORKER_PY'
import sys, os, json, asyncio, tempfile
root = os.path.expanduser(sys.argv[1])
sys.path.insert(0, root)
import aethercli.config as config
_TMP = __import__("pathlib").Path(tempfile.mkdtemp(prefix="aether_worker_"))
config.CONFIG_DIR  = _TMP
config.CONFIG_FILE = _TMP / "config.json"
config.CONFIG_FILE.write_text(json.dumps({"onboarded": True, "model": "qwen3:8b"}))

from aethercli import agent as agent_mod
from aethercli.app import AetherApp, ChatPane
from textual.widgets import Input, Static, Markdown

agent_mod.stream_chat = lambda text: (p for p in ("Hello", " world", "!"))  # fake stream

def pump(pilot, n=60):
    async def _p():
        for _ in range(n):
            await pilot.pause()
            await asyncio.sleep(0.01)
    return _p()

async def collect(drop_thread=False):
    app = AetherApp()
    raised = False; err = ""; md = 0; surfaced = False
    try:
        async with app.run_test() as pilot:
            await pump(pilot, 30)
            app.workspace.query_one(ChatPane).say("[system] ready")
            inp = app.workspace.query_one("#chat-input", Input)
            inp.value = "hi"
            if drop_thread:
                orig = app.run_worker
                def broken(work, *a, **kw):
                    kw.pop("thread", None)      # simulate the pre-fix call
                    return orig(work, *a, **kw)
                app.run_worker = broken
            inp.post_message(Input.Submitted(inp, "hi"))
            await pump(pilot, 120)
            box = app.workspace.query_one(ChatPane).query_one("#messages")
            md = len([c for c in box.children
                      if isinstance(c, Markdown) and "msg-assistant" in c.classes])
            text = " ".join(str(c.render()) for c in box.children if isinstance(c, Static))
            surfaced = ("WorkerError" in text) or ("Ollama error" in text)
    except Exception as e:                       # run_test() re-raises worker failures
        raised = True; err = str(e)
    app.exit()
    return md, surfaced, raised, err

async def main():
    md, surfaced, raised, _ = await collect(drop_thread=False)
    assert md >= 1 and not surfaced and not raised, \
        f"fixed path should stream cleanly (md={md} surfaced={surfaced} raised={raised})"
    print(f"  [thread=True] streamed to completion: markdown_blocks={md}, no WorkerError")

    md2, surf2, raised2, err2 = await collect(drop_thread=True)
    assert raised2 and "WorkerError" in err2 and md2 == 0, \
        "pre-fix simulation must reproduce the WorkerError"
    print(f"  [thread dropped] reproduced exact error: {err2!r}")

asyncio.run(main())
print("WORKER CHECK PASSED: chat submit streams without WorkerError; dropping thread reproduces it")
WORKER_PY
}

worker_check "$DAILY_AI_AGENT"
worker_check "$AETHERCLI"

echo
echo "WORKER FIX APPLIED & VERIFIED in both trees."
echo "Now launching the TUI.  Ctrl+Q quits. If Ollama isn't running the app"
echo "still boots and shows a status banner."
exec "$PYV" "$AETHERCLI/main.py"
