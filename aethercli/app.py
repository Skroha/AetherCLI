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
import threading
from typing import ClassVar

from ollama import Client
from textual import on
from textual.app import App, ComposeResult
from textual.containers import Container, Horizontal, Vertical
from textual.message import Message
from textual.screen import ModalScreen, Screen
from textual.widget import Widget
from textual.widgets import (
    Button,
    DataTable,
    Footer,
    Input,
    Label,
    ListItem,
    ListView,
    Markdown,
    RadioButton,
    RadioSet,
    Static,
)

from . import agent, config, memory, os_tools

# Language options, in fixed display order. Radio sets are built in this order
# and read back by index, so the list must stay stable.
LANG_LABELS = ("Auto", "English", "Banglish", "Both")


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

    BINDINGS: ClassVar[list[tuple[str, str, str]]] = [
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
            due_date = task.get("due_date", "-")
            due_time = task.get("due_time", "")
            due = due_date
            if due_time:
                due = f"{due} · {due_time}"
            carry = ("  ⤴ carry" if (task.get("status") == "pending"
                                     and due_date and due_date <= today and today) else "")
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
    """User memory facts & upcoming schedule summary."""

    DEFAULT_CSS = """
    MemoryWidget {
        height: auto;
        max-height: 14;
        border: round $secondary;
        padding: 0 1;
    }
    """

    def compose(self) -> ComposeResult:
        yield Label("USER MEMORY & SCHEDULE")
        yield Static("", id="memory-body")

    def refresh_data(self) -> None:
        """Refresh the memory panel. Named refresh_data() so it does not
        shadow Textual's Widget.refresh(*regions, ...) layout pass."""
        profile = memory.load_profile()
        cfg = config.load()
        facts = profile.get("facts", [])
        prefs = profile.get("preferences", [])
        events = memory.upcoming_events(limit=2)
        lines = [
            (
                f"[bold]Name:[/bold] {cfg.get('user_name') or profile.get('name') or '—'}"
                f"   [dim]Lang: {cfg.get('language', config.DEFAULT_LANGUAGE)}[/dim]"
            ),
            f"[bold]Facts ({len(facts)}):[/bold] "
            + ("; ".join(facts[-3:]) if facts else "[dim]none yet — just tell me things[/dim]"),
        ]
        if events:
            ev_str = "; ".join(f"{e.get('title')} ({e.get('when')})" for e in events)
            lines.append(f"[bold]Events:[/bold] {ev_str}")
        if prefs:
            lines.append("[bold]Preferences:[/bold] " + "; ".join(prefs[-2:]))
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
        self._exiting = False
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
        if not text or self._busy or self._exiting:
            return
        event.input.value = ""
        self._push_user(text)

        # Fast path: direct commands run locally in <10ms, never touch Ollama.
        if self._handle_command(text):
            return

        # Fast path: natural dismissal ("tumi chole jau", "bye", "exit", etc.)
        dismiss, d_lang = agent.detect_dismissal(text)
        if dismiss:
            self._handle_dismissal(d_lang, text)
            return

        self._busy = True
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
            self.app.call_from_thread(self._refresh_workspace_panels)
            self.app.call_from_thread(self._set_not_busy)

        # Textual 8.x: a sync callable must run as a thread worker, otherwise
        # run_worker raises WorkerError ("non-async function as an async worker").
        # UI updates inside runner use call_from_thread because it now runs off
        # the main (event-loop) thread.
        self.app.run_worker(runner, exclusive=True, group="agent", thread=True)

    def _handle_dismissal(self, lang: str, raw_text: str) -> None:
        """Show a brief friendly goodbye, log session end, and exit after 1.5s."""
        self._exiting = True
        ws = getattr(self.app, "workspace", None)
        if ws is not None:
            ws.stop_checkin_timer()
        cfg = config.get_agent_config()
        bye = agent.dismissal_goodbye(lang, cfg.get("checkin_minutes", config.DEFAULT_CHECKIN_MINUTES))
        self._say_assistant(f"[bold green]Aether >[/bold green]  {bye}")
        memory.log_activity("session-end", f"dismissed: {raw_text[:80]}")
        self.app.workers.cancel_all()
        self.app.set_timer(1.5, self.app.exit)

    def _refresh_workspace_panels(self) -> None:
        ws = getattr(self.app, "workspace", None)
        if ws is not None:
            ws.refresh_task_panels()

    def _handle_command(self, text: str) -> bool:
        """Run a local shortcut instantly (no Ollama). Returns True when `text`
        was a command and got handled; False to fall through to the AI path.

        /add <task>   · + <task>        -> memory.add_task
        /done <id>                      -> memory.complete_task
        /remember <fact>                -> memory.add_fact
        /event <title> | <date/time>    -> memory.add_event
        /timer <minutes|off>            -> check-in timer interval
        /help                           -> this list of fast commands
        """
        s = text.lstrip()
        if s.startswith("/"):
            parts = s[1:].split(maxsplit=1)
            cmd = parts[0].lower()
            rest = parts[1].strip() if len(parts) > 1 else ""
        elif s.startswith("+"):
            cmd, rest = "add", s[1:].strip()
        else:
            return False

        ws = self.app.workspace
        if cmd == "add":
            if not rest:
                self._say_assistant("[bold]Usage:[/bold] /add <task title>")
                return True
            task = memory.add_task(rest)
            ws.refresh_task_panels()
            self._say_assistant(
                f"[bold green]＋ Added[/bold green] task [bold]{task['id']}[/bold] "
                f"“{task['title']}” (due {task['due_date']})")
            return True
        if cmd == "done":
            if not rest:
                self._say_assistant("[bold]Usage:[/bold] /done <task id>")
                return True
            result = memory.complete_task(rest)
            ws.refresh_task_panels()
            self._say_assistant(f"[bold green]✓ {result}[/bold green]")
            return True
        if cmd in ("remember", "rem"):
            if not rest:
                self._say_assistant("[bold]Usage:[/bold] /remember <fact>")
                return True
            result = memory.add_fact(rest)
            ws.refresh_task_panels()
            self._say_assistant(f"[bold cyan]● {result}[/bold cyan]")
            return True
        if cmd == "event":
            if not rest:
                self._say_assistant("[bold]Usage:[/bold] /event <title> | <date/time>")
                return True
            if "|" in rest:
                ev_title, ev_when = (p.strip() for p in rest.split("|", 1))
            else:
                ev_title, ev_when = rest.strip(), "upcoming"
            if not ev_title:
                self._say_assistant("[bold]Usage:[/bold] /event <title> | <date/time>")
                return True
            ev = memory.add_event(ev_title, ev_when)
            ws.refresh_task_panels()
            self._say_assistant(
                f"[bold cyan]📅 Scheduled[/bold cyan] [bold]{ev['id']}[/bold] "
                f"“{ev['title']}” ({ev['when']})")
            return True
        if cmd == "timer":
            if not rest:
                cur = config.get_agent_config().get("checkin_minutes", config.DEFAULT_CHECKIN_MINUTES)
                cur_label = f"{cur}m" if cur and cur > 0 else "off"
                self._say_assistant(
                    f"[bold]Check-in timer:[/bold] {cur_label}  ·  "
                    "Usage: /timer <minutes> or /timer off")
                return True
            arg = rest.strip().lower()
            if arg in ("off", "0", "disable", "stop"):
                config.set_checkin_minutes(0)
                ws.reschedule_checkin()
                ws._refresh_status()
                self._say_assistant("[bold yellow]⏱ Check-in timer turned off.[/bold yellow]")
                return True
            try:
                mins = int(arg.rstrip("m"))
                if mins <= 0:
                    raise ValueError
            except ValueError:
                self._say_assistant("[bold]Usage:[/bold] /timer <minutes> (e.g. /timer 30) or /timer off")
                return True
            saved = config.set_checkin_minutes(mins)
            ws.reschedule_checkin()
            ws._refresh_status()
            self._say_assistant(f"[bold green]⏱ Check-in timer set to {saved}m.[/bold green]")
            return True
        if cmd in ("help", "h"):
            self._say_assistant(
                "[bold]Fast commands — no AI, instant:[/bold]\n"
                "  /add <task>                add a task now\n"
                "  /done <id>                 mark a task done\n"
                "  /remember <fact>           save a fact\n"
                "  /event <title> | <when>    schedule an exam or event\n"
                "  /timer <minutes|off>       set proactive check-in interval\n"
                "  /help                      this list\n"
                "Anything else still goes to Aether (the AI).")
            return True
        # Unknown slash command: let the AI try to make sense of it.
        return False

    def _say_assistant(self, text: str) -> None:
        """Append a one-shot assistant/system line (no streaming, no busy state)."""
        box = self.query_one("#messages")
        block = Static(text, classes="msg-assistant")
        box.mount(block)
        block.scroll_end()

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

    BINDINGS: ClassVar[list[tuple[str, str, str]]] = [("escape", "abort", "Cancel")]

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
                yield _radio_set("ob-lang", list(LANG_LABELS), preselect=config.DEFAULT_LANGUAGE)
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
        ordered = config.order_models(names)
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
        language = LANG_LABELS[pi] if 0 <= pi < len(LANG_LABELS) else config.DEFAULT_LANGUAGE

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

    BINDINGS: ClassVar[list[tuple[str, str, str]]] = [("escape", "dismiss", "Cancel")]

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
        names = config.order_models(names)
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
    BINDINGS: ClassVar[list[tuple[str, str, str]]] = [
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
        self._checkin_timer = None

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
        self.reschedule_checkin()
        if carry:
            titles = ", ".join(t.get("title", "?") for t in carry[:5])
            self.query_one(ChatPane).say(
                f"[bold red]⤴ Carry-over detected:[/bold red] {len(carry)} unfinished "
                f"task(s): {titles}. Want to knock any out today?")

    def stop_checkin_timer(self) -> None:
        """Stop the active check-in interval timer if running."""
        if self._checkin_timer is not None:
            self._checkin_timer.stop()
            self._checkin_timer = None

    def reschedule_checkin(self) -> None:
        """Start or restart the background proactive check-in timer."""
        self.stop_checkin_timer()
        mins = config.get_agent_config().get("checkin_minutes", config.DEFAULT_CHECKIN_MINUTES)
        if mins and mins > 0:
            self._checkin_timer = self.set_interval(mins * 60, self.trigger_checkin)

    def trigger_checkin(self) -> None:
        """Fire native desktop notification + focus terminal + post check-in in ChatPane."""
        if not self.is_mounted:
            return
        cfg = config.get_agent_config()
        msg = agent.build_checkin_message(cfg)
        memory.log_activity("checkin", msg[:120])
        agent.record_assistant_message(msg)
        chat = self.query_one(ChatPane)
        chat._say_assistant(f"[bold green]Aether >[/bold green]  {msg}")
        threading.Thread(
            target=os_tools.trigger_checkin_alert,
            args=("AetherCLI Check-in", msg),
            daemon=True,
        ).start()

    def on_unmount(self) -> None:
        self.stop_checkin_timer()

    def _refresh_status(self) -> None:
        cfg = config.get_agent_config()
        st = os_tools.autostart_status()
        mins = cfg.get("checkin_minutes", config.DEFAULT_CHECKIN_MINUTES)
        timer_label = f"{mins}m" if mins and mins > 0 else "off"
        self._status.update(
            f"[green]● Ollama:[/green] {cfg['model']} @ {cfg['host']}   "
            f"[yellow]Check-in: {timer_label}[/yellow]   "
            f"[cyan]OS: {platform.system()}[/cyan]   "
            f"[magenta]Autostart: {'on' if st['enabled'] else 'off'}[/magenta]   "
            f"[dim]Ctrl+T autostart · Ctrl+M model · Ctrl+Q quit[/dim]")

    def refresh_task_panels(self) -> None:
        self.query_one(TaskWidget).refresh_data()
        self.query_one(MemoryWidget).refresh_data()

    # ------------------------------------------------------------------
    def action_quit(self) -> None:
        self.stop_checkin_timer()
        self.app.workers.cancel_all()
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
        # Auto-detect installed local Ollama models on startup / portable run.
        resolved_cfg, _installed, _changed = config.resolve_runtime_model()

        # Build and mount the primary screen explicitly.
        self.workspace = WorkspaceScreen()
        self.push_screen(self.workspace)

        # First launch: if onboarding hasn't completed, show the wizard on top.
        if not config.is_configured():
            self.push_screen(OnboardingScreen())
        # Seed the agent client with the resolved/configured host.
        cfg = config.get_agent_config() if config.is_configured() else resolved_cfg
        agent.set_host(cfg.get("host", config.DEFAULT_HOST), cfg.get("language"))

    def on_unmount(self) -> None:
        if self.workspace is not None:
            self.workspace.stop_checkin_timer()
        self.workers.cancel_all()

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
