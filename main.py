#!/usr/bin/env python3
"""AetherCLI entry point.

Launches the Textual TUI. Falls back to a minimal rich REPL when stdout is
not a TTY or --no-tui is given, so headless environments still work.
"""
import argparse
import sys

from aethercli import config


def _repl_fallback() -> None:
    """Tiny rich REPL for non-TUI environments."""
    try:
        from rich.console import Console
        from rich.panel import Panel

        from aethercli import agent

        console = Console()
        config.resolve_runtime_model()
        agent_cfg = config.get_agent_config()
        agent.set_host(agent_cfg["host"], agent_cfg.get("language"))
        console.print(Panel(
            "[bold]AetherCLI (repl mode)[/bold] — model "
            f"{agent_cfg['model']} @ {agent_cfg['host']}\n"
            "[dim]Type 'exit' to quit.[/dim]"))
        while True:
            try:
                user = console.input("[bold cyan]You >[/bold cyan] ")
            except (EOFError, KeyboardInterrupt):
                break
            if not user.strip():
                continue
            dismiss, d_lang = agent.detect_dismissal(user.strip())
            if dismiss:
                console.print(agent.dismissal_goodbye(d_lang, agent_cfg.get("checkin_minutes")))
                break
            try:
                parts = agent.run_chat_sync(user.strip())
                for p in parts:
                    if p:
                        console.print(p)
            except Exception as exc:  # noqa: BLE001
                console.print(f"[red]Error:[/red] {exc}")
    except ImportError:
        print("textual/rich not available; install deps: pip install -r requirements.txt")
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aether — Local AI Personal Companion")
    parser.add_argument("--daemon", action="store_true",
                        help="run background check-in watcher silently")
    parser.add_argument("--checkin", action="store_true",
                        help="open the desktop app with a proactive check-in greeting")
    parser.add_argument("--tui", action="store_true",
                        help="launch the legacy Textual terminal interface")
    parser.add_argument("--no-tui", action="store_true",
                        help="force minimal REPL mode")
    args = parser.parse_args()

    if args.daemon:
        from aethercli.web_app import run_daemon
        run_daemon()
        return

    if args.no_tui:
        _repl_fallback()
        return

    if args.tui:
        if not sys.stdout.isatty():
            _repl_fallback()
            return
        try:
            from aethercli.app import AetherApp
        except ImportError as exc:
            print(f"Missing TUI module ({exc}). Install deps: pip install -r requirements.txt")
            sys.exit(1)
        AetherApp().run()
        return

    from aethercli.web_app import launch_desktop_app
    launch_desktop_app(initial_checkin=args.checkin)


if __name__ == "__main__":
    main()
