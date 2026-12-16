# AetherCLI — Local AI Personal Manager & OS Navigator

Offline-first TUI dashboard powered by your local **Ollama** instance.
Sharp, proactive, manager-like persona. Bilingual English / Banglish.
Zero cloud. All personal data stays in `~/.aether-cli/`.

## Requirements
- Python 3.10+
- [Ollama](https://ollama.com) running locally with a tool-capable model
  (recommended: `qwen3:8b`, `llama3.1`, `mistral`)

## Install
    bash create_aether.sh          # scaffold + venv + deps + smoke test
    cd ~/AetherCLI

## Run
    source venv/bin/activate
    python main.py

First launch opens an onboarding wizard: it auto-detects Ollama, lists your
local models, asks for your name and language style, then drops you into the
workspace.

## Layout
    ~/AetherCLI/
    ├── main.py               # entry point (TUI + headless REPL fallback)
    ├── aethercli/
    │   ├── app.py            # Textual TUI (sidebar, chat, modals, hotkeys)
    │   ├── agent.py          # persona, tool-calling loop, streaming, think-strip
    │   ├── memory.py         # tasks.json / profile.json / daily_logs.json
    │   ├── os_tools.py       # cross-platform OS navigation + notifications
    │   └── config.py         # ~/.aether-cli/config.json store
    ├── build.sh              # pyinstaller single-file build
    └── requirements.txt

Your data (portable, per-user):
    ~/.aether-cli/
    ├── config.json     # host, model, name, language, autostart
    ├── tasks.json      # task store
    ├── profile.json    # self-learned facts & preferences
    └── daily_logs.json# activity log

## Keybindings
| Key    | Action                                       |
|--------|---------------------------------------------|
| Ctrl+T | Toggle auto-popup on system boot            |
| Ctrl+M | Switch active model                          |
| Ctrl+Q | Quit                                         |
| Space  | (tasks table focused) toggle selected task   |
| Delete | (tasks table focused) delete selected task   |

## Build a standalone binary (share with friends on GitHub/Telegram)
    cd ~/AetherCLI && bash build.sh
    # Linux:   dist/aethercli
    # Windows: dist\aethercli.exe  (run build.sh from a Windows shell)

Friends just run the binary on a machine with Ollama + a tool-capable model;
the onboarding wizard handles the rest. No config needed.

## Autostart
Toggle inside the app with `Ctrl+T`:
- Linux:   `~/.config/autostart/aethercli.desktop` (terminal window on login)
- Windows: `aethercli.cmd` in the user Startup folder

## Factory reset
    rm -rf ~/.aether-cli
