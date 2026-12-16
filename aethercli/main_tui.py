"""Module entry so the autostart .desktop file can run:
    python -m aethercli.main_tui
Requires running from the repo root (or repo on PYTHONPATH).
"""
from .app import AetherApp

if __name__ == "__main__":
    AetherApp().run()
