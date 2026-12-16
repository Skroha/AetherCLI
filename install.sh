#!/usr/bin/env bash
set -e
echo "🚀 Setting up Aether — Local AI Personal Companion..."
cd "$(dirname "$0")"

# 1. Install system GTK/WebKit2 & Tray dependencies on Ubuntu/Debian
if command -v apt >/dev/null 2>&1; then
  echo "📦 Installing native window & tray libraries..."
  sudo apt update && sudo apt install -y python3-venv python3-gi gir1.2-webkit2-4.1 gir1.2-ayatanaappindicator3-0.1
fi

# 2. Create virtual environment with system-site-packages (for GTK/WebKit2)
if [ ! -d "venv" ]; then
  python3 -m venv --system-site-packages venv
fi

venv/bin/pip install --upgrade pip
venv/bin/pip install -r requirements.txt

# 3. Create desktop app launcher & icon
mkdir -p ~/.local/share/icons ~/.local/share/applications
cat << 'ICON' > ~/.local/share/icons/aethercli.svg
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">
  <defs>
    <linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#0f172a"/><stop offset="100%" stop-color="#1e293b"/></linearGradient>
    <linearGradient id="a" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#38bdf8"/><stop offset="100%" stop-color="#818cf8"/></linearGradient>
  </defs>
  <rect width="128" height="128" rx="28" fill="url(#g)" stroke="#38bdf8" stroke-width="4"/>
  <path d="M64 26 L96 98 H80 L72 78 H56 L48 98 H32 Z M64 46 L59 64 H69 Z" fill="url(#a)"/>
  <circle cx="94" cy="34" r="7" fill="#22c55e"/>
</svg>
ICON

APP_DIR="$(pwd)"
cat << DESK > ~/.local/share/applications/aethercli.desktop
[Desktop Entry]
Version=1.0
Type=Application
Name=Aether
Comment=Local AI Personal Companion
Exec=$APP_DIR/venv/bin/python $APP_DIR/main.py
Icon=$HOME/.local/share/icons/aethercli.svg
Terminal=false
Categories=Utility;Development;
StartupWMClass=Aether
StartupNotify=true
DESK
chmod +x ~/.local/share/applications/aethercli.desktop
update-desktop-database ~/.local/share/applications/ 2>/dev/null || true

echo "✅ Installation complete! Launching Aether..."
nohup "$APP_DIR/venv/bin/python" "$APP_DIR/main.py" >/dev/null 2>&1 &
