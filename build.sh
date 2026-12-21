#!/usr/bin/env bash
# Build a single-file AetherCLI executable with PyInstaller.
#   Linux:   ./build.sh            -> dist/aethercli
#   Windows: bash build.sh         -> dist\aethercli.exe
set -euo pipefail
cd "$(dirname "$0")"

if [ -x "venv/bin/python" ]; then
  PYTHON="venv/bin/python"
elif [ -x ".venv/bin/python" ]; then
  PYTHON=".venv/bin/python"
else
  PYTHON="$(command -v python3)"
fi

# make sure pyinstaller + build deps are present
"$PYTHON" -m pip install --quiet pyinstaller textual ollama rich requests

echo "==> Building single-file binary with $PYTHON"
rm -rf build dist

"$PYTHON" -m PyInstaller --onefile --clean --name aethercli \
    --collect-all textual \
    --collect-all rich \
    --add-data "aethercli/static:aethercli/static" \
    --hidden-import gi \
    --hidden-import gi.repository.WebKit2 \
    main.py

if [ -f "dist/aethercli.exe" ]; then
  echo "==> Build complete: dist/aethercli.exe (run on Windows with Ollama)"
else
  echo "==> Build complete: dist/aethercli (run on Linux with Ollama)"
fi
echo "Friends: install Ollama + pull a tool-capable model, then just run the binary."
