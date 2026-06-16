#!/bin/bash
# Double-click this file on a Mac to start the tool.
# It uses the dependencies bundled in .venv-1 (no pip install needed).
# Requirement: python.org Python 3.13 for macOS must be installed
#   (https://www.python.org/downloads/). If the bundled environment does
#   not start, run instead:  pip install -r requirements.txt
#                            python webapp/server.py
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR" || exit 1
if [ -x ".venv-1/bin/python" ] && .venv-1/bin/python -c "import pandas" 2>/dev/null; then
  PY=".venv-1/bin/python"
else
  echo "Bundled environment not usable here; falling back to system python3."
  echo "If this fails, run: pip install -r requirements.txt"
  PY="python3"
fi
exec "$PY" webapp/server.py
