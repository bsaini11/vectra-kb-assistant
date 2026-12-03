#!/usr/bin/env sh
# One-click start for macOS/Linux: first run sets everything up (~2-3 min), later runs start in seconds.
set -e
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
  echo "[1/3] Creating Python environment..."
  python3 -m venv .venv
  echo "[2/3] Installing packages - first run only, please wait..."
  .venv/bin/python -m pip install -q --disable-pip-version-check -r requirements-local.txt
fi

if [ ! -d .pgdata ]; then
  echo "[3/3] Loading the knowledge base..."
  .venv/bin/python ingest.py
fi

PORT="${PORT:-8000}"
echo "Vectra IT Assistant is starting on http://localhost:$PORT  (Ctrl+C to stop)"
if [ -z "$NO_BROWSER" ]; then
  (sleep 5; (open "http://localhost:$PORT" 2>/dev/null || xdg-open "http://localhost:$PORT" 2>/dev/null) || true) &
fi
exec .venv/bin/python server.py
