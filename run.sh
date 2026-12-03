#!/usr/bin/env sh
# One-click start for macOS/Linux. First run installs packages (~1-2 min); later runs start in seconds.
set -e
cd "$(dirname "$0")"

if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env - please add your OPENAI_API_KEY and PINECONE_API_KEY to it, then run this again."
  exit 1
fi

if [ ! -x .venv/bin/python ]; then
  echo "[1/2] Creating Python environment..."
  python3 -m venv .venv
fi
if [ ! -f .venv/installed.txt ]; then
  echo "[2/2] Installing packages - first run only, please wait..."
  .venv/bin/python -m pip install -q --disable-pip-version-check -r requirements.txt
  echo ok > .venv/installed.txt
fi

if grep -qi '^VECTOR_BACKEND=pgvector' .env; then
  .venv/bin/python -m pip install -q --disable-pip-version-check -r requirements-pgvector.txt
  [ -d .pgdata ] || .venv/bin/python ingest.py
fi

PORT="${PORT:-8000}"
echo "Vectra IT Assistant is starting on http://localhost:$PORT  (Ctrl+C to stop)"
if [ -z "$NO_BROWSER" ]; then
  (sleep 5; (open "http://localhost:$PORT" 2>/dev/null || xdg-open "http://localhost:$PORT" 2>/dev/null) || true) &
fi
exec .venv/bin/python server.py
