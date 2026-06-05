#!/usr/bin/env bash
# Runs the MOF Analysis Assistant locally: backend (FastAPI) + frontend (Streamlit)
set -e

ROOT="$(cd "$(dirname "$0")" && pwd)"
VENV="$ROOT/.venv"
PY="$VENV/bin/python"

if [ ! -x "$PY" ]; then
  echo "Virtual environment not found. First run: python3.10 -m venv .venv && .venv/bin/pip install -r backend/requirements.txt"
  exit 1
fi

# Load .env (if present)
if [ -f "$ROOT/.env" ]; then
  set -a; . "$ROOT/.env"; set +a
fi

echo ">>> Starting backend (http://localhost:8000) ..."
cd "$ROOT/backend"
"$PY" -m uvicorn app.main:app --host 0.0.0.0 --port 8000 &
BACKEND_PID=$!

cleanup() { echo; echo ">>> Shutting down..."; kill $BACKEND_PID 2>/dev/null || true; }
trap cleanup EXIT INT TERM

sleep 3
echo ">>> Starting frontend (http://localhost:8501) ..."
cd "$ROOT/frontend"
BACKEND_URL="http://localhost:8000" "$PY" -m streamlit run app.py
