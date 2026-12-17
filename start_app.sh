#!/usr/bin/env bash
# Start the MiniRag app: the API (FastAPI, :8000) and the web app (React, :5173).
# Open http://localhost:5173 . Ctrl+C stops both.
# The lessons are a separate app: ./start_learn.sh
set -euo pipefail
cd "$(dirname "$0")"
API_PORT="${API_PORT:-8000}"
WEB_PORT="${WEB_PORT:-5173}"
for port in "$API_PORT" "$WEB_PORT"; do
  if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Port $port is already in use (an earlier ./start_app.sh still running?):"
    lsof -nP -iTCP:"$port" -sTCP:LISTEN | tail -n +2
    echo "Stop it first, or choose other ports: API_PORT=8001 WEB_PORT=5174 ./start_app.sh"
    exit 1
  fi
done
./deps.sh
if [ ! -d web/node_modules ]; then (cd web && npm install --no-audit --no-fund); fi
export MINIRAG_API="http://localhost:$API_PORT"   # where the web app's dev proxy sends /api
trap 'kill 0' EXIT INT TERM
.venv/bin/uvicorn api.main:app --port "$API_PORT" &
(cd web && npx vite --port "$WEB_PORT" --strictPort --bypass-lock) &   # ports were checked above
wait
