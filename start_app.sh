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
api_pid=$!
# Start the web app only once the API answers: Vite is ready in a fraction of a second, the API needs a few
# seconds to import its packages, and a browser tab left open would otherwise get "proxy error" right away.
echo "Waiting for the API on port $API_PORT ..."
for _ in $(seq 1 120); do
  if curl -s -o /dev/null "http://127.0.0.1:$API_PORT/openapi.json"; then break; fi
  if ! kill -0 "$api_pid" 2>/dev/null; then echo "The API stopped while starting (see the error above)."; exit 1; fi
  sleep 0.5
done
(cd web && npx vite --port "$WEB_PORT" --strictPort --bypass-lock) &   # ports were checked above
wait
