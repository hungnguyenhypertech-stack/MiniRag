#!/usr/bin/env bash
# Start the MiniRag app: the API (FastAPI, :8000) and the web app (React, :5173).
# Open http://localhost:5173 . Ctrl+C stops both.
# The lessons are a separate app: ./start_learn.sh
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -d web/node_modules ]; then (cd web && npm install --no-audit --no-fund); fi
trap 'kill 0' EXIT INT TERM
.venv/bin/uvicorn api.main:app --port "${API_PORT:-8000}" &
(cd web && npm run dev) &
wait
