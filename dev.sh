#!/usr/bin/env bash
# Start the whole app for development: API (:8000), lessons in Streamlit (:8501), web app (:5173).
# Ctrl+C stops all three. Open http://localhost:5173
set -euo pipefail
cd "$(dirname "$0")"
trap 'kill 0' EXIT INT TERM
.venv/bin/uvicorn api.main:app --port 8000 &
.venv/bin/streamlit run app.py --server.port 8501 --server.headless true &
(cd web && npm run dev) &
wait
