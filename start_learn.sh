#!/usr/bin/env bash
# Start the lessons ("Học RAG", Streamlit, :8501). Open http://localhost:8501 . Ctrl+C stops it.
# The MiniRag app is separate: ./start_app.sh
set -euo pipefail
cd "$(dirname "$0")"
./deps.sh
cd learn
exec ../.venv/bin/streamlit run app.py --server.port "${LEARN_PORT:-8501}"
