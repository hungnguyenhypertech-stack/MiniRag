#!/usr/bin/env bash
# Install the Python packages in requirements.txt into .venv when that file changed since the
# last install. The start scripts call this, so a new package never needs a manual step.
# The .venv here was made by uv and has no pip, so this uses uv when it exists, else python -m pip.
set -euo pipefail
cd "$(dirname "$0")"
stamp=.venv/.requirements-installed
if [ ! -f "$stamp" ] || [ requirements.txt -nt "$stamp" ]; then
  echo "Installing Python packages from requirements.txt ..."
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python .venv/bin/python -q -r requirements.txt
  else
    .venv/bin/python -m ensurepip --upgrade >/dev/null 2>&1 || true
    .venv/bin/python -m pip install -q -r requirements.txt
  fi
  touch "$stamp"
fi
