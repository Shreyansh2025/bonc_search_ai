#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# start.sh — Production startup script for the standalone BONC Search AI API.
#
# First-time setup:
#   chmod +x start.sh
#
# Run:
#   ./start.sh
# ---------------------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ -f .env ]; then
  echo "[start.sh] Loading .env"
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

echo "[start.sh] Starting BONC Search AI on ${HOST:-127.0.0.1}:${PORT:-8002} with ${WEB_CONCURRENCY:-1} worker(s)..."

if [ -x "$SCRIPT_DIR/venv/bin/gunicorn" ]; then
  # shellcheck disable=SC1091
  source "$SCRIPT_DIR/venv/bin/activate"
  exec "$SCRIPT_DIR/venv/bin/gunicorn" -c gunicorn.conf.py app.search_main:app
elif [ -x "$SCRIPT_DIR/.venv/bin/gunicorn" ]; then
  # shellcheck disable=SC1091
  source "$SCRIPT_DIR/.venv/bin/activate"
  exec "$SCRIPT_DIR/.venv/bin/gunicorn" -c gunicorn.conf.py app.search_main:app
else
  exec gunicorn -c gunicorn.conf.py app.search_main:app
fi
