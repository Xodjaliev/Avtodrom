#!/usr/bin/env bash
# Avtodrom Smart — web server. Reads .env automatically (via config).
set -e
cd "$(dirname "$0")"
HOST="${WEB_HOST:-0.0.0.0}"
PORT="${WEB_PORT:-8000}"
echo "Starting Avtodrom Smart web on $HOST:$PORT ..."
exec venv/bin/uvicorn web.app:app --host "$HOST" --port "$PORT"
