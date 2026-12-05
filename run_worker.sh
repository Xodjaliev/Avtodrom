#!/usr/bin/env bash
# Avtodrom Smart — processing worker (heavy: YOLO + OCR). Run on a GPU host.
set -e
cd "$(dirname "$0")"
# Pull REDIS_URL / queue name from .env if present.
REDIS_URL=$(grep -E '^REDIS_URL=' .env 2>/dev/null | head -1 | cut -d= -f2- | tr -d '"')
QUEUE=$(grep -E '^RQ_QUEUE_NAME=' .env 2>/dev/null | head -1 | cut -d= -f2- | tr -d '"')
REDIS_URL="${REDIS_URL:-redis://localhost:6379/0}"
QUEUE="${QUEUE:-avtodrom}"
# macOS: avoid fork+torch crashes (harmless on Linux).
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
echo "Starting worker on queue '$QUEUE' (redis: $REDIS_URL) ..."
exec venv/bin/rq worker --worker-class rq.SimpleWorker --url "$REDIS_URL" "$QUEUE"
