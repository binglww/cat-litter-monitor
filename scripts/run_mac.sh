#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
UVICORN="$ROOT_DIR/.venv/bin/uvicorn"

if [[ ! -x "$UVICORN" ]]; then
  echo "Virtualenv not found at $ROOT_DIR/.venv. Please create it and install backend/requirements.txt."
  exit 1
fi

RESTART=0
if [[ "${1:-}" == "--restart" ]]; then
  RESTART=1
  shift
fi

MODE="${1:-full}"

EXISTING_PIDS="$(pgrep -f "uvicorn app.main:app" || true)"
if [[ -n "$EXISTING_PIDS" ]]; then
  if [[ "$RESTART" -eq 1 ]]; then
    echo "Stopping existing Cat Litter Monitor process(es): $EXISTING_PIDS"
    kill $EXISTING_PIDS 2>/dev/null || true
    for _ in 1 2 3 4 5 6; do
      sleep 0.5
      STILL_ALIVE="$(pgrep -f "uvicorn app.main:app" || true)"
      [[ -z "$STILL_ALIVE" ]] && break
    done
    STILL_ALIVE="$(pgrep -f "uvicorn app.main:app" || true)"
    if [[ -n "$STILL_ALIVE" ]]; then
      echo "Force-stopping stubborn process(es): $STILL_ALIVE"
      kill -9 $STILL_ALIVE 2>/dev/null || true
      sleep 0.5
    fi
  else
    echo "Cat Litter Monitor is already running (PID: $EXISTING_PIDS)."
    echo "Use './scripts/run_mac.sh --restart $MODE' to replace it instead of spawning a duplicate."
    exit 1
  fi
fi

HOST="${CLM_API_HOST:-0.0.0.0}"
PORT="${CLM_API_PORT:-8080}"

echo "Starting Cat Litter Monitor (single-process unified mode=$MODE)..."
echo "Web Dashboard: http://127.0.0.1:$PORT (LAN: http://$HOST:$PORT)"

export CLM_MODE="$MODE"
export CLM_ENABLE_WORKER="true"
export PYTHONPATH="$ROOT_DIR/backend"

# Hold both PreventUserIdleSystemSleep (-i) and PreventSystemSleep on AC (-s) on macOS
if [[ "$(uname -s)" == "Darwin" ]] && command -v caffeinate >/dev/null 2>&1; then
  exec caffeinate -is "$UVICORN" app.main:app --host "$HOST" --port "$PORT"
else
  exec "$UVICORN" app.main:app --host "$HOST" --port "$PORT"
fi
