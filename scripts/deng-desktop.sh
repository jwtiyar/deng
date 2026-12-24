#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ASR_ROOT="${DENG_ASR_ROOT:-$PROJECT_DIR/../kurdish-asr}"
PORT="${DENG_PORT:-8765}"
URL="http://127.0.0.1:${PORT}/"
LOG_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/deng"
LOG_FILE="$LOG_DIR/deng-${PORT}.log"

if [[ ! -d "$ASR_ROOT" ]]; then
  echo "Deng: kurdish-asr project not found at $ASR_ROOT" >&2
  exit 1
fi
if [[ ! -x "$PROJECT_DIR/.venv/bin/python" ]]; then
  echo "Deng: Python environment missing. Set it up with:" >&2
  echo "  cd \"$PROJECT_DIR\" && uv venv --python 3.14 .venv && uv pip install --python .venv/bin/python -r requirements-dev.txt" >&2
  exit 1
fi

latest_checkpoint_info() {
  PYTHONPATH="$PROJECT_DIR" "$PROJECT_DIR/.venv/bin/python" - "$ASR_ROOT" <<'PY'
import sys
from pathlib import Path
from server.models import find_latest_checkpoint

checkpoint = find_latest_checkpoint(Path(sys.argv[1]))
print(f"{checkpoint.name}\t{checkpoint.modified}")
PY
}

server_ready() {
  curl -fsS --max-time 2 -o /dev/null "$URL" 2>/dev/null
}

deng_pids() {
  local pid args cwd
  for pid in $(fuser "$PORT/tcp" 2>/dev/null || true); do
    args="$(ps -p "$pid" -o args= 2>/dev/null || true)"
    [[ "$args" == *"-m server"* ]] || continue
    cwd="$(readlink "/proc/$pid/cwd" 2>/dev/null || true)"
    if [[ "$args" == *"deng"* || "$args" == *"--asr-root $ASR_ROOT"* || "$cwd" == "$PROJECT_DIR" ]]; then
      printf '%s\n' "$pid"
    fi
  done
}

server_is_stale() {
  local pids="$1" pid etimes start now
  now="$(date +%s)"
  for pid in $pids; do
    etimes="$(ps -p "$pid" -o etimes= 2>/dev/null | tr -d '[:space:]')"
    [[ "$etimes" =~ ^[0-9]+$ ]] || continue
    start=$((now - etimes))
    if awk -v model_mtime="$LATEST_MTIME" -v server_start="$start" 'BEGIN { exit !(model_mtime > server_start + 1) }'; then
      return 0
    fi
  done
  return 1
}

stop_deng() {
  local pids pid
  pids="$(deng_pids)"
  [[ -z "$pids" ]] && return 0
  for pid in $pids; do kill "$pid" 2>/dev/null || true; done
  for _ in $(seq 1 50); do
    pids="$(deng_pids)"
    [[ -z "$pids" ]] && return 0
    sleep 0.1
  done
  for pid in $pids; do kill -9 "$pid" 2>/dev/null || true; done
}

open_browser() {
  [[ "${DENG_NO_OPEN:-}" == "1" ]] && return 0
  if command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$URL" >/dev/null 2>&1 &
  elif command -v chromium >/dev/null 2>&1; then
    chromium "$URL" >/dev/null 2>&1 &
  elif command -v google-chrome >/dev/null 2>&1; then
    google-chrome "$URL" >/dev/null 2>&1 &
  else
    echo "Deng: no browser launcher found; open $URL manually" >&2
  fi
}

latest_info="$(latest_checkpoint_info)" || {
  echo "Deng: no valid ct2-ckb* checkpoint found under $ASR_ROOT" >&2
  exit 1
}
IFS=$'\t' read -r LATEST_NAME LATEST_MTIME <<< "$latest_info"

if server_ready; then
  pids="$(deng_pids)"
  if [[ -n "$pids" ]] && server_is_stale "$pids"; then
    echo "Deng: checkpoint $LATEST_NAME is newer than the running server; restarting" >&2
    stop_deng
  else
    open_browser
    exit 0
  fi
fi

if [[ ! -f "$PROJECT_DIR/dist/index.html" ]]; then
  echo "Deng: building GUI…" >&2
  (cd "$PROJECT_DIR" && npm run build)
fi

mkdir -p "$LOG_DIR"
nohup "$PROJECT_DIR/.venv/bin/python" -m server --port "$PORT" --asr-root "$ASR_ROOT" \
  >"$LOG_FILE" 2>&1 </dev/null &
server_pid=$!

for _ in $(seq 1 100); do
  if server_ready; then
    open_browser
    exit 0
  fi
  if ! kill -0 "$server_pid" 2>/dev/null; then
    echo "Deng: server exited during startup. See $LOG_FILE" >&2
    tail -n 40 "$LOG_FILE" >&2 || true
    exit 1
  fi
  sleep 0.1
done

echo "Deng: server did not become ready. See $LOG_FILE" >&2
tail -n 40 "$LOG_FILE" >&2 || true
exit 1
