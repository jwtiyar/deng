#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ASR_ROOT="${DENG_ASR_ROOT:-$PROJECT_DIR/../kurdish-asr}"

if [[ ! -d "$ASR_ROOT" ]]; then
  echo "Deng: kurdish-asr project not found at $ASR_ROOT" >&2
  exit 1
fi
if [[ ! -x "$PROJECT_DIR/.venv/bin/python" ]]; then
  echo "Deng: Python environment missing. Set it up with:" >&2
  echo "  cd \"$PROJECT_DIR\" && uv venv --python 3.14 .venv && uv pip install --python .venv/bin/python -r requirements-dev.txt" >&2
  exit 1
fi

cd "$PROJECT_DIR"
exec "$PROJECT_DIR/.venv/bin/python" -m deng --asr-root "$ASR_ROOT" "$@"
