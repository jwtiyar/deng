#!/usr/bin/env bash
# Package the latest ct2-ckb checkpoint as the release model asset.
# Upload the resulting zip to the `model-v1` release on jwtiyar/deng.
set -euo pipefail

DENG_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ASR_ROOT="${1:-$DENG_ROOT/../kurdish-asr}"
PY="${PYTHON:-$DENG_ROOT/.venv/bin/python}"
OUT="${2:-deng-model-ct2-ckb.zip}"

cd "$DENG_ROOT"
CHECKPOINT="$("$PY" - "$ASR_ROOT" <<'PY'
import sys
from pathlib import Path
from server.models import find_latest_checkpoint
print(find_latest_checkpoint(Path(sys.argv[1])).path)
PY
)"

echo "Packaging $CHECKPOINT"
OUT="$(mkdir -p "$(dirname "$OUT")" && cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
(cd "$(dirname "$CHECKPOINT")" && zip -qr "$OUT" "$(basename "$CHECKPOINT")")
ls -lh "$OUT"
echo "Upload with: gh release upload model-v1 '$OUT' --repo jwtiyar/deng"
