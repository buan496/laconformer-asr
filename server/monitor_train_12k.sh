#!/usr/bin/env bash
set -euo pipefail

ROOT="${ASR_ROOT:-/data/asr/project/speech_recognition_system}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
cd "$ROOT"

echo "== Process =="
if [ -f logs/train_12k_server.pid ]; then
  PID="$(cat logs/train_12k_server.pid)"
  ps -p "$PID" -o pid,etime,stat,cmd || true
else
  echo "logs/train_12k_server.pid not found"
fi

echo
echo "== GPU =="
nvidia-smi || true

echo
echo "== Latest Log =="
tail -n 80 logs/train_12k_server.log || true

echo
echo "== Checkpoints =="
ls -lh checkpoints/server_12k 2>/dev/null || true

echo
echo "== Summary =="
if [ -f checkpoints/server_12k/train_summary.json ]; then
  "$PYTHON_BIN" - <<'PY'
import json
with open("checkpoints/server_12k/train_summary.json", encoding="utf-8") as f:
    data = json.load(f)
print(json.dumps(data.get("metrics", data), ensure_ascii=False, indent=2))
PY
else
  echo "train_summary.json not generated yet"
fi
