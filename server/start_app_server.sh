#!/usr/bin/env bash
set -euo pipefail

ROOT="${ASR_ROOT:-/data/asr/project/speech_recognition_system}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
cd "$ROOT"

mkdir -p logs

export ASR_CHECKPOINT="${ASR_CHECKPOINT:-$ROOT/checkpoints/server_full/best_model.pt}"
export ASR_TOKENIZER="${ASR_TOKENIZER:-$ROOT/checkpoints/server_full/tokenizer.json}"
export PORT="${PORT:-5000}"
export PYTHONUNBUFFERED=1

nohup "$PYTHON_BIN" app.py > logs/app_server.log 2>&1 &
echo $! > logs/app_server.pid
echo "app started, pid=$(cat logs/app_server.pid), port=$PORT"
echo "log: $ROOT/logs/app_server.log"
