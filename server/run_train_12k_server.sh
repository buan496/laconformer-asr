#!/usr/bin/env bash
set -euo pipefail

ROOT="${ASR_ROOT:-/data/asr/project/speech_recognition_system}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
cd "$ROOT"

mkdir -p logs checkpoints/server_12k

export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

EPOCHS="${EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-6}"
LR="${LR:-0.001}"
WARMUP_STEPS="${WARMUP_STEPS:-1000}"

nohup "$PYTHON_BIN" scripts/train.py \
  --train_manifest data/manifests_server/train_manifest_12k.txt \
  --val_manifest data/manifests_server/val_manifest_2k.txt \
  --tokenizer checkpoints/server_12k/tokenizer.json \
  --checkpoint_dir checkpoints/server_12k \
  --epochs "$EPOCHS" \
  --batch_size "$BATCH_SIZE" \
  --n_conformer 12 \
  --d_model 256 \
  --inject_layer 6 \
  --device cuda \
  --lr "$LR" \
  --warmup_steps "$WARMUP_STEPS" \
  --num_workers "$NUM_WORKERS" \
  --save_every 1 \
  --auto_resume \
  > logs/train_12k_server.log 2>&1 &

echo $! > logs/train_12k_server.pid
echo "12k training started, pid=$(cat logs/train_12k_server.pid)"
echo "log: $ROOT/logs/train_12k_server.log"
