#!/usr/bin/env bash
set -euo pipefail

ROOT="${ASR_ROOT:-/data/asr/project/speech_recognition_system}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
cd "$ROOT"

mkdir -p logs checkpoints/server_smoke

export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

"$PYTHON_BIN" scripts/train.py \
  --train_manifest data/manifests_server/train_manifest.txt \
  --val_manifest data/manifests_server/val_manifest.txt \
  --tokenizer checkpoints/server_smoke/tokenizer.json \
  --checkpoint_dir checkpoints/server_smoke \
  --epochs 2 \
  --batch_size 4 \
  --n_conformer 4 \
  --d_model 64 \
  --inject_layer 2 \
  --device cuda \
  --lr 0.001 \
  --warmup_steps 20 \
  --num_workers 2 \
  --smoke_test \
  2>&1 | tee logs/smoke_server.log
