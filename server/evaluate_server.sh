#!/usr/bin/env bash
set -euo pipefail

ROOT="${ASR_ROOT:-/data/asr/project/speech_recognition_system}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
cd "$ROOT"

mkdir -p results

CHECKPOINT="${CHECKPOINT:-checkpoints/server_full/best_model.pt}"
TOKENIZER="${TOKENIZER:-checkpoints/server_full/tokenizer.json}"
MANIFEST="${MANIFEST:-data/manifests_server/test_manifest.txt}"
OUTPUT="${OUTPUT:-results/test_eval.json}"

"$PYTHON_BIN" scripts/evaluate_asr.py \
  --manifest "$MANIFEST" \
  --checkpoint "$CHECKPOINT" \
  --tokenizer "$TOKENIZER" \
  --output "$OUTPUT" \
  2>&1 | tee results/evaluate.log
