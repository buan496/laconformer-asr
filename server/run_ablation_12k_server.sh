#!/usr/bin/env bash
set -euo pipefail

ROOT="${ASR_12K_ROOT:-/data/asr_12k}"
PROJECT="$ROOT/project/speech_recognition_system"
PYTHON_BIN="${PYTHON_BIN:-python3}"

cd "$PROJECT"
mkdir -p "$ROOT/logs" "$ROOT/checkpoints/ablation_12k"

export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-24}"
NUM_WORKERS="${NUM_WORKERS:-8}"
LR="${LR:-0.0005}"
WARMUP_STEPS="${WARMUP_STEPS:-2000}"
LANG_LOSS_WEIGHT="${LANG_LOSS_WEIGHT:-0.1}"
TRAIN_MANIFEST="${TRAIN_MANIFEST:-$ROOT/manifests/train_manifest_12k.txt}"
VAL_MANIFEST="${VAL_MANIFEST:-$ROOT/manifests/val_manifest_2k.txt}"
TOKENIZER="${TOKENIZER:-$ROOT/checkpoints/server_12k_tuned/tokenizer.json}"

if [ ! -f "$TOKENIZER" ]; then
  TOKENIZER="$ROOT/checkpoints/ablation_12k/tokenizer.json"
fi

run_case() {
  local name="$1"
  shift
  local checkpoint_dir="$ROOT/checkpoints/ablation_12k/$name"
  local log_file="$ROOT/logs/ablation_12k_${name}.log"

  mkdir -p "$checkpoint_dir"
  echo "============================================================"
  echo "Ablation case: $name"
  echo "Log: $log_file"
  echo "Checkpoint: $checkpoint_dir"
  echo "============================================================"

  "$PYTHON_BIN" scripts/train.py \
    --train_manifest "$TRAIN_MANIFEST" \
    --val_manifest "$VAL_MANIFEST" \
    --tokenizer "$TOKENIZER" \
    --checkpoint_dir "$checkpoint_dir" \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --n_conformer 12 \
    --d_model 256 \
    --inject_layer 6 \
    --device cuda \
    --lr "$LR" \
    --warmup_steps "$WARMUP_STEPS" \
    --lang_loss_weight "$LANG_LOSS_WEIGHT" \
    --num_workers "$NUM_WORKERS" \
    --save_every 1 \
    --no_augment \
    --auto_resume \
    "$@" 2>&1 | tee "$log_file"
}

# Default cases are enough for the paper ablation table.
# Override CASES if needed, for example:
# CASES="full no_injection no_laf inject_3 inject_9 inject_11" bash server/run_ablation_12k_server.sh
CASES="${CASES:-full no_injection no_laf}"

for case_name in $CASES; do
  case "$case_name" in
    full)
      run_case "full"
      ;;
    no_injection)
      run_case "no_injection" --disable_lang_injection
      ;;
    no_laf)
      run_case "no_laf" --disable_laf
      ;;
    inject_3)
      run_case "inject_3" --inject_layer 3
      ;;
    inject_9)
      run_case "inject_9" --inject_layer 9
      ;;
    inject_11)
      run_case "inject_11" --inject_layer 11
      ;;
    *)
      echo "Unknown ablation case: $case_name" >&2
      exit 1
      ;;
  esac
done

echo "All ablation cases finished."
