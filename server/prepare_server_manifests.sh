#!/usr/bin/env bash
set -euo pipefail

ROOT="${ASR_ROOT:-/data/asr/project/speech_recognition_system}"
DATA_ROOT="${ASR_DATA_ROOT:-/data/asr/dataset}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

cd "$ROOT"

mkdir -p data/manifests_server

COMMON_ARGS=(
  --map "H:/speech/dataset/aishell/data_aishell=$DATA_ROOT/aishell/data_aishell"
  --map "H:/speech/dataset/librispeech/LibriSpeech=$DATA_ROOT/librispeech/LibriSpeech"
)

"$PYTHON_BIN" scripts/rewrite_manifest_paths.py \
  --input data/manifests/train_manifest.txt \
  --output data/manifests_server/train_manifest.txt \
  "${COMMON_ARGS[@]}"

"$PYTHON_BIN" scripts/rewrite_manifest_paths.py \
  --input data/manifests/val_manifest.txt \
  --output data/manifests_server/val_manifest.txt \
  "${COMMON_ARGS[@]}"

"$PYTHON_BIN" scripts/rewrite_manifest_paths.py \
  --input data/manifests/test_manifest.txt \
  --output data/manifests_server/test_manifest.txt \
  "${COMMON_ARGS[@]}"

"$PYTHON_BIN" - <<'PY'
from pathlib import Path
from collections import Counter

base = Path("data/manifests_server")
for name in ["train_manifest.txt", "val_manifest.txt", "test_manifest.txt"]:
    counts = Counter()
    missing = 0
    rows = 0
    for line in (base / name).open(encoding="utf-8"):
        path, _text, lang = line.rstrip("\n").split("|")
        rows += 1
        counts[lang] += 1
        missing += int(not Path(path).exists())
    print(name, rows, dict(counts), "missing", missing)
PY
