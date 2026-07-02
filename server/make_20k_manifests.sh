#!/usr/bin/env bash
set -euo pipefail

ROOT="${ASR_ROOT:-/data/asr/project/speech_recognition_system}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
cd "$ROOT"

mkdir -p data/manifests_server

"$PYTHON_BIN" scripts/make_manifest_subset.py \
  --input data/manifests_server/train_manifest.txt \
  --output data/manifests_server/train_manifest_20k.txt \
  --zh 10000 \
  --en 10000 \
  --seed 2026 \
  --shuffle

"$PYTHON_BIN" scripts/make_manifest_subset.py \
  --input data/manifests_server/val_manifest.txt \
  --output data/manifests_server/val_manifest_2k.txt \
  --zh 1000 \
  --en 1000 \
  --seed 2026 \
  --shuffle

"$PYTHON_BIN" - <<'PY'
from pathlib import Path
from collections import Counter

for name in ["train_manifest_20k.txt", "val_manifest_2k.txt"]:
    counter = Counter()
    missing = 0
    rows = 0
    for line in Path("data/manifests_server", name).open(encoding="utf-8"):
        path, _text, lang = line.rstrip("\n").split("|")
        rows += 1
        counter[lang] += 1
        missing += int(not Path(path).exists())
    print(name, rows, dict(counter), "missing", missing)
PY
