#!/usr/bin/env bash
set -euo pipefail

ROOT="${ASR_ROOT:-/data/asr/project/speech_recognition_system}"
DATA_ROOT="${ASR_DATA_ROOT:-/data/asr/dataset}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

cd "$ROOT"

echo "== GPU =="
nvidia-smi || true

echo "== Python =="
"$PYTHON_BIN" - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
PY

echo "== Dataset =="
test -d "$DATA_ROOT/aishell/data_aishell/wav/train" && echo "AISHELL train: ok"
test -d "$DATA_ROOT/aishell/data_aishell/wav/dev" && echo "AISHELL dev: ok"
test -d "$DATA_ROOT/aishell/data_aishell/wav/test" && echo "AISHELL test: ok"
test -d "$DATA_ROOT/librispeech/LibriSpeech/train-clean-100" && echo "LibriSpeech train-clean-100: ok"
test -d "$DATA_ROOT/librispeech/LibriSpeech/dev-clean" && echo "LibriSpeech dev-clean: ok"
test -d "$DATA_ROOT/librispeech/LibriSpeech/test-clean" && echo "LibriSpeech test-clean: ok"

echo "== Import =="
"$PYTHON_BIN" - <<'PY'
import sys
sys.path.insert(0, "src")
from speech_recognition.model import ConformerASR
from speech_recognition.dataset import Tokenizer
print("project import: ok")
PY
