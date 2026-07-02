#!/usr/bin/env bash
set -euo pipefail

ROOT="${ASR_ROOT:-/data/asr/project/speech_recognition_system}"
VENV="${ASR_VENV:-/data/asr/venv/asr_thesis}"
WHEELHOUSE="${ASR_WHEELHOUSE:-/data/asr/wheelhouse}"

python3.10 -m venv "$VENV"
source "$VENV/bin/activate"
python -m pip install --upgrade pip
python -m pip install --no-index --find-links "$WHEELHOUSE" -r "$ROOT/server/requirements_server.txt"

python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
PY
