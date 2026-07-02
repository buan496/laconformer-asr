#!/usr/bin/env bash
set -euo pipefail

# CPU演示服务启动脚本。为2核2GB服务器限制线程数，避免推理时占满内存。

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_DIR"

export ASR_CHECKPOINT="${ASR_CHECKPOINT:-$PROJECT_DIR/checkpoints/asr/best_model.pt}"
export ASR_TOKENIZER="${ASR_TOKENIZER:-$PROJECT_DIR/checkpoints/asr/tokenizer.json}"
export ASR_MAX_UPLOAD_MB="${ASR_MAX_UPLOAD_MB:-80}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PORT="${PORT:-5000}"

source .venv/bin/activate

# 单worker更适合小内存服务器；timeout放宽，避免较长音频推理时被误杀。
exec gunicorn app:app \
  --workers 1 \
  --bind "127.0.0.1:${PORT}" \
  --timeout 300 \
  --access-logfile - \
  --error-logfile -
