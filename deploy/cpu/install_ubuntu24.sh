#!/usr/bin/env bash
set -euo pipefail

# Ubuntu 24.04 CPU部署安装脚本。
# 服务器只负责网页演示和模型推理，不在该机器上训练模型。

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_DIR"

sudo apt-get update
sudo apt-get install -y python3-venv python3-pip ffmpeg nginx

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip wheel setuptools

# 安装CPU版PyTorch和torchaudio，适合无GPU或低配置云服务器推理。
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r deploy/cpu/requirements.txt

echo "安装完成。可以执行: bash deploy/cpu/start_server.sh"
