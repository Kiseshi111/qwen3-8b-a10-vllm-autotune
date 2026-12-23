#!/usr/bin/env bash
set -euo pipefail

# 魔搭 GPU 环境 24G：ubuntu22.04-cuda13.0.3-py312-torch2.13.0
# 仅在 import vllm 失败时运行本脚本

pip install -U modelscope

if python3 -c "import vllm" 2>/dev/null; then
  python3 -c "import vllm; print('vllm already installed:', vllm.__version__)"
  exit 0
fi

echo "Installing vLLM for CUDA 13 (cu130 index) ..."
pip install vllm --extra-index-url https://download.pytorch.org/whl/cu130
python3 -c "import vllm; print('vllm', vllm.__version__)"