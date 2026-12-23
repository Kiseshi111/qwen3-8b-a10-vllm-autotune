#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/frozen_bench.env"

mkdir -p "${MODELSCOPE_CACHE}" "${VLLM_CACHE_ROOT}" "$(dirname "${MODEL_DIR_AWQ}")" "${ARTIFACTS_DIR}"

if ! command -v modelscope >/dev/null 2>&1; then
  echo "ERROR: modelscope CLI 未安装，请先执行: pip install -U modelscope"
  exit 1
fi

echo "=== AWQ download ==="
echo "MODEL_ID_AWQ=${MODEL_ID_AWQ}"
echo "MODEL_DIR_AWQ=${MODEL_DIR_AWQ}"
echo "若 404 或无权，请在魔搭搜索「Qwen3-8B AWQ」确认仓库 id，并 export MODEL_ID_AWQ=... 后重试"
echo "===================="

echo "Downloading ${MODEL_ID_AWQ} -> ${MODEL_DIR_AWQ} ..."
modelscope download --model "${MODEL_ID_AWQ}" --local_dir "${MODEL_DIR_AWQ}"
echo "Done. Disk usage:"
du -sh "${MODEL_DIR_AWQ}"
echo ""
echo "起服示例（下载完成后）:"
echo "  QUANTIZATION=${QUANTIZATION_AWQ} OVERRIDE_MODEL_DIR=${MODEL_DIR_AWQ} bash serve_baseline.sh"