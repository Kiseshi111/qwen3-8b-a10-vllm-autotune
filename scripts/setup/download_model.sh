#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/frozen_bench.env"

mkdir -p "${MODELSCOPE_CACHE}" "${VLLM_CACHE_ROOT}" "$(dirname "${MODEL_DIR}")" "${ARTIFACTS_DIR}"

if ! command -v modelscope >/dev/null 2>&1; then
  echo "ERROR: modelscope CLI 未安装，请先执行: pip install -U modelscope"
  exit 1
fi

echo "Downloading ${MODEL_ID} -> ${MODEL_DIR} ..."
modelscope download --model "${MODEL_ID}" --local_dir "${MODEL_DIR}"
echo "Done. Disk usage:"
du -sh "${MODEL_DIR}"
