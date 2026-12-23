#!/usr/bin/env bash
# 在 Linux / 魔搭本机打包上传实验包（不含大块 logs 可选）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
INCLUDE_LOGS="${INCLUDE_LOGS:-0}"
STAMP="$(date +%Y%m%d_%H%M)"
OUT="${1:-/mnt/workspace/a10_cuda_autotune_upload_${STAMP}.tar.gz}"

cd "${ROOT_DIR}"

if [ "${INCLUDE_LOGS}" = "1" ]; then
  tar -czf "${OUT}" README.md configs prompts scripts results docs
else
  tar -czf "${OUT}" \
    README.md configs prompts scripts \
    results/tables results/env results/perf results/quality \
    docs
fi

echo "OK: ${OUT}"
ls -lh "${OUT}"