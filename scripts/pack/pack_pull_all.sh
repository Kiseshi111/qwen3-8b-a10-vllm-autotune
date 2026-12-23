#!/usr/bin/env bash
# 魔搭 DSW：打包本实验目录，下载到本机后解压至包根目录。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
STAMP="$(date +%Y%m%d_%H%M)"
OUT="${1:-/mnt/workspace/a10_cuda_pull_all_${STAMP}.tar.gz}"

cd "${ROOT_DIR}"

EXTRA=()
[ -d outputs ] && EXTRA+=(outputs)

echo "=== Packing to ${OUT} ==="
echo "  configs/ prompts/ scripts/ results/ docs/ README.md"
[ -d outputs ] && echo "  outputs/ (evalscope reports)"

tar -czf "${OUT}" \
  README.md \
  configs \
  prompts \
  scripts \
  results \
  docs \
  "${EXTRA[@]}"

echo "OK"
ls -lh "${OUT}"
echo ""
echo "DSW 下载 ${OUT} 后本机解压："
echo "  tar -xzf a10_cuda_pull_all_${STAMP}.tar.gz -C path/to/a10_cuda_autotune"