#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export PACKAGE_ROOT="${PACKAGE_ROOT:-${ROOT_DIR}}"
# shellcheck source=/dev/null
source "${ROOT_DIR}/configs/frozen_bench.env"

mkdir -p "${VLLM_CACHE_ROOT}" "${ARTIFACTS_DIR}" "${LOGS_DIR}"

MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-0}"
ENABLE_CHUNKED_PREFILL="${ENABLE_CHUNKED_PREFILL:-}"
QUANTIZATION="${QUANTIZATION:-}"
OVERRIDE_MODEL_DIR="${OVERRIDE_MODEL_DIR:-${MODEL_DIR}}"
OVERRIDE_GPU_MEM_UTIL="${OVERRIDE_GPU_MEM_UTIL:-${GPU_MEM_UTIL}}"
OVERRIDE_MAX_MODEL_LEN="${OVERRIDE_MAX_MODEL_LEN:-${MAX_MODEL_LEN}}"

CMD=(
  vllm serve "${OVERRIDE_MODEL_DIR}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --dtype "${DTYPE}"
  --gpu-memory-utilization "${OVERRIDE_GPU_MEM_UTIL}"
  --max-model-len "${OVERRIDE_MAX_MODEL_LEN}"
  --host 0.0.0.0
  --port "${PORT}"
)

if [ "${ENABLE_PREFIX_CACHING}" = "1" ]; then
  CMD+=(--enable-prefix-caching)
else
  CMD+=(--no-enable-prefix-caching)
fi

if [ -n "${MAX_NUM_BATCHED_TOKENS}" ]; then
  CMD+=(--max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}")
fi

if [ -n "${MAX_NUM_SEQS}" ]; then
  CMD+=(--max-num-seqs "${MAX_NUM_SEQS}")
fi

if [ "${ENABLE_CHUNKED_PREFILL}" = "1" ]; then
  CMD+=(--enable-chunked-prefill)
elif [ "${ENABLE_CHUNKED_PREFILL}" = "0" ]; then
  CMD+=(--no-enable-chunked-prefill)
fi

if [ -n "${QUANTIZATION}" ]; then
  CMD+=(--quantization "${QUANTIZATION}")
fi

echo "=== LAUNCH CMD ==="
printf '%q ' "${CMD[@]}"
echo
echo "=================="

exec "${CMD[@]}"