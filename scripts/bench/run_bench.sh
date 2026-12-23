#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export PACKAGE_ROOT="${PACKAGE_ROOT:-${ROOT_DIR}}"
# shellcheck source=/dev/null
source "${ROOT_DIR}/configs/frozen_bench.env"

mkdir -p "${ARTIFACTS_DIR}" "${LOGS_DIR}"

MODE="${1:-}"
ARG2="${2:-}"

if [ -z "${MODE}" ]; then
  echo "Usage:"
  echo "  bash scripts/bench/run_bench.sh closed <max_concurrency> [tag]"
  echo "  REQ_RATE=4 bash scripts/bench/run_bench.sh open [tag]"
  exit 1
fi

run_warmup() {
  echo "=== WARMUP (${WARMUP_PROMPTS} prompts) ==="
  vllm bench serve \
    --backend openai \
    --base-url "${BASE_URL}" \
    --model "${MODEL_DIR}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --endpoint /v1/completions \
    --dataset-name random \
    --random-input-len "${RANDOM_INPUT_LEN}" \
    --random-output-len "${RANDOM_OUTPUT_LEN}" \
    --seed "${BENCH_SEED}" \
    --num-prompts "${WARMUP_PROMPTS}" \
    --request-rate inf \
    --max-concurrency 4 >/dev/null
}

if [ "${MODE}" = "closed" ]; then
  CONC="${ARG2:?missing max_concurrency}"
  TAG="${3:-closed_c${CONC}}"
  OUT_FILE="${TAG}.json"
  run_warmup
  echo "=== CLOSED-LOOP BENCH (max_concurrency=${CONC}) -> ${ARTIFACTS_DIR}/${OUT_FILE} ==="
  vllm bench serve \
    --backend openai \
    --base-url "${BASE_URL}" \
    --model "${MODEL_DIR}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --endpoint /v1/completions \
    --dataset-name random \
    --random-input-len "${RANDOM_INPUT_LEN}" \
    --random-output-len "${RANDOM_OUTPUT_LEN}" \
    --seed "${BENCH_SEED}" \
    --num-prompts "${NUM_PROMPTS}" \
    --request-rate inf \
    --max-concurrency "${CONC}" \
    --goodput "ttft:${SLO_TTFT_P99_MS}" "tpot:${SLO_TPOT_P99_MS}" \
    --save-result \
    --result-dir "${ARTIFACTS_DIR}" \
    --result-filename "${OUT_FILE}"
elif [ "${MODE}" = "open" ]; then
  REQ_RATE="${REQ_RATE:-${DEFAULT_REQ_RATE}}"
  TAG="${ARG2:-open_r${REQ_RATE}}"
  OUT_FILE="${TAG}.json"
  run_warmup
  echo "=== OPEN-LOOP BENCH (request_rate=${REQ_RATE}) -> ${ARTIFACTS_DIR}/${OUT_FILE} ==="
  vllm bench serve \
    --backend openai \
    --base-url "${BASE_URL}" \
    --model "${MODEL_DIR}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --endpoint /v1/completions \
    --dataset-name random \
    --random-input-len "${RANDOM_INPUT_LEN}" \
    --random-output-len "${RANDOM_OUTPUT_LEN}" \
    --seed "${BENCH_SEED}" \
    --num-prompts "${NUM_PROMPTS}" \
    --request-rate "${REQ_RATE}" \
    --goodput "ttft:${SLO_TTFT_P99_MS}" "tpot:${SLO_TPOT_P99_MS}" \
    --save-result \
    --result-dir "${ARTIFACTS_DIR}" \
    --result-filename "${OUT_FILE}"
else
  echo "ERROR: unknown mode '${MODE}' (expected 'closed' or 'open')"
  exit 1
fi