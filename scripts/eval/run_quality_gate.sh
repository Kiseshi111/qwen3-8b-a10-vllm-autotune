#!/usr/bin/env bash
# 阶段 5 质量门禁：BF16 vs AWQ，非思考模式（与 smoke_test 一致）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export PACKAGE_ROOT="${PACKAGE_ROOT:-${ROOT_DIR}}"
# shellcheck source=/dev/null
source "${ROOT_DIR}/configs/frozen_bench.env"
cd "${ROOT_DIR}"

until curl -sf "${BASE_URL}/health" >/dev/null; do
  echo "Waiting for ${BASE_URL}/health ..."
  sleep 2
done

python3 scripts/bench/smoke_test.py

RUN_EVAL() {
  local label="$1"
  local out="$2"
  local extra="${3:-}"
  # shellcheck disable=SC2086
  python3 scripts/eval/run_quality_eval.py \
    --label "${label}" \
    --out "${out}" \
    --append "${TABLES_DIR}/results_quality.tsv" \
    --note "fixed_prompts enable_thinking=false" \
    ${extra}
}

echo "=== Tier1 quality (current server) ==="

if [ "${1:-}" = "awq" ]; then
  RUN_EVAL awq_nonthink "${QUALITY_DIR}/quality_awq_nonthink.jsonl"
elif [ "${1:-}" = "bf16" ]; then
  RUN_EVAL bf16_nonthink "${QUALITY_DIR}/quality_bf16_nonthink.jsonl"
elif [ "${1:-}" = "awq_pp15" ]; then
  RUN_EVAL awq_nonthink_pp15 "${QUALITY_DIR}/quality_awq_pp15.jsonl" --presence-penalty 1.5
else
  echo "Usage: bash scripts/eval/run_quality_gate.sh awq|bf16|awq_pp15"
  exit 1
fi