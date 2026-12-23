#!/usr/bin/env bash
# 兼容抽测：EvalScope gsm8k(limit50) + 非思考/思考/流式/tools
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export PACKAGE_ROOT="${PACKAGE_ROOT:-${ROOT_DIR}}"
# shellcheck source=/dev/null
source "${ROOT_DIR}/configs/frozen_bench.env"
cd "${ROOT_DIR}"

PREFIX="${1:-}"
if [ "${PREFIX}" != "bf16" ] && [ "${PREFIX}" != "awq" ]; then
  echo "Usage: bash scripts/eval/run_compat_drill.sh bf16|awq"
  exit 1
fi

mkdir -p "${LOGS_DIR}"
LOG="${LOGS_DIR}/${PREFIX}_compat_drill.log"
exec > >(tee -a "${LOG}") 2>&1

echo "=== compat drill prefix=${PREFIX} $(date -Iseconds) ==="
until curl -sf "${BASE_URL}/health" >/dev/null; do
  echo "waiting ${BASE_URL}/health ..."
  sleep 2
done
python3 scripts/bench/smoke_test.py

if ! python3 -c "import evalscope" 2>/dev/null; then
  pip install -U evalscope
fi

echo "=== EvalScope gsm8k limit=50 ==="
evalscope eval \
  --model "${SERVED_MODEL_NAME}" \
  --api-url "${BASE_URL}/v1" \
  --api-key EMPTY \
  --eval-type openai_api \
  --datasets gsm8k \
  --limit 50 \
  2>&1 | tee "${LOGS_DIR}/${PREFIX}_evalscope_gsm8k.log"

echo "=== nonthink ==="
curl -s "${BASE_URL}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"${SERVED_MODEL_NAME}\",
    \"max_tokens\": 64,
    \"temperature\": 0,
    \"stream\": false,
    \"chat_template_kwargs\": {\"enable_thinking\": false},
    \"messages\": [{\"role\": \"user\", \"content\": \"17乘以19等于多少？只答数字\"}]
  }" | tee "${LOGS_DIR}/${PREFIX}_compat_nonthink.json" | python3 -m json.tool

echo "=== think ==="
curl -s "${BASE_URL}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"${SERVED_MODEL_NAME}\",
    \"max_tokens\": 512,
    \"temperature\": 0.6,
    \"stream\": false,
    \"chat_template_kwargs\": {\"enable_thinking\": true},
    \"messages\": [{\"role\": \"user\", \"content\": \"17乘以19等于多少？只答数字\"}]
  }" | tee "${LOGS_DIR}/${PREFIX}_compat_think.json" | python3 -m json.tool

echo "=== stream ==="
curl -sN "${BASE_URL}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"${SERVED_MODEL_NAME}\",
    \"stream\": true,
    \"max_tokens\": 64,
    \"temperature\": 0,
    \"chat_template_kwargs\": {\"enable_thinking\": false},
    \"messages\": [{\"role\": \"user\", \"content\": \"用一句话介绍杭州\"}]
  }" | tee "${LOGS_DIR}/${PREFIX}_compat_stream_sse.txt"

echo "=== tools ==="
curl -s "${BASE_URL}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"${SERVED_MODEL_NAME}\",
    \"max_tokens\": 256,
    \"temperature\": 0,
    \"chat_template_kwargs\": {\"enable_thinking\": false},
    \"messages\": [{\"role\": \"user\", \"content\": \"北京现在多少度？请查天气\"}],
    \"tools\": [{
      \"type\": \"function\",
      \"function\": {
        \"name\": \"get_weather\",
        \"description\": \"city weather\",
        \"parameters\": {
          \"type\": \"object\",
          \"properties\": {\"city\": {\"type\": \"string\"}},
          \"required\": [\"city\"]
        }
      }
    }],
    \"tool_choice\": \"auto\"
  }" | tee "${LOGS_DIR}/${PREFIX}_compat_tools.json" | python3 -m json.tool

echo "[OK] logs: ${LOGS_DIR}/${PREFIX}_compat_* and ${LOG}"