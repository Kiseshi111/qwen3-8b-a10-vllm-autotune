# 接口兼容与公开题库抽测指南

在 [REPRO_SIGNOFF.md](REPRO_SIGNOFF.md) 与 `results/tables/results_quality.tsv` 完成后，使用本指南补齐思考开关、流式 SSE、工具调用与 EvalScope 公开题库检查。本指南不修改 `configs/frozen_bench.env`。

## 前置准备

1. 进入实验包根目录并导出 `PACKAGE_ROOT`。
2. 确认本机推理服务健康检查返回 HTTP 200。

```bash
cd /mnt/workspace/qwen3-8b-a10-vllm-autotune
export PACKAGE_ROOT="$(pwd)"
until curl -sf http://127.0.0.1:8000/health >/dev/null; do sleep 2; done
```

## 一键执行兼容演练

BF16 与 AWQ 须分别起服后各执行一次。

```bash
bash scripts/eval/run_compat_drill.sh bf16
```

AWQ 服务下将参数替换为 `awq`。产物写入 `results/logs/${PREFIX}_compat_*` 与 `results/logs/${PREFIX}_evalscope_gsm8k.log`。

## 分步执行 EvalScope GSM8K 抽测

1. 若当前环境未安装 EvalScope，先执行安装。

```bash
pip install -U evalscope
```

2. 调用本机 OpenAI 兼容接口执行 50 题抽测。

```bash
evalscope eval \
  --model qwen3-8b \
  --api-url http://127.0.0.1:8000/v1 \
  --api-key EMPTY \
  --eval-type openai_api \
  --datasets gsm8k \
  --limit 50 \
  2>&1 | tee "results/logs/evalscope_gsm8k_$(date +%Y%m%d_%H%M).log"
```

3. 评测结束后，从 `outputs/<时间戳>/reports/qwen3-8b/gsm8k.json` 读取正确数与得分，写入 `results/tables/results_eval.tsv`。执行 `bash scripts/pack/pack_pull_all.sh` 时会自动包含 `outputs/` 目录。

## 切换 AWQ 服务参考命令

```bash
pkill -9 -f "vllm serve" || true; sleep 2
QUANTIZATION="${QUANTIZATION_AWQ:-awq}" \
  OVERRIDE_MODEL_DIR="${MODEL_DIR_AWQ:-/mnt/workspace/models/Qwen3-8B-AWQ}" \
  bash scripts/bench/serve_baseline.sh 2>&1 | tee results/logs/serve_compat_awq.log
```
