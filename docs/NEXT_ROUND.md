# A10 24G 复现顺序与可选加测

延迟红线定义在 `configs/frozen_bench.env`：TTFT P99 不超过 2000 ms，TPOT P99 不超过 80 ms。验收签收页见 [REPRO_SIGNOFF.md](REPRO_SIGNOFF.md)。

执行下列任意命令前，先在实验包根目录导出 `PACKAGE_ROOT`。

```bash
cd /mnt/workspace/qwen3-8b-a10-vllm-autotune
export PACKAGE_ROOT="$(pwd)"
```

## 已完成项

| 阶段 | 账本或产物 |
| --- | --- |
| BF16 闭环与开环基线 | `results/tables/results.tsv` 与 `results/perf/` |
| BF16 到达率二分 | `results/tables/results_sla.tsv` |
| AWQ 到达率扫描 | `results/tables/results_quant.tsv` |
| 36 条固定质量门禁 | `results/tables/results_quality.tsv` 与 `results/quality/` |
| EvalScope GSM8K 50 题 | `results/tables/results_eval.tsv` 与 `results/logs/*evalscope*.log` |

## 可选加测

| 优先级 | 内容 | 输出位置 |
| --- | --- | --- |
| 可选 | BF16 闭环 40 并发对照 Retrivium | `results/perf/closed_c40_repro.json` |
| 可选 | AWQ 到达率 4.75 req/s 细边界 | `results/tables/results_quant.tsv` |
| 可选 | 前缀缓存开关对照 | 独立 run 标签与日志 |
| 可选 | 从 DSW 补拉 `outputs/` HTML 报告 | 实验包根目录 `outputs/` |
| 建议 | 思考模式、流式 SSE 与工具调用检查 | [COMPAT_DRILL.md](COMPAT_DRILL.md) |
| 横向 | AMD 192G 同评测面实验 | `adhoc_jobs/amd192_rocm_autotune/` |

## 常用复现命令

### AWQ 起服与压测

1. 清理旧服务进程并启动 AWQ 服务。

```bash
pkill -9 -f "vllm serve" || true; pkill -9 -f "EngineCore" || true; sleep 2
QUANTIZATION="${QUANTIZATION_AWQ:-awq}" \
  OVERRIDE_MODEL_DIR="${MODEL_DIR_AWQ:-/mnt/workspace/models/Qwen3-8B-AWQ}" \
  bash scripts/bench/serve_baseline.sh 2>&1 | tee results/logs/serve_quant_awq.log
```

2. 等待健康检查通过，执行压测并写入账本。

```bash
until curl -sf http://127.0.0.1:8000/health >/dev/null; do sleep 2; done
REQ_RATE=4.5 bash scripts/bench/run_bench.sh open quant_awq_r4p5
python3 scripts/bench/parse_result.py results/perf/quant_awq_r4p5.json \
  --round 2 --parent 1 --knob "awq+req_rate=4.5" --note "量化精度换速率" \
  --append results/tables/results_quant.tsv
```

终端日志建议同步 `tee` 到 `results/logs/bench_quant_awq_r4p5.log`。标签、JSON 名、日志名与 `--knob` 四处的到达率数字须保持一致。

### 质量门禁重跑

1. 在 AWQ 服务下执行质量门禁。

```bash
bash scripts/eval/run_quality_gate.sh awq
```

2. 切换至 BF16 服务后执行质量门禁并打印差值。

```bash
bash scripts/eval/run_quality_gate.sh bf16
python3 scripts/eval/compare_quality_tsv.py
```

### EvalScope GSM8K 抽测

```bash
evalscope eval --model qwen3-8b --api-url http://127.0.0.1:8000/v1 --api-key EMPTY \
  --eval-type openai_api --datasets gsm8k --limit 50 \
  2>&1 | tee "results/logs/evalscope_gsm8k_$(date +%Y%m%d_%H%M).log"
```

### Retrivium 40 并发对照

在 BF16 服务下执行，结果对照 [Retrivium A10G 512/256](https://retrivium.ai/journal/a10g-qwen3-vllm-kv-pressure-queue-tail-ttft-owner-evidence.md)。

```bash
bash scripts/bench/run_bench.sh closed 40 closed_c40_repro
```

### 打包回传

```bash
bash scripts/pack/pack_pull_all.sh
```
