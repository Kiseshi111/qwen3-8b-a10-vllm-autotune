# A10 24G 开源基准复现签收单

> 在 NVIDIA A10 24G 上，Qwen3-8B BF16 闭环吞吐与 TrueFoundry、AWS 公开同卡实测对齐，瓶颈位于显存占满后的 KV 缓存容量墙；改用官方 AWQ W4 后，相同延迟红线下的开环可达速率上限从 2.5 req/s 升至 4.5 req/s，36 条固定质量门禁与 GSM8K 50 题抽测均无精度回退。

验收锚点为与同卡型公开 vLLM 实测对齐，不与官方 API 单价对比。

## 环境指纹

| 项 | 值 |
| --- | --- |
| GPU | NVIDIA A10，约 23 GiB 可见显存 |
| 模型 | `Qwen/Qwen3-8B` BF16 与 `Qwen/Qwen3-8B-AWQ` W4 |
| 推理框架 | vLLM 0.27.1 |
| 压测协议 | random 512 输入 / 256 输出，seed 42，`/v1/completions` |
| 质量协议 | `/v1/chat/completions`，非思考模式，温度 0 |
| 延迟红线 | 首字延迟 TTFT P99 不超过 2000 ms，单字延迟 TPOT P99 不超过 80 ms |

## 主对照表

| 对照维度 | 本机结果 | 公开参照或基线 | 判定 | 主链接 |
| --- | --- | --- | --- | --- |
| 闭环 4 并发输出吞吐 | 101.5 tok/s | TrueFoundry A10 约 100 tok/s；AWS A10G 101 tok/s | 复现对齐 | [TrueFoundry vLLM benchmark](https://www.truefoundry.com/blog/vllm-benchmark) |
| 闭环 8 并发输出吞吐 | 183.2 tok/s | AWS A10G 163.7 tok/s | 略高于参照 | [AWS G5 A10G](https://aws.amazon.com/ko/blogs/tech/cost-effective-llm-serving-with-gpu-tensor-parallelism-on-ec2-g5-g6/) |
| 闭环 16 并发输出吞吐 | 310.4 tok/s | TrueFoundry 348 tok/s；AWS 378.8 tok/s | 合理偏低 | [TrueFoundry vLLM benchmark](https://www.truefoundry.com/blog/vllm-benchmark) |
| BF16 超载尾延迟 | 3.0 req/s 下 TTFT P99 4346 ms | Retrivium A10G 512/256 c40 TTFT P99 9626 ms | 同向 KV 排队机制 | [Retrivium A10G](https://retrivium.ai/journal/a10g-qwen3-vllm-kv-pressure-queue-tail-ttft-owner-evidence.md) |
| AWQ W4 开环上限 | 4.5 req/s keep，5.0 req/s discard | BF16 2.5 req/s keep，3.0 req/s discard | 上界从 2.5 推至 4.5 | [results/tables/results_quant.tsv](../results/tables/results_quant.tsv) |
| 36 条质量门禁 | AWQ 94.4%，BF16 91.7% | 相对 BF16 掉幅不超过 5 个百分点 | 通过 | [results/tables/results_quality.tsv](../results/tables/results_quality.tsv) |
| GSM8K 50 题抽测 | AWQ 96%，BF16 96% | 双方均为 48 / 50 | 打平 | [results/tables/results_eval.tsv](../results/tables/results_eval.tsv) |

## 展开与证据

### 闭环吞吐口径差异

TrueFoundry 采用短对话约 180 输入 / 140 输出，AWS 未披露完整长度细节。本实验固定 512 输入 / 256 输出，预填充计算量更重，因此 16 并发吞吐略低于公开值符合预期。低并发 4 与 8 档位已排除环境限速异常。证据文件为 `results/perf/closed_c4.json`、`results/perf/closed_c8.json` 与 `results/perf/closed_c16.json`。

### KV 缓存瓶颈与 AWQ 收益

| 配置 | 权重加载显存 | 可用 KV 缓存 | 开环延迟签收 | 证据 |
| --- | --- | --- | --- | --- |
| BF16 | 15.27 GiB | 3.38 GiB | 不超过 2.5 req/s | `results/logs/serve_r0.log` 与 `results/tables/results_sla.tsv` |
| AWQ W4 | 5.71 GiB | 12.93 GiB | 不超过 4.5 req/s | `results/logs/serve_quant_awq.log` 与 `results/tables/results_quant.tsv` |

AWQ 在 4.5 req/s 下输出吞吐 818.8 tok/s，TTFT P99 826.7 ms，TPOT P99 77.9 ms，原始输出见 `results/perf/quant_awq_r4p5.json`。到达率 5.0 req/s 时 TPOT P99 达到 83.1 ms 超过红线，记为 discard。

### 36 条固定质量门禁

| 标签 | 通过率 | 精确匹配 | JSON 合法率 | 空答失败 | 重复失败 | 失败用例 |
| --- | --- | --- | --- | --- | --- | --- |
| `bf16_nonthink` | 0.917 | 0.861 | 1.000 | 0 | 0 | `logic_02`、`logic_03`、`code_03` |
| `awq_nonthink` | 0.944 | 0.917 | 1.000 | 0 | 0 | `logic_02`、`arith_06` |

逐例输出位于 `results/quality/quality_bf16_nonthink.jsonl` 与 `results/quality/quality_awq_nonthink.jsonl`。运行 `python scripts/eval/compare_quality_tsv.py` 输出相对 BF16 +2.7 个百分点，满足练习阈值。官方精度先验参考 [Qwen3-8B-AWQ 模型卡](https://huggingface.co/Qwen/Qwen3-8B-AWQ#performance)。

### EvalScope GSM8K 50 题抽测

| 后端 | 样本数 | 正确数 | 得分 | 评测平均吞吐 | 平均时延 | 摘要日志 |
| --- | --- | --- | --- | --- | --- | --- |
| BF16 | 50 | 48 | 96% | 28.67 tok/s | 46.476 s | `results/logs/bf16_evalscope_gsm8k.log` |
| AWQ W4 | 50 | 48 | 96% | 64.18 tok/s | 23.097 s | `results/logs/awq_evalscope_gsm8k.log` |

评测通过 EvalScope 1.16.0 调用本机 OpenAI 兼容接口 `http://127.0.0.1:8000/v1`，参数为 `limit=50`、`seed=42`、`temperature=0.0`。EvalScope 默认未强制关闭思考模式，与 36 条固定题协议不同，仅在同一命令下比较 BF16 与 AWQ。结构化报告目录在魔搭实例工作目录下的 `outputs/<evalscope-run-id>/`，本次压缩包未包含 HTML 目录。

## 后续可选加测

1. 在 BF16 服务下运行 `bash scripts/bench/run_bench.sh closed 40 closed_c40_repro`，对照 Retrivium 的 40 并发数据。
2. 在 AWQ 服务下补充 `REQ_RATE=4.75`，收窄 4.5 与 5.0 之间的速率边界。
3. 业务出现长系统提示词或检索增强前缀时，再单独开启 `--enable-prefix-caching` 对照测试。
4. 按 [COMPAT_DRILL.md](COMPAT_DRILL.md) 补做思考模式、流式 SSE 与工具调用检查。

详见 [NEXT_ROUND.md](NEXT_ROUND.md)。
