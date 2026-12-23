# Qwen3-8B 单卡 A10 24G vLLM 调优与复现

> NVIDIA A10 24G、vLLM 0.27.1、Qwen3-8B，固定随机 512 输入与 256 输出。BF16 在 4.0 req/s 下 TTFT P99 为 20.0 秒，达标上限 2.5 req/s；切换 AWQ W4 后，4.0 req/s 下 TTFT P99 降至 723.4 ms，同一延迟红线内可达 4.5 req/s，输出吞吐 818.8 tok/s。下文记录完整测量数据与未获收益的调参轮次。

## 核心对比

同一台机器、同一套 `vllm bench serve` 负载，数据集 `random`（`--dataset-name random`，512/256 token）、延迟红线 TTFT P99 ≤ 2000 ms 与 TPOT P99 ≤ 80 ms。

| 指标 | BF16 开环 4.0 req/s 基线 | BF16 开环签收 2.5 req/s | AWQ W4 开环签收 4.5 req/s |
| --- | --- | --- | --- |
| 输出吞吐 | 472.1 tok/s | 497.2 tok/s | 818.8 tok/s |
| 达标吞吐 goodput | 0.645 req/s | 1.942 req/s | 3.198 req/s |
| TTFT P99 | 20010.7 ms | 640.2 ms | 826.7 ms |
| TPOT P99 | 100.4 ms | 69.4 ms | 77.9 ms |
| 可用 KV 缓存 | 3.38 GiB | 3.38 GiB | 12.93 GiB |

在相同的 4.0 req/s 到达率下，AWQ W4 将输出吞吐提高 70.4%，goodput 提升至 4.9 倍，TTFT P99 从 20 秒降到 723 ms。在各自满足延迟红线的最高到达率下，签收上限从 2.5 req/s 推到 4.5 req/s。

## 闭环基线与同卡对账

拿到魔搭 A10 24G 实例后，先跑 BF16 闭环并发摸底，排除驱动、容器或 CPU 调度限速。

| 并发档位 | 本机输出吞吐 | TTFT P99 | TPOT P99 | 公开同卡参照 |
| --- | --- | --- | --- | --- |
| closed 4 | 101.5 tok/s | 531.7 ms | 38.9 ms | TrueFoundry A10 约 100；AWS A10G 101 |
| closed 8 | 183.2 tok/s | 943.4 ms | 41.6 ms | AWS A10G 163.7 |
| closed 16 | 310.4 tok/s | 1873.0 ms | 46.4 ms | TrueFoundry 348；AWS 378.8 |

低并发 4 与 8 档位与 [TrueFoundry vLLM benchmark](https://www.truefoundry.com/blog/vllm-benchmark) 和 [AWS G5 A10G](https://aws.amazon.com/ko/blogs/tech/cost-effective-llm-serving-with-gpu-tensor-parallelism-on-ec2-g5-g6/) 对齐。16 并发略低于 TrueFoundry，因本实验输入固定为 512，重于对方短对话约 180 输入。数据排除驱动或环境限速异常。

## 调度单旋钮试验

基线在 4.0 req/s 下已经明显超载：稳态请求吞吐只有约 1.84 req/s，TTFT P99 达到 20010.7 ms，TPOT P99 为 100.4 ms。我们按惯例依次试了三个单变量调度参数，全部没有解决超载。

| 轮次 | 改动参数 | 输出吞吐 | goodput | TTFT P99 | TPOT P99 | 结论 |
| --- | --- | --- | --- | --- | --- | --- |
| R0 | 基线 | 472.1 tok/s | 0.645 req/s | 20010.7 ms | 100.4 ms | keep |
| R1 | `max_num_batched_tokens=8192` | 477.9 tok/s | 0.635 req/s | 19396.7 ms | 100.4 ms | 落在噪声内 |
| R2 | `enable_chunked_prefill=0` | 477.3 tok/s | 0.653 req/s | 19511.9 ms | 100.9 ms | 落在噪声内 |
| R3 | `max_num_seqs=16` | 304.0 tok/s | 0.190 req/s | 49353.6 ms | 47.0 ms | 尾延迟恶化 |

R1 与 R2 的吞吐波动只有 1% 左右，低于 3% 噪声阈值。R3 把最大并发压到 16，确实把 TPOT P99 从 100.4 ms 压到了 47.0 ms，代价是排队暴涨，TTFT P99 冲到 49.4 秒，goodput 直接腰斩。这说明问题不在单步调度切块，而在显存里根本放不下这么多并发请求。

期间还踩了一个工程坑：Round 1 首次压测没有等 `/health` 返回 200 就直接发压，得到一行 `0.000` 误测记录。记录保留在 `results/tables/results.tsv` 作审计，对应失败日志已移除，以 `results/logs/bench_r1_retry.log` 为准。

## KV 显存瓶颈与 BF16 上界

`results/logs/serve_r0.log` 显示：

- BF16 权重加载占用 **15.27 GiB**。
- 可用 KV 缓存只剩 **3.38 GiB**，约 24576 token。
- 在 4.0 req/s 到达率下，`GPU KV cache usage` 峰值顶到 **99.6%**，大量请求进入 `Waiting` 队列。

这与 [Retrivium A10G](https://retrivium.ai/journal/a10g-qwen3-vllm-kv-pressure-queue-tail-ttft-owner-evidence.md) 在同样 512/256 负载下的结论一致：BF16 占满 24G 卡后，吞吐越往高拉，排队引起的 TTFT 尾延迟越失控。

于是先停止拧调度，回到同一 BF16 服务上二分寻找真实可达上限。

| 到达率 | 输出吞吐 | goodput | TTFT P99 | TPOT P99 | 判定 |
| --- | --- | --- | --- | --- | --- |
| 1.0 req/s | 232.4 tok/s | 0.908 req/s | 362.2 ms | 48.7 ms | keep |
| 1.5 req/s | 331.4 tok/s | 1.295 req/s | 451.2 ms | 53.9 ms | keep |
| 2.0 req/s | 420.0 tok/s | 1.641 req/s | 489.1 ms | 60.9 ms | keep |
| 2.5 req/s | 497.2 tok/s | 1.942 req/s | 640.2 ms | 69.4 ms | keep |
| 3.0 req/s | 502.4 tok/s | 1.060 req/s | 4346.4 ms | 86.4 ms | discard |

2.5 到 3.0 req/s 之间只增加了 5.2 tok/s 输出，TTFT P99 却跳了近 7 倍。BF16 在本负载下的保守签收上限就是 **2.5 req/s**。

## AWQ W4 量化验证

既然瓶颈是权重挤占 KV 显存，最直接的杠杆是权重量化。切到官方 `Qwen/Qwen3-8B-AWQ` 后，权重加载显存从 15.27 GiB 降到 **5.71 GiB**，可用 KV 缓存从 3.38 GiB 涨到 **12.93 GiB**。

直接从 BF16 刚挂掉的 3.0 req/s 开始往上扫：

| 到达率 | 输出吞吐 | goodput | TTFT P99 | TPOT P99 | 判定 |
| --- | --- | --- | --- | --- | --- |
| 3.0 req/s | 673.3 tok/s | 2.630 req/s | 452.9 ms | 38.4 ms | keep |
| 4.0 req/s | 804.6 tok/s | 3.143 req/s | 723.4 ms | 63.1 ms | keep |
| 4.5 req/s | 818.8 tok/s | 3.198 req/s | 826.7 ms | 77.9 ms | keep |
| 5.0 req/s | 837.2 tok/s | 2.878 req/s | 927.5 ms | 83.1 ms | discard |

到了 5.0 req/s，TTFT P99 依然只有 927.5 ms，不再像 BF16 那样先炸排队；真正先触碰红线的是 TPOT P99 达到 83.1 ms，超过 80 ms 上限。瓶颈终于从 KV 容量墙切换到了解码时延边界。AWQ W4 保守签收上限为 **4.5 req/s**。

## 质量门禁与 GSM8K 抽测

性能翻倍不等于能上线。对外更有对照意义的是 **EvalScope GSM8K 50 题**；`prompts/quality_prompts.jsonl` 的 36 道本地小题只用于本轮量化后快速回归 chat 契约，不当作行业基准。

我们用同一套 `/v1/chat/completions` 接口跑了两层验证：

| 验证集 | BF16 | AWQ W4 | 变化 | 证据 |
| --- | --- | --- | --- | --- |
| 36 条固定质量门禁 | 0.917 | 0.944 | +2.7 个百分点 | `results/tables/results_quality.tsv` |
| 固定题 JSON 合法率 | 1.000 | 1.000 | 持平 | `results/quality/` |
| 固定题空答与重复 | 0 / 0 | 0 / 0 | 持平 | `results/quality/` |
| EvalScope GSM8K 50 题 | 48 / 50，96% | 48 / 50，96% | 持平 | `results/tables/results_eval.tsv` |
| GSM8K 评测过程均速 | 28.67 tok/s | 64.18 tok/s | 2.24 倍 | `results/logs/*evalscope*.log` |

36 条固定题里，BF16 失败 `logic_02`、`logic_03`、`code_03`，AWQ 失败 `logic_02`、`arith_06`，没有出现量化独有的空输出或复读崩盘。GSM8K 50 题两边同为 48 / 50，AWQ 平均耗时从 46.5 s 降到 23.1 s。

## 调优日志

| 阶段 | 动作 | 核心指标变化 |
| --- | --- | --- |
| 基线摸底 | BF16 闭环 c4/c8/c16 | 101.5 / 183.2 / 310.4 tok/s，对齐公开 A10/A10G |
| 调度 R1 | `max_num_batched_tokens=8192` | goodput 0.645 → 0.635 req/s，无收益 |
| 调度 R2 | `enable_chunked_prefill=0` | goodput 0.645 → 0.653 req/s，无收益 |
| 调度 R3 | `max_num_seqs=16` | TPOT P99 100.4 → 47.0 ms，TTFT P99 20.0 → 49.4 s |
| 边界扫描 | BF16 开环 1.0 至 3.0 req/s | 签收 ≤ 2.5 req/s，3.0 req/s TTFT P99 跃至 4346 ms |
| 权重量化 | 切换官方 AWQ W4 | 权重 15.27 → 5.71 GiB，KV 缓存 3.38 → 12.93 GiB |
| 量化扫描 | AWQ 开环 3.0 至 5.0 req/s | 签收 ≤ 4.5 req/s，818.8 tok/s，5.0 req/s TPOT 越线 |
| 质量门禁 | 36 条固定题非思考模式 | 0.917 → 0.944，无空答与重复 |
| 公开抽测 | EvalScope GSM8K limit 50 | 96% 对 96%，均值吞吐 28.67 → 64.18 tok/s |

## 关键结论

1. 先算显存再拧参数。在 24G 卡上，BF16 权重吃掉 15.27 GiB 后，调度旋钮几乎没有腾挪空间，盲目限并发反而拖垮首字延迟。
2. 量化是小卡第一杠杆。AWQ W4 释放出 3.8 倍 KV 缓存，直接把 4.0 req/s 的 TTFT P99 从 20 秒压到 723 ms。
3. 签收必须看红线和 goodput，而不是单看总吞吐。AWQ 在 5.0 req/s 时总吞吐还在涨，但 goodput 已经开始掉，TPOT P99 突破了 80 ms。
4. 量化后必须挂质量门禁。36 条固定题与 GSM8K 50 题都未退化，说明本次收益来自真实容量释放，没有以明显掉点换速度。

## 局限与后续

- 压测流量为 vLLM 内置 random 512/256 合成数据，不代表真实 ShareGPT 或线上业务长短分布。
- GSM8K 为 50 题抽测且未强制关闭思考模式，不代表全集 1319 题正式榜单。
- 若继续深挖，可补跑 AWQ 到达率 4.75 req/s、BF16 闭环 40 并发对照 Retrivium、以及长前缀场景下的 Prefix Cache 开关实验。

## 目录结构与复现

| 路径 | 职责 |
| --- | --- |
| `configs/frozen_bench.env` | 冻结评测面环境变量，加载前须设置 `PACKAGE_ROOT` |
| `prompts/quality_prompts.jsonl` | 36 条固定质量门禁用例 |
| `scripts/setup/` | 环境检查、依赖安装与模型下载 |
| `scripts/bench/` | 起服、压测、冒烟与记账 |
| `scripts/eval/` | 质量门禁、结果对比与兼容演练 |
| `scripts/pack/` | 魔搭 DSW 上传与回传打包 |
| `results/tables/` | 5 张 TSV 汇总账本 |
| `results/env/` | 硬件与软件环境快照 |
| `results/perf/` | `vllm bench serve` 原始 JSON |
| `results/quality/` | 36 条固定题逐例 JSONL |
| `results/logs/` | 起服、压测、冒烟与 EvalScope 日志 |
| `docs/` | 签收单、实测复盘、兼容演练与可选加测 |
| 原始服务日志 | 本公开仓不含 `results/logs/`，仅保留 TSV 与 JSON 产物 |

复现基线与质量门禁：

```bash
cd /mnt/workspace/qwen3-8b-a10-vllm-autotune
export PACKAGE_ROOT="$(pwd)"
sed -i 's/\r$//' configs/*.env scripts/**/*.sh 2>/dev/null || true

bash scripts/setup/env_check.sh | tee results/env/env_snapshot.txt
bash scripts/bench/serve_baseline.sh 2>&1 | tee results/logs/serve_r0.log
```

另一终端等待健康检查通过后压测并回传：

```bash
export PACKAGE_ROOT="$(pwd)"
until curl -sf http://127.0.0.1:8000/health >/dev/null; do sleep 2; done
python3 scripts/bench/smoke_test.py
bash scripts/bench/run_bench.sh closed 4
REQ_RATE=4 bash scripts/bench/run_bench.sh open r0_baseline
python3 scripts/eval/compare_quality_tsv.py
bash scripts/pack/pack_pull_all.sh
```

更多文档：`docs/REPRO_SIGNOFF.md`、`docs/SESSION_LOG_20261223.md`、`docs/NEXT_ROUND.md`、`docs/COMPAT_DRILL.md`。
