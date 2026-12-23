# 魔搭 A10 24G 实测复盘 2026-12-23

> 本轮在魔搭 NVIDIA A10 24G 上完成 Qwen3-8B BF16 基线摸底、调度单旋钮验证、BF16 与 AWQ W4 到达率扫描、36 条固定质量门禁及 EvalScope GSM8K 50 题抽测。瓶颈确认为显存占满后的 KV 缓存容量墙；AWQ W4 将延迟达标速率上限从 2.5 req/s 推至 4.5 req/s，两套质量验证均未出现退化。

## 实例与环境

| 项 | 值 |
| --- | --- |
| 环境 | 魔搭 DSW；性能摸底与质量评测分两台 Pod 执行 |
| GPU 与显存 | NVIDIA A10，23028 MiB |
| 驱动与 CUDA | 驱动 580.178.04，CUDA 13.0 |
| 推理框架 | vLLM 0.27.1，无 `download-kernels` 子命令 |
| 权重路径 | `/mnt/workspace/models/Qwen3-8B` 与 `/mnt/workspace/models/Qwen3-8B-AWQ` |
| 环境快照 | `results/env/env_snapshot.txt` |

## 评测面与协议

| 类别 | 设置 | 对应脚本或文件 |
| --- | --- | --- |
| 性能压测 | `vllm bench serve`，random 512 输入 / 256 输出，seed 42，`/v1/completions` | `configs/frozen_bench.env` 与 `scripts/bench/run_bench.sh` |
| 契约冒烟 | `17 × 19`，期望正文包含 `323` | `scripts/bench/smoke_test.py` |
| 固定质量门禁 | 36 条题库，`/v1/chat/completions`，非思考模式，温度 0 | `prompts/quality_prompts.jsonl` 与 `scripts/eval/run_quality_eval.py` |
| 公开题抽测 | EvalScope 1.16.0，`gsm8k`，`limit=50`，`openai_api` | `results/tables/results_eval.tsv` |

## 核心账本汇总

### 闭环吞吐

| 并发档位 | 输出吞吐 | TTFT P99 | TPOT P99 | 证据文件 |
| --- | --- | --- | --- | --- |
| 4 | 101.47 tok/s | 531.65 ms | 38.87 ms | `results/perf/closed_c4.json` |
| 8 | 183.16 tok/s | 943.36 ms | 41.57 ms | `results/perf/closed_c8.json` |
| 16 | 310.37 tok/s | 1872.98 ms | 46.44 ms | `results/perf/closed_c16.json` |

### 调度单旋钮对照

数据源为 `results/tables/results.tsv`，到达率固定为 4 req/s。

| 轮次 | 改动旋钮 | 达标吞吐 goodput | TTFT P99 | TPOT P99 | 状态 |
| --- | --- | --- | --- | --- | --- |
| 0 | baseline | 0.645 req/s | 20010.7 ms | 100.4 ms | keep |
| 1 | `max_num_batched_tokens=8192` | 0.635 req/s | 19396.7 ms | 100.4 ms | discard |
| 2 | `enable_chunked_prefill=0` | 0.653 req/s | 19511.9 ms | 100.9 ms | discard |
| 3 | `max_num_seqs=16` | 0.190 req/s | 49353.6 ms | 47.0 ms | discard |

Round 1 账本首行 `0.000` 为服务尚未就绪时的误测记录，保留在 TSV 中作审计依据；对应失败日志已移除，以 `results/logs/bench_r1_retry.log` 为准。

### KV 容量与到达率扫描

BF16 加载权重 15.27 GiB，可用 KV 缓存仅 3.38 GiB；在 4 req/s 超载下调度旋钮收益落在 3% 噪声内，限并发虽降低 TPOT 但大幅恶化 TTFT。AWQ W4 加载权重 5.71 GiB，可用 KV 缓存升至 12.93 GiB。

| 精度 | 到达率区间 | 判定 | 账本 |
| --- | --- | --- | --- |
| BF16 | 1.0 至 2.5 req/s | keep，2.5 时 TTFT P99 640 ms，TPOT P99 69.4 ms | `results/tables/results_sla.tsv` |
| BF16 | 3.0 req/s | discard，TTFT P99 4346 ms，TPOT P99 86.4 ms | `results/tables/results_sla.tsv` |
| AWQ W4 | 3.0 至 4.5 req/s | keep，4.5 时 TTFT P99 827 ms，TPOT P99 77.9 ms | `results/tables/results_quant.tsv` |
| AWQ W4 | 5.0 req/s | discard，TPOT P99 83.1 ms 超过红线 | `results/tables/results_quant.tsv` |

### 质量门禁与 GSM8K

36 条固定题结果来自 `results/tables/results_quality.tsv`，`compare_quality_tsv.py` 计算相对 BF16 变化为 +2.7 个百分点，练习阈值通过。

| 标签 | 通过率 | 失败用例 |
| --- | --- | --- |
| `awq_nonthink` | 0.944 | `logic_02`、`arith_06` |
| `bf16_nonthink` | 0.917 | `logic_02`、`logic_03`、`code_03` |

EvalScope GSM8K 50 题结果来自 `results/tables/results_eval.tsv`：BF16 与 AWQ 均为 48 / 50，得分 96%；评测过程平均吞吐分别为 28.67 tok/s 与 64.18 tok/s，平均时延分别为 46.476 s 与 23.097 s。该吞吐为长思考或长输出抽测过程统计，不与闭环压测混比。

## 口径澄清

1. EvalScope 调用的是本机 `vllm serve` 启动的 OpenAI 兼容 HTTP API，地址为 `http://127.0.0.1:8000/v1`，未调用外部云端 API，也未在评测进程中重复加载权重。
2. 同事海光 K100_AI 报告中的 `sharegpt_fixed1000_v2` 属于并发 1 下的固定对话吞吐回放，与本包 GSM8K 数学题正确率和 36 条门禁分属不同层，不混表对比。
3. 魔搭回传包 `a10_cuda_pull_all_20261223_1421.tar.gz` 未包含 `outputs/` HTML 报告目录，结构化得分以 `results/tables/results_eval.tsv` 与 `results/logs/*evalscope*.log` 摘要为准。

## 问题与处理记录

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| 仓库路径不存在 | 魔搭初始目录无 Git 仓 | 改用文件浏览器上传整包 |
| 脚本报 `set: pipefail` 无效选项 | Windows 上传带 CRLF | 执行 `sed -i 's/\r$//'` 转为 LF |
| Round 1 首次压测全失败 | 服务未就绪即发压 | 压测前增加 `/health` 轮询；删除 `bench_r1.log` |
| 重启报 8000 端口占用 | 旧 `vllm serve` 或 `EngineCore` 未退出 | 重启前执行 `pkill -9` 并核对显存进程 |
| `results_quality.tsv` 表头与首行粘连 | 原文件缺尾换行且重复追加 | 修复 `run_quality_eval.py` 追加逻辑，账本保留单行 |
| 解压出现乱码重复日志 | 中文文件名经 Windows tar 编码失真 | 删除乱码副本，备料日志改名为 `prep_manual_20261223.log` |

## 产物索引

| 类别 | 路径 |
| --- | --- |
| 原始压测 JSON | `results/perf/` |
| 质量逐例 JSONL | `results/quality/` |
| 服务与压测日志 | `results/logs/` |
| 备料阶段终端全文 | `results/logs/prep_manual_20261223.log` |
| 开源基准一页签收 | [REPRO_SIGNOFF.md](REPRO_SIGNOFF.md) |
| 可选加测命令 | [NEXT_ROUND.md](NEXT_ROUND.md) |

## 名词表

| 名词 | 说明 |
| --- | --- |
| TTFT | Time To First Token，请求发出至收到首个输出 token 的耗时 |
| TPOT | Time Per Output Token，生成阶段平均每生成一个输出 token 的耗时 |
| goodput | 同时满足 TTFT 与 TPOT 延迟红线的有效请求吞吐速率 |
| KV 缓存 | 推理时保存历史注意力键与值的显存区域，容量限制并发请求数 |
| AWQ W4 | Activation-aware Weight Quantization，将权重压缩为 4 位整数以释放显存 |
| OpenAI 兼容 API | 按 OpenAI HTTP 路径与 JSON 格式暴露的本地推理服务接口 |
