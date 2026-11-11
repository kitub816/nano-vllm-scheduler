# Nano-vLLM：面向混合负载的 LLM 推理调度与 KV Cache 资源管理

基于开源 nano-vLLM 学习项目的源码级二次开发，研究长短请求混合负载下的 **Prefill/Decode 调度、公平性、KV Cache 资源竞争与抢占恢复**。在 RTX 4060 Laptop GPU 8GB 与 Qwen3-0.6B 上设计受控实验，结合逐 Token 时间、真实队列状态和 Block 引用计数验证实现与取舍。

直接开发基线来自 [TuNaiChao/learn-nano-vllm](https://github.com/TuNaiChao/learn-nano-vllm)，推理引擎原项目为 [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)，原作者 Xingkai Yu。本项目的工作集中在调度策略、资源接纳控制和性能评测；模型实现、GPU 执行与算子能力沿用上游。

[核心源码](nanovllm/engine/scheduler.py) · [Benchmark 方法与命令](benchmarks/README.md) · [原版学习文档](docs/README.md) · [MIT License](LICENSE)

## 核心改造

| 方向 | 本项目新增或改造 | 验证入口 |
|---|---|---|
| 混合负载调度 | 可配置 Prefill-first / Decode-first；连续 Decode 轮次公平性保护；running 队列内 Round-robin Decode | [Scheduler](nanovllm/engine/scheduler.py)、[策略测试](tests/test_scheduler_policy.py)、[RR 测试](tests/test_scheduler_round_robin.py) |
| KV Cache 资源管理 | 按真实物理 Block 成本控制首次 Prefill 接纳；静态 Reserve；观测抢占、恢复重算与 Prefix 复用 | [接纳测试](tests/test_scheduler_admission.py)、[KV 高压 Benchmark](benchmarks/kv_pressure_bench.py)、[Reserve 分析](benchmarks/kv_admission_analysis_zh.md) |
| 可复现性能评测 | TTFT、ITL、输出 Throughput、KV Block 占用、Preemption、Recomputed Tokens；独立进程暖机、重复实验、原始 CSV/JSON 和完整性校验 | [指标实现](benchmarks/metrics.py)、[可靠性校验](benchmarks/reliability.py)、[资源测试](tests/test_kv_pressure.py) |

Prefill/Decode 跨阶段公平性与 running 内部的 Decode 轮转分别控制：前者限制连续 Decode 批次，后者让本轮已服务请求回到 running 队尾。每批仍只执行 Prefill 或 Decode，不混合两类批次。

Reserve 估算 `请求总块数 − 已活跃共享的 Prefix 块数`；空闲缓存重新启用仍占用 free Block。它是首次接纳的软余量保护，已有 Chunked Prefill、抢占恢复和 running 为空时的前进路径不被错误阻塞，也不保证全程无抢占。

**Prefill 成本模型与 Bounded Bypass 属于实验探索**，结论见后文，未作为核心性能优化收益展示。

## 系统架构

```mermaid
flowchart TD
    Input["Prompt / Token IDs + SamplingParams"] --> Add["LLMEngine.add_request()"]
    Add --> Seq["Sequence"]
    Seq --> Waiting["waiting"]
    Step["LLMEngine.step()"] --> Schedule["Scheduler.schedule()"]
    Waiting --> Schedule
    Running["running"] --> Schedule
    Schedule -->|Prefill allocation / Prefix reuse| Blocks["BlockManager"]
    Schedule -->|Decode page expansion| Blocks
    Schedule -->|Prefill or Decode batch| Runner["ModelRunner.run()"]
    Blocks -->|Sequence.block_table| Runner
    Runner -->|read / write| KV["GPU KV Cache"]
    Runner --> Sample["Token Sampling + tolist()"]
    Sample --> Post["Scheduler.postprocess()"]
    Post -->|unfinished Prefill chunk| Waiting
    Post -->|continue scheduling| Running
    Post -->|EOS / max_tokens| Release["BlockManager.deallocate()"]
    Schedule -->|insufficient KV for Decode| Preempt["Scheduler.preempt()"]
    Preempt --> Release
    Preempt -->|appendleft for recovery Prefill| Waiting
    Release --> Free["decrement ref_count; free block when zero"]
    Free --> Blocks
```

图中为控制与数据依赖。GPU KV 张量由 `ModelRunner.allocate_kv_cache()` 初始化，BlockManager 管理池内 Block ID、缓存索引与引用计数。最后一个 Prefill Chunk 在 schedule 时进入 running；postprocess 对尚未完成的 Chunk 不追加输出 Token。请求结束释放资源，被抢占请求保留输出并重新 Prefill，允许利用合法 Prefix 命中减少恢复计算。

当前路径是同步的 `schedule → run → postprocess`。Benchmark 只能在 step 间隙注入新请求，不是生产级异步在线服务压测。

## 关键实验结果

以下每项都是 **同一阶段、相同工作负载与配置下的三次独立进程运行均值**。先暖机再计时；分位数在每次运行内按 type 7 线性插值计算，再汇总跨次结果。两项实验的负载和测量窗口不同，不进行跨实验性能对照。完整标准差、逐次值与限制见各自报告。

### 实验一：Decode Round-robin

第四阶段混合负载：12 请求、492 输出 Token，Prefill-first，`max_model_len=512`、`max_num_batched_tokens=256`、`max_num_seqs=4`，只切换 Decode 队列策略。

| 指标 | Head-first | Round-robin |
|---|---:|---:|
| ITL P99 | 1695.17 ms | 318.38 ms |
| Output Throughput | 108.81 tok/s | 126.99 tok/s |
| ITL Mean | 62.70 ms | 71.21 ms |
| ITL P95 | 34.96 ms | 88.71 ms |

ITL P99 相对下降约 **81.2%**，输出吞吐相对提升约 **16.7%**；同时 ITL Mean/P95 变差。轮转减少极端等待，但让部分请求经历更多中等长度的等待，不能据此声称所有延迟指标都改善。

来源：[第四阶段 Decode 队列公平性报告](benchmarks/decode_queue_analysis_zh.md)，比较 A（Prefill-first + Head-first）与 B（Prefill-first + Round-robin）。

### 实验二：KV Admission Reserve

第六阶段第二步高压负载：80 请求、每请求输出16 Token，Prompt 为248/504 Token，原生容量105个 KV Block，每块256 Token。B0/B16 均为 Prefill-first + Round-robin，只改变静态余量0/16；`max_model_len=768`、批 Token 预算256、批次请求上限4。

| 指标 | B0：reserve=0 | B16：reserve=16 |
|---|---:|---:|
| Preemption | 28 次 | 17 次 |
| Recomputed Tokens | 11289 | 6929 |
| TTFT Mean | 2.957 s | 4.046 s |
| Output Throughput | 86.213 tok/s | 86.098 tok/s |

重算 Token 减少约 **38.62%**，代价是请求首次接纳更晚、TTFT Mean 增加；吞吐均值近似持平，不能宣布统计可靠的吞吐提升。静态余量可能把部分等待从 Decode 转移至 Prefill，**Reserve 默认关闭**。

来源：[第六阶段第二步 Reserve 报告](benchmarks/kv_admission_analysis_zh.md)。报告保留 B0/B4/B8/B16 全部阈值及参考策略，不只展示B16。

## 负面实验与设计取舍

- **Prefill Cost Model 未部署。**在独立进程留出集上，q 线性模型的 Step Wall MAE 为2.752 ms，常数基线为2.410 ms；部分误差分位数改善没有形成稳定的预测优势。当前不引入 Cost-aware Scheduler。见 [Prefill Profiling](benchmarks/prefill_profile_analysis_zh.md) 与 [Timeline / 留出验证](benchmarks/prefill_timeline_analysis_zh.md)。
- **Bounded Bypass 默认关闭。**只看 waiting 第二项，并限制每请求首次接纳前最多被越过一次。B8实测中局部请求等待缩短，但整体等待收益不稳定，尾延迟及大请求等待变差，吞吐均值下降约1.83%。见 [FIFO 离线分析](benchmarks/fifo_hol_analysis_zh.md) 与 [Bypass 实测](benchmarks/kv_bypass_analysis_zh.md)。独立离线分支不等于连续轨迹或真实GPU收益。
- **手写 Triton SiLUAndMul 保留为独立实验。**比较 PyTorch Eager、原 `torch.compile` 与手写融合 Kernel，并对 flat/row 布局、BLOCK 和 num_warps 做有限筛选。冻结配置后进行三次独立进程验证，真实 BF16、D=3072 路径未稳定优于 `torch.compile`，因此未替换 Qwen3MLP，也未宣称模型端到端加速。见 [Kernel 基线实验](experiments/silu_mul_analysis_zh.md) 与 [针对性调优](experiments/silu_mul_tuning_analysis_zh.md)。

## 环境与运行

### 实测环境与依赖约束

| 组件 | 已验证的实验环境 |
|---|---|
| GPU | NVIDIA RTX 4060 Laptop GPU，8GB |
| 模型 | Qwen3-0.6B，本地权重 |
| 系统 | WSL2 Ubuntu |
| Python | 3.12（当前环境3.12.16） |
| PyTorch | 2.7.1+cu126 |
| Triton | 3.3.1 |
| Transformers | 4.51.3 |
| FlashAttention | 2.8.3.post2 |

这是本项目的实测组合，不代表所有依赖下限组合都完成验证。[pyproject.toml](pyproject.toml) 声明 Python `>=3.10,<3.13`、Torch `>=2.4.0`、Triton `>=3.0.0`、Transformers `>=4.51.0`，以及未固定版本的 `flash-attn`、`xxhash`；目前没有精确锁定完整环境。

### 使用当前仓库代码

先准备本地 Qwen3-0.6B 模型与兼容的 GPU 依赖环境。下面的注册命令针对**已有上述兼容依赖的 `.venv`**，`--no-deps` 不会安装依赖。当前环境使用 uv，未自带 pip；有 pip 的其他环境也可使用标准 editable 安装。

```bash
git clone --branch feat/mixed-load-scheduler https://github.com/kitub816/nano-vllm-scheduler.git
cd nano-vllm-scheduler
# 在项目根目录，先准备好兼容的 .venv，再注册当前仓库
uv pip install --python .venv/bin/python --no-deps -e .
export MODEL_PATH="/path/to/Qwen3-0.6B"
```

最小推理示例；`MODEL_PATH` 应指向你自己的模型目录。示例显式启用 Round-robin，模型加载及推理需要 GPU。

```bash
.venv/bin/python - <<'PY'
import os
from nanovllm import LLM, SamplingParams

if __name__ == "__main__":
    llm = LLM(
        os.environ["MODEL_PATH"],
        tensor_parallel_size=1,
        enforce_eager=True,
        max_model_len=512,
        max_num_batched_tokens=256,
        max_num_seqs=4,
        gpu_memory_utilization=0.65,
        scheduling_policy="prefill_first",
        decode_queue_policy="round_robin",
    )
    outputs = llm.generate(
        ["Explain KV Cache in one sentence."],
        SamplingParams(temperature=0.6, max_tokens=32),
        use_tqdm=False,
    )
    print(outputs[0]["text"])
PY
```

### 调度配置默认值

以 [Config](nanovllm/config.py) 为准，以下是库默认值，不是上面示例的全部显式设置：

| 参数 | 默认值 | 含义 |
|---|---|---|
| `scheduling_policy` | `"prefill_first"` | 可选 `"decode_first"` |
| `max_consecutive_decode_steps` | `0` | 关闭跨阶段保护；正整数限制连续成功Decode批次 |
| `decode_queue_policy` | `"head_first"` | 可选 `"round_robin"` |
| `kv_admission_policy` | `"none"` | 可选 `"reserve"` |
| `kv_reserve_blocks` | `0` | 非负整数；reserve模式的首次接纳余量 |
| `kv_bounded_bypass` | `False` | 默认关闭的有限绕过实验 |

`decode_first_fair2` 是 Benchmark 标签，对应 `scheduling_policy="decode_first"` 和 `max_consecutive_decode_steps=2`，不是 Config 的第三种策略值。`max_num_seqs` 限制单批请求数量，不是全局running队列上限。KV容量在模型初始化时根据可用显存计算，105 Block只属于上述特定实验，不是固定默认值。

## Benchmark 复现与测试

从项目根目录执行。保留原139项CPU回归，使用真实队列、BlockManager及合成测量数据；新增独立Kernel测试后，完整测试集为152项。禁用CUDA时143项通过、9项GPU正确性测试明确跳过；在兼容的CUDA环境可执行全部152项。测试不加载模型权重，部分CPU测试会在临时目录创建和清理fixture。

```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python -B -m unittest discover -s tests -v
# 兼容的CUDA环境：包含GPU算子正确性测试，不运行Benchmark
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m unittest discover -s tests -v
```

### 精确混合负载与RR对比

已公开的[第三阶段精简基线](benchmarks/baselines/stage3/README.md)包含精确Prompt Token IDs、输出长度、计划到达时间、汇总及来源哈希。第四阶段复用了这套12请求工作负载。

`--workload-from`严格比较完整配置，包含模型绝对路径。跨机器复现时，创建仅调整模型路径的本地输入副本，保留已提交基线不变：

```bash
.venv/bin/python - <<'PY'
import json
import os
from pathlib import Path

source = Path("benchmarks/baselines/stage3/workload.json")
workload = json.loads(source.read_text())
workload["config"]["model"] = str(Path(os.environ["MODEL_PATH"]).resolve())
target = Path("results_repro_inputs/stage3_workload.json")
target.parent.mkdir(parents=True, exist_ok=True)
if target.exists():
    raise FileExistsError(f"Use a fresh input path: {target}")
target.write_text(json.dumps(workload, ensure_ascii=False, indent=2) + "\n")
PY
.venv/bin/python -m benchmarks.mixed_load_bench \
  --model "$MODEL_PATH" --workload-from results_repro_inputs/stage3_workload.json \
  --policies prefill_first prefill_first_rr decode_first_fair2 decode_first_fair2_rr \
  --repeats 3 --order-mode rotate --output-dir results_stage4_reproduce
```

随机种子、请求数、到达设置、暖机及引擎配置仍须与基线一致；修改模型路径不保证不同机器上的耗时或采样输出完全相同。

### KV高压与Reserve对比

```bash
.venv/bin/python -m benchmarks.kv_pressure_bench \
  --model "$MODEL_PATH" --expected-blocks 105 \
  --pressures low medium high \
  --policies prefill_first B0 B4 B8 B16 decode_first_fair2_rr \
  --repeats 3 --output-dir results_kv_admission_reproduce
```

该命令在新目录生成负载与结果。`--expected-blocks 105`检查实际容量，不会强制缩减或伪造容量；容量不一致时会报错，不应与本文105 Block结果直接对照。

### 方法与报告索引

| 内容 | 实现入口 | 方法与正式报告 |
|---|---|---|
| 混合负载、逐Token观察 | [mixed_load_bench.py](benchmarks/mixed_load_bench.py) | [Benchmark说明](benchmarks/README.md)、[可靠性复核](benchmarks/benchmark_analysis_zh.md) |
| Decode队列公平性 | [decode_queue_analysis.py](benchmarks/decode_queue_analysis.py) | [RR实验](benchmarks/decode_queue_analysis_zh.md) |
| Prefill计算成本 | [prefill_profile.py](benchmarks/prefill_profile.py)、[prefill_timeline.py](benchmarks/prefill_timeline.py)、[prefill_cost_model.py](benchmarks/prefill_cost_model.py) | [Profiling](benchmarks/prefill_profile_analysis_zh.md)、[Timeline与成本模型](benchmarks/prefill_timeline_analysis_zh.md) |
| KV资源竞争、Reserve | [kv_pressure_bench.py](benchmarks/kv_pressure_bench.py)、[kv_admission_analysis.py](benchmarks/kv_admission_analysis.py) | [高压基线](benchmarks/kv_pressure_analysis_zh.md)、[Reserve](benchmarks/kv_admission_analysis_zh.md) |
| FIFO分析、Bounded Bypass | [fifo_hol_analysis.py](benchmarks/fifo_hol_analysis.py)、[kv_bypass_analysis.py](benchmarks/kv_bypass_analysis.py) | [离线分析](benchmarks/fifo_hol_analysis_zh.md)、[GPU对比](benchmarks/kv_bypass_analysis_zh.md) |
| 独立SiLUAndMul Kernel | [triton_silu_mul.py](experiments/triton_silu_mul.py)、[bench_silu_mul.py](experiments/bench_silu_mul.py) | [Eager / Compile / Triton基线](experiments/silu_mul_analysis_zh.md) |
| SiLUAndMul有限调优 | [triton_silu_mul_tuned.py](experiments/triton_silu_mul_tuned.py)、[tune_silu_mul.py](experiments/tune_silu_mul.py) | [冻结配置与跨进程验证](experiments/silu_mul_tuning_analysis_zh.md) |

大量本地 `results/`、`results_*/` 原始文件、模型和wheel未进入Git，报告中的本地路径不代表已公开下载资源。其他机器需运行相应Benchmark产生自己的原始数据；精简汇总无法重建逐Token时间戳。使用新的输出目录，避免覆盖既有实验。部分分析入口会生成报告或派生CSV，操作前应阅读其方法说明。

## 上游来源、边界与许可证

- **原引擎能力**：Qwen3模型实现、采样、Paged KV/Prefix Cache、Chunked Prefill、Continuous Batching、Tensor Parallelism、CUDA Graph及GPU算子来自上游基础。本项目在既有机制上改造调度与接纳，并增加CPU回归、资源观察、Profiling和离线分析；没有重写整个推理引擎。
- **直接开发基线**：[TuNaiChao/learn-nano-vllm](https://github.com/TuNaiChao/learn-nano-vllm)，包含中文学习材料；**推理引擎原项目**：[GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)。原版机制可参考[学习文档目录](docs/README.md)；新增策略以当前源码和Benchmark文档为准。
- **实验边界**：单GPU、单模型、受控有限负载、少量独立重复；时钟、温度、WSL主机调度及插桩会影响耗时。TTFT/ITL是GPU结果可用、真实append之后的主机观察时间，不是纯Kernel时间或网络客户端延迟；没有实现异步服务、PD分离或分布式调度实验。
- **文档时点**：各阶段报告保留当时的实验设置、提交状态与测试数量。当前完整测试集为152项，禁用CUDA时143项通过、9项跳过；原139项CPU回归全部保留。历史报告不代表当前分支尚未提交相应功能。
- **许可证**：仓库使用[MIT License](LICENSE)，保留原作者`Copyright (c) 2025 Xingkai Yu`；项目包元数据见[pyproject.toml](pyproject.toml)。上游原有能力与本项目增量应分别归属，不将上述受控结果外推为普遍性能承诺。
