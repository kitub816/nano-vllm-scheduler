# Triton Fused SiLUAndMul 独立候选评测

日期：2026-11-09（Asia/Shanghai）。未替换Qwen3MLP，未修改原有调度器、BlockManager、ModelRunner或权重。

## 源码与真实输入

原SiluAndMul.forward已使用`@torch.compile`，计算`F.silu(gate)*up`。Qwen3MLP先调用MergedColumnParallelLinear，再调用该激活，最后down_proj。权重映射gate_proj→分片0、up_proj→分片1，故输入每行为`[gate(D),up(D)]`。本地Qwen3-0.6B配置intermediate_size=3072、hidden_size=1024、28层、BF16；TP=1时D=3072。

对未替换算子的真实模型首层MLP注册只读pre-hook，观察到连续BF16输入`[N,6144]`，stride=(6144,1)，N为1/4/16/44/64/256。N表示Token行数：Prefill为本轮实际Token总数，Decode为本轮序列数。N=44来自Chunked Prefill余段；FP32/FP16和D=3073属于独立算子覆盖，不声称是该模型当前实测dtype/宽度。enforce_eager关闭的是Runner的CUDA Graph，原激活依然torch.compile。

现有未跟踪草稿曾把行数n传给元素mask，导致只写前n个输出；本次先用测试复现，再改成n*d。保留原草稿于本地结果目录。单Kernel逐输出元素读取gate/up，FP32算术，末尾一次输出cast；空张量不启动Kernel。只支持CUDA连续二维FP32/FP16/BF16，拒绝requires_grad，未实现backward。

## 测量方法与边界

正式数据完整包含3个独立进程×30形状：N=1/4/16/64/256，D=3072/3073，FP32/FP16/BF16。每个provider/模式每进程9次重复，每次100个调用，精确shape暖机30次。相同输入、固定随机种子20261109，shape顺序固定随机化，provider顺序每轮轮换。

B直接加载现有activation.py中的原SiluAndMul模块。每shape重置Dynamo缓存避免跨网格达到重编译上限，并检查至少生成一个编译图；正式窗口编译frame增量全部为0。首次JIT、图捕获、正确性检查、GPU元数据和序列化均不计入正式窗口。

**Graph-replay为主要设备比较**：CUDA Event包围100个捕获调用，再除以100；输出分配发生在捕获期，重放复用固定buffer，不含Python分配/提交循环。它仍含设备图调度与Kernel执行，不等于严格的活跃Kernel时间和。相同输入重复访问，未清L2，属于热缓存微测。

**Native API另报**：每次正常调用都经缓存分配器申请输出；CUDA Event流跨度可能包含主机提交空隙，perf_counter wall还包含Python、缓存分配和末尾同步。B为原nn.Module调用，C为独立函数，包装开销不同；API更快不能等同于Kernel更快或模型集成收益。

CUDA Event和异步计时方法参考[PyTorch CUDA说明](https://docs.pytorch.org/docs/stable/notes/cuda.html)；融合及近似指数参考[Triton官方教程](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)。实际API以本机Torch 2.7.1+cu126、Triton 3.3.1、CUDA 12.6为准，GPU为RTX 4060 Laptop 8GB。

## 全形状设备结果

单位µs；时间为三个进程各自9次P50的均值，SD为三个P50的样本标准差。B/C为compiled÷Triton，>1表示候选更快。faster/slower须三个进程均超过5%描述性门限；mixed表示跨次方向或门限不稳定，不表示统计显著性。

| dtype | N | D | Eager | Compile | Triton ± SD | B/C | 结论 |
|---|---:|---:|---:|---:|---:|---:|---|
| bf16 | 1 | 3072 | 3.393 | 1.439 | 1.440 ± 0.224 | 1.000 | within_5pct |
| fp16 | 1 | 3072 | 4.902 | 1.959 | 1.997 ± 0.406 | 0.981 | within_5pct |
| fp32 | 1 | 3072 | 4.574 | 2.024 | 2.010 ± 0.233 | 1.007 | within_5pct |
| bf16 | 1 | 3073 | 5.936 | 2.242 | 2.260 ± 0.601 | 0.992 | within_5pct |
| fp16 | 1 | 3073 | 3.154 | 1.306 | 1.283 ± 0.191 | 1.018 | within_5pct |
| fp32 | 1 | 3073 | 2.529 | 1.038 | 1.089 ± 0.012 | 0.953 | mixed |
| bf16 | 4 | 3072 | 3.785 | 1.170 | 1.130 ± 0.033 | 1.036 | within_5pct |
| fp16 | 4 | 3072 | 3.789 | 1.252 | 1.105 ± 0.009 | 1.132 | consistent_faster |
| fp32 | 4 | 3072 | 2.908 | 1.160 | 1.130 ± 0.012 | 1.027 | within_5pct |
| bf16 | 4 | 3073 | 4.226 | 1.365 | 1.294 ± 0.220 | 1.055 | mixed |
| fp16 | 4 | 3073 | 5.304 | 1.675 | 1.594 ± 0.250 | 1.051 | mixed |
| fp32 | 4 | 3073 | 5.734 | 2.208 | 2.167 ± 0.231 | 1.019 | within_5pct |
| bf16 | 16 | 3072 | 5.304 | 1.751 | 1.693 ± 0.609 | 1.034 | within_5pct |
| fp16 | 16 | 3072 | 4.693 | 1.533 | 1.454 ± 0.266 | 1.054 | consistent_faster |
| fp32 | 16 | 3072 | 3.553 | 1.478 | 1.440 ± 0.006 | 1.026 | mixed |
| bf16 | 16 | 3073 | 7.902 | 2.526 | 2.502 ± 0.371 | 1.009 | within_5pct |
| fp16 | 16 | 3073 | 4.120 | 1.389 | 1.314 ± 0.039 | 1.057 | mixed |
| fp32 | 16 | 3073 | 7.345 | 3.229 | 2.959 ± 0.181 | 1.091 | consistent_faster |
| bf16 | 64 | 3072 | 7.269 | 2.031 | 2.386 ± 0.020 | 0.851 | consistent_slower |
| fp16 | 64 | 3072 | 12.981 | 3.618 | 3.700 ± 1.643 | 0.978 | within_5pct |
| fp32 | 64 | 3072 | 6.881 | 2.553 | 2.543 ± 0.062 | 1.004 | mixed |
| bf16 | 64 | 3073 | 10.042 | 3.748 | 3.721 ± 0.645 | 1.007 | within_5pct |
| fp16 | 64 | 3073 | 7.093 | 2.714 | 2.611 ± 0.057 | 1.039 | mixed |
| fp32 | 64 | 3073 | 10.008 | 3.929 | 3.863 ± 0.400 | 1.017 | within_5pct |
| bf16 | 256 | 3072 | 20.893 | 4.526 | 6.648 ± 0.073 | 0.681 | consistent_slower |
| fp16 | 256 | 3072 | 33.113 | 6.451 | 9.854 ± 2.356 | 0.655 | consistent_slower |
| fp32 | 256 | 3072 | 28.785 | 7.341 | 7.711 ± 1.100 | 0.952 | mixed |
| bf16 | 256 | 3073 | 49.725 | 16.558 | 16.678 ± 3.630 | 0.993 | within_5pct |
| fp16 | 256 | 3073 | 19.613 | 7.506 | 7.561 ± 0.070 | 0.993 | within_5pct |
| fp32 | 256 | 3073 | 43.800 | 15.780 | 16.626 ± 1.441 | 0.949 | mixed |

**模型集成判断：暂不值得进入默认替换。**真实BF16、D=3072五个N的分类为`{'within_5pct': 3, 'consistent_slower': 2}`，没有稳定超过5%的设备收益。
N=64的设备延迟相对Compile增加约17.48%；这个比较使用全部三个独立进程，不以API时间替代GPU时间。
N=256的设备延迟相对Compile增加约46.88%；这个比较使用全部三个独立进程，不以API时间替代GPU时间。

本次稳定设备收益条件：fp16 N=4,D=3072；fp16 N=16,D=3072；fp32 N=16,D=3073。不外推到当前模型BF16路径或其他GPU。

分类统计：`{"graph_replay": {"within_5pct": 15, "mixed": 9, "consistent_faster": 3, "consistent_slower": 3}, "native_api": {"consistent_faster": 30}}`。

## Native API的实际BF16宽度

以下为三个进程Native API Wall P50的均值，单位µs，包含前述输出分配与包装开销。

| N | Eager wall | Compile wall | Triton wall |
|---|---:|---:|---:|
| 1 | 24.779 | 32.086 | 21.537 |
| 4 | 25.828 | 31.967 | 22.571 |
| 16 | 27.551 | 33.781 | 22.715 |
| 64 | 25.406 | 32.261 | 21.512 |
| 256 | 32.151 | 31.299 | 22.511 |

## 误差与容差

参考为同dtype PyTorch Eager的chunk→F.silu→mul；FP16/BF16的Eager中间SiLU会先舍入，融合实现以FP32中间量仅最后舍入，因此不要求逐位一致。逐元素检查abs_error <= atol + rtol*abs(reference)，不是只比较绝对误差与atol。每case的max/mean/RMSE、rtol/atol保留于correctness.csv，整个输出参与计算，包括非BLOCK整倍数的尾部。下表为三个进程及各shape中的最大误差统计，mean/RMSE列为最坏case，不是池化平均。

| dtype | provider | 输入 | max abs | max-case mean abs | max-case RMSE | rtol / atol |
|---|---|---|---:|---:|---:|---|
| bf16 | compile | normal | 0.25 | 0.00190611 | 0.0075814 | 0.02 / 0.02 |
| bf16 | compile | signed_edge | 0 | 0 | 0 | 0.02 / 0.02 |
| bf16 | triton | normal | 0.25 | 0.00190611 | 0.0075814 | 0.02 / 0.02 |
| bf16 | triton | signed_edge | 0 | 0 | 0 | 0.02 / 0.02 |
| fp16 | compile | normal | 0.03125 | 0.000225745 | 0.000937195 | 0.002 / 0.002 |
| fp16 | compile | signed_edge | 4.76837e-07 | 3.97364e-08 | 1.37651e-07 | 0.002 / 0.002 |
| fp16 | triton | normal | 0.03125 | 0.000225745 | 0.000937195 | 0.002 / 0.002 |
| fp16 | triton | signed_edge | 4.76837e-07 | 3.97364e-08 | 1.37651e-07 | 0.002 / 0.002 |
| fp32 | compile | normal | 3.8147e-06 | 3.55615e-08 | 1.38648e-07 | 1e-05 / 2e-06 |
| fp32 | compile | signed_edge | 2.38419e-07 | 2.23905e-08 | 6.93613e-08 | 1e-05 / 2e-06 |
| fp32 | triton | normal | 3.8147e-06 | 3.55615e-08 | 1.38648e-07 | 1e-05 / 2e-06 |
| fp32 | triton | signed_edge | 2.38419e-07 | 2.23905e-08 | 6.93613e-08 | 1e-05 / 2e-06 |

## 失败记录、Profiler与结论

测试：保留原139项；新增7项测试，全量GPU环境146项通过、失败/错误/跳过均为0。CPU无CUDA环境141项通过、5项GPU测试按明确原因Skip。GPU网格覆盖45个shape/dtype组合×2输入模式，并额外检查零值、空tensor、非BLOCK整数倍、无效输入与requires_grad拒绝。日志保留于本地all_tests_gpu.log与all_tests_cpu.log。

首轮完整网格试采在额外Profiler诊断中遇到无CUDA事件，保留run0/failure.json与部分样本，未进入正式汇总。Profiler小进程另有profile_pilot结果，确认Eager两次CUDA Kernel，原torch.compile和候选各一次；Profiler耗时带采集开销，不作为无插桩性能。正式formal0/1/2明确关闭Profiler。

是否进入模型集成应以真实BF16、D=3072对Compile的结果为主，不能只看比Eager更快。当前已有自动融合；若仅少数小shape微小受益、较大shape退化，建议暂不进入默认模型替换。Native API包装优势需在相同nn.Module封装及完整MLP/端到端路径另行验证。本任务没有任何模型集成或端到端加速结论。

局限：单GPU/模型、3个独立进程、相同固定shape顺序、热缓存、无连续时钟/功耗采样；没有Nsight占用率或内存事务证据，不能唯一归因于BLOCK=256、索引除法、频率或某个硬件瓶颈。FP32/FP16与非规则D的覆盖不能代替BF16真实模型验证。

## 原始文件与复现

本地`results_silu_mul_20261109`由既有Git忽略规则排除，未上传原始大数据。formal0/1/2各自保存metadata、源码快照、raw_samples/correctness/summary/comparison CSV与results.json；每个shape保留9次原始计时、P50/P95/mean/SD/min/max，跨进程保留逐次P50及其SD和范围。观察记录见observation/model_observation.json。

```bash
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B -m experiments.bench_silu_mul --output-dir results_silu_reproduce/formal0 --no-kernel-proof
# 分别用formal1、formal2再各运行一次，始终使用新目录
.venv/bin/python -B -m experiments.analyze_silu_mul --results results_silu_reproduce
.venv/bin/python -B -m experiments.analyze_silu_mul --results results_silu_reproduce --verify
```

默认只运行独立算子；模型shape观察需显式传--observe-model与--observe-only。GPU不可用时GPU测试明确Skip，Benchmark明确失败；不安装依赖、不Commit/Push，不覆盖已有结果。
