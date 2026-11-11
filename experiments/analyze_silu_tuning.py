"""Validate frozen tuning artifacts and report all shapes; standard library only."""

import argparse
from collections import defaultdict
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import statistics as stats


KEYS = ("n", "d", "dtype", "provider", "mode")
PROVIDERS = ("compile", "original", "tuned")
SHAPES = set(itertools.product((1, 4, 16, 44, 64, 256), (3072, 3073),
                              ("fp32", "fp16", "bf16")))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def percentile(values, p):
    values = sorted(values)
    offset = (len(values)-1)*p
    lower, upper = math.floor(offset), math.ceil(offset)
    return values[lower]+(values[upper]-values[lower])*(offset-lower)


def csv_matches(path, rows):
    with path.open(newline="") as stream:
        actual = list(csv.DictReader(stream))
    require(len(actual) == len(rows), f"CSV row count differs: {path}")
    for actual_row, expected in zip(actual, rows):
        require(set(actual_row) == set(expected), f"CSV fields differ: {path}")
        for key, value in expected.items():
            actual_value = actual_row[key]
            if value is None:
                require(actual_value == "", f"CSV null differs: {path}:{key}")
            elif isinstance(value, (float, int)):
                require(float(actual_value) == value, f"CSV numeric value differs: {path}:{key}")
            else:
                require(actual_value == str(value), f"CSV text differs: {path}:{key}")


def recompute(raw):
    groups = defaultdict(list)
    for row in raw:
        groups[tuple(row[k] for k in KEYS)].append(row)
    result = {}
    for key, rows in groups.items():
        event = [r["event_us"] for r in rows]
        wall = [r["wall_us"] for r in rows if r["wall_us"] is not None]
        result[key] = dict(samples=len(rows), p50_us=percentile(event, .5),
            p95_us=percentile(event, .95), mean_us=stats.fmean(event),
            std_us=stats.stdev(event), min_us=min(event), max_us=max(event),
            wall_p50_us=percentile(wall, .5) if wall else None)
    return result


def validate_run(directory, formal):
    require(not (directory/"failure.json").exists(), f"recorded failure: {directory}")
    result = json.loads((directory/"results.json").read_text())
    meta = result["metadata"]
    for field, filename in (("raw_samples", "raw_samples.csv"),
                            ("summary", "summary.csv"), ("correctness", "correctness.csv")):
        csv_matches(directory/filename, result[field])
    for field, filename in (("metadata", "metadata.json"), ("cases", "case_metadata.json"),
                            ("diagnostics", "diagnostics.json")):
        require(result[field] == json.loads((directory/filename).read_text()),
                f"JSON sidecar differs: {directory}/{filename}")
    for name, digest in meta["source_sha256"].items():
        require(hashlib.sha256((directory/"sources"/name).read_bytes()).hexdigest() == digest,
                f"archived source hash differs: {directory}/{name}")
    shapes = SHAPES if formal else {(64, 3072, "bf16"), (256, 3072, "bf16")}
    configs = [(layout, block, warps) for layout in ("flat", "row")
               for block in (128, 256, 512, 1024) for warps in (4, 8)]
    providers = set(PROVIDERS) if formal else {"compile", "original"} | {
        f"{layout}_b{block}_w{warps}" for layout, block, warps in configs}
    modes = {"graph_replay", "native_api"} if formal else {"graph_replay"}
    require(set(map(tuple, meta["shapes"])) == shapes, f"wrong shape grid: {directory}")
    require(len(result["cases"]) == len(shapes), f"missing cases: {directory}")
    require({(c["n"], c["d"], c["dtype"]) for c in result["cases"]} == shapes,
            f"case grid differs: {directory}")
    require(all(c["compiled_graphs"] >= 1 and c["measured_compile_frames"] == 0
                for c in result["cases"]), f"compile fallback/recompilation: {directory}")
    expected = {(*shape, provider, mode, repeat) for shape in shapes
                for provider in providers for mode in modes for repeat in range(meta["repeats"])}
    actual = [tuple(r[k] for k in (*KEYS, "repeat")) for r in result["raw_samples"]]
    require(len(actual) == len(set(actual)) and set(actual) == expected,
            f"missing or duplicate measurements: {directory}")
    for row in result["raw_samples"]:
        require(math.isfinite(row["event_us"]) and row["event_us"] > 0,
                f"invalid event duration: {directory}")
        require((row["wall_us"] is None) == (row["mode"] == "graph_replay"),
                f"wrong timing scope: {directory}")
        if row["wall_us"] is not None:
            require(math.isfinite(row["wall_us"]) and row["wall_us"] > 0,
                    f"invalid wall duration: {directory}")
    errors = result["correctness"]
    expected_errors = {(*shape, provider, pattern) for shape in shapes for provider in providers
                       for pattern in ("normal", "signed_edge")}
    actual_errors = [tuple(r[k] for k in ("n", "d", "dtype", "provider", "pattern")) for r in errors]
    require(len(actual_errors) == len(set(actual_errors)) and set(actual_errors) == expected_errors,
            f"missing/duplicate correctness measurements: {directory}")
    for row in errors:
        require(all(math.isfinite(row[k]) and row[k] >= 0 for k in ("max_abs", "mean_abs", "rmse")),
                f"invalid error metrics: {directory}")
        require({k: row[k] for k in ("rtol", "atol")} == meta["tolerances"][row["dtype"]],
                f"tolerance changed: {directory}")
    recomputed = recompute(result["raw_samples"])
    require(len(result["summary"]) == len(recomputed), f"summary count differs: {directory}")
    for row in result["summary"]:
        key = tuple(row[k] for k in KEYS)
        for field, value in recomputed[key].items():
            require(row[field] == value, f"summary recomputation differs: {directory}:{key}:{field}")
    for row in result["diagnostics"]:
        require(row["programs"] == math.prod(row["grid"]), "diagnostic grid differs")
        for key in ("ptx_file", "ttgir_file"):
            require((directory/row[key]).stat().st_size > 0, f"missing {key}: {directory}")
    return result


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def distribution(values):
    return dict(mean=stats.fmean(values), std=stats.stdev(values),
                min=min(values), max=max(values))


def aggregate(runs):
    indexed = [{tuple(r[k] for k in KEYS): r for r in run["summary"]} for run in runs]
    rows = []
    for n, d, dtype in sorted(SHAPES):
        for mode in ("graph_replay", "native_api"):
            row = dict(n=n, d=d, dtype=dtype, mode=mode, processes=len(runs), samples_per_process=9)
            times = {}
            for provider in PROVIDERS:
                values = [run[n, d, dtype, provider, mode] for run in indexed]
                times[provider] = [r["p50_us"] for r in values]
                for key, value in distribution(times[provider]).items():
                    row[f"{provider}_p50_{key}_us"] = value
                row[f"{provider}_p50_runs_us"] = json.dumps(times[provider])
                if mode == "native_api":
                    for key, value in distribution([r["wall_p50_us"] for r in values]).items():
                        row[f"{provider}_wall_p50_{key}_us"] = value
                # Logical bytes of two inputs + one output, NOT measured DRAM traffic.
                row[f"{provider}_logical_GBps"] = 3*n*d*(4 if dtype == "fp32" else 2)/stats.fmean(times[provider])/1000
            for baseline in ("compile", "original"):
                ratios = [a/b for a, b in zip(times[baseline], times["tuned"])]
                for key, value in distribution(ratios).items():
                    row[f"{baseline}_over_tuned_{key}"] = value
                row[f"{baseline}_over_tuned_runs"] = json.dumps(ratios)
                row[f"{baseline}_over_tuned_ratio_of_means"] = stats.fmean(times[baseline])/stats.fmean(times["tuned"])
            ratios = json.loads(row["compile_over_tuned_runs"])
            row["consistency"] = ("all_faster_gt5pct" if min(ratios) > 1.05 else
                                  "all_slower_gt5pct" if max(ratios) < 1/1.05 else
                                  "all_within5pct" if all(1/1.05 <= r <= 1.05 for r in ratios) else
                                  "mixed")
            rows.append(row)
    return rows


def check_selection(screen):
    rows = {(r["n"], r["provider"]): r for r in screen["summary"]}
    scores = screen["selection"]["scores"]
    require(len(scores) == 16, "wrong screening grid")
    for score in scores:
        ratios = [rows[n, "original"]["p50_us"]/rows[n, score["name"]]["p50_us"] for n in (64, 256)]
        require(score["ratio_n64"] == ratios[0] and score["ratio_n256"] == ratios[1], "selection ratio differs")
        require(score["eligible"] == (min(ratios) >= 1/1.05), "selection regression guard differs")
        require(score["geometric_mean_speedup"] == math.sqrt(math.prod(ratios)), "selection score differs")
    require(screen["selection"]["selection"] == max((r for r in scores if r["eligible"]),
            key=lambda r: r["geometric_mean_speedup"]), "selection is not the predeclared winner")


def ptx_rows(root, runs):
    result = []
    for run_name, run in runs:
        for diag in run["diagnostics"]:
            text = (root/run_name/diag["ptx_file"]).read_text()
            text = "\n".join(line for line in text.splitlines() if not line.strip().startswith("//"))
            row = dict(run=run_name, **{k: diag[k] for k in
                ("n", "d", "layout", "block", "warps", "programs", "n_regs", "n_spills", "shared_bytes")})
            row["integer_div_rem_static"] = len(re.findall(r"\b(?:div|rem)\.(?:s|u)\d+\b", text))
            row["float_div_static"] = len(re.findall(r"\bdiv\.(?:full\.|approx\.|rn\.)?f\d+\b", text))
            row["mul_hi_static"] = len(re.findall(r"\bmul\.hi\.", text))
            row["shr_static"] = len(re.findall(r"\bshr\.", text))
            row["load_types"] = ",".join(sorted(set(re.findall(r"\bld\.global[.\w]*", text))))
            row["store_types"] = ",".join(sorted(set(re.findall(r"\bst\.global[.\w]*", text))))
            result.append(row)
    return result


def test_result(path):
    text = path.read_text()
    count = int(re.search(r"Ran (\d+) tests", text)[1])
    require(re.search(r"^OK(?: \(skipped=\d+\))?\s*$", text, re.MULTILINE), f"tests did not pass: {path}")
    match = re.search(r"OK \(skipped=(\d+)\)", text)
    skipped = int(match[1]) if match else 0
    return dict(total=count, passed=count-skipped, failed=0, skipped=skipped)


def make_report(data, root):
    rows, screen = data["aggregate"], data["screen_selection"]
    lines = ["# Fused SiLUAndMul 针对性调优：Task 02", "",
        "结论：保留独立实验算子，不替换 Qwen3MLP。放大 BLOCK 改善了原手写版本的大 N 退化，但真实 BF16、D=3072 路径没有稳定优于原 torch.compile；小 N 和不规则 D 还存在退化。筛选集的最佳成绩没有在三次独立进程验证中转化为普遍收益。", "",
        "## 实现与基线保护", "",
        "Task 01 的 `triton_silu_mul.py`、`bench_silu_mul.py`、原 `activation.py` 的 `@torch.compile` 均未修改。原文件另存于本次结果根目录 `baseline_sources/`。本次新建 `triton_silu_mul_tuned.py`：flat 直接复用原 JIT kernel；row 使用二维 grid `(ceil(D/BLOCK), N)`，每个 Program 处理一行的一段元素，尾部 `col<D` 掩码。FP32 中间计算后统一转换为输出 dtype，无模型集成、权重或调度改动。", "",
        "候选固定为 flat/row × BLOCK={128,256,512,1024} × warps={4,8}，共 16 个。原配置是 flat/256/4。新增入口的默认 row/256/4 仅供独立调用，正式结果始终显式传入冻结选择，不存在按 shape 自动择优。", "",
        "## 方法与时间范围", "",
        "环境：RTX 4060 Laptop GPU 8GB，WSL2，PyTorch 2.7.1+cu126、CUDA 12.6、Triton 3.3.1。真实模型路径为 Qwen3-0.6B、BF16、D=3072；N=44 是既有模型观测到的形状，本次一并保留。", "",
        "所有提供者都经同一 `UnifiedCall(nn.Module)` 外层调用，compile 直接包原编译 forward，避免仅 compile 多一层 Module 分发。native API 仍包含各实现本身的参数验证、partial 和分配差异，不能把它当作纯 GPU 比较。", "",
        "每 shape 至少 40 次显式暖机，并先完成正常/边界数据校验及图捕获。每个图展开 200 次调用，正式 9 轮；每轮交错轮换三个提供者，三个独立 Python 进程随机化 shape 顺序。输入按固定 seed、N、D 生成，三进程每 shape 输入 SHA256 一致。计时窗口 Dynamo 新编译帧为 0，每 shape 编译图数至少 1，拒绝 eager fallback。", "",
        "主指标是 CUDA Event 包围 Graph replay 的流时间除以 200，包含图执行/节点间隙而不是孤立单 kernel 的硬件 duration。输出分配发生在捕获阶段，replay 不含 Python 或输出分配。辅助 Native API Event 是包含主机提交空隙的流时间，Wall 是 perf_counter 的调用、缓存分配、事件记录和最终同步总时间；两者均除以 200，不能简单相减得到 Python 开销。", "",
        "相同输入、热缓存重复调用，不刷新 L2，不代表冷缓存或端到端模型。P50/P95 采用 type-7 线性插值 `(n-1)*p`。下表时间是三进程各自 P50 的均值 ± 样本标准差（µs）；每进程 9 个批均值样本。跨进程 speedup 逐次配对，5% 分类只作描述，非显著性检验。", "",
        "## 有限筛选（不作正式性能结论）", "",
        "只用 BF16、D=3072、N=64/256；每候选每 shape 18 轮。最大化 original/candidate 两点几何平均，且任一点不能比原版慢超过 5%。配置随后冻结，正式 N=1/4/16/44、所有 D=3073 和另外两种 dtype 不参与选择。", "",
        "|候选|N64 P50 µs|N256 P50 µs|原版/候选 N64|N256|几何平均|满足保护|",
        "|---|---:|---:|---:|---:|---:|---|"]
    screen_lookup = {(r["n"], r["provider"]): r["p50_us"] for r in data["screen_summary"]}
    for score in sorted(screen["scores"], key=lambda r: -r["geometric_mean_speedup"]):
        name = score["name"]
        lines.append(f"|{name}|{screen_lookup[64,name]:.3f}|{screen_lookup[256,name]:.3f}|{score['ratio_n64']:.3f}|{score['ratio_n256']:.3f}|{score['geometric_mean_speedup']:.3f}|{score['eligible']}|")
    lines += ["", "选择结果：**flat/1024/4**，不是 row。筛选的 flat/256/4 与 original 使用同一个 GPU kernel，但 N256 P50 仍相差约 8%，说明存在测量波动；不能把筛选排序直接解释为硬件因果。所有候选与原始样本均保留，未按正式结果再次选参。", "",
        "## 全量正式对照：Graph replay", "",
        "原版 = flat/256/4；调优 = 冻结的 flat/1024/4。c/t 是 compile/调优的逐进程配对比值，>1 代表调优快。完整逐进程 min/max、标准差和辅助指标见本次 analysis CSV。", "",
        "|dtype|D|N|compile µs|原版 µs|调优 µs|c/t 三次|一致性（5%带）|",
        "|---|---:|---:|---:|---:|---:|---|---|"]
    verdict = {"all_faster_gt5pct": "三次均快>5%", "all_slower_gt5pct": "三次均慢>5%",
               "all_within5pct": "三次均在±5%带", "mixed": "混合"}
    for row in sorted((r for r in rows if r["mode"] == "graph_replay"), key=lambda r:(r["dtype"],r["d"],r["n"])):
        times = "|".join(f"{row[p+'_p50_mean_us']:.3f} ± {row[p+'_p50_std_us']:.3f}" for p in PROVIDERS)
        ratios = "/".join(f"{v:.3f}" for v in json.loads(row["compile_over_tuned_runs"]))
        lines.append(f"|{row['dtype']}|{row['d']}|{row['n']}|{times}|{ratios}|{verdict[row['consistency']]}|")
    lines += ["", "## 辅助指标：BF16 Native API", "",
        "以下都是三进程 P50 的均值，单位 µs。E 为 Native CUDA Event，W 为含 Python/缓存分配/同步的 Wall。全 dtype 同口径结果见 `native_comparison.csv`。Graph replay 与 Native API 相差很大，不能将 API 优势当成设备优势。", "",
        "|D|N|compile E/W|原版 E/W|调优 E/W|", "|---:|---:|---:|---:|---:|"]
    for row in (r for r in rows if r["mode"] == "native_api" and r["dtype"] == "bf16"):
        times = "|".join(f"{row[p+'_p50_mean_us']:.2f}/{row[p+'_wall_p50_mean_us']:.2f}" for p in PROVIDERS)
        lines.append(f"|{row['d']}|{row['n']}|{times}|")
    lines += ["", "## 正确性与数据核验", "",
        "新增 6 个测试方法；其中全候选矩阵为 16配置 × 6个N × 3个D（17/3072/3073）× 3种dtype × 2种输入 = 1728 次对照，另测空张量、零、非法输入和原配置逐位一致。不是把 1728 个子用例虚算为 unittest 方法数量。", "",
        "正式正确性记录 648 条（3进程 × 36shape × 3提供者 × 2种输入），筛选另有 72 条。参考是 eager `F.silu(gate)*up`；低精度 eager 会先舍入 SiLU 中间结果，融合路径只在最后舍入，故大幅值处绝对误差可大于 atol，但仍满足 `atol + rtol*abs(ref)`。", "",
        "|dtype|rtol / atol|最大绝对误差|最大 mean_abs（单case）|最大 RMSE（单case）|",
        "|---|---|---:|---:|---:|"]
    for dtype, values in data["errors"].items():
        tol = data["tolerances"][dtype]
        lines.append(f"|{dtype}|{tol['rtol']} / {tol['atol']}|{values['max_abs']:.8g}|{values['mean_abs']:.8g}|{values['rmse']:.8g}|")
    lines += ["", f"GPU 全量测试：{data['tests']['gpu']}；禁用 CUDA：{data['tests']['cpu']}。日志位于本次结果根目录。原 146 项全部保留；本次总计 152 项。", "",
        "校验器从原始数据重新计算 P50/P95/均值/样本标准差/min/max；核验 CSV/JSON 一致、记录唯一、形状齐全、跨进程输入哈希一致、源代码快照哈希一致、冻结选择未改变、无计时窗口编译。正式 5832 条原始计时 + 筛选 648 条计时齐全。", "",
        "## N64/N256 诊断：证据与边界", "",
        "BF16、D=3072 编译产物表如下。寄存器来自实际编译内核；指令是 PTX 静态计数，不是动态指令数或硬件利用率。", "",
        "|布局/BLOCK/warps|N64 Programs|N256 Programs|regs/thread|spills|shared B|整数 mul.hi / shr|global load/store 类型|",
        "|---|---:|---:|---:|---:|---:|---|---|"]
    diags = data["ptx_diagnostics"]
    for layout, block in (("flat",256),("flat",1024),("row",256),("row",1024)):
        matching = [r for r in diags if r["run"] == "screen" and r["d"] == 3072 and
                    r["layout"] == layout and r["block"] == block and r["warps"] == 4]
        small, big = (next(r for r in matching if r["n"] == n) for n in (64,256))
        lines.append(f"|{layout}/{block}/4|{small['programs']}|{big['programs']}|{small['n_regs']}|{small['n_spills']}|{small['shared_bytes']}|{small['mul_hi_static']} / {small['shr_static']}|{small['load_types']} / {small['store_types']}|")
    lines += ["", "BLOCK 从 256 到 1024 时 Program 数减少 4 倍，寄存器数增加，D3072 的加载/存储从 `ld/st.global.b32` 变为 `ld/st.global.v4.b32`；row 的确消除了用于行列换算的 mul.hi/shr，但并未在筛选胜出。各版本均无寄存器 spill、shared=0。原始诊断中的 `div_or_rem` 包含 sigmoid 的浮点 `div.full.f32`，不能当作整数地址除法；校验器另行区分整数与浮点指令，见 `ptx_diagnostics.csv`。", "",
        "不规则 D3073 也保留实际编译产物：flat/1024/4 在 N64 的 Program 数为 193，regs/thread=38，输入为 `ld.global.b16`，输出为 `st.global.v4.b32`，静态 mul.hi/shr 为 8/16；D3072 对应为 192、33、v4.b32 输入/输出及 1/2。这证实不规则宽度会改变生成代码，不能把 D3072 的向量化结论外推到 D3073；仍不能据此单独解释所有耗时差异。", "",
        "这些证据支持“配置显著改变了任务粒度和生成代码”，但未测实际 occupancy、访存吞吐、cache命中、SM stall 或 kernel 间隙，不足以唯一定位性能原因。没有 Nsight 硬件计数器或本次 CUDA timeline 证据，因此不能断言瓶颈是带宽、寄存器或启动开销。", "",
        "logical_GBps 按 `(2读+1写)*N*D*元素字节数/Graph时间` 计算，写入比较表；它是热缓存下的逻辑吞吐，不能冒充 DRAM 有效带宽。", "",
        f"采样前后 nvidia-smi 快照范围：{data['gpu_snapshot_ranges']}。不是连续 kernel 内采样，未锁频，无法把时钟波动定量归因于某个 shape。独立进程消除了部分进程状态影响，但没有消除 GPU 电源状态、WSL/主机调度、cache及时间漂移；明显的跨进程绝对时间变化全部保留，不筛掉慢运行。", "",
        "## 取舍与停止决定", "",
        "BF16 D3072：N64 三次均在 5% 带内；N256 调优三次都慢于 compile，其中一次明显退化；N1/4 三次均退化超过 5%，N16 也没有优势。D3073 某些大 N 有收益，但小 N 明显退化。当前不能据单一胜出 shape 推进 Qwen3MLP 替换。", "",
        "停止扩大搜索，保留全部 16 候选与单一冻结配置的独立结果。若未来继续，应先控制时钟/电源状态、增强重复稳定性，再对可选算子开展完整 MLP 与模型端到端验证；本任务未引入按 N 特判、未改变模型默认路径、未宣称端到端吞吐提升。", "",
        "## 原始数据与复现", "",
        f"本次本地独立结果根目录：`{root.name}/`，旧 `results_silu_mul_20261109/` 保持不变。`screen/selection.json` 固化规则与源哈希；`formal0..2/` 含 raw_samples.csv、correctness.csv、summary.csv、results.json、metadata、case_metadata、PTX/TTGIR及 sources 快照。`analysis/` 含全量图/原生对照、PTX核验和 verification.json。大批原始数据是本地文件，不宣称已发布到 GitHub。", "",
        "复现必须使用新输出目录，不能覆盖既有结果。筛选完成后不要编辑五个已冻结源文件，否则正式运行会因哈希不一致报错。", "",
        "```bash", "# 每条正式运行均启动独立进程；禁止并发 GPU 计时", "python -B -m experiments.tune_silu_mul --mode screen --output-dir results_silu_tune_NEW/screen --iterations 200 --repeats 18 --warmup 40",
        "for i in 0 1 2; do", "  python -B -m experiments.tune_silu_mul --mode formal \\",
        "    --selection results_silu_tune_NEW/screen/selection.json \\",
        "    --output-dir results_silu_tune_NEW/formal$i --process-index $i \\",
        "    --iterations 200 --repeats 9 --warmup 40 || exit 1", "done",
        "python -B -m unittest discover -s tests -v > results_silu_tune_NEW/all_tests_gpu.log 2>&1",
        "CUDA_VISIBLE_DEVICES='' python -B -m unittest discover -s tests -v > results_silu_tune_NEW/all_tests_cpu.log 2>&1",
        "python -B -m experiments.analyze_silu_tuning --root results_silu_tune_NEW --report /tmp/silu_tuning_report.md", "```", "",
        "官方资料：[triton.Config](https://triton-lang.org/main/python-api/generated/triton.Config.html) 说明 BLOCK 与 num_warps 的配置含义；[Fused Softmax 教程](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html) 展示读取编译内核寄存器/共享内存的方法。本实验按实际 Triton 3.3.1 编译产物记录数值，没有用教程推导未经测量的 occupancy。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    output = args.root/"analysis"
    require(not output.exists(), "analysis output exists; preserve it or choose a new run root")
    screen = validate_run(args.root/"screen", False)
    check_selection(screen)
    require(json.loads((args.root/"screen/selection.json").read_text()) == screen["selection"], "screen selection differs")
    runs = [validate_run(args.root/f"formal{i}", True) for i in range(3)]
    hashes = [{(c["n"],c["d"],c["dtype"]):c["input_sha256"] for c in r["cases"]} for r in runs]
    require(hashes[0] == hashes[1] == hashes[2], "independent process inputs differ")
    require([r["metadata"]["process_index"] for r in runs] == [0,1,2], "process indexes differ")
    for i, run in enumerate(runs):
        require(run["metadata"]["source_sha256"] == screen["metadata"]["source_sha256"], "screen/formal sources differ")
        require((args.root/f"formal{i}/selection.json").read_bytes() == (args.root/"screen/selection.json").read_bytes(), "formal selection differs")
        require(run["metadata"]["selected"] == screen["selection"]["selection"]["config"], "formal config differs")
        for key in ("warmup", "iterations", "seed", "torch", "triton", "cuda", "gpu", "tolerances"):
            require(run["metadata"][key] == screen["metadata"][key], f"run conditions differ: {key}")
        require(run["metadata"]["repeats"] == 9, "wrong formal repetition count")
    rows = aggregate(runs)
    gpu = [snapshot for run in runs for case in run["cases"]
           for snapshot in (case["gpu_before"],case["gpu_after"]) if snapshot]
    ranges = {k: dict(min=min(float(s[k]) for s in gpu), max=max(float(s[k]) for s in gpu))
              for k in ("temperature.gpu", "clocks.current.sm", "power.draw")}
    errors = {dtype:{metric:max(r[metric] for run in runs for r in run["correctness"] if r["dtype"]==dtype)
                    for metric in ("max_abs", "mean_abs", "rmse")} for dtype in ("fp32","fp16","bf16")}
    data = dict(validated=True, raw_formal_rows=sum(len(r["raw_samples"]) for r in runs),
        raw_screen_rows=len(screen["raw_samples"]), correctness_formal_rows=sum(len(r["correctness"]) for r in runs),
        screen_selection=screen["selection"], screen_summary=screen["summary"], aggregate=rows,
        errors=errors, tolerances=runs[0]["metadata"]["tolerances"], gpu_snapshot_ranges=ranges,
        ptx_diagnostics=ptx_rows(args.root, [("screen",screen)]+[(f"formal{i}",r) for i,r in enumerate(runs)]),
        tests={name:test_result(args.root/f"all_tests_{name}.log") for name in ("gpu","cpu")})
    report = make_report(data, args.root)
    require(not args.report.exists(), "report exists; refuse overwrite")
    output.mkdir()
    write_csv(output/"graph_comparison.csv", [r for r in rows if r["mode"]=="graph_replay"])
    write_csv(output/"native_comparison.csv", [r for r in rows if r["mode"]=="native_api"])
    write_csv(output/"ptx_diagnostics.csv", data["ptx_diagnostics"])
    (output/"verification.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    args.report.write_text(report)
    print(json.dumps({k:data[k] for k in ("validated","raw_formal_rows","raw_screen_rows","correctness_formal_rows","tests")},indent=2))


if __name__ == "__main__":
    main()
