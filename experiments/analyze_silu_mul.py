"""Standard-library verification/aggregation of all three complete GPU runs."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, stdev


PROVIDERS = ("eager", "compile", "triton")
MODES = ("graph_replay", "native_api")


def csv_matches(path, rows):
    with path.open(newline="") as file:
        actual=list(csv.DictReader(file))
    expected=[{k:"" if v is None else str(v) for k,v in row.items()} for row in rows]
    if actual!=expected:
        raise ValueError(f"CSV/JSON mismatch: {path}")


def write_csv(path, rows):
    with path.open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_run(path):
    if (path/"failure.json").exists():
        raise ValueError("failed/partial run cannot enter comparison")
    payload=json.loads((path/"results.json").read_text())
    meta=payload["metadata"]
    shapes={(n,d,t) for n in meta["n_values"] for d in meta["d_values"] for t in meta["dtypes"]}
    expected={(n,d,t,p,m,r) for n,d,t in shapes for p in PROVIDERS for m in MODES for r in range(meta["repeats"])}
    seen=[]
    for row in payload["raw_samples"]:
        seen.append(tuple(row[k] for k in ("n","d","dtype","provider","mode","repeat")))
        if not math.isfinite(row["event_us"]) or row["event_us"]<=0:
            raise ValueError("invalid timing")
        if (row["mode"]=="native_api") != (row["wall_us"] is not None):
            raise ValueError("allocation/wall timing scope differs")
    if set(seen)!=expected or len(seen)!=len(expected):
        raise ValueError("missing or duplicate raw timing sample")
    grouped=defaultdict(list)
    for row in payload["raw_samples"]:
        grouped[tuple(row[k] for k in ("n","d","dtype","provider","mode"))].append(row)
    summaries={tuple(r[k] for k in ("n","d","dtype","provider","mode")):r for r in payload["summary"]}
    if set(summaries)!=set(grouped) or len(summaries)!=len(payload["summary"]):
        raise ValueError("summary membership differs")
    for key,rows in grouped.items():
        values=sorted(r["event_us"] for r in rows)
        wall=sorted(r["wall_us"] for r in rows if r["wall_us"] is not None)
        def quantile(v,p):
            i=(len(v)-1)*p;lo=math.floor(i);hi=math.ceil(i)
            return v[lo]+(v[hi]-v[lo])*(i-lo)
        expected_summary=dict(samples=len(values),p50_us=quantile(values,.5),p95_us=quantile(values,.95),
            mean_us=fmean(values),std_us=stdev(values),min_us=min(values),max_us=max(values),
            wall_p50_us=quantile(wall,.5) if wall else None)
        if any(summaries[key][k]!=value for k,value in expected_summary.items()):
            raise ValueError("summary does not match raw samples")
    for row in payload["comparison"]:
        n,d,dtype,mode=(row[k] for k in ("n","d","dtype","mode"))
        a,b,c=(summaries[n,d,dtype,p,mode]["p50_us"] for p in PROVIDERS)
        if (row["eager_us"],row["compile_us"],row["triton_us"],row["compile_over_triton"],row["eager_over_triton"])!=(a,b,c,b/c,a/c):
            raise ValueError("comparison does not match raw per-provider medians")
    case_ids={(r["n"],r["d"],r["dtype"]) for r in payload["cases"]}
    if case_ids!=shapes or len(payload["cases"])!=len(shapes):
        raise ValueError("case grid differs")
    if any(r["compiled_graphs"]<1 or r["measured_compile_frames"] for r in payload["cases"]):
        raise ValueError("eager fallback or compilation in measured window")
    errors=payload["correctness"]
    expected_errors={(n,d,t,p,pattern) for n,d,t in shapes for p in PROVIDERS for pattern in ("normal","signed_edge")}
    error_keys=[tuple(r[k] for k in ("n","d","dtype","provider","pattern")) for r in errors]
    if set(error_keys)!=expected_errors or len(error_keys)!=len(expected_errors):
        raise ValueError("correctness grid differs")
    for row in errors:
        if not all(math.isfinite(row[k]) and row[k]>=0 for k in ("max_abs","mean_abs","rmse")):
            raise ValueError("invalid error statistics")
    for field in ("raw_samples","correctness","summary","comparison"):
        csv_matches(path/(field+".csv"),payload[field])
    for name,digest in meta["source_sha256"].items():
        archived=path/(Path(name).stem+"_source.py")
        if hashlib.sha256(archived.read_bytes()).hexdigest()!=digest:
            raise ValueError("measured source snapshot differs")
    return payload


def analyze(root):
    runs=[verify_run(root/f"formal{i}") for i in range(3)]
    if any(r["metadata"]["source_sha256"]!=runs[0]["metadata"]["source_sha256"] for r in runs):
        raise ValueError("formal runs used different source code")
    for key in ("n_values","d_values","dtypes","seed","iterations","warmup","repeats"):
        if any(r["metadata"][key]!=runs[0]["metadata"][key] for r in runs):
            raise ValueError("formal workload/timing configurations differ")
    groups=defaultdict(list)
    for i,run in enumerate(runs):
        for row in run["comparison"]:
            groups[row["n"],row["d"],row["dtype"],row["mode"]].append((i,row))
    table=[]
    for (n,d,dtype,mode),values in sorted(groups.items()):
        if len(values)!=3:
            raise ValueError("missing process repeat")
        eager,compiled,triton=([v[1][key] for v in values] for key in ("eager_us","compile_us","triton_us"))
        ratios=[v[1]["compile_over_triton"] for v in values]
        verdict=("consistent_faster" if min(ratios)>1.05 else "consistent_slower" if max(ratios)<1/1.05
                 else "within_5pct" if min(ratios)>=1/1.05 and max(ratios)<=1.05 else "mixed")
        wall={}
        for provider in PROVIDERS:
            wall[provider]=[next(s["wall_p50_us"] for s in run["summary"]
                if (s["n"],s["d"],s["dtype"],s["mode"],s["provider"])==(n,d,dtype,mode,provider)) for run in runs]
        table.append(dict(n=n,d=d,dtype=dtype,mode=mode,processes=3,
            eager_p50_mean_us=fmean(eager),compile_p50_mean_us=fmean(compiled),triton_p50_mean_us=fmean(triton),
            compile_process_sd_us=stdev(compiled),triton_process_sd_us=stdev(triton),
            triton_process_min_us=min(triton),triton_process_max_us=max(triton),
            compile_over_triton=fmean(compiled)/fmean(triton),ratio_min=min(ratios),ratio_max=max(ratios),verdict=verdict,
            eager_wall_us=fmean(wall["eager"]) if mode=="native_api" else None,
            compile_wall_us=fmean(wall["compile"]) if mode=="native_api" else None,
            triton_wall_us=fmean(wall["triton"]) if mode=="native_api" else None))
    error_groups=defaultdict(list)
    for run in runs:
        for row in run["correctness"]:
            error_groups[row["dtype"],row["provider"],row["pattern"]].append(row)
    errors=[dict(dtype=t,provider=p,pattern=pattern,max_abs=max(r["max_abs"] for r in rows),
                 max_case_mean_abs=max(r["mean_abs"] for r in rows),max_case_rmse=max(r["rmse"] for r in rows),
                 rtol=rows[0]["rtol"],atol=rows[0]["atol"],case_samples=len(rows))
            for (t,p,pattern),rows in sorted(error_groups.items())]
    counts={mode:dict(Counter(r["verdict"] for r in table if r["mode"]==mode)) for mode in MODES}
    return dict(kind="three independent real GPU runs; no synthetic performance",table=table,errors=errors,
                verdict_counts=counts,metadata=[r["metadata"] for r in runs],
                classification="each process ratio >1.05 for faster or <1/1.05 for slower; descriptive band, not significance")


def report(result,root):
    add=[]
    add.extend(["# Triton Fused SiLUAndMul 独立候选评测", "", "日期：2026-11-09（Asia/Shanghai）。未替换Qwen3MLP，未修改原有调度器、BlockManager、ModelRunner或权重。", "",
        "## 源码与真实输入", "",
        "原SiluAndMul.forward已使用`@torch.compile`，计算`F.silu(gate)*up`。Qwen3MLP先调用MergedColumnParallelLinear，再调用该激活，最后down_proj。权重映射gate_proj→分片0、up_proj→分片1，故输入每行为`[gate(D),up(D)]`。本地Qwen3-0.6B配置intermediate_size=3072、hidden_size=1024、28层、BF16；TP=1时D=3072。", "",
        "对未替换算子的真实模型首层MLP注册只读pre-hook，观察到连续BF16输入`[N,6144]`，stride=(6144,1)，N为1/4/16/44/64/256。N表示Token行数：Prefill为本轮实际Token总数，Decode为本轮序列数。N=44来自Chunked Prefill余段；FP32/FP16和D=3073属于独立算子覆盖，不声称是该模型当前实测dtype/宽度。enforce_eager关闭的是Runner的CUDA Graph，原激活依然torch.compile。", "",
        "现有未跟踪草稿曾把行数n传给元素mask，导致只写前n个输出；本次先用测试复现，再改成n*d。保留原草稿于本地结果目录。单Kernel逐输出元素读取gate/up，FP32算术，末尾一次输出cast；空张量不启动Kernel。只支持CUDA连续二维FP32/FP16/BF16，拒绝requires_grad，未实现backward。", "",
        "## 测量方法与边界", "",
        "正式数据完整包含3个独立进程×30形状：N=1/4/16/64/256，D=3072/3073，FP32/FP16/BF16。每个provider/模式每进程9次重复，每次100个调用，精确shape暖机30次。相同输入、固定随机种子20261109，shape顺序固定随机化，provider顺序每轮轮换。", "",
        "B直接加载现有activation.py中的原SiluAndMul模块。每shape重置Dynamo缓存避免跨网格达到重编译上限，并检查至少生成一个编译图；正式窗口编译frame增量全部为0。首次JIT、图捕获、正确性检查、GPU元数据和序列化均不计入正式窗口。", "",
        "**Graph-replay为主要设备比较**：CUDA Event包围100个捕获调用，再除以100；输出分配发生在捕获期，重放复用固定buffer，不含Python分配/提交循环。它仍含设备图调度与Kernel执行，不等于严格的活跃Kernel时间和。相同输入重复访问，未清L2，属于热缓存微测。", "",
        "**Native API另报**：每次正常调用都经缓存分配器申请输出；CUDA Event流跨度可能包含主机提交空隙，perf_counter wall还包含Python、缓存分配和末尾同步。B为原nn.Module调用，C为独立函数，包装开销不同；API更快不能等同于Kernel更快或模型集成收益。", "",
        "CUDA Event和异步计时方法参考[PyTorch CUDA说明](https://docs.pytorch.org/docs/stable/notes/cuda.html)；融合及近似指数参考[Triton官方教程](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)。实际API以本机Torch 2.7.1+cu126、Triton 3.3.1、CUDA 12.6为准，GPU为RTX 4060 Laptop 8GB。", "",
        "## 全形状设备结果", "",
        "单位µs；时间为三个进程各自9次P50的均值，SD为三个P50的样本标准差。B/C为compiled÷Triton，>1表示候选更快。faster/slower须三个进程均超过5%描述性门限；mixed表示跨次方向或门限不稳定，不表示统计显著性。", "",
        "| dtype | N | D | Eager | Compile | Triton ± SD | B/C | 结论 |", "|---|---:|---:|---:|---:|---:|---:|---|"])
    for row in result["table"]:
        if row["mode"]=="graph_replay":
            r=row
            add.append(f"| {r['dtype']} | {r['n']} | {r['d']} | {r['eager_p50_mean_us']:.3f} | {r['compile_p50_mean_us']:.3f} | {r['triton_p50_mean_us']:.3f} ± {r['triton_process_sd_us']:.3f} | {r['compile_over_triton']:.3f} | {r['verdict']} |")
    actual=[r for r in result["table"] if r["mode"]=="graph_replay" and r["dtype"]=="bf16" and r["d"]==3072]
    actual_counts=dict(Counter(r["verdict"] for r in actual))
    add.extend(["",f"**模型集成判断：暂不值得进入默认替换。**真实BF16、D=3072五个N的分类为`{actual_counts}`，没有稳定超过5%的设备收益。"])
    for r in actual:
        if r["verdict"]=="consistent_slower":
            add.append(f"N={r['n']}的设备延迟相对Compile增加约{100*(1/r['compile_over_triton']-1):.2f}%；这个比较使用全部三个独立进程，不以API时间替代GPU时间。")
    winners=[f"{r['dtype']} N={r['n']},D={r['d']}" for r in result["table"] if r["mode"]=="graph_replay" and r["verdict"]=="consistent_faster"]
    add.extend(["", "本次稳定设备收益条件："+"；".join(winners)+"。不外推到当前模型BF16路径或其他GPU。"])
    add.extend(["", "分类统计：`"+json.dumps(result["verdict_counts"],ensure_ascii=False)+"`。", "",
        "## Native API的实际BF16宽度", "", "以下为三个进程Native API Wall P50的均值，单位µs，包含前述输出分配与包装开销。", "",
        "| N | Eager wall | Compile wall | Triton wall |", "|---|---:|---:|---:|"])
    for r in result["table"]:
        if r["mode"]=="native_api" and r["dtype"]=="bf16" and r["d"]==3072:
            add.append(f"| {r['n']} | {r['eager_wall_us']:.3f} | {r['compile_wall_us']:.3f} | {r['triton_wall_us']:.3f} |")
    add.extend(["", "## 误差与容差", "",
        "参考为同dtype PyTorch Eager的chunk→F.silu→mul；FP16/BF16的Eager中间SiLU会先舍入，融合实现以FP32中间量仅最后舍入，因此不要求逐位一致。逐元素检查abs_error <= atol + rtol*abs(reference)，不是只比较绝对误差与atol。每case的max/mean/RMSE、rtol/atol保留于correctness.csv，整个输出参与计算，包括非BLOCK整倍数的尾部。下表为三个进程及各shape中的最大误差统计，mean/RMSE列为最坏case，不是池化平均。", "",
        "| dtype | provider | 输入 | max abs | max-case mean abs | max-case RMSE | rtol / atol |", "|---|---|---|---:|---:|---:|---|"])
    for r in result["errors"]:
        if r["provider"]!="eager":
            add.append(f"| {r['dtype']} | {r['provider']} | {r['pattern']} | {r['max_abs']:.6g} | {r['max_case_mean_abs']:.6g} | {r['max_case_rmse']:.6g} | {r['rtol']} / {r['atol']} |")
    add.extend(["", "## 失败记录、Profiler与结论", "",
        "测试：保留原139项；新增7项测试，全量GPU环境146项通过、失败/错误/跳过均为0。CPU无CUDA环境141项通过、5项GPU测试按明确原因Skip。GPU网格覆盖45个shape/dtype组合×2输入模式，并额外检查零值、空tensor、非BLOCK整数倍、无效输入与requires_grad拒绝。日志保留于本地all_tests_gpu.log与all_tests_cpu.log。", "",
        "首轮完整网格试采在额外Profiler诊断中遇到无CUDA事件，保留run0/failure.json与部分样本，未进入正式汇总。Profiler小进程另有profile_pilot结果，确认Eager两次CUDA Kernel，原torch.compile和候选各一次；Profiler耗时带采集开销，不作为无插桩性能。正式formal0/1/2明确关闭Profiler。", "",
        "是否进入模型集成应以真实BF16、D=3072对Compile的结果为主，不能只看比Eager更快。当前已有自动融合；若仅少数小shape微小受益、较大shape退化，建议暂不进入默认模型替换。Native API包装优势需在相同nn.Module封装及完整MLP/端到端路径另行验证。本任务没有任何模型集成或端到端加速结论。", "",
        "局限：单GPU/模型、3个独立进程、相同固定shape顺序、热缓存、无连续时钟/功耗采样；没有Nsight占用率或内存事务证据，不能唯一归因于BLOCK=256、索引除法、频率或某个硬件瓶颈。FP32/FP16与非规则D的覆盖不能代替BF16真实模型验证。", "",
        "## 原始文件与复现", "",
        f"本地`{root}`由既有Git忽略规则排除，未上传原始大数据。formal0/1/2各自保存metadata、源码快照、raw_samples/correctness/summary/comparison CSV与results.json；每个shape保留9次原始计时、P50/P95/mean/SD/min/max，跨进程保留逐次P50及其SD和范围。观察记录见observation/model_observation.json。", "",
        "```bash", ".venv/bin/python -B -m unittest discover -s tests -v",
        ".venv/bin/python -B -m experiments.bench_silu_mul --output-dir results_silu_reproduce/formal0 --no-kernel-proof",
        "# 分别用formal1、formal2再各运行一次，始终使用新目录",
        ".venv/bin/python -B -m experiments.analyze_silu_mul --results results_silu_reproduce",
        ".venv/bin/python -B -m experiments.analyze_silu_mul --results results_silu_reproduce --verify", "```", "",
        "默认只运行独立算子；模型shape观察需显式传--observe-model与--observe-only。GPU不可用时GPU测试明确Skip，Benchmark明确失败；不安装依赖、不Commit/Push，不覆盖已有结果。"])
    return "\n".join(add)+"\n"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("results_silu_mul_20261109"))
    parser.add_argument("--report",type=Path,default=Path("experiments/silu_mul_analysis_zh.md"))
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    result=analyze(args.results)
    out=args.results/"analysis"
    if args.verify:
        if json.loads((out/"analysis.json").read_text())!=result:
            raise ValueError("derived analysis differs")
        csv_matches(out/"cross_process.csv",result["table"])
        csv_matches(out/"errors.csv",result["errors"])
        print("Verified all three full runs, CSV/JSON, source snapshots and cross-process analysis")
        return
    if out.exists():
        raise ValueError("analysis output already exists; never overwrite raw results")
    out.mkdir()
    (out/"analysis.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    write_csv(out/"cross_process.csv",result["table"])
    write_csv(out/"errors.csv",result["errors"])
    args.report.write_text(report(result,args.results),encoding="utf-8")
    print(f"Saved {args.report}; all formal CSV/JSON verified")


if __name__=="__main__":
    main()
