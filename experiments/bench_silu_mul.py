"""Independent Eager / existing torch.compile / Triton forward microbenchmark.

CUDA graph replay excludes capture-time output allocation and most Python launch
gaps. Native API wall time includes cached allocation, dispatch and final sync;
its CUDA-event interval can include host submission gaps, not pure kernel time.
No model substitution, downloads, dependency installation or scheduler edits.
"""

import argparse
import atexit
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
from statistics import fmean, stdev
import subprocess
import sys
import time
import traceback

import torch
import torch.nn.functional as F
import triton

from experiments.triton_silu_mul import fused_silu_mul


DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
TOLERANCES = {"fp32": dict(rtol=1e-5, atol=2e-6),
              "fp16": dict(rtol=2e-3, atol=2e-3), "bf16": dict(rtol=2e-2, atol=2e-2)}
PROVIDERS = ("eager", "compile", "triton")
SOURCE_ROOT = Path(__file__).resolve().parents[1]


def percentile(values, p):
    values = sorted(values)
    k = (len(values)-1)*p
    lo, hi = math.floor(k), math.ceil(k)
    return values[lo] + (values[hi]-values[lo])*(k-lo)


def eager_silu_mul(x):
    gate, up = x.chunk(2, -1)
    return F.silu(gate) * up


def compiled_module():
    # Import just activation.py, avoiding nanovllm.__init__ and model loading.
    path = SOURCE_ROOT / "nanovllm/layers/activation.py"
    spec = importlib.util.spec_from_file_location("silu_original_activation", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.SiluAndMul()


def gpu_snapshot():
    fields = ["temperature.gpu", "clocks.current.sm", "clocks.current.memory", "power.draw"]
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu="+",".join(fields),
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        if result.returncode:
            return dict(unavailable=result.stderr.strip())
        return dict(zip(fields, result.stdout.strip().splitlines()[0].split(", ")))
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(unavailable=str(exc))


def error_metrics(result, reference):
    diff = result.double()-reference.double()
    return dict(max_abs=diff.abs().max().item(), mean_abs=diff.abs().mean().item(),
                rmse=diff.square().mean().sqrt().item())


def inputs(n, d, dtype, seed, pattern):
    if pattern == "normal":
        generator = torch.Generator(device="cuda").manual_seed(seed)
        return torch.randn((n, 2*d), device="cuda", dtype=dtype, generator=generator)*2
    values = torch.tensor([-100., -40., -12., -2., -1e-4, -0., 0., 1e-4, 2., 12., 40., 100.],
                          device="cuda", dtype=dtype)
    return values[torch.arange(n*2*d, device="cuda") % len(values)].reshape(n, 2*d)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def native_sample(fn, x, iterations):
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    torch.cuda.synchronize()
    begin = time.perf_counter()
    start.record()
    for _ in range(iterations):
        y = fn(x)
    stop.record()
    stop.synchronize()
    wall_us = (time.perf_counter()-begin)*1e6/iterations
    return start.elapsed_time(stop)*1000/iterations, wall_us


def capture(fn, x, iterations):
    graph = torch.cuda.CUDAGraph()
    # All providers have already compiled and warmed up on this exact tensor.
    with torch.cuda.graph(graph):
        for _ in range(iterations):
            y = fn(x)
    torch.cuda.synchronize()
    graph.replay()
    torch.cuda.synchronize()
    return graph, y  # Keep the captured output live until measurements finish.


def graph_sample(graph, iterations):
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    graph.replay()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop)*1000/iterations


def kernel_profile(fn, x, path):
    """One diagnostic forward, outside timing; profiler perturbs kernel times."""
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as profiler:
        y = fn(x)
        torch.cuda.synchronize()
    events = [dict(name=e.name, duration_us=e.time_range.elapsed_us())
              for e in profiler.events() if str(e.device_type).endswith("CUDA")]
    if not events:
        raise RuntimeError("requested CUDA kernel profiling produced no CUDA events")
    profiler.export_chrome_trace(str(path))
    return dict(events=events, cuda_event_count=len(events),
                cuda_duration_sum_us=sum(e["duration_us"] for e in events),
                timing_scope="single diagnostic forward under torch.profiler; not uninstrumented performance")


def observe_model(model, directory):
    """Read actual activation inputs; hooks do not replace weights or forward."""
    from nanovllm import LLM, SamplingParams
    engine = LLM(model, tensor_parallel_size=1, enforce_eager=True, max_model_len=512,
                 max_num_batched_tokens=256, max_num_seqs=4, gpu_memory_utilization=.65)
    seen = []
    layer = engine.model_runner.model.model.layers[0].mlp.act_fn
    def hook(module, args):
        x = args[0]
        seen.append(dict(shape=list(x.shape), dtype=str(x.dtype), stride=list(x.stride()),
                         contiguous=x.is_contiguous(), device=str(x.device)))
    handle = layer.register_forward_pre_hook(hook)
    try:
        for length, count in ((16, 1), (64, 1), (16, 4), (300, 1)):
            ids = engine.tokenizer.encode("Describe KV cache and request scheduling. "*100,
                                          add_special_tokens=False)[:length]
            for _ in range(count):
                engine.add_request(ids, SamplingParams(max_tokens=4, ignore_eos=True))
            steps = 0
            while not engine.is_finished():
                engine.step()
                steps += 1
                if steps > 1000:
                    raise RuntimeError("model observation did not drain")
        config = engine.model_runner.config.hf_config
        result = dict(model=model, intermediate_size=config.intermediate_size,
                      configured_dtype=str(config.dtype), tensor_parallel_size=1,
                      runner_enforce_eager=True, activation_still_torch_compiled=True,
                      observations=seen)
        (directory/"model_observation.json").write_text(json.dumps(result, indent=2)+"\n")
    finally:
        handle.remove()
        atexit.unregister(engine.exit)
        engine.exit()
    return result


def summarize(raw):
    groups = {}
    for row in raw:
        key = tuple(row[k] for k in ("n", "d", "dtype", "provider", "mode"))
        groups.setdefault(key, []).append(row)
    rows = []
    for (n, d, dtype, provider, mode), values in groups.items():
        event = [r["event_us"] for r in values]
        wall = [r["wall_us"] for r in values if r["wall_us"] is not None]
        rows.append(dict(n=n, d=d, dtype=dtype, provider=provider, mode=mode, samples=len(event),
                         p50_us=percentile(event, .5), p95_us=percentile(event, .95),
                         mean_us=fmean(event), std_us=stdev(event) if len(event)>1 else 0.,
                         min_us=min(event), max_us=max(event),
                         wall_p50_us=percentile(wall, .5) if wall else None))
    return rows


def comparisons(summary):
    keyed = {(r["n"], r["d"], r["dtype"], r["provider"], r["mode"]): r for r in summary}
    result = []
    for n, d, dtype, provider, mode in keyed:
        if provider != "triton":
            continue
        c, b, a = [keyed[n,d,dtype,p,mode] for p in ("triton", "compile", "eager")]
        ratio = b["p50_us"]/c["p50_us"]
        # Practical descriptive band; not a significance test.
        verdict = "faster" if ratio > 1.05 else "slower" if ratio < 1/1.05 else "within_5pct"
        result.append(dict(n=n,d=d,dtype=dtype,mode=mode,eager_us=a["p50_us"],
                           compile_us=b["p50_us"],triton_us=c["p50_us"],
                           compile_over_triton=ratio,eager_over_triton=a["p50_us"]/c["p50_us"],
                           verdict=verdict))
    return result


def run(args, directory):
    from torch._dynamo.utils import counters
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no synthetic benchmark fallback")
    if "bf16" in args.dtypes and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unsupported; requested grid must not be silently reduced")
    torch.set_grad_enabled(False)
    sources = ("experiments/triton_silu_mul.py", "experiments/bench_silu_mul.py",
               "nanovllm/layers/activation.py", "nanovllm/models/qwen3.py")
    metadata = dict(torch=torch.__version__,triton=triton.__version__,cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),capability=list(torch.cuda.get_device_capability(0)),
        seed=args.seed,repeats=args.repeats,iterations=args.iterations,warmup=args.warmup,
        python=sys.version,source_sha256={name:hashlib.sha256((SOURCE_ROOT/name).read_bytes()).hexdigest() for name in sources},
        modes={"graph_replay":"CUDA events / captured op; fixed buffers, allocation at capture only; hot-input graph replay",
               "native_api":"CUDA stream span can contain CPU launch gaps; perf_counter wall includes cached allocation, Python dispatch and final sync"},
        percentiles="type 7 linear interpolation (n-1)*p",gpu_before=gpu_snapshot(),
        float_math="FP32 compute then output cast; eager additionally rounds its SiLU intermediate in FP16/BF16",
        tolerances=TOLERANCES,baseline="actual unmodified SiluAndMul nn.Module with existing @torch.compile",
        n_values=args.n_values,d_values=args.d_values,dtypes=args.dtypes,kernel_proof=args.kernel_proof)
    (directory/"metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    for name in sources:
        (directory/(Path(name).stem+"_source.py")).write_bytes((SOURCE_ROOT/name).read_bytes())
    if args.observe_model:
        observe_model(args.observe_model,directory)
        if args.observe_only:
            return
    raw, errors, cases = [], [], []
    rng = random.Random(args.seed)
    shapes=[(n,d,dtype) for n in args.n_values for d in args.d_values for dtype in args.dtypes]
    rng.shuffle(shapes)
    for case_index,(n,d,label) in enumerate(shapes):
        torch._dynamo.reset()  # Prevent the eight-variant cache limit/fallback across the grid.
        dtype=DTYPES[label]
        x=inputs(n,d,dtype,args.seed+n+d,"normal")
        compiled=compiled_module()
        functions={"eager":eager_silu_mul,"compile":compiled,"triton":fused_silu_mul}
        graphs_before=counters["stats"]["unique_graphs"]
        for pattern in ("normal","signed_edge"):
            values=x if pattern=="normal" else inputs(n,d,dtype,args.seed,"signed_edge")
            reference=eager_silu_mul(values)
            for provider,fn in functions.items():
                result=fn(values)
                torch.testing.assert_close(result,reference,**TOLERANCES[label])
                errors.append(dict(n=n,d=d,dtype=label,provider=provider,pattern=pattern,
                                   **TOLERANCES[label],**error_metrics(result,reference)))
        for _ in range(args.warmup):
            for fn in functions.values():
                fn(x)
        torch.cuda.synchronize()
        new_graphs=counters["stats"]["unique_graphs"]-graphs_before
        if new_graphs<1:
            raise RuntimeError("torch.compile did not produce a graph; refusing eager fallback comparison")
        captured={provider:capture(fn,x,args.iterations) for provider,fn in functions.items()}
        reference=eager_silu_mul(x)
        for graph,output in captured.values():
            torch.testing.assert_close(output,reference,**TOLERANCES[label])
        frames=counters["frames"]["total"]
        gpu_before=gpu_snapshot()
        for repeat in range(args.repeats):
            order=list(PROVIDERS[repeat%3:]+PROVIDERS[:repeat%3])
            for provider in order:
                event_us=graph_sample(captured[provider][0],args.iterations)
                raw.append(dict(case_index=case_index,n=n,d=d,dtype=label,provider=provider,
                    mode="graph_replay",repeat=repeat,event_us=event_us,wall_us=None))
            for provider in reversed(order):
                event_us,wall_us=native_sample(functions[provider],x,args.iterations)
                raw.append(dict(case_index=case_index,n=n,d=d,dtype=label,provider=provider,
                    mode="native_api",repeat=repeat,event_us=event_us,wall_us=wall_us))
        if counters["frames"]["total"]!=frames:
            raise RuntimeError("JIT/graph compilation in measured window")
        cases.append(dict(case_index=case_index,n=n,d=d,dtype=label,compiled_graphs=new_graphs,
                          measured_compile_frames=0,gpu_before=gpu_before,gpu_after=gpu_snapshot()))
        if args.kernel_proof and label=="bf16" and d==3072 and n in (1,256):
            cases[-1]["kernel_profiles"]={provider:kernel_profile(fn,x,
                directory/f"kernel_trace_n{n}_{provider}.json") for provider,fn in functions.items()}
        write_csv(directory/"raw_samples.csv",raw)
        write_csv(directory/"correctness.csv",errors)
        (directory/"case_metadata.json").write_text(json.dumps(cases,indent=2)+"\n")
        print(f"{case_index+1}/{len(shapes)} N={n} D={d} {label}: correctness + timing done",flush=True)
        del captured,functions,compiled,x
    summary=summarize(raw)
    comparison=comparisons(summary)
    write_csv(directory/"summary.csv",summary)
    write_csv(directory/"comparison.csv",comparison)
    payload=dict(metadata=metadata,cases=cases,raw_samples=raw,correctness=errors,
                 summary=summary,comparison=comparison,gpu_after=gpu_snapshot())
    (directory/"results.json").write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
    return payload


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",required=True,type=Path)
    parser.add_argument("--n-values",nargs="+",type=int,default=[1,4,16,64,256])
    parser.add_argument("--d-values",nargs="+",type=int,default=[3072,3073])
    parser.add_argument("--dtypes",nargs="+",choices=tuple(DTYPES),default=list(DTYPES))
    parser.add_argument("--repeats",type=int,default=9)
    parser.add_argument("--iterations",type=int,default=100)
    parser.add_argument("--warmup",type=int,default=30)
    parser.add_argument("--seed",type=int,default=20261109)
    parser.add_argument("--observe-model")
    parser.add_argument("--observe-only",action="store_true")
    parser.add_argument("--kernel-proof",action=argparse.BooleanOptionalAction,default=False,
                        help="diagnostic profiler outside timing; use a separate small-grid process")
    args=parser.parse_args()
    if (args.repeats<3 or args.iterations<1 or args.warmup<1 or min(args.n_values+args.d_values)<1
            or len(set(args.n_values))!=len(args.n_values) or len(set(args.d_values))!=len(args.d_values)
            or len(set(args.dtypes))!=len(args.dtypes) or (args.observe_only and not args.observe_model)):
        parser.error("positive unique shapes, repeats>=3, positive iterations/warmup required")
    directory=args.output_dir
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("output directory must be empty; never overwrite results")
    directory.mkdir(parents=True,exist_ok=True)
    try:
        run(args,directory)
    except Exception as exc:
        (directory/"failure.json").write_text(json.dumps(dict(error=repr(exc),traceback=traceback.format_exc()),indent=2)+"\n")
        raise


if __name__=="__main__":
    main()
