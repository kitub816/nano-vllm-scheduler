"""Finite screening then frozen independent-process validation; no model edits."""

import argparse
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
import traceback

import torch
import triton
from torch import nn

from experiments.bench_silu_mul import (DTYPES, TOLERANCES, compiled_module, inputs,
    error_metrics, eager_silu_mul, gpu_snapshot, capture, graph_sample, native_sample,
    summarize, write_csv)
from experiments.triton_silu_mul import fused_silu_mul
from experiments.triton_silu_mul_tuned import CONFIGS, fused_silu_mul_candidate, launch_candidate


SOURCE_ROOT = Path(__file__).resolve().parents[1]
PROVIDERS = ("compile", "original", "tuned")
SOURCES = ("experiments/triton_silu_mul.py", "experiments/bench_silu_mul.py",
           "experiments/triton_silu_mul_tuned.py", "experiments/tune_silu_mul.py",
           "nanovllm/layers/activation.py")


class UnifiedCall(nn.Module):
    """Exactly one common Module.__call__ -> forward -> implementation layer."""
    def __init__(self, implementation):
        super().__init__()
        self.implementation = implementation

    def forward(self, x):
        return self.implementation(x)


def candidate_name(config):
    layout, block, warps = config
    return f"{layout}_b{block}_w{warps}"


def candidate_function(config):
    layout, block, warps = config
    return UnifiedCall(partial(fused_silu_mul_candidate, layout=layout,
                              block_size=block, num_warps=warps))


def functions_for(config=None, screen=False):
    # Use the original compiled forward directly inside the common outer Module;
    # no extra inner Module.__call__ for just one provider.
    functions = {"compile": UnifiedCall(compiled_module().forward),
                 "original": UnifiedCall(fused_silu_mul)}
    if screen:
        functions.update({candidate_name(c): candidate_function(c) for c in CONFIGS})
    else:
        functions["tuned"] = candidate_function(config)
    if {type(fn) for fn in functions.values()} != {UnifiedCall}:
        raise RuntimeError("providers do not share the same outer wrapper")
    return functions


def diagnostic(x, config, directory, label):
    out = torch.empty((x.shape[0], x.shape[1]//2), dtype=x.dtype, device=x.device)
    layout, block, warps = config
    kernel = launch_candidate(x, out, layout, block, warps)
    torch.cuda.synchronize()
    kernel._init_handles()
    ptx = kernel.asm["ptx"]
    ttgir = kernel.asm["ttgir"]
    (directory/(label+".ptx")).write_text(ptx)
    (directory/(label+".ttgir")).write_text(ttgir)
    n, d = x.shape[0], x.shape[1]//2
    grid = [triton.cdiv(n*d, block)] if layout == "flat" else [triton.cdiv(d, block), n]
    ptx_body = "\n".join(line for line in ptx.splitlines() if not line.strip().startswith("//"))
    instruction_counts = {name: len(re.findall(pattern, ptx_body)) for name, pattern in {
        "div_or_rem": r"\b(?:div|rem)\.", "mul_hi": r"\bmul\.hi\.",
        "shift_right": r"\bshr\.", "global_load": r"\bld\.global[.\w]*\s",
        "global_store": r"\bst\.global[.\w]*\s"}.items()}
    return dict(layout=layout, block=block, warps=warps, grid=grid,
                programs=math.prod(grid), n_regs=kernel.n_regs, n_spills=kernel.n_spills,
                shared_bytes=kernel.metadata.shared, ptx_static_instructions=instruction_counts,
                ptx_file=label+".ptx", ttgir_file=label+".ttgir")


def metadata(args):
    return dict(torch=torch.__version__, triton=triton.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
        seed=args.seed, iterations=args.iterations, repeats=args.repeats, warmup=args.warmup,
        wrapper="UnifiedCall(nn.Module) for all; original compiled Module.forward avoids double Module dispatch",
        arithmetic="FP32 intermediate, single output cast for all Triton candidates; original compile unchanged",
        primary="CUDA Graph replay event span / captured op, excludes capture-time allocation",
        auxiliary="native API CUDA stream span plus perf_counter wall; cached output allocation included",
        cache="same-input hot-cache repeated calls; no L2 flush, not DRAM bandwidth measurement",
        tolerances=TOLERANCES, percentile="linear type 7", gpu_before=gpu_snapshot(),
        source_sha256={name: hashlib.sha256((SOURCE_ROOT/name).read_bytes()).hexdigest() for name in SOURCES})


def warm_and_check(functions, x, label, seed, warmup):
    from torch._dynamo.utils import counters
    before = counters["stats"]["unique_graphs"]
    errors = []
    n, d = x.shape[0], x.shape[1]//2
    for pattern in ("normal", "signed_edge"):
        values = x if pattern == "normal" else inputs(n, d, x.dtype, seed, pattern)
        reference = eager_silu_mul(values)
        for provider, fn in functions.items():
            result = fn(values)
            torch.testing.assert_close(result, reference, **TOLERANCES[label])
            errors.append(dict(provider=provider, pattern=pattern, n=n, d=d, dtype=label,
                               **TOLERANCES[label], **error_metrics(result, reference)))
    for _ in range(warmup):
        for fn in functions.values():
            fn(x)
    torch.cuda.synchronize()
    compiled_graphs = counters["stats"]["unique_graphs"]-before
    if compiled_graphs < 1:
        raise RuntimeError("torch.compile did not compile; eager fallback not accepted")
    return errors, compiled_graphs


def measure(functions, x, args, modes, rng):
    from torch._dynamo.utils import counters
    graphs = {name: capture(fn, x, args.iterations) for name, fn in functions.items()}
    reference = eager_silu_mul(x)
    label = next(k for k, v in DTYPES.items() if v == x.dtype)
    for graph, output in graphs.values():
        torch.testing.assert_close(output, reference, **TOLERANCES[label])
    frames = counters["frames"]["total"]
    order = list(functions)
    rng.shuffle(order)
    rows = []
    for repeat in range(args.repeats):
        rotated = order[repeat % len(order):] + order[:repeat % len(order)]
        # Randomized rotation in screening; formal 9 repeats balance all 3 providers.
        for mode in modes:
            active = rotated if mode == "graph_replay" else list(reversed(rotated))
            for name in active:
                if mode == "graph_replay":
                    event, wall = graph_sample(graphs[name][0], args.iterations), None
                else:
                    event, wall = native_sample(functions[name], x, args.iterations)
                rows.append(dict(n=x.shape[0], d=x.shape[1]//2, dtype=label, provider=name,
                    mode=mode, repeat=repeat, event_us=event, wall_us=wall))
    if counters["frames"]["total"] != frames:
        raise RuntimeError("compilation occurred in measured window")
    return rows


def select(screen_summary):
    base = {r["n"]: r["p50_us"] for r in screen_summary if r["provider"] == "original"}
    if set(base) != {64, 256}:
        raise ValueError("screen must contain both predeclared large N shapes")
    scores = []
    for config in CONFIGS:
        name = candidate_name(config)
        chosen = {r["n"]: r["p50_us"] for r in screen_summary if r["provider"] == name}
        ratios = {n: base[n]/chosen[n] for n in (64, 256)}
        scores.append(dict(name=name, config=dict(layout=config[0],block_size=config[1],num_warps=config[2]),
            geometric_mean_speedup=math.sqrt(ratios[64]*ratios[256]),
            ratio_n64=ratios[64], ratio_n256=ratios[256],
            eligible=min(ratios.values()) >= 1/1.05))
    eligible = [r for r in scores if r["eligible"]]
    if not eligible:
        raise RuntimeError("no candidate satisfies both-shape regression guard; stop without integration")
    selected = max(eligible, key=lambda r: r["geometric_mean_speedup"])
    return dict(selection=selected, scores=scores,
        rule="One fixed config maximizing geometric mean original/candidate on BF16 D3072 N64/256, neither shape >5% slower than original; exact ties use CONFIGS order",
        holdout_shapes="N1/4/16/44 and irregular D3073 were not used for timing selection; three formal processes validate the frozen config")


@torch.inference_mode()
def run(args, directory):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no synthetic fallback")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("target BF16 CUDA path unavailable")
    meta = metadata(args)
    for name in SOURCES:
        dest = directory/"sources"/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((SOURCE_ROOT/name).read_bytes())
    selected = None
    if args.mode == "formal":
        selection_bytes = args.selection.read_bytes()
        (directory/"selection.json").write_bytes(selection_bytes)
        selection = json.loads(selection_bytes)
        selected = selection["selection"]["config"]
        screen_meta = selection["screen_source_sha256"]
        if screen_meta != meta["source_sha256"]:
            raise ValueError("source changed between screening and formal validation")
        config = (selected["layout"], selected["block_size"], selected["num_warps"])
        shapes = [(n,d,label) for n in (1,4,16,44,64,256) for d in (3072,3073) for label in DTYPES]
    else:
        config = None
        shapes = [(64,3072,"bf16"),(256,3072,"bf16")]
    rng = random.Random(args.seed+args.process_index)
    rng.shuffle(shapes)
    meta.update(mode=args.mode, process_index=args.process_index, selected=selected,
                shapes=shapes, source_root=str(SOURCE_ROOT))
    (directory/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    raw, errors, cases, diagnoses = [], [], [], []
    for index,(n,d,label) in enumerate(shapes):
        torch._dynamo.reset()
        x = inputs(n,d,DTYPES[label],args.seed+n+d,"normal")
        # Exact input digest excludes shape-order and CUDA RNG consumption ambiguity.
        digest = hashlib.sha256(x.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
        functions = functions_for(config,screen=args.mode=="screen")
        err, graphs = warm_and_check(functions,x,label,args.seed,args.warmup)
        errors.extend(err)
        before = gpu_snapshot()
        raw.extend(measure(functions,x,args,("graph_replay",) if args.mode=="screen" else ("graph_replay","native_api"),rng))
        cases.append(dict(case_index=index,n=n,d=d,dtype=label,input_sha256=digest,
                          compiled_graphs=graphs,measured_compile_frames=0,
                          gpu_before=before,gpu_after=gpu_snapshot()))
        if label=="bf16" and n in (64,256):
            configs = CONFIGS if args.mode=="screen" else (("flat",256,4),config)
            for cfg in configs:
                diag = diagnostic(x,cfg,directory,f"n{n}_d{d}_{candidate_name(cfg)}")
                diagnoses.append(dict(n=n,d=d,dtype=label,**diag))
        write_csv(directory/"raw_samples.csv",raw)
        write_csv(directory/"correctness.csv",errors)
        (directory/"case_metadata.json").write_text(json.dumps(cases,indent=2)+"\n")
        (directory/"diagnostics.json").write_text(json.dumps(diagnoses,indent=2)+"\n")
        print(f"{args.mode} {index+1}/{len(shapes)} N={n} D={d} {label}",flush=True)
        del functions,x
    summary = summarize(raw)
    write_csv(directory/"summary.csv",summary)
    result = dict(metadata=meta,cases=cases,raw_samples=raw,correctness=errors,
                  summary=summary,diagnostics=diagnoses,gpu_after=gpu_snapshot())
    if args.mode=="screen":
        selection = select(summary)
        selection["screen_source_sha256"] = meta["source_sha256"]
        (directory/"selection.json").write_text(json.dumps(selection,indent=2)+"\n")
        result["selection"] = selection
    (directory/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("screen","formal"),required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--selection",type=Path)
    parser.add_argument("--process-index",type=int,default=0)
    parser.add_argument("--seed",type=int,default=20261109)
    parser.add_argument("--iterations",type=int,default=200)
    parser.add_argument("--repeats",type=int,default=9)
    parser.add_argument("--warmup",type=int,default=40)
    args = parser.parse_args()
    if args.mode=="formal" and not args.selection:
        parser.error("formal requires the frozen screening selection")
    if args.iterations<1 or args.repeats<3 or args.warmup<1:
        parser.error("positive iterations/warmup and repeats>=3 required")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("use a new empty output directory; never overwrite results")
    args.output_dir.mkdir(parents=True,exist_ok=True)
    try:
        run(args,args.output_dir)
    except Exception as exc:
        (args.output_dir/"failure.json").write_text(json.dumps(dict(error=repr(exc),traceback=traceback.format_exc()),indent=2)+"\n")
        raise


if __name__=="__main__":
    main()
