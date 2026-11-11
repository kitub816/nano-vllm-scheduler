"""Finite flat/row launch candidates. Original Task 01 code stays unchanged."""

import torch
import triton
import triton.language as tl

from experiments.triton_silu_mul import silu_mul_kernel


CONFIGS = tuple((layout, block, warps) for layout in ("flat", "row")
                for block in (128, 256, 512, 1024) for warps in (4, 8))


def validate_config(layout, block_size, num_warps):
    if (layout not in ("flat", "row") or type(block_size) is not int
            or block_size not in (128, 256, 512, 1024) or type(num_warps) is not int
            or num_warps not in (4, 8)):
        raise ValueError("supported candidates: flat/row, BLOCK=128/256/512/1024, warps=4/8")


@triton.jit
def row_silu_mul_kernel(X, Y, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(1)
    col = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    mask = col < D
    offset = row*(2*D) + col
    gate = tl.load(X+offset, mask=mask, other=0.).to(tl.float32)
    up = tl.load(X+offset+D, mask=mask, other=0.).to(tl.float32)
    result = gate*tl.sigmoid(gate)*up
    tl.store(Y+row*D+col, result, mask=mask)


def launch_candidate(x, out, layout, block_size, num_warps):
    """Internal launch used for both execution and compiled PTX diagnostics."""
    n, d = x.shape[0], x.shape[1]//2
    if layout == "flat":
        return silu_mul_kernel[(triton.cdiv(n*d, block_size),)](
            x, out, d, n*d, block_size, num_warps=num_warps)
    return row_silu_mul_kernel[(triton.cdiv(d, block_size), n)](
        x, out, d, block_size, num_warps=num_warps)


def fused_silu_mul_candidate(x, *, layout="row", block_size=256, num_warps=4):
    """Forward-only [N,2D] -> [N,D]; selection is explicit, never per-shape auto-tuning."""
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    if not x.is_cuda:
        raise ValueError("x must be a CUDA tensor")
    if x.ndim != 2 or x.shape[1] % 2:
        raise ValueError("x must have shape [N,2D]")
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")
    if x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise TypeError("only FP32, FP16 and BF16 supported")
    if x.requires_grad:
        raise ValueError("forward-only inference kernel: requires_grad unsupported")
    validate_config(layout, block_size, num_warps)
    out = torch.empty((x.shape[0], x.shape[1]//2), dtype=x.dtype, device=x.device)
    if out.numel():
        launch_candidate(x, out, layout, block_size, num_warps)
    return out
