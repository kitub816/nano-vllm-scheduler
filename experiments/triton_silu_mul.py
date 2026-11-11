"""Standalone forward-only SiLU(gate) * up; not installed into Qwen3MLP.

Input rows are [gate(D), up(D)]. Arithmetic uses FP32, then a single output
cast. Low-precision results need not match eager's rounded intermediate bits.
"""

import torch
import triton
import triton.language as tl

@triton.jit
def silu_mul_kernel(
    X,Y,
    D:tl.constexpr,
    NUMEL,
    BLOCK: tl.constexpr,
):
    # 当前 GPU Program 的编号
    pid = tl.program_id(0)

    # 本 Program 负责的输出元素索引
    idx = pid *BLOCK + tl.arange(0,BLOCK)
    mask = idx < NUMEL

    # 输出元素属于第几行、第几列
    row = idx // D
    col = idx % D

    # 输入每行是 [gate(D), up(D)]
    gate_offset = row * (2 * D) + col
    up_offset = gate_offset + D

    # 从显存读取，并转为FP32进行计算
    gate = tl.load(X + gate_offset, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(X + up_offset, mask=mask, other=0.0).to(tl.float32)

    # SiLU(gate) * up
    result = gate * tl.sigmoid(gate) * up

    # 直接写入输出，无须保存SiLU中间Tensor
    tl.store(Y + idx, result, mask=mask)


def fused_silu_mul(x: torch.Tensor) -> torch.Tensor:
    """Accept a contiguous CUDA [N, 2D] FP32/FP16/BF16 tensor, return [N,D].

    This first candidate implements inference only, with no autograd backward.
    Empty tensors return an empty output without launching a zero-size grid.
    """
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    if not x.is_cuda:
        raise ValueError("x must be a CUDA tensor")
    if x.ndim != 2 or x.shape[1] % 2:
        raise ValueError("x must have shape [N, 2D]")
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")
    if x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise TypeError("only FP32, FP16 and BF16 are supported")
    if x.requires_grad:
        raise ValueError("forward-only inference kernel: requires_grad is unsupported")

    n = x.shape[0]
    d = x.shape[1] // 2

    out = torch.empty(
        (n, d), device=x.device, dtype=x.dtype
    )
    if n * d == 0:
        return out

    block = 256
    grid = (triton.cdiv(n * d, block),)

    silu_mul_kernel[grid](
        x, out, d, n * d, block
    )

    return out
