"""
Dynamic NVRTC Elementwise Graph Fusion Compiler (`colure.jit`).
Compiles arbitrary C++ math expressions over GPU tensors into a single cached CUDA kernel
with zero intermediate tensor allocations.
"""
from __future__ import annotations

import ctypes
import hashlib
from typing import Tuple

from . import _core
from .tensor import Tensor


def fused_expr(expr: str, *inputs: Tensor) -> Tensor:
    """
    Compiles and executes a fused elementwise CUDA kernel for `expr` over `x0, x1, ..., x{k-1}`.
    Built-in functions: `silu(x)`, `gelu(x)`, `relu(x)`, `sigmoid(x)`, `tanhf(x)`, `__expf(x)`, `logf(x)`, `sqrtf(x)`.

    Example:
        y = colure.jit.fused_expr("(x0 + x1) * silu(x2)", a, b, c)
    """
    assert len(inputs) >= 1, "fused_expr requires at least 1 input tensor"
    shape: Tuple[int, ...] = inputs[0].shape
    numel = inputs[0].numel
    for t in inputs[1:]:
        assert t.shape == shape, f"Shape mismatch in fused_expr: {t.shape} vs {shape}"

    h = hashlib.sha1(f"{len(inputs)}:{expr}".encode("utf-8")).hexdigest()[:16]
    kname = f"colure_jit_{h}".encode("utf-8")
    expr_b = expr.encode("utf-8")

    ptr_arr = (_core.c_ptr * len(inputs))(*[t.ptr for t in inputs])
    out = Tensor(shape)
    _core.check(
        _core.lib.colure_jit_fused_elem(kname, expr_b, ptr_arr, len(inputs), out.ptr, numel),
        f"jit.fused_expr({expr})",
    )
    return out
