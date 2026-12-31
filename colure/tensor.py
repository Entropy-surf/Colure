from __future__ import annotations

import ctypes
import math
from contextlib import contextmanager
from typing import Callable, Iterable, Optional, Sequence, Tuple

import numpy as np

from . import _core

_GRAD_ENABLED = True
_AMP_ENABLED = False


@contextmanager
def no_grad():
    global _GRAD_ENABLED
    prev = _GRAD_ENABLED
    _GRAD_ENABLED = False
    try:
        yield
    finally:
        _GRAD_ENABLED = prev


@contextmanager
def amp_autocast(enabled: bool = True):
    """Automatic Mixed Precision: routes Linear GEMMs to FP16 Tensor Cores with FP32 accumulation."""
    global _AMP_ENABLED
    prev = _AMP_ENABLED
    _AMP_ENABLED = bool(enabled)
    try:
        yield
    finally:
        _AMP_ENABLED = prev


def is_grad_enabled() -> bool:
    return _GRAD_ENABLED


def _prod(shape: Sequence[int]) -> int:
    p = 1
    for s in shape:
        p *= int(s)
    return p


class GPUBuffer:
    """Reference-counted GPU memory buffer backed by Colure's Rust caching arena."""

    __slots__ = ("ptr", "nbytes")

    def __init__(self, nbytes: int, zero: bool = False):
        _core.init()
        self.nbytes = int(nbytes)
        self.ptr = _core.lib.colure_alloc(max(self.nbytes, 4))
        if self.ptr == 0:
            _core.check(-1, "alloc")
        if zero and self.nbytes > 0:
            _core.check(_core.lib.colure_zero(self.ptr, self.nbytes), "zero")

    def free(self) -> None:
        if self.ptr != 0:
            _core.lib.colure_free(self.ptr)
            self.ptr = 0

    def __del__(self):
        self.free()


class Tensor:
    """GPU-resident Tensor with reverse-mode autograd and fused CUDA kernels."""

    def __init__(
        self,
        shape: Tuple[int, ...],
        dtype: str = "float32",
        buf: Optional[GPUBuffer] = None,
        requires_grad: bool = False,
        zero: bool = False,
        _parents: Tuple["Tensor", ...] = (),
        _backward: Optional[Callable[[], None]] = None,
    ):
        self.shape = tuple(int(s) for s in shape)
        self.dtype = dtype
        self.numel = _prod(self.shape)
        self.itemsize = 4 if dtype in ("float32", "int32", "uint32") else (1 if dtype == "int8" else 2)
        self.nbytes = self.numel * self.itemsize
        self._buf = buf if buf is not None else GPUBuffer(self.nbytes, zero=zero)
        self.requires_grad = bool(requires_grad and _GRAD_ENABLED) if _backward is not None else bool(requires_grad)
        self.grad: Optional[Tensor] = None
        self._parents = _parents
        self._backward_fn = _backward

    @property
    def ptr(self) -> int:
        return self._buf.ptr

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @classmethod
    def from_numpy(cls, arr: np.ndarray, requires_grad: bool = False) -> "Tensor":
        if arr.dtype == np.float64:
            arr = arr.astype(np.float32)
        elif arr.dtype == np.int64:
            arr = arr.astype(np.int32)
        arr = np.ascontiguousarray(arr)
        dtype_map = {
            np.dtype(np.float32): "float32",
            np.dtype(np.int32): "int32",
            np.dtype(np.int8): "int8",
            np.dtype(np.uint32): "uint32",
        }
        dtype = dtype_map.get(arr.dtype)
        if dtype is None:
            raise TypeError(f"Unsupported numpy dtype: {arr.dtype}")
        t = cls(arr.shape, dtype=dtype, requires_grad=requires_grad)
        if t.nbytes > 0:
            _core.check(_core.lib.colure_htod(t.ptr, arr.ctypes.data, t.nbytes), "htod")
        return t

    @classmethod
    def zeros(cls, shape: Tuple[int, ...], dtype: str = "float32", requires_grad: bool = False) -> "Tensor":
        return cls(shape, dtype=dtype, requires_grad=requires_grad, zero=True)

    @classmethod
    def ones(cls, shape: Tuple[int, ...], dtype: str = "float32", requires_grad: bool = False) -> "Tensor":
        if dtype == "float32":
            t = cls(shape, dtype=dtype, requires_grad=requires_grad)
            if t.numel > 0:
                _core.check(_core.lib.colure_fill_f32(t.ptr, 1.0, t.numel), "ones")
            return t
        return cls.from_numpy(np.ones(shape, dtype=np.float32), requires_grad=requires_grad)

    @classmethod
    def full(cls, shape: Tuple[int, ...], value: float, requires_grad: bool = False) -> "Tensor":
        t = cls(shape, dtype="float32", requires_grad=requires_grad)
        if t.numel > 0:
            _core.check(_core.lib.colure_fill_f32(t.ptr, float(value), t.numel), "full")
        return t

    @classmethod
    def randn(cls, shape: Tuple[int, ...], std: float = 1.0, requires_grad: bool = False) -> "Tensor":
        arr = (np.random.randn(*shape) * std).astype(np.float32)
        return cls.from_numpy(arr, requires_grad=requires_grad)

    def numpy(self) -> np.ndarray:
        if self.dtype == "bfloat16":
            raw = np.empty(self.shape, dtype=np.uint16)
            if self.nbytes > 0:
                _core.check(_core.lib.colure_dtoh(raw.ctypes.data, self.ptr, self.nbytes), "dtoh")
            return (raw.astype(np.uint32) << 16).view(np.float32)
        np_dtype = {
            "float32": np.float32,
            "float16": np.float16,
            "int32": np.int32,
            "int8": np.int8,
            "uint32": np.uint32,
        }[self.dtype]
        out = np.empty(self.shape, dtype=np_dtype)
        if self.nbytes > 0:
            _core.check(_core.lib.colure_dtoh(out.ctypes.data, self.ptr, self.nbytes), "dtoh")
        return out

    def to_bf16(self) -> "Tensor":
        if self.dtype == "bfloat16":
            return self
        assert self.dtype == "float32", f"to_bf16 expects float32, got {self.dtype}"
        req = self.requires_grad and _GRAD_ENABLED
        out = Tensor(self.shape, dtype="bfloat16", requires_grad=req, _parents=(self,) if req else ())
        _core.check(_core.lib.colure_cast_f32_to_bf16(self.ptr, out.ptr, self.numel), "to_bf16")
        if req:
            def _bwd(g):
                dx = Tensor(self.shape, dtype="float32")
                _core.check(_core.lib.colure_cast_bf16_to_f32(g.ptr, dx.ptr, self.numel), "to_bf16_bwd")
                self._accum_grad(dx)
            out._backward_fn = _bwd
        return out

    def to_fp16(self) -> "Tensor":
        if self.dtype == "float16":
            return self
        assert self.dtype == "float32", f"to_fp16 expects float32, got {self.dtype}"
        req = self.requires_grad and _GRAD_ENABLED
        out = Tensor(self.shape, dtype="float16", requires_grad=req, _parents=(self,) if req else ())
        _core.check(_core.lib.colure_cast_f32_to_f16(self.ptr, out.ptr, self.numel), "to_fp16")
        if req:
            def _bwd(g):
                dx = Tensor(self.shape, dtype="float32")
                _core.check(_core.lib.colure_cast_f16_to_f32(g.ptr, dx.ptr, self.numel), "to_fp16_bwd")
                self._accum_grad(dx)
            out._backward_fn = _bwd
        return out

    def to_fp32(self) -> "Tensor":
        if self.dtype == "float32":
            return self
        assert self.dtype in ("bfloat16", "float16"), f"to_fp32 unsupported dtype {self.dtype}"
        is_bf16 = self.dtype == "bfloat16"
        req = self.requires_grad and _GRAD_ENABLED
        out = Tensor(self.shape, dtype="float32", requires_grad=req, _parents=(self,) if req else ())
        fn = _core.lib.colure_cast_bf16_to_f32 if is_bf16 else _core.lib.colure_cast_f16_to_f32
        _core.check(fn(self.ptr, out.ptr, self.numel), "to_fp32")
        if req:
            src_dtype = self.dtype
            def _bwd(g):
                dx = Tensor(self.shape, dtype=src_dtype)
                bfn = _core.lib.colure_cast_f32_to_bf16 if is_bf16 else _core.lib.colure_cast_f32_to_f16
                _core.check(bfn(g.ptr, dx.ptr, self.numel), "to_fp32_bwd")
                self._accum_grad(dx)
            out._backward_fn = _bwd
        return out

    def item(self) -> float:
        return float(self.numpy().reshape(-1)[0])

    def clone(self) -> "Tensor":
        out = Tensor(self.shape, dtype=self.dtype, requires_grad=False)
        if self.nbytes > 0:
            _core.check(_core.lib.colure_dtod(out.ptr, self.ptr, self.nbytes), "dtod")
        return out

    def detach(self) -> "Tensor":
        return Tensor(self.shape, dtype=self.dtype, buf=self._buf, requires_grad=False)

    def view(self, *shape: int) -> "Tensor":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        inferred = list(shape)
        neg_idx = None
        known = 1
        for i, s in enumerate(inferred):
            if s == -1:
                neg_idx = i
            else:
                known *= s
        if neg_idx is not None:
            inferred[neg_idx] = self.numel // known
        new_shape = tuple(inferred)
        assert _prod(new_shape) == self.numel, f"Cannot view {self.shape} as {new_shape}"
        req = self.requires_grad and _GRAD_ENABLED
        out = Tensor(new_shape, dtype=self.dtype, buf=self._buf, requires_grad=req, _parents=(self,) if req else ())
        if req:
            def _bwd(g):
                self._accum_grad(g.view(self.shape))
            out._backward_fn = _bwd
        return out

    def zero_grad(self) -> None:
        if self.grad is not None:
            _core.check(_core.lib.colure_zero(self.grad.ptr, self.grad.nbytes), "zero_grad")

    def _accum_grad(self, g: "Tensor") -> None:
        if not self.requires_grad:
            return
        if self.grad is None:
            self.grad = g
        else:
            _core.check(_core.lib.colure_axpy_f32(self.grad.ptr, g.ptr, 1.0, self.numel), "accum_grad")

    def backward(self, grad: Optional["Tensor"] = None) -> None:
        if grad is not None:
            self.grad = grad
        elif self.grad is None:
            assert self.numel == 1, "backward() without grad requires scalar tensor"
            self.grad = Tensor.ones(self.shape)

        # Iterative topological sort (zero recursive closure cycles -> instant deterministic VRAM free!)
        topo: list[Tensor] = []
        visited = set()
        stack: list[tuple[Tensor, bool]] = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                topo.append(node)
                continue
            nid = id(node)
            if nid in visited:
                continue
            visited.add(nid)
            stack.append((node, True))
            for p in node._parents:
                if id(p) not in visited:
                    stack.append((p, False))

        while topo:
            node = topo.pop()
            fn = node._backward_fn
            if fn is not None:
                g = node.grad
                node._backward_fn = None
                node._parents = ()
                if not isinstance(node, Parameter):
                    node.grad = None
                if g is not None:
                    fn(g)

    # ---- Core Ops ----
    def __add__(self, other) -> "Tensor":
        if isinstance(other, (int, float)):
            val = float(other)
            req = self.requires_grad and _GRAD_ENABLED
            out = Tensor(self.shape, requires_grad=req, _parents=(self,) if req else ())
            _core.check(_core.lib.colure_add_scalar_f32(self.ptr, val, out.ptr, self.numel), "add_scalar")
            if req:
                def _bwd(g):
                    self._accum_grad(g)
                out._backward_fn = _bwd
            return out
        assert self.shape == other.shape, f"Shape mismatch: {self.shape} vs {other.shape}"
        req = (self.requires_grad or other.requires_grad) and _GRAD_ENABLED
        out = Tensor(self.shape, requires_grad=req, _parents=(self, other) if req else ())
        _core.check(_core.lib.colure_add_f32(self.ptr, other.ptr, out.ptr, self.numel), "add")
        if req:
            def _bwd(g):
                if self.requires_grad:
                    self._accum_grad(g if not other.requires_grad else g.clone())
                if other.requires_grad:
                    other._accum_grad(g)
            out._backward_fn = _bwd
        return out

    def __radd__(self, other) -> "Tensor":
        return self.__add__(other)

    def __sub__(self, other) -> "Tensor":
        if isinstance(other, (int, float)):
            return self.__add__(-float(other))
        assert self.shape == other.shape
        req = (self.requires_grad or other.requires_grad) and _GRAD_ENABLED
        out = Tensor(self.shape, requires_grad=req, _parents=(self, other) if req else ())
        _core.check(_core.lib.colure_sub_f32(self.ptr, other.ptr, out.ptr, self.numel), "sub")
        if req:
            def _bwd(g):
                if self.requires_grad:
                    self._accum_grad(g.clone())
                if other.requires_grad:
                    neg = Tensor(g.shape)
                    _core.check(_core.lib.colure_scale_f32(g.ptr, -1.0, neg.ptr, g.numel), "sub_bwd")
                    other._accum_grad(neg)
            out._backward_fn = _bwd
        return out

    def __rsub__(self, other) -> "Tensor":
        if isinstance(other, (int, float)):
            return Tensor.full(self.shape, float(other)) - self
        return NotImplemented

    def __neg__(self) -> "Tensor":
        return self.__mul__(-1.0)

    def __mul__(self, other) -> "Tensor":
        if isinstance(other, (int, float)):
            s = float(other)
            req = self.requires_grad and _GRAD_ENABLED
            out = Tensor(self.shape, requires_grad=req, _parents=(self,) if req else ())
            _core.check(_core.lib.colure_scale_f32(self.ptr, s, out.ptr, self.numel), "scale")
            if req:
                def _bwd(g):
                    da = Tensor(self.shape)
                    _core.check(_core.lib.colure_scale_f32(g.ptr, s, da.ptr, self.numel), "scale_bwd")
                    self._accum_grad(da)
                out._backward_fn = _bwd
            return out
        assert self.shape == other.shape
        req = (self.requires_grad or other.requires_grad) and _GRAD_ENABLED
        out = Tensor(self.shape, requires_grad=req, _parents=(self, other) if req else ())
        _core.check(_core.lib.colure_mul_f32(self.ptr, other.ptr, out.ptr, self.numel), "mul")
        if req:
            def _bwd(g):
                if self.requires_grad:
                    da = Tensor(self.shape)
                    _core.check(_core.lib.colure_mul_f32(g.ptr, other.ptr, da.ptr, self.numel), "mul_bwd_a")
                    self._accum_grad(da)
                if other.requires_grad:
                    db = Tensor(other.shape)
                    _core.check(_core.lib.colure_mul_f32(g.ptr, self.ptr, db.ptr, other.numel), "mul_bwd_b")
                    other._accum_grad(db)
            out._backward_fn = _bwd
        return out

    def __rmul__(self, other) -> "Tensor":
        return self.__mul__(other)

    def __truediv__(self, other) -> "Tensor":
        if isinstance(other, (int, float)):
            return self.__mul__(1.0 / float(other))
        assert self.shape == other.shape
        req = (self.requires_grad or other.requires_grad) and _GRAD_ENABLED
        out = Tensor(self.shape, requires_grad=req, _parents=(self, other) if req else ())
        _core.check(_core.lib.colure_div_f32(self.ptr, other.ptr, out.ptr, self.numel), "div")
        if req:
            def _bwd(g):
                if self.requires_grad:
                    da = Tensor(self.shape)
                    _core.check(_core.lib.colure_div_f32(g.ptr, other.ptr, da.ptr, self.numel), "div_bwd_a")
                    self._accum_grad(da)
                if other.requires_grad:
                    bb = Tensor(other.shape)
                    ga = Tensor(other.shape)
                    pos = Tensor(other.shape)
                    db = Tensor(other.shape)
                    _core.check(_core.lib.colure_mul_f32(other.ptr, other.ptr, bb.ptr, other.numel), "div_bwd_bb")
                    _core.check(_core.lib.colure_mul_f32(g.ptr, self.ptr, ga.ptr, other.numel), "div_bwd_ga")
                    _core.check(_core.lib.colure_div_f32(ga.ptr, bb.ptr, pos.ptr, other.numel), "div_bwd_pos")
                    _core.check(_core.lib.colure_scale_f32(pos.ptr, -1.0, db.ptr, other.numel), "div_bwd_b")
                    other._accum_grad(db)
            out._backward_fn = _bwd
        return out

    def __rtruediv__(self, other) -> "Tensor":
        if isinstance(other, (int, float)):
            return Tensor.full(self.shape, float(other)) / self
        return NotImplemented

    def exp(self) -> "Tensor":
        req = self.requires_grad and _GRAD_ENABLED
        out = Tensor(self.shape, requires_grad=req, _parents=(self,) if req else ())
        _core.check(_core.lib.colure_exp_f32(self.ptr, out.ptr, self.numel), "exp")
        if req:
            out_saved = out.detach()
            def _bwd(g):
                dx = Tensor(self.shape)
                _core.check(_core.lib.colure_mul_f32(g.ptr, out_saved.ptr, dx.ptr, self.numel), "exp_bwd")
                self._accum_grad(dx)
            out._backward_fn = _bwd
        return out

    def log(self) -> "Tensor":
        req = self.requires_grad and _GRAD_ENABLED
        out = Tensor(self.shape, requires_grad=req, _parents=(self,) if req else ())
        _core.check(_core.lib.colure_log_f32(self.ptr, out.ptr, self.numel), "log")
        if req:
            def _bwd(g):
                dx = Tensor(self.shape)
                _core.check(_core.lib.colure_div_f32(g.ptr, self.ptr, dx.ptr, self.numel), "log_bwd")
                self._accum_grad(dx)
            out._backward_fn = _bwd
        return out

    def sqrt(self) -> "Tensor":
        req = self.requires_grad and _GRAD_ENABLED
        out = Tensor(self.shape, requires_grad=req, _parents=(self,) if req else ())
        _core.check(_core.lib.colure_sqrt_f32(self.ptr, out.ptr, self.numel), "sqrt")
        if req:
            out_saved = out.detach()
            def _bwd(g):
                two_y = Tensor(self.shape)
                dx = Tensor(self.shape)
                _core.check(_core.lib.colure_scale_f32(out_saved.ptr, 2.0, two_y.ptr, self.numel), "sqrt_bwd_2y")
                _core.check(_core.lib.colure_div_f32(g.ptr, two_y.ptr, dx.ptr, self.numel), "sqrt_bwd")
                self._accum_grad(dx)
            out._backward_fn = _bwd
        return out

    def sum(self) -> "Tensor":
        req = self.requires_grad and _GRAD_ENABLED
        out = Tensor((1,), requires_grad=req, _parents=(self,) if req else ())
        _core.check(_core.lib.colure_reduce_sum_f32(self.ptr, out.ptr, self.numel), "reduce_sum")
        if req:
            def _bwd(g):
                dx = Tensor(self.shape)
                _core.check(_core.lib.colure_fill_from_scalar_f32(g.ptr, 1.0, dx.ptr, self.numel), "sum_bwd")
                self._accum_grad(dx)
            out._backward_fn = _bwd
        return out

    def mean(self) -> "Tensor":
        inv_n = 1.0 / float(max(self.numel, 1))
        req = self.requires_grad and _GRAD_ENABLED
        out = Tensor((1,), requires_grad=req, _parents=(self,) if req else ())
        tmp = Tensor((1,))
        _core.check(_core.lib.colure_reduce_sum_f32(self.ptr, tmp.ptr, self.numel), "reduce_mean_sum")
        _core.check(_core.lib.colure_scale_f32(tmp.ptr, inv_n, out.ptr, 1), "reduce_mean_scale")
        if req:
            def _bwd(g):
                dx = Tensor(self.shape)
                _core.check(_core.lib.colure_fill_from_scalar_f32(g.ptr, inv_n, dx.ptr, self.numel), "mean_bwd")
                self._accum_grad(dx)
            out._backward_fn = _bwd
        return out

    def transpose(self) -> "Tensor":
        assert self.ndim == 2, f"transpose() expects 2D tensor, got shape {self.shape}"
        M, N = self.shape
        req = self.requires_grad and _GRAD_ENABLED
        out = Tensor((N, M), requires_grad=req, _parents=(self,) if req else ())
        _core.check(_core.lib.colure_transpose_2d_f32(self.ptr, out.ptr, M, N), "transpose")
        if req:
            def _bwd(g):
                dx = Tensor((M, N))
                _core.check(_core.lib.colure_transpose_2d_f32(g.ptr, dx.ptr, N, M), "transpose_bwd")
                self._accum_grad(dx)
            out._backward_fn = _bwd
        return out

    @property
    def T(self) -> "Tensor":
        return self.transpose()

    def silu(self) -> "Tensor":
        return _unary_op(self, 0, "silu")

    def gelu(self) -> "Tensor":
        return _unary_op(self, 1, "gelu")

    def relu(self) -> "Tensor":
        return _unary_op(self, 2, "relu")

    def sigmoid(self) -> "Tensor":
        return _unary_op(self, 3, "sigmoid")

    def sigmoid2(self) -> "Tensor":
        """2 * sigmoid(x) in (0, 2) for Signed Householder-Gated DeltaNet beta gates."""
        return _unary_op(self, 4, "sigmoid2")

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, dtype={self.dtype}, requires_grad={self.requires_grad})"


class Parameter(Tensor):
    """Trainable parameter tensor whose gradient is preserved after backward()."""

    def __init__(self, data: Tensor):
        super().__init__(data.shape, dtype=data.dtype, buf=data._buf, requires_grad=True)


def _unary_op(x: Tensor, op_id: int, name: str) -> Tensor:
    req = x.requires_grad and _GRAD_ENABLED
    out = Tensor(x.shape, requires_grad=req, _parents=(x,) if req else ())
    _core.check(_core.lib.colure_unary_f32(op_id, x.ptr, out.ptr, x.numel), name)
    if req:
        def _bwd(g):
            dx = Tensor(x.shape)
            _core.check(_core.lib.colure_unary_bwd_f32(op_id, g.ptr, x.ptr, dx.ptr, x.numel), f"{name}_bwd")
            x._accum_grad(dx)
        out._backward_fn = _bwd
    return out


# ---- High-Performance Fused Ops ----

def linear(x: Tensor, weight: Tensor, bias: Optional[Tensor] = None) -> Tensor:
    """Computes Y = X @ W^T + b using Tensor Cores (TF32, FP16 AMP, or native BF16/FP16)."""
    in_shape = x.shape
    K = in_shape[-1]
    N, K_w = weight.shape
    assert K == K_w, f"Linear dim mismatch: X[..., {K}] vs W[{N}, {K_w}]"
    M = x.numel // K
    out_shape = in_shape[:-1] + (N,)

    req = (x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)) and _GRAD_ENABLED
    parents = [x, weight] + ([bias] if bias is not None else [])

    # Native zero-cast BF16 / FP16 Tensor-Core path (2x lower VRAM!)
    if x.dtype == weight.dtype and x.dtype in ("bfloat16", "float16"):
        assert bias is None, "Native BF16/FP16 linear expects bias=None"
        dt = x.dtype
        gemm_lp = _core.lib.colure_gemm_bf16 if dt == "bfloat16" else _core.lib.colure_gemm_fp16
        out = Tensor(out_shape, dtype=dt, requires_grad=req, _parents=tuple(parents) if req else ())
        _core.check(gemm_lp(x.ptr, weight.ptr, out.ptr, M, N, K, 0, 1, 1.0, 0.0, 1), f"linear_fwd_{dt}")
        if req:
            def _bwd_lp(dy):
                if x.requires_grad:
                    dx = Tensor(in_shape, dtype=dt)
                    _core.check(
                        gemm_lp(dy.ptr, weight.ptr, dx.ptr, M, K, N, 0, 0, 1.0, 0.0, 1),
                        f"linear_bwd_dx_{dt}",
                    )
                    x._accum_grad(dx)
                if weight.requires_grad:
                    if weight.grad is None:
                        weight.grad = Tensor(weight.shape, dtype=dt)
                        beta = 0.0
                    else:
                        beta = 1.0
                    _core.check(
                        gemm_lp(dy.ptr, x.ptr, weight.grad.ptr, N, K, M, 1, 0, 1.0, beta, 1),
                        f"linear_bwd_dw_{dt}",
                    )
            out._backward_fn = _bwd_lp
        return out

    out = Tensor(out_shape, requires_grad=req, _parents=tuple(parents) if req else ())
    gemm_fn = _core.lib.colure_gemm_fp16_tc if _AMP_ENABLED else _core.lib.colure_gemm_f32

    _core.check(
        gemm_fn(x.ptr, weight.ptr, out.ptr, M, N, K, 0, 1, 1.0, 0.0),
        "linear_fwd",
    )
    if bias is not None:
        _core.check(_core.lib.colure_add_bias(out.ptr, bias.ptr, M, N), "add_bias")

    if req:
        use_amp = _AMP_ENABLED
        def _bwd(dy):
            bwd_gemm = _core.lib.colure_gemm_fp16_tc if use_amp else _core.lib.colure_gemm_f32
            if x.requires_grad:
                # dX[M, K] = dY[M, N] @ W[N, K]
                dx = Tensor(in_shape)
                _core.check(
                    bwd_gemm(dy.ptr, weight.ptr, dx.ptr, M, K, N, 0, 0, 1.0, 0.0),
                    "linear_bwd_dx",
                )
                x._accum_grad(dx)
            if weight.requires_grad:
                # dW[N, K] = dY[M, N]^T @ X[M, K]
                if weight.grad is None:
                    weight.grad = Tensor(weight.shape)
                    beta = 0.0
                else:
                    beta = 1.0
                _core.check(
                    bwd_gemm(dy.ptr, x.ptr, weight.grad.ptr, N, K, M, 1, 0, 1.0, beta),
                    "linear_bwd_dw",
                )
            if bias is not None and bias.requires_grad:
                db = Tensor(bias.shape)
                _core.check(_core.lib.colure_sum_rows(dy.ptr, db.ptr, M, N), "linear_bwd_db")
                bias._accum_grad(db)

        out._backward_fn = _bwd
    return out


def rmsnorm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    D = x.shape[-1]
    N = x.numel // D
    req = (x.requires_grad or weight.requires_grad) and _GRAD_ENABLED
    out = Tensor(x.shape, requires_grad=req, _parents=(x, weight) if req else ())
    rstd = Tensor((N,)) if req else None
    rstd_ptr = rstd.ptr if rstd is not None else 0
    _core.check(_core.lib.colure_rmsnorm_fwd(x.ptr, weight.ptr, out.ptr, rstd_ptr, N, D, eps), "rmsnorm_fwd")
    if req:
        def _bwd(dy):
            dx = Tensor(x.shape)
            if weight.requires_grad and weight.grad is None:
                weight.grad = Tensor.zeros(weight.shape)
            dw_ptr = weight.grad.ptr if weight.requires_grad else 0
            _core.check(
                _core.lib.colure_rmsnorm_bwd(dy.ptr, x.ptr, weight.ptr, rstd.ptr, dx.ptr, dw_ptr, N, D),
                "rmsnorm_bwd",
            )
            if x.requires_grad:
                x._accum_grad(dx)
        out._backward_fn = _bwd
    return out


def layernorm(x: Tensor, weight: Tensor, bias: Optional[Tensor] = None, eps: float = 1e-5) -> Tensor:
    """Fused LayerNorm (CUDA + CPU) with full reverse-mode autograd."""
    D = x.shape[-1]
    N = x.numel // D
    req = (x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)) and _GRAD_ENABLED
    parents = [x, weight] + ([bias] if bias is not None else [])
    out = Tensor(x.shape, requires_grad=req, _parents=tuple(parents) if req else ())
    mean = Tensor((N,)) if req else None
    rstd = Tensor((N,)) if req else None
    _core.check(
        _core.lib.colure_layernorm_fwd(
            x.ptr, weight.ptr, bias.ptr if bias is not None else 0,
            out.ptr, mean.ptr if mean is not None else 0, rstd.ptr if rstd is not None else 0,
            N, D, eps,
        ),
        "layernorm_fwd",
    )
    if req:
        def _bwd(dy):
            dx = Tensor(x.shape)
            if weight.requires_grad and weight.grad is None:
                weight.grad = Tensor.zeros(weight.shape)
            if bias is not None and bias.requires_grad and bias.grad is None:
                bias.grad = Tensor.zeros(bias.shape)
            _core.check(
                _core.lib.colure_layernorm_bwd(
                    dy.ptr, x.ptr, weight.ptr, mean.ptr, rstd.ptr, dx.ptr,
                    weight.grad.ptr if weight.requires_grad else 0,
                    bias.grad.ptr if (bias is not None and bias.requires_grad) else 0,
                    N, D,
                ),
                "layernorm_bwd",
            )
            if x.requires_grad:
                x._accum_grad(dx)
        out._backward_fn = _bwd
    return out


def swiglu(gate: Tensor, up: Tensor) -> Tensor:
    assert gate.shape == up.shape
    req = (gate.requires_grad or up.requires_grad) and _GRAD_ENABLED
    out = Tensor(gate.shape, requires_grad=req, _parents=(gate, up) if req else ())
    _core.check(_core.lib.colure_swiglu_fwd(gate.ptr, up.ptr, out.ptr, gate.numel), "swiglu_fwd")
    if req:
        def _bwd(dy):
            dgate = Tensor(gate.shape)
            dup = Tensor(up.shape)
            _core.check(
                _core.lib.colure_swiglu_bwd(dy.ptr, gate.ptr, up.ptr, dgate.ptr, dup.ptr, gate.numel),
                "swiglu_bwd",
            )
            if gate.requires_grad:
                gate._accum_grad(dgate)
            if up.requires_grad:
                up._accum_grad(dup)
        out._backward_fn = _bwd
    return out


def rope(x: Tensor, pos_offset: int = 0, theta_base: float = 10000.0) -> Tensor:
    """Fused Rotary Position Embedding on [B, T, H, D]. Zero-copy out-of-place in grad mode, in-place in no_grad mode."""
    B, T, H, D = x.shape
    req = x.requires_grad and _GRAD_ENABLED
    out = Tensor(x.shape, requires_grad=req, _parents=(x,) if req else ()) if req else x
    _core.check(_core.lib.colure_rope(x.ptr, out.ptr, B, T, H, D, pos_offset, theta_base, 0), "rope_fwd")
    if req:
        def _bwd(dy):
            dx = Tensor(x.shape)
            _core.check(_core.lib.colure_rope(dy.ptr, dx.ptr, B, T, H, D, pos_offset, theta_base, 1), "rope_bwd")
            x._accum_grad(dx)
        out._backward_fn = _bwd
    return out


def flash_attention(q: Tensor, k: Tensor, v: Tensor, causal: bool = True) -> Tensor:
    """Tiled Online-Softmax FlashAttention on [B, T, H, D] with O(T) VRAM (TF32 or FP16 AMP)."""
    B, T, H, D = q.shape
    scale = 1.0 / math.sqrt(D)
    flags = (1 if causal else 0) | (2 if _AMP_ENABLED else 0)
    req = (q.requires_grad or k.requires_grad or v.requires_grad) and _GRAD_ENABLED
    out = Tensor(q.shape, requires_grad=req, _parents=(q, k, v) if req else ())
    lse = Tensor((B, H, T)) if req else None
    lse_ptr = lse.ptr if lse is not None else 0
    _core.check(
        _core.lib.colure_flash_attn_fwd(
            q.ptr, k.ptr, v.ptr, out.ptr, lse_ptr, B, T, H, D, scale, flags
        ),
        "flash_attn_fwd",
    )
    if req:
        out_saved = out.detach()
        def _bwd(dy):
            dq = Tensor(q.shape)
            dk = Tensor(k.shape)
            dv = Tensor(v.shape)
            _core.check(
                _core.lib.colure_flash_attn_bwd(
                    q.ptr, k.ptr, v.ptr, out_saved.ptr, dy.ptr, lse.ptr,
                    dq.ptr, dk.ptr, dv.ptr, B, T, H, D, scale, flags
                ),
                "flash_attn_bwd",
            )
            if q.requires_grad:
                q._accum_grad(dq)
            if k.requires_grad:
                k._accum_grad(dk)
            if v.requires_grad:
                v._accum_grad(dv)
        out._backward_fn = _bwd
    return out


class _LossTensor(Tensor):
    """Lightweight async loss handle that avoids GPU->CPU sync until .item()/.numpy() is read."""

    def __init__(self, losses_gpu: Tensor, requires_grad: bool, parents, bwd_fn):
        super().__init__(
            (1,), dtype="float32", buf=losses_gpu._buf, requires_grad=requires_grad,
            _parents=parents, _backward=bwd_fn,
        )
        self._losses_gpu = losses_gpu

    def numpy(self) -> np.ndarray:
        return np.array([float(self._losses_gpu.numpy().mean())], dtype=np.float32)

    def item(self) -> float:
        return float(self._losses_gpu.numpy().mean())


def fused_cross_entropy(logits: Tensor, targets: Tensor, inplace_grad: bool = True) -> Tensor:
    """
    Fused Cross-Entropy Loss + Softmax Gradient (100% async on GPU, zero CPU sync stall).
    When `inplace_grad=True` (default), computes dlogits directly in-place on the logits buffer
    during forward+backward, eliminating the entire [B*T, V] softmax probability & gradient allocation!
    """
    V = logits.shape[-1]
    N = logits.numel // V
    req = logits.requires_grad and _GRAD_ENABLED
    losses = Tensor((N,))
    if req:
        dlogits = logits.detach() if inplace_grad else Tensor(logits.shape)
        dlogits_ptr = dlogits.ptr
    else:
        dlogits = None
        dlogits_ptr = 0

    _core.check(
        _core.lib.colure_fused_cross_entropy(
            logits.ptr, targets.ptr, losses.ptr, dlogits_ptr, N, V, 1.0 / float(N)
        ),
        "fused_cross_entropy",
    )

    if req:
        def _bwd(_g):
            logits._accum_grad(dlogits)
        return _LossTensor(losses, True, (logits,), _bwd)
    return _LossTensor(losses, False, (), None)


def embedding(indices: Tensor, weight: Tensor) -> Tensor:
    N = indices.numel
    D = weight.shape[1]
    out_shape = indices.shape + (D,)
    req = weight.requires_grad and _GRAD_ENABLED
    out = Tensor(out_shape, requires_grad=req, _parents=(weight,) if req else ())
    _core.check(_core.lib.colure_embedding_fwd(indices.ptr, weight.ptr, out.ptr, N, D), "embedding_fwd")
    if req:
        def _bwd(dy):
            if weight.grad is None:
                weight.grad = Tensor.zeros(weight.shape)
            _core.check(
                _core.lib.colure_embedding_bwd(indices.ptr, dy.ptr, weight.grad.ptr, N, D),
                "embedding_bwd",
            )
        out._backward_fn = _bwd
    return out


def qat_fake_quant(x: Tensor, bits: int = 8, scale: Optional[float] = None) -> Tensor:
    """Quantization-Aware Training (QAT) fake-quantization with Straight-Through Estimator (STE)."""
    qmax = float((1 << (bits - 1)) - 1)
    qmin = -qmax
    if scale is None:
        arr = x.numpy()
        scale = float(max(np.max(np.abs(arr)) / qmax, 1e-8))
    req = x.requires_grad and _GRAD_ENABLED
    out = Tensor(x.shape, requires_grad=req, _parents=(x,) if req else ())
    _core.check(
        _core.lib.colure_qat_fake_quant(0, x.ptr, 0, out.ptr, scale, qmin, qmax, x.numel),
        "qat_fake_quant_fwd",
    )
    if req:
        def _bwd(dy):
            dx = Tensor(x.shape)
            _core.check(
                _core.lib.colure_qat_fake_quant(1, dy.ptr, x.ptr, dx.ptr, scale, qmin, qmax, x.numel),
                "qat_fake_quant_bwd",
            )
            x._accum_grad(dx)
        out._backward_fn = _bwd
    return out


def permute_bthd_bhtd(x: Tensor, inverse: bool = False) -> Tensor:
    """Permutes [B, T, H, D] -> [B, H, T, D] (or inverse when inverse=True)."""
    if not inverse:
        B, T, H, D = x.shape
        out_shape = (B, H, T, D)
    else:
        B, H, T, D = x.shape
        out_shape = (B, T, H, D)
    req = x.requires_grad and _GRAD_ENABLED
    out = Tensor(out_shape, requires_grad=req, _parents=(x,) if req else ())
    _core.check(
        _core.lib.colure_permute_bthd_bhtd(x.ptr, out.ptr, B, T, H, D, 1 if inverse else 0),
        "permute_bthd_bhtd",
    )
    if req:
        def _bwd(dy):
            dx = Tensor(x.shape)
            _core.check(
                _core.lib.colure_permute_bthd_bhtd(dy.ptr, dx.ptr, B, T, H, D, 0 if inverse else 1),
                "permute_bthd_bhtd_bwd",
            )
            x._accum_grad(dx)
        out._backward_fn = _bwd
    return out


def householder_deltanet(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    alphas: Tensor,
    betas: Tensor,
    chunk_size: int = 64,
    eps: float = 1e-5,
    use_wy: bool = True,
) -> Tensor:
    """
    Signed Householder-Gated DeltaNet (O(T) linear time, O(1) SMEM chunk-checkpointed exact adjoint).
    When `use_wy=True` (default on CUDA), uses the Chunkwise Parallel WY Tensor-Core forward kernel
    (64x fewer sequential steps + cuBLAS Strided Batched Tensor Core GEMM!).
    """
    BH, T, D = q.shape
    assert k.shape == (BH, T, D) and v.shape == (BH, T, D)
    assert alphas.shape == (BH, T) and betas.shape == (BH, T)
    assert D <= 64, f"Householder DeltaNet kernel supports head_dim D <= 64 (got {D})"

    req = (q.requires_grad or k.requires_grad or v.requires_grad or alphas.requires_grad or betas.requires_grad) and _GRAD_ENABLED
    out = Tensor((BH, T, D), requires_grad=req, _parents=(q, k, v, alphas, betas) if req else ())
    num_chunks = (T + chunk_size - 1) // chunk_size
    m_ckpt = Tensor((BH, num_chunks, D, D)) if req else None
    ckpt_ptr = m_ckpt.ptr if m_ckpt is not None else 0

    fwd_fn = (
        _core.lib.colure_householder_deltanet_wy_fwd
        if (use_wy and chunk_size <= 64)
        else _core.lib.colure_householder_deltanet_fwd
    )
    _core.check(
        fwd_fn(
            q.ptr, k.ptr, v.ptr, alphas.ptr, betas.ptr, out.ptr, ckpt_ptr,
            BH, T, D, chunk_size, eps,
        ),
        "householder_deltanet_fwd",
    )

    if req:
        def _bwd(dy):
            dq = Tensor((BH, T, D))
            dk = Tensor((BH, T, D))
            dv = Tensor((BH, T, D))
            da = Tensor((BH, T))
            db = Tensor((BH, T))
            _core.check(
                _core.lib.colure_householder_deltanet_bwd(
                    q.ptr, k.ptr, v.ptr, alphas.ptr, betas.ptr, dy.ptr, m_ckpt.ptr,
                    dq.ptr, dk.ptr, dv.ptr, da.ptr, db.ptr,
                    BH, T, D, chunk_size, eps,
                ),
                "householder_deltanet_bwd",
            )
            if q.requires_grad:
                q._accum_grad(dq)
            if k.requires_grad:
                k._accum_grad(dk)
            if v.requires_grad:
                v._accum_grad(dv)
            if alphas.requires_grad:
                alphas._accum_grad(da)
            if betas.requires_grad:
                betas._accum_grad(db)
        out._backward_fn = _bwd
    return out


def split_qkv(qkv: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Splits fused QKV projection [..., 3*D] into (q, k, v) each [..., D] with single-kernel concat backward."""
    total_d = qkv.shape[-1]
    assert total_d % 3 == 0, f"split_qkv last dim ({total_d}) must be divisible by 3"
    D = total_d // 3
    N = qkv.numel // total_d
    out_shape = qkv.shape[:-1] + (D,)
    req = qkv.requires_grad and _GRAD_ENABLED

    q = Tensor(out_shape, requires_grad=req, _parents=(qkv,) if req else ())
    k = Tensor(out_shape, requires_grad=req, _parents=(qkv,) if req else ())
    v = Tensor(out_shape, requires_grad=req, _parents=(qkv,) if req else ())
    _core.check(_core.lib.colure_split_3(qkv.ptr, q.ptr, k.ptr, v.ptr, N, D), "split_qkv")

    if req:
        pending: list[Optional[Tensor]] = [None, None, None]

        def _make_bwd(slot: int):
            def _bwd(g: Tensor):
                pending[slot] = g
                if pending[0] is not None and pending[1] is not None and pending[2] is not None:
                    dx = Tensor(qkv.shape)
                    _core.check(
                        _core.lib.colure_concat_3(
                            pending[0].ptr, pending[1].ptr, pending[2].ptr, dx.ptr, N, D
                        ),
                        "concat_qkv_bwd",
                    )
                    pending[0] = pending[1] = pending[2] = None
                    qkv._accum_grad(dx)
            return _bwd

        q._backward_fn = _make_bwd(0)
        k._backward_fn = _make_bwd(1)
        v._backward_fn = _make_bwd(2)

    return q, k, v


def split_gate_up(gu: Tensor) -> Tuple[Tensor, Tensor]:
    """Splits fused Gate/Up projection [..., 2*H] into (gate, up) each [..., H] with single-kernel concat backward."""
    total_h = gu.shape[-1]
    assert total_h % 2 == 0, f"split_gate_up last dim ({total_h}) must be divisible by 2"
    H = total_h // 2
    N = gu.numel // total_h
    out_shape = gu.shape[:-1] + (H,)
    req = gu.requires_grad and _GRAD_ENABLED

    gate = Tensor(out_shape, requires_grad=req, _parents=(gu,) if req else ())
    up = Tensor(out_shape, requires_grad=req, _parents=(gu,) if req else ())
    _core.check(_core.lib.colure_split_2(gu.ptr, gate.ptr, up.ptr, N, H), "split_gate_up")

    if req:
        pending: list[Optional[Tensor]] = [None, None]

        def _make_bwd(slot: int):
            def _bwd(g: Tensor):
                pending[slot] = g
                if pending[0] is not None and pending[1] is not None:
                    dx = Tensor(gu.shape)
                    _core.check(
                        _core.lib.colure_concat_2(pending[0].ptr, pending[1].ptr, dx.ptr, N, H),
                        "concat_gate_up_bwd",
                    )
                    pending[0] = pending[1] = None
                    gu._accum_grad(dx)
            return _bwd

        gate._backward_fn = _make_bwd(0)
        up._backward_fn = _make_bwd(1)

    return gate, up


def swiglu_packed(gu: Tensor) -> Tensor:
    """Super-fused SwiGLU operating directly on packed [..., 2*H] gate/up projection with zero split/concat buffers."""
    total_h = gu.shape[-1]
    assert total_h % 2 == 0, f"swiglu_packed last dim ({total_h}) must be divisible by 2"
    H = total_h // 2
    N = gu.numel // total_h
    out_shape = gu.shape[:-1] + (H,)
    req = gu.requires_grad and _GRAD_ENABLED

    out = Tensor(out_shape, requires_grad=req, _parents=(gu,) if req else ())
    _core.check(_core.lib.colure_swiglu_packed_fwd(gu.ptr, out.ptr, N, H), "swiglu_packed_fwd")
    if req:
        gu_shape = gu.shape

        def _bwd(dy: Tensor):
            dgu = Tensor(gu_shape)
            _core.check(
                _core.lib.colure_swiglu_packed_bwd(dy.ptr, gu.ptr, dgu.ptr, N, H),
                "swiglu_packed_bwd",
            )
            gu._accum_grad(dgu)

        out._backward_fn = _bwd
    return out


def split_qkv_rope(
    qkv: Tensor,
    n_heads: int,
    head_dim: int,
    pos_offset: int = 0,
    theta_base: float = 10000.0,
    release_input: bool = False,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Super-fused QKV split + RoPE on [B, T, 3*H*hd] -> (q, k, v) each [B, T, H, hd] with fused inverse-RoPE concat backward."""
    B, T, total_d = qkv.shape
    assert total_d == 3 * n_heads * head_dim, (
        f"split_qkv_rope expected last dim {3 * n_heads * head_dim}, got {total_d}"
    )
    assert head_dim % 2 == 0, f"split_qkv_rope head_dim ({head_dim}) must be even"
    out_shape = (B, T, n_heads, head_dim)
    req = qkv.requires_grad and _GRAD_ENABLED

    q = Tensor(out_shape, requires_grad=req, _parents=(qkv,) if req else ())
    k = Tensor(out_shape, requires_grad=req, _parents=(qkv,) if req else ())
    v = Tensor(out_shape, requires_grad=req, _parents=(qkv,) if req else ())
    _core.check(
        _core.lib.colure_split_qkv_rope(
            qkv.ptr, q.ptr, k.ptr, v.ptr, B, T, n_heads, head_dim, pos_offset, theta_base
        ),
        "split_qkv_rope",
    )
    qkv_shape = qkv.shape
    if release_input:
        qkv._buf.free()

    if req:
        pending: list[Optional[Tensor]] = [None, None, None]

        def _make_bwd(slot: int):
            def _bwd(g: Tensor):
                pending[slot] = g
                if pending[0] is not None and pending[1] is not None and pending[2] is not None:
                    dx = Tensor(qkv_shape)
                    _core.check(
                        _core.lib.colure_concat_qkv_rope_bwd(
                            pending[0].ptr,
                            pending[1].ptr,
                            pending[2].ptr,
                            dx.ptr,
                            B,
                            T,
                            n_heads,
                            head_dim,
                            pos_offset,
                            theta_base,
                        ),
                        "concat_qkv_rope_bwd",
                    )
                    pending[0] = pending[1] = pending[2] = None
                    qkv._accum_grad(dx)

            return _bwd

        q._backward_fn = _make_bwd(0)
        k._backward_fn = _make_bwd(1)
        v._backward_fn = _make_bwd(2)

    return q, k, v


def conv2d(
    x: Tensor,
    weight: Tensor,
    bias: Optional[Tensor] = None,
    stride: int = 1,
    padding: int = 0,
    kH: Optional[int] = None,
    kW: Optional[int] = None,
) -> Tensor:
    """
    Native GPU/CPU 2D Convolution via im2col + Tensor-Core GEMM (zero-atomic col2im backward).
    x: [B, C_in, H, W], weight: [C_out, C_in * kH * kW] (or [C_out, C_in, kH, kW]).
    """
    B, C_in, H, W = x.shape
    if weight.ndim == 4:
        C_out, w_cin, kh_w, kw_w = weight.shape
        assert w_cin == C_in, f"Conv2d in_channels mismatch: {C_in} vs {w_cin}"
        kH = kh_w if kH is None else kH
        kW = kw_w if kW is None else kW
    else:
        C_out, K = weight.shape
        if kH is None or kW is None:
            side = int(math.isqrt(K // C_in))
            kH = side if kH is None else kH
            kW = side if kW is None else kW
        assert K == C_in * kH * kW, f"Conv2d weight dim mismatch: {K} vs {C_in * kH * kW}"

    K = C_in * kH * kW
    Ho = (H + 2 * padding - kH) // stride + 1
    Wo = (W + 2 * padding - kW) // stride + 1
    M = B * Ho * Wo
    N = C_out

    req = (
        x.requires_grad
        or weight.requires_grad
        or (bias is not None and bias.requires_grad)
    ) and _GRAD_ENABLED
    parents = [x, weight] + ([bias] if bias is not None else [])
    use_amp = _AMP_ENABLED
    out_nhwc = Tensor((M, N))

    if use_amp:
        cols_f16 = Tensor((M, K), dtype="float16")
        _core.check(
            _core.lib.colure_im2col_f16(x.ptr, cols_f16.ptr, B, C_in, H, W, kH, kW, stride, padding, Ho, Wo),
            "conv2d_im2col_f16",
        )
        w_f16 = Tensor(weight.shape, dtype="float16")
        _core.check(_core.lib.colure_cast_f32_to_f16(weight.ptr, w_f16.ptr, weight.numel), "conv2d_w_f16")
        _core.check(
            _core.lib.colure_gemm_fp16(cols_f16.ptr, w_f16.ptr, out_nhwc.ptr, M, N, K, 0, 1, 1.0, 0.0, 0),
            "conv2d_gemm_f16",
        )
        cols = cols_f16
    else:
        cols = Tensor((M, K))
        _core.check(
            _core.lib.colure_im2col_f32(x.ptr, cols.ptr, B, C_in, H, W, kH, kW, stride, padding, Ho, Wo),
            "conv2d_im2col",
        )
        _core.check(_core.lib.colure_gemm_f32(cols.ptr, weight.ptr, out_nhwc.ptr, M, N, K, 0, 1, 1.0, 0.0), "conv2d_gemm")

    if bias is not None:
        _core.check(_core.lib.colure_add_bias(out_nhwc.ptr, bias.ptr, M, N), "conv2d_add_bias")

    out = Tensor((B, C_out, Ho, Wo), requires_grad=req, _parents=tuple(parents) if req else ())
    _core.check(_core.lib.colure_nhwc_to_nchw_f32(out_nhwc.ptr, out.ptr, B, Ho * Wo, C_out), "conv2d_nhwc_nchw")

    if req:
        saved_cols = cols if weight.requires_grad else None
        saved_w_f16 = w_f16 if use_amp else None

        def _bwd(dy: Tensor):
            dy_nhwc = Tensor((M, N))
            _core.check(
                _core.lib.colure_nchw_to_nhwc_f32(dy.ptr, dy_nhwc.ptr, B, Ho * Wo, C_out),
                "conv2d_bwd_nchw_nhwc",
            )
            if use_amp:
                dy_f16 = Tensor((M, N), dtype="float16")
                _core.check(_core.lib.colure_cast_f32_to_f16(dy_nhwc.ptr, dy_f16.ptr, M * N), "conv2d_bwd_dy_f16")
                if x.requires_grad:
                    dcols = Tensor((M, K))
                    _core.check(
                        _core.lib.colure_gemm_fp16(dy_f16.ptr, saved_w_f16.ptr, dcols.ptr, M, K, N, 0, 0, 1.0, 0.0, 0),
                        "conv2d_bwd_dcols_f16",
                    )
                    dx = Tensor((B, C_in, H, W))
                    _core.check(
                        _core.lib.colure_col2im_f32(
                            dcols.ptr, dx.ptr, B, C_in, H, W, kH, kW, stride, padding, Ho, Wo
                        ),
                        "conv2d_bwd_col2im",
                    )
                    x._accum_grad(dx)
                if weight.requires_grad:
                    if weight.grad is None:
                        weight.grad = Tensor(weight.shape)
                        beta = 0.0
                    else:
                        beta = 1.0
                    _core.check(
                        _core.lib.colure_gemm_fp16(dy_f16.ptr, saved_cols.ptr, weight.grad.ptr, N, K, M, 1, 0, 1.0, beta, 0),
                        "conv2d_bwd_dw_f16",
                    )
            else:
                if x.requires_grad:
                    dcols = Tensor((M, K))
                    _core.check(
                        _core.lib.colure_gemm_f32(dy_nhwc.ptr, weight.ptr, dcols.ptr, M, K, N, 0, 0, 1.0, 0.0),
                        "conv2d_bwd_dcols",
                    )
                    dx = Tensor((B, C_in, H, W))
                    _core.check(
                        _core.lib.colure_col2im_f32(
                            dcols.ptr, dx.ptr, B, C_in, H, W, kH, kW, stride, padding, Ho, Wo
                        ),
                        "conv2d_bwd_col2im",
                    )
                    x._accum_grad(dx)
                if weight.requires_grad:
                    if weight.grad is None:
                        weight.grad = Tensor(weight.shape)
                        beta = 0.0
                    else:
                        beta = 1.0
                    _core.check(
                        _core.lib.colure_gemm_f32(dy_nhwc.ptr, saved_cols.ptr, weight.grad.ptr, N, K, M, 1, 0, 1.0, beta),
                        "conv2d_bwd_dw",
                    )
            if bias is not None and bias.requires_grad:
                db = Tensor(bias.shape)
                _core.check(_core.lib.colure_sum_rows(dy_nhwc.ptr, db.ptr, M, N), "conv2d_bwd_db")
                bias._accum_grad(db)

        out._backward_fn = _bwd

    return out
