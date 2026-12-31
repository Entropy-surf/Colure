"""
Zero-copy PyTorch drop-in ops (`colure.torch_ops`), inspired by Dark-Forest's `darkforest.torch_ops`.
Lets existing PyTorch models call Colure's fused Rust + CUDA kernels directly via `data_ptr()`
with full PyTorch autograd support.
"""
from __future__ import annotations

import torch

from . import _core


class _HouseholderDeltaNetFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, alphas, betas, chunk_size: int = 64, eps: float = 1e-5):
        _core.init()
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        alphas = alphas.contiguous()
        betas = betas.contiguous()

        BH, T, D = q.shape
        out = torch.empty_like(q)
        num_chunks = (T + chunk_size - 1) // chunk_size
        m_ckpt = torch.empty((BH, num_chunks, D, D), device=q.device, dtype=torch.float32)

        torch.cuda.current_stream().synchronize()
        _core.check(
            _core.lib.colure_householder_deltanet_fwd(
                q.data_ptr(), k.data_ptr(), v.data_ptr(),
                alphas.data_ptr(), betas.data_ptr(),
                out.data_ptr(), m_ckpt.data_ptr(),
                BH, T, D, chunk_size, eps,
            ),
            "torch_ops.householder_deltanet_fwd",
        )
        _core.synchronize()
        ctx.save_for_backward(q, k, v, alphas, betas, m_ckpt)
        ctx.chunk_size = chunk_size
        ctx.eps = eps
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, alphas, betas, m_ckpt = ctx.saved_tensors
        dout = dout.contiguous()
        BH, T, D = q.shape

        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        da = torch.empty_like(alphas)
        db = torch.empty_like(betas)

        torch.cuda.current_stream().synchronize()
        _core.check(
            _core.lib.colure_householder_deltanet_bwd(
                q.data_ptr(), k.data_ptr(), v.data_ptr(),
                alphas.data_ptr(), betas.data_ptr(),
                dout.data_ptr(), m_ckpt.data_ptr(),
                dq.data_ptr(), dk.data_ptr(), dv.data_ptr(),
                da.data_ptr(), db.data_ptr(),
                BH, T, D, ctx.chunk_size, ctx.eps,
            ),
            "torch_ops.householder_deltanet_bwd",
        )
        _core.synchronize()
        return dq, dk, dv, da, db, None, None


class _RMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps: float = 1e-6):
        _core.init()
        x = x.contiguous()
        weight = weight.contiguous()
        D = x.shape[-1]
        N = x.numel() // D
        y = torch.empty_like(x)
        rstd = torch.empty((N,), device=x.device, dtype=torch.float32)

        torch.cuda.current_stream().synchronize()
        _core.check(
            _core.lib.colure_rmsnorm_fwd(x.data_ptr(), weight.data_ptr(), y.data_ptr(), rstd.data_ptr(), N, D, eps),
            "torch_ops.rmsnorm_fwd",
        )
        _core.synchronize()
        ctx.save_for_backward(x, weight, rstd)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, rstd = ctx.saved_tensors
        dy = dy.contiguous()
        D = x.shape[-1]
        N = x.numel() // D
        dx = torch.empty_like(x)
        dw = torch.zeros_like(weight)

        torch.cuda.current_stream().synchronize()
        _core.check(
            _core.lib.colure_rmsnorm_bwd(
                dy.data_ptr(), x.data_ptr(), weight.data_ptr(), rstd.data_ptr(),
                dx.data_ptr(), dw.data_ptr(), N, D,
            ),
            "torch_ops.rmsnorm_bwd",
        )
        _core.synchronize()
        return dx, dw, None


def householder_deltanet(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alphas: torch.Tensor,
    betas: torch.Tensor,
    chunk_size: int = 64,
    eps: float = 1e-5,
) -> torch.Tensor:
    return _HouseholderDeltaNetFn.apply(q, k, v, alphas, betas, chunk_size, eps)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _RMSNormFn.apply(x, weight, eps)
