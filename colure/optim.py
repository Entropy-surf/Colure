from __future__ import annotations

from typing import Iterable, List

from . import _core
from .tensor import Parameter, Tensor


class AdamW:
    """Single-kernel Fused AdamW optimizer with integrated zero_grad."""

    def __init__(
        self,
        params: Iterable[Parameter],
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        self.params: List[Parameter] = list(params)
        self.lr = float(lr)
        self.beta1 = float(betas[0])
        self.beta2 = float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.step_num = 0
        self.m: List[Tensor] = [Tensor.zeros(p.shape) for p in self.params]
        self.v: List[Tensor] = [Tensor.zeros(p.shape) for p in self.params]

    def step(self, zero_grad: bool = True, grad_scale: float = 1.0) -> None:
        self.step_num += 1
        inv_bc1 = 1.0 / (1.0 - self.beta1 ** self.step_num)
        inv_bc2 = 1.0 / (1.0 - self.beta2 ** self.step_num)
        zg = 1 if zero_grad else 0

        active = [
            (p, m, v)
            for p, m, v in zip(self.params, self.m, self.v)
            if p.grad is not None
        ]
        if not active:
            return

        n = len(active)
        c_ptr = _core.c_ptr
        c_int64 = _core.c_int64
        c_float = _core.c_float

        p_arr = (c_ptr * n)(*[p.ptr for p, _, _ in active])
        g_arr = (c_ptr * n)(*[p.grad.ptr for p, _, _ in active])
        m_arr = (c_ptr * n)(*[m.ptr for _, m, _ in active])
        v_arr = (c_ptr * n)(*[v.ptr for _, _, v in active])
        n_arr = (c_int64 * n)(*[p.numel for p, _, _ in active])
        w_arr = (c_float * n)(*[self.weight_decay if p.ndim >= 2 else 0.0 for p, _, _ in active])

        _core.check(
            _core.lib.colure_fused_adamw_multi(
                n, p_arr, g_arr, m_arr, v_arr, n_arr, w_arr,
                self.lr, self.beta1, self.beta2, self.eps,
                inv_bc1, inv_bc2, grad_scale, zg,
            ),
            "fused_adamw_multi",
        )

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()


class SGD:
    """Momentum SGD optimizer with decoupled weight decay."""

    def __init__(
        self,
        params: Iterable[Parameter],
        lr: float = 1e-2,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
    ):
        self.params: List[Parameter] = list(params)
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.vel: List[Tensor] = [Tensor.zeros(p.shape) for p in self.params]

    def step(self, zero_grad: bool = True) -> None:
        import numpy as np

        for p, v in zip(self.params, self.vel):
            if p.grad is None:
                continue
            g = p.grad.numpy()
            w = p.numpy()
            if self.weight_decay > 0.0:
                g = g + self.weight_decay * w
            vn = self.momentum * v.numpy() + g
            w = w - self.lr * vn
            _core.check(_core.lib.colure_htod(v.ptr, np.ascontiguousarray(vn, dtype=np.float32).ctypes.data, v.nbytes), "sgd_v")
            _core.check(_core.lib.colure_htod(p.ptr, np.ascontiguousarray(w, dtype=np.float32).ctypes.data, p.nbytes), "sgd_p")
            if zero_grad:
                p.zero_grad()

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()


class CosineAnnealingLR:
    """Linear warmup + cosine decay LR scheduler."""

    def __init__(self, optimizer, total_steps: int, warmup_steps: int = 0, min_lr: float = 0.0):
        self.optimizer = optimizer
        self.base_lr = float(optimizer.lr)
        self.total_steps = max(int(total_steps), 1)
        self.warmup_steps = int(warmup_steps)
        self.min_lr = float(min_lr)
        self.cur_step = 0

    def step(self) -> float:
        import math

        self.cur_step += 1
        if self.cur_step <= self.warmup_steps and self.warmup_steps > 0:
            lr = self.base_lr * (self.cur_step / self.warmup_steps)
        else:
            prog = min(1.0, (self.cur_step - self.warmup_steps) / max(self.total_steps - self.warmup_steps, 1))
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1.0 + math.cos(math.pi * prog))
        self.optimizer.lr = lr
        return lr


def clip_grad_norm_(params: Iterable[Parameter], max_norm: float) -> float:
    """Computes global L2 gradient norm and scales gradients in-place if norm > max_norm."""
    import math
    import numpy as np

    plist = [p for p in params if p.grad is not None]
    total_sq = 0.0
    for p in plist:
        g = p.grad.numpy()
        total_sq += float(np.sum(g * g))
    norm = math.sqrt(total_sq)
    if norm > max_norm and norm > 1e-12:
        scale = max_norm / norm
        for p in plist:
            g = (p.grad.numpy() * scale).astype(np.float32)
            _core.check(_core.lib.colure_htod(p.grad.ptr, g.ctypes.data, p.grad.nbytes), "clip_grad")
    return norm
