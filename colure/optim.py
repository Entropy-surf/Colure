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

        for p, m, v in zip(self.params, self.m, self.v):
            if p.grad is None:
                continue
            wd = self.weight_decay if p.ndim >= 2 else 0.0
            _core.check(
                _core.lib.colure_fused_adamw(
                    p.ptr, p.grad.ptr, m.ptr, v.ptr, p.numel,
                    self.lr, self.beta1, self.beta2, self.eps, wd,
                    inv_bc1, inv_bc2, grad_scale, zg,
                ),
                "fused_adamw",
            )

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()
