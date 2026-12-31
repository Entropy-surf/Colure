from __future__ import annotations

from typing import Callable

from .tensor import Tensor, is_grad_enabled, no_grad


def checkpoint(fn: Callable[[Tensor], Tensor], x: Tensor) -> Tensor:
    """
    Activation Checkpointing (Rematerialization):
    Runs `fn(x)` under `no_grad()` during the forward pass so zero intermediate activations
    are stored in VRAM. During backward, re-runs `fn` with autograd enabled to compute gradients.
    Dramatically cuts peak training VRAM on deep Transformers!
    """
    if not is_grad_enabled():
        return fn(x)

    with no_grad():
        out_detached = fn(x.detach())

    out = Tensor(
        out_detached.shape,
        dtype=out_detached.dtype,
        buf=out_detached._buf,
        requires_grad=True,
        _parents=(x,),
    )

    def _bwd(g):
        x_leaf = Tensor(x.shape, dtype=x.dtype, buf=x._buf, requires_grad=x.requires_grad)
        recomputed = fn(x_leaf)
        recomputed.backward(g)
        if x.requires_grad and x_leaf.grad is not None:
            x._accum_grad(x_leaf.grad)

    out._backward_fn = _bwd
    return out
