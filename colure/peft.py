"""
Parameter-Efficient Fine-Tuning (`colure.peft`): First-class LoRA & QLoRA (4-bit base + FP32 adapters).
Fine-tune large LLMs in a fraction of the VRAM, then merge adapters for zero-overhead inference.
"""
from __future__ import annotations

import math
from typing import Optional

from . import _core
from .nn import Linear, Module
from .quant import QuantizedLinear
from .tensor import Parameter, Tensor, linear, no_grad


class LoRALinear(Module):
    """Frozen base Linear + trainable low-rank adapters: Y = W x + (alpha / r) * B (A x)."""

    def __init__(self, base: Linear, rank: int = 8, alpha: float = 16.0):
        self.base = base
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False

        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = rank
        self.scale = float(alpha) / float(rank)

        self.lora_A = Parameter(Tensor.randn((rank, self.in_features), std=1.0 / math.sqrt(self.in_features)))
        self.lora_B = Parameter(Tensor.zeros((self.out_features, rank)))

    def parameters(self):
        return [self.lora_A, self.lora_B]

    def __call__(self, x: Tensor) -> Tensor:
        base_out = self.base(x)
        h = linear(x, self.lora_A)
        delta = linear(h, self.lora_B)
        if self.scale != 1.0:
            s_t = Tensor.from_numpy(
                __import__("numpy").full(delta.shape, self.scale, dtype="float32")
            )
            delta = delta * s_t
        return base_out + delta

    def merge(self) -> Linear:
        """Folds LoRA weights into base FP32 Linear for zero-overhead inference."""
        with no_grad():
            w_np = self.base.weight.numpy()
            a_np = self.lora_A.numpy()
            b_np = self.lora_B.numpy()
            merged = w_np + self.scale * (b_np @ a_np)
            out = Linear(self.in_features, self.out_features, bias=(self.base.bias is not None))
            out.weight = Parameter(Tensor.from_numpy(merged.astype("float32")))
            if self.base.bias is not None:
                out.bias = Parameter(self.base.bias.clone())
        return out


class QLoRALinear(Module):
    """
    QLoRA: Frozen Packed-INT4 base weights (6.4x smaller VRAM!) + trainable FP32 LoRA adapters.
    """

    def __init__(
        self,
        weight_fp32: Tensor,
        bias: Optional[Tensor] = None,
        rank: int = 8,
        alpha: float = 16.0,
        group_size: int = 64,
    ):
        self.qbase = QuantizedLinear(weight_fp32, bias=bias, bits=4, group_size=group_size)
        self.in_features = self.qbase.in_features
        self.out_features = self.qbase.out_features
        self.rank = rank
        self.scale = float(alpha) / float(rank)

        self.lora_A = Parameter(Tensor.randn((rank, self.in_features), std=1.0 / math.sqrt(self.in_features)))
        self.lora_B = Parameter(Tensor.zeros((self.out_features, rank)))

    def parameters(self):
        return [self.lora_A, self.lora_B]

    def __call__(self, x: Tensor) -> Tensor:
        with no_grad():
            base_out = self.qbase(x.detach())
        h = linear(x, self.lora_A)
        delta = linear(h, self.lora_B)
        return base_out + delta


def apply_lora(
    model: Module,
    rank: int = 8,
    alpha: float = 16.0,
    target_names: tuple[str, ...] = ("wq", "wk", "wv", "wqkv", "wo", "w_gate", "w_up", "w_gate_up", "w_down"),
) -> dict:
    """Freezes all model weights and injects LoRA adapters into target Linear layers."""
    total_params = model.num_parameters()
    for p in model.parameters():
        p.requires_grad = False

    injected = 0

    def _visit(mod):
        nonlocal injected
        for name, val in list(mod.__dict__.items()):
            if isinstance(val, Linear) and name in target_names:
                setattr(mod, name, LoRALinear(val, rank=rank, alpha=alpha))
                injected += 1
            elif isinstance(val, list):
                for item in val:
                    if hasattr(item, "__dict__"):
                        _visit(item)
            elif hasattr(val, "__dict__") and not isinstance(val, (Tensor, LoRALinear, QLoRALinear)):
                _visit(val)

    _visit(model)
    trainable = sum(p.numel for p in model.parameters() if p.requires_grad)
    return {
        "layers_adapted": injected,
        "total_params": total_params,
        "trainable_params": trainable,
        "trainable_pct": 100.0 * trainable / max(total_params, 1),
    }


def apply_qlora(
    model: Module,
    rank: int = 8,
    alpha: float = 16.0,
    group_size: int = 64,
    target_names: tuple[str, ...] = ("wq", "wk", "wv", "wqkv", "wo", "w_gate", "w_up", "w_gate_up", "w_down"),
) -> dict:
    """Quantizes target Linear layers to packed INT4 (freeing FP32 weights) and attaches FP32 LoRA adapters."""
    for p in model.parameters():
        p.requires_grad = False

    fp32_bytes = 0
    quant_bytes = 0
    injected = 0

    def _visit(mod):
        nonlocal fp32_bytes, quant_bytes, injected
        for name, val in list(mod.__dict__.items()):
            if isinstance(val, Linear) and name in target_names:
                fp32_bytes += val.weight.nbytes
                ql = QLoRALinear(val.weight, val.bias, rank=rank, alpha=alpha, group_size=group_size)
                quant_bytes += ql.qbase.nbytes_weights()
                setattr(mod, name, ql)
                val.weight._buf.free()
                injected += 1
            elif isinstance(val, list):
                for item in val:
                    if hasattr(item, "__dict__"):
                        _visit(item)
            elif hasattr(val, "__dict__") and not isinstance(val, (Tensor, LoRALinear, QLoRALinear)):
                _visit(val)

    _visit(model)
    _core.empty_cache()
    trainable = sum(p.numel for p in model.parameters() if p.requires_grad)
    return {
        "layers_adapted": injected,
        "trainable_params": trainable,
        "fp32_base_mb": fp32_bytes / (1024 ** 2),
        "int4_base_mb": quant_bytes / (1024 ** 2),
        "base_compression": fp32_bytes / max(quant_bytes, 1),
    }
