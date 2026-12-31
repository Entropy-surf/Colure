from __future__ import annotations

from typing import Optional

from . import _core
from .tensor import Parameter, Tensor, linear, qat_fake_quant


class QuantizedLinear:
    """
    Post-Training Quantized Linear layer supporting:
    - INT8 per-channel symmetric quantization (4x VRAM reduction)
    - INT4 group-wise packed quantization (8x INT4 per uint32 -> ~7.1x VRAM reduction)
    Runs fused dequant-GEMM/GEMV CUDA kernels directly without materializing FP32 weights.
    """

    def __init__(
        self,
        weight_fp32: Tensor,
        bias: Optional[Tensor] = None,
        bits: int = 4,
        group_size: int = 64,
    ):
        assert bits in (4, 8), f"Supported bits: 4 or 8 (got {bits})"
        self.out_features, self.in_features = weight_fp32.shape
        self.bits = bits
        self.group_size = group_size
        self.bias = bias.detach() if bias is not None else None

        N, K = self.out_features, self.in_features
        if bits == 8:
            self.w_q = Tensor((N, K), dtype="int8")
            self.scales = Tensor((N,), dtype="float32")
            self.zeros = None
            _core.check(
                _core.lib.colure_quantize_int8(weight_fp32.ptr, self.w_q.ptr, self.scales.ptr, N, K),
                "quantize_int8",
            )
        else:
            assert K % 8 == 0 and K % group_size == 0, (
                f"INT4 requires in_features ({K}) divisible by 8 and group_size ({group_size})"
            )
            num_groups = K // group_size
            self.w_q = Tensor((N, K // 8), dtype="uint32")
            self.scales = Tensor((N, num_groups), dtype="float32")
            self.zeros = Tensor((N, num_groups), dtype="float32")
            _core.check(
                _core.lib.colure_quantize_int4(
                    weight_fp32.ptr, self.w_q.ptr, self.scales.ptr, self.zeros.ptr,
                    N, K, group_size,
                ),
                "quantize_int4",
            )

    def nbytes_weights(self) -> int:
        total = self.w_q.nbytes + self.scales.nbytes
        if self.zeros is not None:
            total += self.zeros.nbytes
        if self.bias is not None:
            total += self.bias.nbytes
        return total

    def __call__(self, x: Tensor) -> Tensor:
        in_shape = x.shape
        K = in_shape[-1]
        assert K == self.in_features
        M = x.numel // K
        out_shape = in_shape[:-1] + (self.out_features,)
        out = Tensor(out_shape)
        bias_ptr = self.bias.ptr if self.bias is not None else 0

        if self.bits == 8:
            _core.check(
                _core.lib.colure_fused_int8_gemm(
                    x.ptr, self.w_q.ptr, self.scales.ptr, bias_ptr, out.ptr,
                    M, self.out_features, K,
                ),
                "fused_int8_gemm",
            )
        else:
            _core.check(
                _core.lib.colure_fused_int4_gemm(
                    x.ptr, self.w_q.ptr, self.scales.ptr, self.zeros.ptr, bias_ptr, out.ptr,
                    M, self.out_features, K, self.group_size,
                ),
                "fused_int4_gemm",
            )
        return out

    def parameters(self):
        return []


class QATLinear:
    """Quantization-Aware Training (QAT) Linear layer using fused STE fake-quantization."""

    def __init__(self, weight: Parameter, bias: Optional[Parameter] = None, bits: int = 8):
        self.weight = weight
        self.bias = bias
        self.bits = bits

    def __call__(self, x: Tensor) -> Tensor:
        w_q = qat_fake_quant(self.weight, bits=self.bits)
        return linear(x, w_q, self.bias)

    def parameters(self):
        return [self.weight] + ([self.bias] if self.bias is not None else [])


def quantize_model(model, bits: int = 4, group_size: int = 64, skip_names: tuple[str, ...] = ("lm_head",)):
    """
    In-place Post-Training Quantization (PTQ) of all Linear layers in `model`.
    Replaces Linear -> QuantizedLinear and frees FP32 weights immediately.
    Returns a summary dict with before/after weight VRAM and compression ratio.
    """
    from .nn import Linear

    fp32_bytes = 0
    quant_bytes = 0
    replaced = 0

    def _visit(mod, prefix=""):
        nonlocal fp32_bytes, quant_bytes, replaced
        for name, val in list(mod.__dict__.items()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(val, Linear) and name not in skip_names:
                fp32_bytes += val.weight.nbytes + (val.bias.nbytes if val.bias is not None else 0)
                q_layer = QuantizedLinear(val.weight, val.bias, bits=bits, group_size=group_size)
                quant_bytes += q_layer.nbytes_weights()
                setattr(mod, name, q_layer)
                # Free original FP32 weight buffer immediately
                val.weight._buf.free()
                replaced += 1
            elif isinstance(val, list):
                for idx, item in enumerate(val):
                    if hasattr(item, "__dict__"):
                        _visit(item, f"{full_name}[{idx}]")
            elif hasattr(val, "__dict__") and not isinstance(val, (Tensor, QuantizedLinear)):
                _visit(val, full_name)

    _visit(model)
    _core.empty_cache()
    return {
        "layers_quantized": replaced,
        "bits": bits,
        "group_size": group_size if bits == 4 else None,
        "fp32_weight_mb": fp32_bytes / (1024 ** 2),
        "quant_weight_mb": quant_bytes / (1024 ** 2),
        "compression_ratio": (fp32_bytes / quant_bytes) if quant_bytes > 0 else 1.0,
    }


def prepare_qat(model, bits: int = 8, skip_names: tuple[str, ...] = ("lm_head",)):
    """Converts Linear layers in `model` to QATLinear for Quantization-Aware Training."""
    from .nn import Linear

    replaced = 0

    def _visit(mod):
        nonlocal replaced
        for name, val in list(mod.__dict__.items()):
            if isinstance(val, Linear) and name not in skip_names:
                setattr(mod, name, QATLinear(val.weight, val.bias, bits=bits))
                replaced += 1
            elif isinstance(val, list):
                for item in val:
                    if hasattr(item, "__dict__"):
                        _visit(item)
            elif hasattr(val, "__dict__") and not isinstance(val, (Tensor, QATLinear)):
                _visit(val)

    _visit(model)
    return replaced
