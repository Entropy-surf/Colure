from . import _core, checkpoint, data, io, jit, nn, optim, peft, quant, tokenizer
from .io import load, load_state_dict, save, state_dict
from .tensor import (
    Parameter,
    Tensor,
    amp_autocast,
    embedding,
    flash_attention,
    fused_cross_entropy,
    householder_deltanet,
    is_grad_enabled,
    layernorm,
    linear,
    no_grad,
    permute_bthd_bhtd,
    qat_fake_quant,
    rmsnorm,
    rope,
    swiglu,
)


def set_device(device: str) -> str:
    return _core.set_device(device)


def get_device() -> str:
    return _core.get_device()


class _AmpNamespace:
    autocast = staticmethod(amp_autocast)


amp = _AmpNamespace()


class _CudaNamespace:
    @staticmethod
    def device_info() -> dict:
        return _core.device_info()

    @staticmethod
    def synchronize() -> None:
        _core.synchronize()

    @staticmethod
    def empty_cache() -> None:
        _core.empty_cache()

    @staticmethod
    def memory_stats() -> dict:
        return _core.memory_stats()

    @staticmethod
    def memory_allocated() -> int:
        return _core.memory_stats()["active_bytes"]

    @staticmethod
    def max_memory_allocated() -> int:
        return _core.memory_stats()["peak_active_bytes"]

    @staticmethod
    def memory_reserved() -> int:
        return _core.memory_stats()["reserved_bytes"]

    @staticmethod
    def reset_peak_memory_stats() -> None:
        _core.reset_peak_memory_stats()


cuda = _CudaNamespace()

__all__ = [
    "Tensor",
    "Parameter",
    "no_grad",
    "is_grad_enabled",
    "linear",
    "rmsnorm",
    "swiglu",
    "rope",
    "flash_attention",
    "fused_cross_entropy",
    "embedding",
    "qat_fake_quant",
    "nn",
    "optim",
    "quant",
    "peft",
    "jit",
    "io",
    "data",
    "tokenizer",
    "layernorm",
    "save",
    "load",
    "state_dict",
    "load_state_dict",
    "checkpoint",
    "amp",
    "set_device",
    "get_device",
    "cuda",
]
