from . import _core, checkpoint, data, io, jit, nn, optim, peft, quant, tokenizer, trainer
from .io import load, load_state_dict, save, state_dict
from .nn import create_llm
from .trainer import Trainer

__version__ = "1.3.0"
from .tensor import (
    Parameter,
    Tensor,
    amp_autocast,
    conv2d,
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
    split_gate_up,
    split_qkv,
    split_qkv_rope,
    swiglu,
    swiglu_packed,
)


def set_device(device: str) -> str:
    return _core.set_device(device)


def get_device() -> str:
    return _core.get_device()


class GradScaler:
    """Dynamic loss scaler for FP16 Tensor-Core AMP training with automatic overflow recovery."""

    def __init__(self, init_scale: float = 1024.0, growth_factor: float = 2.0, backoff_factor: float = 0.5, growth_interval: int = 200):
        self.scale = float(init_scale)
        self.growth_factor = float(growth_factor)
        self.backoff_factor = float(backoff_factor)
        self.growth_interval = int(growth_interval)
        self._growth_tracker = 0

    def step(self, optimizer, zero_grad: bool = True) -> bool:
        import numpy as np

        for p in optimizer.params:
            if p.grad is not None and not np.isfinite(p.grad.numpy()).all():
                self.scale = max(1.0, self.scale * self.backoff_factor)
                self._growth_tracker = 0
                if zero_grad:
                    optimizer.zero_grad()
                return False
        optimizer.step(zero_grad=zero_grad, grad_scale=1.0 / self.scale)
        self._growth_tracker += 1
        if self._growth_tracker >= self.growth_interval:
            self.scale *= self.growth_factor
            self._growth_tracker = 0
        return True


class _AmpNamespace:
    autocast = staticmethod(amp_autocast)
    GradScaler = GradScaler


amp = _AmpNamespace()


class CUDAGraph:
    """Captures a sequence of GPU kernel launches into a single replayable CUDA Graph."""

    def __init__(self):
        self._handle = 0
        self._capturing = False

    def capture_begin(self) -> None:
        _core.check(_core.lib.colure_graph_begin_capture(), "graph_begin_capture")
        self._capturing = True

    def capture_end(self) -> None:
        import ctypes

        handle = ctypes.c_uint64(0)
        rc = _core.lib.colure_graph_end_capture(ctypes.byref(handle))
        self._capturing = False
        _core.check(rc, "graph_end_capture")
        self._handle = handle.value

    def __enter__(self) -> "CUDAGraph":
        self.capture_begin()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if exc_type is not None:
            if self._capturing:
                self._capturing = False
                _core.lib.colure_graph_abort_capture()
            return False
        self.capture_end()
        return False

    def replay(self) -> None:
        if self._handle == 0:
            raise RuntimeError("CUDAGraph has not been captured yet")
        _core.check(_core.lib.colure_graph_launch(self._handle), "graph_launch")

    def destroy(self) -> None:
        if self._handle != 0:
            handle = self._handle
            self._handle = 0
            try:
                _core.lib.colure_graph_destroy(handle)
            except Exception:
                pass

    def __del__(self):
        self.destroy()


class _CudaNamespace:
    CUDAGraph = CUDAGraph

    @staticmethod
    def capture_step(fn, warmup: int = 2) -> CUDAGraph:
        for _ in range(warmup):
            fn()
        _core.synchronize()
        g = CUDAGraph()
        with g:
            fn()
        return g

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
    "trainer",
    "Trainer",
    "create_llm",
    "split_qkv",
    "split_gate_up",
    "split_qkv_rope",
    "swiglu_packed",
    "conv2d",
    "CUDAGraph",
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
