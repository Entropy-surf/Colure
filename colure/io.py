"""Fast binary serialization (`colure.save` / `colure.load`) for FP32 and quantized models."""
from __future__ import annotations

from typing import Dict
import numpy as np

from .tensor import Parameter, Tensor


def state_dict(model) -> Dict[str, np.ndarray]:
    sd: Dict[str, np.ndarray] = {}

    def _visit(obj, prefix=""):
        if isinstance(obj, Tensor):
            sd[prefix] = obj.numpy()
        elif isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                _visit(item, f"{prefix}.{idx}" if prefix else str(idx))
        elif hasattr(obj, "__dict__"):
            for k, v in obj.__dict__.items():
                if k.startswith("_"):
                    continue
                if isinstance(v, (Tensor, list, tuple)) or hasattr(v, "__dict__"):
                    name = f"{prefix}.{k}" if prefix else k
                    _visit(v, name)

    _visit(model)
    return sd


def load_state_dict(model, sd: Dict[str, np.ndarray]) -> int:
    loaded = 0

    def _visit(obj, prefix=""):
        nonlocal loaded
        if isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                _visit(item, f"{prefix}.{idx}" if prefix else str(idx))
        elif hasattr(obj, "__dict__"):
            for k, v in list(obj.__dict__.items()):
                if k.startswith("_"):
                    continue
                name = f"{prefix}.{k}" if prefix else k
                if isinstance(v, Parameter) and name in sd:
                    setattr(obj, k, Parameter(Tensor.from_numpy(sd[name])))
                    loaded += 1
                elif isinstance(v, Tensor) and name in sd:
                    setattr(obj, k, Tensor.from_numpy(sd[name], requires_grad=v.requires_grad))
                    loaded += 1
                elif isinstance(v, (list, tuple)) or hasattr(v, "__dict__"):
                    _visit(v, name)

    _visit(model)
    return loaded


def save(model, path: str) -> int:
    sd = state_dict(model)
    np.savez(path, **sd)
    return len(sd)


def load(model, path: str) -> int:
    data = np.load(path)
    sd = {k: data[k] for k in data.files}
    return load_state_dict(model, sd)
