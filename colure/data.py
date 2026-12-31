"""Zero-overhead Dataset & DataLoader for Colure."""
from __future__ import annotations

from typing import Iterator, Tuple
import numpy as np

from .tensor import Tensor


class DataLoader:
    def __init__(self, x: np.ndarray, y: np.ndarray, batch_size: int = 32, shuffle: bool = True):
        assert len(x) == len(y)
        self.x = x
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __len__(self) -> int:
        return (len(self.x) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[Tuple[Tensor, Tensor]]:
        n = len(self.x)
        idx = np.random.permutation(n) if self.shuffle else np.arange(n)
        for start in range(0, n, self.batch_size):
            batch_idx = idx[start : start + self.batch_size]
            yield Tensor.from_numpy(self.x[batch_idx]), Tensor.from_numpy(self.y[batch_idx])
