"""High-level, zero-boilerplate training loop (`colure.Trainer`)."""
from __future__ import annotations

import time
from typing import Dict, List, Optional

from . import _core
from .optim import AdamW, CosineAnnealingLR, clip_grad_norm_
from .tensor import Tensor, amp_autocast


class Trainer:
    """
    One-line trainer for any Colure model:
        trainer = colure.Trainer(model, lr=3e-3, amp=True)
        stats = trainer.fit(x, y, steps=25, log_every=5)
    """

    def __init__(
        self,
        model,
        lr: float = 3e-4,
        weight_decay: float = 0.01,
        amp: bool = False,
        grad_clip: Optional[float] = 1.0,
        warmup_steps: int = 0,
    ):
        self.model = model
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = AdamW(self.params, lr=lr, weight_decay=weight_decay)
        self.amp = bool(amp)
        self.grad_clip = grad_clip
        self.warmup_steps = int(warmup_steps)

    def _train_step(self, x: Tensor, y: Tensor, scheduler: Optional[CosineAnnealingLR] = None) -> float:
        with amp_autocast(self.amp):
            out = self.model(x, y)
            loss = out[1] if isinstance(out, tuple) else out
        loss_val = loss.item()
        loss.backward()
        if self.grad_clip is not None and self.grad_clip > 0.0:
            clip_grad_norm_(self.params, self.grad_clip)
        self.optimizer.step(zero_grad=True)
        if scheduler is not None:
            scheduler.step()
        return loss_val

    def fit(
        self,
        x: Tensor,
        y: Tensor,
        steps: int = 20,
        log_every: int = 0,
    ) -> Dict[str, object]:
        scheduler = CosineAnnealingLR(self.optimizer, total_steps=steps, warmup_steps=self.warmup_steps)
        _core.reset_peak_memory_stats()
        losses: List[float] = []
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            lv = self._train_step(x, y, scheduler)
            losses.append(lv)
            if log_every and (step == 1 or step % log_every == 0 or step == steps):
                vram_mb = _core.memory_stats()["peak_active_bytes"] / 1e6
                print(f"  step {step:3d}/{steps} | loss = {lv:.4f} | lr = {self.optimizer.lr:.5f} | peak VRAM = {vram_mb:.1f} MB")

        _core.synchronize()
        elapsed = max(time.perf_counter() - t0, 1e-9)
        total_tokens = x.numel * steps
        peak_vram_mb = _core.memory_stats()["peak_active_bytes"] / 1e6
        return {
            "losses": losses,
            "tok_per_sec": total_tokens / elapsed,
            "peak_vram_mb": peak_vram_mb,
            "elapsed_sec": elapsed,
        }

    def fit_loader(
        self,
        loader,
        epochs: int = 1,
        log_every: int = 0,
    ) -> Dict[str, object]:
        total_steps = max(len(loader) * epochs, 1)
        scheduler = CosineAnnealingLR(self.optimizer, total_steps=total_steps, warmup_steps=self.warmup_steps)
        _core.reset_peak_memory_stats()
        losses: List[float] = []
        total_tokens = 0
        t0 = time.perf_counter()
        step = 0

        for _ in range(epochs):
            for xb, yb in loader:
                step += 1
                lv = self._train_step(xb, yb, scheduler)
                losses.append(lv)
                total_tokens += xb.numel
                if log_every and (step == 1 or step % log_every == 0 or step == total_steps):
                    vram_mb = _core.memory_stats()["peak_active_bytes"] / 1e6
                    print(f"  step {step:3d}/{total_steps} | loss = {lv:.4f} | lr = {self.optimizer.lr:.5f} | peak VRAM = {vram_mb:.1f} MB")

        _core.synchronize()
        elapsed = max(time.perf_counter() - t0, 1e-9)
        peak_vram_mb = _core.memory_stats()["peak_active_bytes"] / 1e6
        return {
            "losses": losses,
            "tok_per_sec": total_tokens / elapsed,
            "peak_vram_mb": peak_vram_mb,
            "elapsed_sec": elapsed,
        }
