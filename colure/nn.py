from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

from . import _core
from .checkpoint import checkpoint
from .tensor import (
    Parameter,
    Tensor,
    embedding,
    flash_attention,
    fused_cross_entropy,
    householder_deltanet,
    layernorm,
    linear,
    no_grad,
    permute_bthd_bhtd,
    rmsnorm,
    rope,
    split_gate_up,
    split_qkv,
    split_qkv_rope,
    swiglu,
    swiglu_packed,
)


class Module:
    def parameters(self) -> List[Parameter]:
        params: List[Parameter] = []
        seen = set()

        def _collect(obj):
            if isinstance(obj, Parameter):
                if id(obj) not in seen:
                    seen.add(id(obj))
                    params.append(obj)
            elif isinstance(obj, Module):
                for v in obj.__dict__.values():
                    _collect(v)
            elif hasattr(obj, "parameters") and callable(obj.parameters):
                for p in obj.parameters():
                    if id(p) not in seen:
                        seen.add(id(p))
                        params.append(p)
            elif isinstance(obj, (list, tuple)):
                for item in obj:
                    _collect(item)

        _collect(self)
        return params

    def num_parameters(self) -> int:
        return sum(p.numel for p in self.parameters())

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()


class Linear(Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        self.in_features = in_features
        self.out_features = out_features
        std = 1.0 / math.sqrt(in_features)
        self.weight = Parameter(Tensor.randn((out_features, in_features), std=std))
        self.bias = Parameter(Tensor.zeros((out_features,))) if bias else None

    def __call__(self, x: Tensor) -> Tensor:
        return linear(x, self.weight, self.bias)


class Embedding(Module):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = Parameter(Tensor.randn((num_embeddings, embedding_dim), std=0.02))

    def __call__(self, indices: Tensor) -> Tensor:
        return embedding(indices, self.weight)


class RMSNorm(Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        self.dim = dim
        self.eps = eps
        self.weight = Parameter(Tensor.ones((dim,)))

    def __call__(self, x: Tensor) -> Tensor:
        return rmsnorm(x, self.weight, self.eps)


class LayerNorm(Module):
    def __init__(self, dim: int, eps: float = 1e-5, bias: bool = True):
        self.dim = dim
        self.eps = eps
        self.weight = Parameter(Tensor.ones((dim,)))
        self.bias = Parameter(Tensor.zeros((dim,))) if bias else None

    def __call__(self, x: Tensor) -> Tensor:
        return layernorm(x, self.weight, self.bias, self.eps)


class SwiGLU(Module):
    def __init__(self, dim: int, hidden_dim: int):
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.w_gate_up = Linear(dim, 2 * hidden_dim, bias=False)
        self.w_down = Linear(hidden_dim, dim, bias=False)

    def __call__(self, x: Tensor) -> Tensor:
        return self.w_down(swiglu_packed(self.w_gate_up(x)))


class FlashCausalAttention(Module):
    """Multi-Head Causal Self-Attention with Fused QKV, Fused RoPE & Tensor-Core FlashAttention."""

    def __init__(self, dim: int, n_heads: int, rope_theta: float = 10000.0):
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.rope_theta = rope_theta

        self.wqkv = Linear(dim, 3 * dim, bias=False)
        self.wo = Linear(dim, dim, bias=False)

    def __call__(self, x: Tensor, pos_offset: int = 0, cache: Optional[dict] = None) -> Tensor:
        B, T, D = x.shape
        qkv = self.wqkv(x)
        q, k, v = split_qkv_rope(
            qkv,
            self.n_heads,
            self.head_dim,
            pos_offset=pos_offset,
            theta_base=self.rope_theta,
            release_input=True,
        )

        if cache is not None:
            max_t = cache["max_t"]
            _core.check(
                _core.lib.colure_kv_cache_update(
                    k.ptr, v.ptr, cache["k"].ptr, cache["v"].ptr,
                    B, T, max_t, pos_offset, self.n_heads, self.head_dim,
                ),
                "kv_cache_update",
            )
            if T == 1:
                attn_out = Tensor((B, 1, self.n_heads, self.head_dim))
                scale = 1.0 / math.sqrt(self.head_dim)
                _core.check(
                    _core.lib.colure_flash_attn_decode(
                        q.ptr, cache["k"].ptr, cache["v"].ptr, attn_out.ptr,
                        B, max_t, pos_offset + 1, self.n_heads, self.head_dim, scale,
                    ),
                    "flash_attn_decode",
                )
                return self.wo(attn_out.view(B, 1, D))

        attn_out = flash_attention(q, k, v, causal=True)
        return self.wo(attn_out.view(B, T, D))


class HouseholderDeltaNetLayer(Module):
    """
    Signed Householder-Gated DeltaNet sequence mixer (O(T) linear time, O(1) decode state,
    negative-eigenvalue beta in (0, 2) for exact state tracking).
    """

    def __init__(self, dim: int, n_heads: int, chunk_size: int = 64):
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.chunk_size = chunk_size

        self.wq = Linear(dim, dim, bias=False)
        self.wk = Linear(dim, dim, bias=False)
        self.wv = Linear(dim, dim, bias=False)
        self.w_alpha = Linear(dim, n_heads, bias=True)
        self.w_beta = Linear(dim, n_heads, bias=True)
        self.wo = Linear(dim, dim, bias=False)

    def __call__(self, x: Tensor, pos_offset: int = 0, cache: Optional[dict] = None) -> Tensor:
        B, T, D = x.shape
        H, hd = self.n_heads, self.head_dim

        if cache is not None and T == 1:
            # O(1) constant-memory, constant-latency recurrent decode step!
            q = self.wq(x).view(B * H, hd)
            k = self.wk(x).view(B * H, hd)
            v = self.wv(x).view(B * H, hd)
            alphas = self.w_alpha(x).sigmoid().view(B * H)
            betas = self.w_beta(x).sigmoid2().view(B * H)
            out = Tensor((B * H, hd))
            _core.check(
                _core.lib.colure_householder_deltanet_step(
                    q.ptr, k.ptr, v.ptr, alphas.ptr, betas.ptr,
                    cache["m_state"].ptr, out.ptr, B * H, hd, 1e-5,
                ),
                "deltanet_step",
            )
            return self.wo(out.view(B, 1, D))

        q = permute_bthd_bhtd(self.wq(x).view(B, T, H, hd)).view(B * H, T, hd)
        k = permute_bthd_bhtd(self.wk(x).view(B, T, H, hd)).view(B * H, T, hd)
        v = permute_bthd_bhtd(self.wv(x).view(B, T, H, hd)).view(B * H, T, hd)

        # alpha in (0, 1), beta in (0, 2) via signed Householder reflection range
        alphas = permute_bthd_bhtd(self.w_alpha(x).sigmoid().view(B, T, H, 1)).view(B * H, T)
        betas = permute_bthd_bhtd(self.w_beta(x).sigmoid2().view(B, T, H, 1)).view(B * H, T)

        out = householder_deltanet(q, k, v, alphas, betas, chunk_size=self.chunk_size)
        out = permute_bthd_bhtd(out.view(B, H, T, hd), inverse=True).view(B, T, D)
        return self.wo(out)


class TransformerBlock(Module):
    def __init__(self, dim: int, n_heads: int, ffn_dim: int, eps: float = 1e-6, mixer: str = "flash"):
        self.mixer = mixer
        self.norm1 = RMSNorm(dim, eps=eps)
        if mixer == "deltanet":
            self.attn = HouseholderDeltaNetLayer(dim, n_heads)
        elif mixer == "flash":
            self.attn = FlashCausalAttention(dim, n_heads)
        else:
            raise ValueError(f"Unknown mixer: {mixer} (expected 'flash' or 'deltanet')")
        self.norm2 = RMSNorm(dim, eps=eps)
        self.ffn = SwiGLU(dim, ffn_dim)

    def __call__(self, x: Tensor, pos_offset: int = 0, cache: Optional[dict] = None) -> Tensor:
        h = x + self.attn(self.norm1(x), pos_offset=pos_offset, cache=cache)
        return h + self.ffn(self.norm2(h))


class ColureLLM(Module):
    """
    Modern AI Language Model powered by Colure's fused Rust + CUDA kernels:
    - Architecture modes (`arch`):
        * "flash":    Pure FlashAttention + RoPE Transformer (Llama-style)
        * "deltanet": Pure Signed Householder-Gated DeltaNet (O(T) linear time, O(1) state!)
        * "hybrid":   Interleaved DeltaNet + FlashAttention (3:1 ratio, Jamba/Qwen3-Next style)
    - Fused RMSNorm, Fused SwiGLU, Fused In-Place Cross-Entropy
    - Optional Activation Checkpointing (`use_checkpoint=True`)
    """

    def __init__(
        self,
        vocab_size: int,
        dim: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        ffn_dim: Optional[int] = None,
        use_checkpoint: bool = False,
        arch: str = "flash",
    ):
        self.vocab_size = vocab_size
        self.dim = dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.ffn_dim = ffn_dim if ffn_dim is not None else ((int(dim * 8 / 3) + 63) // 64) * 64
        self.use_checkpoint = use_checkpoint
        self.arch = arch

        self.tok_emb = Embedding(vocab_size, dim)
        self.layers = []
        for idx in range(n_layers):
            if arch == "flash":
                mixer = "flash"
            elif arch == "deltanet":
                mixer = "deltanet"
            elif arch == "hybrid":
                mixer = "flash" if (idx + 1) % 4 == 0 else "deltanet"
            else:
                raise ValueError(f"Unknown arch: {arch}")
            self.layers.append(TransformerBlock(dim, n_heads, self.ffn_dim, mixer=mixer))
        self.norm = RMSNorm(dim)
        self.lm_head = Linear(dim, vocab_size, bias=False)

    def allocate_cache(self, batch_size: int = 1, max_seq_len: int = 2048) -> List[dict]:
        caches = []
        hd = self.dim // self.n_heads
        for layer in self.layers:
            if layer.mixer == "flash":
                caches.append({
                    "max_t": max_seq_len,
                    "k": Tensor.zeros((batch_size, max_seq_len, self.n_heads, hd)),
                    "v": Tensor.zeros((batch_size, max_seq_len, self.n_heads, hd)),
                })
            else:
                caches.append({
                    "m_state": Tensor.zeros((batch_size * self.n_heads, hd, hd)),
                })
        return caches

    def forward(
        self,
        input_ids: Tensor,
        pos_offset: int = 0,
        caches: Optional[List[dict]] = None,
    ) -> Tensor:
        h = self.tok_emb(input_ids)
        for idx, layer in enumerate(self.layers):
            layer_cache = caches[idx] if caches is not None else None
            if self.use_checkpoint and layer_cache is None:
                h = checkpoint(layer, h)
            else:
                h = layer(h, pos_offset=pos_offset, cache=layer_cache)
        h = self.norm(h)
        return self.lm_head(h)

    def __call__(self, input_ids: Tensor, targets: Optional[Tensor] = None):
        logits = self.forward(input_ids)
        if targets is None:
            return logits
        loss = fused_cross_entropy(logits, targets, inplace_grad=True)
        return logits, loss

    @staticmethod
    def _sample_next_token(
        logits: np.ndarray,
        history: List[int],
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
    ) -> int:
        logits = logits.astype(np.float64, copy=True)
        if repetition_penalty != 1.0 and history:
            for tok in set(history):
                if 0 <= tok < logits.shape[0]:
                    logits[tok] = logits[tok] / repetition_penalty if logits[tok] > 0 else logits[tok] * repetition_penalty
        if temperature <= 0.0:
            return int(np.argmax(logits))
        logits = logits / float(temperature)
        if top_k > 0 and top_k < logits.shape[0]:
            kth = np.partition(logits, -top_k)[-top_k]
            logits[logits < kth] = -np.inf
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= np.sum(probs)
        if 0.0 < top_p < 1.0:
            order = np.argsort(-probs)
            cum = np.cumsum(probs[order])
            keep = cum <= top_p
            keep[0] = True
            filtered = np.zeros_like(probs)
            filtered[order[keep]] = probs[order[keep]]
            probs = filtered / np.sum(filtered)
        return int(np.random.choice(len(probs), p=probs))

    def generate(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        use_cache: bool = True,
    ) -> List[int]:
        tokens = list(prompt_ids)
        with no_grad():
            if use_cache and _core.get_device() == "cuda":
                max_seq = len(tokens) + max_new_tokens + 1
                caches = self.allocate_cache(batch_size=1, max_seq_len=max_seq)
                logits = None
                for pos, tok in enumerate(tokens):
                    inp = Tensor.from_numpy(np.array([[tok]], dtype=np.int32))
                    logits = self.forward(inp, pos_offset=pos, caches=caches).numpy()[0, -1]
                for step in range(max_new_tokens):
                    next_tok = self._sample_next_token(logits, tokens, temperature, top_k, top_p, repetition_penalty)
                    tokens.append(next_tok)
                    if step + 1 < max_new_tokens:
                        inp = Tensor.from_numpy(np.array([[next_tok]], dtype=np.int32))
                        logits = self.forward(inp, pos_offset=len(tokens) - 1, caches=caches).numpy()[0, -1]
                return tokens

            for _ in range(max_new_tokens):
                inp = Tensor.from_numpy(np.array([tokens], dtype=np.int32))
                logits = self.forward(inp).numpy()[0, -1]
                next_tok = self._sample_next_token(logits, tokens, temperature, top_k, top_p, repetition_penalty)
                tokens.append(next_tok)
        return tokens

    # ---- Ergonomic High-Level API ----

    def quantize(self, bits: int = 4, group_size: int = 64, skip_names: tuple[str, ...] = ("lm_head",)) -> dict:
        from .quant import quantize_model

        return quantize_model(self, bits=bits, group_size=group_size, skip_names=skip_names)

    def apply_lora(self, rank: int = 8, alpha: float = 16.0) -> dict:
        from .peft import apply_lora

        return apply_lora(self, rank=rank, alpha=alpha)

    def apply_qlora(self, rank: int = 8, alpha: float = 16.0, group_size: int = 64) -> dict:
        from .peft import apply_qlora

        return apply_qlora(self, rank=rank, alpha=alpha, group_size=group_size)

    def save(self, path: str) -> int:
        from .io import save

        return save(self, path)

    def load(self, path: str) -> int:
        from .io import load

        return load(self, path)

    def summary(self) -> str:
        n_params = self.num_parameters()
        fp32_mb = n_params * 4 / (1024 ** 2)
        int4_mb = fp32_mb / 6.4
        mixers = [l.mixer for l in self.layers]
        n_flash = mixers.count("flash")
        n_dn = mixers.count("deltanet")
        return (
            f"ColureLLM(arch={self.arch!r}, vocab={self.vocab_size}, dim={self.dim}, "
            f"layers={self.n_layers} [{n_dn} DeltaNet / {n_flash} FlashAttn], "
            f"heads={self.n_heads}, ffn={self.ffn_dim}, checkpoint={self.use_checkpoint})\n"
            f"  Parameters: {n_params:,} ({n_params/1e6:.2f}M)\n"
            f"  Est. Weights: {fp32_mb:.2f} MB (FP32) | ~{int4_mb:.2f} MB (INT4)"
        )

    def chat(
        self,
        prompt: str,
        tokenizer,
        max_new_tokens: int = 32,
        temperature: float = 0.7,
        top_k: int = 20,
        top_p: float = 0.9,
        repetition_penalty: float = 1.05,
        use_cache: bool = True,
    ) -> str:
        prompt_ids = tokenizer.encode(prompt)
        out_ids = self.generate(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            use_cache=use_cache,
        )
        return tokenizer.decode(out_ids)


_LLM_PRESETS = {
    "nano":   {"dim": 128, "n_layers": 4,  "n_heads": 4},
    "small":  {"dim": 256, "n_layers": 6,  "n_heads": 4},
    "medium": {"dim": 512, "n_layers": 6,  "n_heads": 8},
    "base":   {"dim": 768, "n_layers": 12, "n_heads": 12},
}


def create_llm(
    preset: str = "small",
    vocab_size: int = 320,
    arch: str = "hybrid",
    use_checkpoint: bool = False,
) -> ColureLLM:
    """One-line factory for building ColureLLM presets ('nano', 'small', 'medium', 'base')."""
    if preset not in _LLM_PRESETS:
        raise ValueError(f"Unknown preset {preset!r}. Choose from: {list(_LLM_PRESETS)}")
    cfg = _LLM_PRESETS[preset]
    return ColureLLM(
        vocab_size=vocab_size,
        dim=cfg["dim"],
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        arch=arch,
        use_checkpoint=use_checkpoint,
    )


class Sequential(Module):
    def __init__(self, *layers):
        self.layers = list(layers)

    def __call__(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class Conv2d(Module):
    """2D Convolution powered by Colure's Tensor-Core Linear GEMM (im2col + GEMM)."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = True):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.k = kernel_size
        self.stride = stride
        self.padding = padding
        fan_in = in_channels * kernel_size * kernel_size
        self.weight = Parameter(Tensor.randn((out_channels, fan_in), std=1.0 / math.sqrt(fan_in)))
        self.bias = Parameter(Tensor.zeros((out_channels,))) if bias else None

    def __call__(self, x: Tensor) -> Tensor:
        # x: [B, C, H, W] -> im2col [B * H_out * W_out, C*k*k] -> Tensor-Core GEMM -> [B, out_C, H_out, W_out]
        x_np = x.numpy()
        B, C, H, W = x_np.shape
        if self.padding > 0:
            x_np = np.pad(x_np, ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)))
        Hp, Wp = x_np.shape[2], x_np.shape[3]
        Ho = (Hp - self.k) // self.stride + 1
        Wo = (Wp - self.k) // self.stride + 1
        cols = np.empty((B, Ho, Wo, C, self.k, self.k), dtype=np.float32)
        for i in range(self.k):
            i_max = i + self.stride * Ho
            for j in range(self.k):
                j_max = j + self.stride * Wo
                cols[:, :, :, :, i, j] = x_np[:, :, i:i_max:self.stride, j:j_max:self.stride].transpose(0, 2, 3, 1)
        cols_2d = Tensor.from_numpy(cols.reshape(B * Ho * Wo, C * self.k * self.k))
        out_2d = linear(cols_2d, self.weight, self.bias)
        out_np = out_2d.numpy().reshape(B, Ho, Wo, self.out_channels).transpose(0, 3, 1, 2)
        return Tensor.from_numpy(np.ascontiguousarray(out_np))


def mse_loss(pred: Tensor, target: Tensor) -> Tensor:
    """Mean Squared Error loss with full reverse-mode autograd."""
    diff = pred - target
    sq = diff * diff
    arr = sq.numpy()
    val = float(arr.mean())
    req = pred.requires_grad
    out = Tensor.from_numpy(np.array([val], dtype=np.float32), requires_grad=req)
    if req:
        out._parents = (pred,)
        scale = 2.0 / float(pred.numel)
        def _bwd(_g):
            grad = Tensor.from_numpy((diff.numpy() * scale).astype(np.float32))
            pred._accum_grad(grad)
        out._backward_fn = _bwd
    return out
