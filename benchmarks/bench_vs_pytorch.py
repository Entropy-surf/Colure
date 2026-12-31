import gc
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import colure

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


# ---- Reference PyTorch Llama-style Transformer (identical architecture) ----
class TorchRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class TorchSwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


def _torch_apply_rope(x, cos, sin):
    half = x.shape[-1] // 2
    x0, x1 = x[..., :half], x[..., half:]
    return torch.cat((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1)


class TorchCausalAttn(nn.Module):
    def __init__(self, dim, n_heads, max_seq=2048, theta=10000.0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        half = self.head_dim // 2
        freqs = theta ** (-2.0 * torch.arange(0, half, dtype=torch.float32) / self.head_dim)
        t = torch.arange(0, max_seq, dtype=torch.float32)
        ang = torch.outer(t, freqs)
        self.register_buffer("cos_cached", ang.cos().view(1, max_seq, 1, half), persistent=False)
        self.register_buffer("sin_cached", ang.sin().view(1, max_seq, 1, half), persistent=False)

    def forward(self, x):
        B, T, D = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim)
        k = self.wk(x).view(B, T, self.n_heads, self.head_dim)
        v = self.wv(x).view(B, T, self.n_heads, self.head_dim)
        cos = self.cos_cached[:, :T]
        sin = self.sin_cached[:, :T]
        q = _torch_apply_rope(q, cos, sin).transpose(1, 2)
        k = _torch_apply_rope(k, cos, sin).transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(out.transpose(1, 2).contiguous().view(B, T, D))


class TorchBlock(nn.Module):
    def __init__(self, dim, n_heads, ffn_dim):
        super().__init__()
        self.norm1 = TorchRMSNorm(dim)
        self.attn = TorchCausalAttn(dim, n_heads)
        self.norm2 = TorchRMSNorm(dim)
        self.ffn = TorchSwiGLU(dim, ffn_dim)

    def forward(self, x):
        h = x + self.attn(self.norm1(x))
        return h + self.ffn(self.norm2(h))


class TorchLLM(nn.Module):
    def __init__(self, vocab_size, dim, n_layers, n_heads, ffn_dim):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList([TorchBlock(dim, n_heads, ffn_dim) for _ in range(n_layers)])
        self.norm = TorchRMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, x, targets=None):
        h = self.tok_emb(x)
        for layer in self.layers:
            h = layer(h)
        logits = self.lm_head(self.norm(h))
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


def bench_fused_ops():
    print("\n" + "=" * 78)
    print("BENCHMARK 1: Fused Kernels (Speed & Peak VRAM) — Colure vs PyTorch")
    print("=" * 78)

    # 1A: RMSNorm (B=8, T=512, D=1024)
    B, T, D = 8, 512, 1024
    x_np = np.random.randn(B, T, D).astype(np.float32)
    w_np = np.ones(D, dtype=np.float32)

    # PyTorch
    xt = torch.tensor(x_np, device="cuda")
    wt = torch.tensor(w_np, device="cuda")
    torch.cuda.synchronize()
    for _ in range(10):
        _ = xt * torch.rsqrt(xt.pow(2).mean(-1, keepdim=True) + 1e-6) * wt
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(50):
        yt = xt * torch.rsqrt(xt.pow(2).mean(-1, keepdim=True) + 1e-6) * wt
    torch.cuda.synchronize()
    pt_ms = (time.perf_counter() - t0) * 1000 / 50
    pt_vram = torch.cuda.max_memory_allocated() / 1e6

    # Colure
    xc = colure.Tensor.from_numpy(x_np)
    wc = colure.Tensor.from_numpy(w_np)
    colure.cuda.reset_peak_memory_stats()
    with colure.no_grad():
        for _ in range(5):
            _ = colure.rmsnorm(xc, wc)
        colure.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            yc = colure.rmsnorm(xc, wc)
        colure.cuda.synchronize()
    co_ms = (time.perf_counter() - t0) * 1000 / 50
    co_vram = colure.cuda.max_memory_allocated() / 1e6
    print(f"  RMSNorm [8,512,1024]:       PyTorch {pt_ms:6.3f} ms ({pt_vram:6.1f} MB) | Colure {co_ms:6.3f} ms ({co_vram:6.1f} MB) -> {pt_ms/co_ms:.2f}x faster, {pt_vram/co_vram:.2f}x less VRAM")

    # 1B: SwiGLU (B=8, T=512, H=2816)
    H = 2816
    g_np = np.random.randn(B, T, H).astype(np.float32)
    u_np = np.random.randn(B, T, H).astype(np.float32)
    gt = torch.tensor(g_np, device="cuda")
    ut = torch.tensor(u_np, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    for _ in range(5):
        _ = F.silu(gt) * ut
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        _ = F.silu(gt) * ut
    torch.cuda.synchronize()
    pt_ms = (time.perf_counter() - t0) * 1000 / 50
    pt_vram = torch.cuda.max_memory_allocated() / 1e6

    gc_t = colure.Tensor.from_numpy(g_np)
    uc_t = colure.Tensor.from_numpy(u_np)
    colure.cuda.reset_peak_memory_stats()
    with colure.no_grad():
        for _ in range(5):
            _ = colure.swiglu(gc_t, uc_t)
        colure.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            _ = colure.swiglu(gc_t, uc_t)
        colure.cuda.synchronize()
    co_ms = (time.perf_counter() - t0) * 1000 / 50
    co_vram = colure.cuda.max_memory_allocated() / 1e6
    print(f"  SwiGLU  [8,512,2816]:       PyTorch {pt_ms:6.3f} ms ({pt_vram:6.1f} MB) | Colure {co_ms:6.3f} ms ({co_vram:6.1f} MB) -> {pt_ms/co_ms:.2f}x faster, {pt_vram/co_vram:.2f}x less VRAM")

    # 1C: Fused Cross-Entropy Fwd+Bwd on Large Vocab (N=1024, V=32000)
    N, V = 1024, 32000
    l_np = np.random.randn(N, V).astype(np.float32)
    t_np = np.random.randint(0, V, size=(N,), dtype=np.int32)

    del xt, wt, yt, gt, ut
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    lt = torch.tensor(l_np, device="cuda", requires_grad=True)
    tt = torch.tensor(t_np, device="cuda", dtype=torch.long)
    for _ in range(3):
        lt.grad = None
        F.cross_entropy(lt, tt).backward()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(20):
        lt.grad = None
        F.cross_entropy(lt, tt).backward()
    torch.cuda.synchronize()
    pt_ms = (time.perf_counter() - t0) * 1000 / 20
    pt_vram = torch.cuda.max_memory_allocated() / 1e6

    del xc, wc, yc, gc_t, uc_t
    colure.cuda.empty_cache()
    colure.cuda.reset_peak_memory_stats()
    lc_src = colure.Tensor.from_numpy(l_np, requires_grad=False)
    tc = colure.Tensor.from_numpy(t_np)
    for _ in range(3):
        lc = lc_src.clone()
        lc.requires_grad = True
        colure.fused_cross_entropy(lc, tc, inplace_grad=True).backward()
    colure.cuda.synchronize()
    colure.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(20):
        lc = lc_src.clone()
        lc.requires_grad = True
        colure.fused_cross_entropy(lc, tc, inplace_grad=True).backward()
    colure.cuda.synchronize()
    co_ms = (time.perf_counter() - t0) * 1000 / 20
    co_vram = colure.cuda.max_memory_allocated() / 1e6
    print(f"  CrossEntropy [1024,32000]:  PyTorch {pt_ms:6.3f} ms ({pt_vram:6.1f} MB) | Colure {co_ms:6.3f} ms ({co_vram:6.1f} MB) -> {pt_ms/co_ms:.2f}x faster, {pt_vram/co_vram:.2f}x less VRAM")


def bench_llm_training():
    print("\n" + "=" * 78)
    print("BENCHMARK 2: Full LLM Training Step (Fwd + Bwd + AdamW) — Colure vs PyTorch")
    print("=" * 78)

    vocab_size, dim, n_layers, n_heads = 8192, 512, 6, 8
    ffn_dim = ((int(dim * 8 / 3) + 63) // 64) * 64
    B, T = 4, 256
    tokens_per_step = B * T
    x_np = np.random.randint(0, vocab_size, size=(B, T), dtype=np.int32)
    y_np = np.roll(x_np, -1, axis=1)

    # PyTorch
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    pt_model = TorchLLM(vocab_size, dim, n_layers, n_heads, ffn_dim).cuda()
    pt_opt = torch.optim.AdamW(pt_model.parameters(), lr=3e-4)
    xt = torch.tensor(x_np, device="cuda", dtype=torch.long)
    yt = torch.tensor(y_np, device="cuda", dtype=torch.long)

    for _ in range(5):
        pt_opt.zero_grad(set_to_none=True)
        _, loss = pt_model(xt, yt)
        loss.backward()
        pt_opt.step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(15):
        pt_opt.zero_grad(set_to_none=True)
        _, loss = pt_model(xt, yt)
        loss.backward()
        pt_opt.step()
    torch.cuda.synchronize()
    pt_ms = (time.perf_counter() - t0) * 1000 / 15
    pt_vram = torch.cuda.max_memory_allocated() / 1e6
    pt_params = sum(p.numel() for p in pt_model.parameters())

    # PyTorch BF16 AMP
    for _ in range(5):
        pt_opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss = pt_model(xt, yt)
        loss.backward()
        pt_opt.step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(15):
        pt_opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss = pt_model(xt, yt)
        loss.backward()
        pt_opt.step()
    torch.cuda.synchronize()
    pt_bf16_ms = (time.perf_counter() - t0) * 1000 / 15
    pt_bf16_vram = torch.cuda.max_memory_allocated() / 1e6

    del pt_model, pt_opt, xt, yt
    torch.cuda.empty_cache()

    # Colure (Standard)
    colure.cuda.empty_cache()
    colure.cuda.reset_peak_memory_stats()
    co_model = colure.nn.ColureLLM(vocab_size, dim, n_layers, n_heads, ffn_dim, use_checkpoint=False)
    co_opt = colure.optim.AdamW(co_model.parameters(), lr=3e-4)
    xc = colure.Tensor.from_numpy(x_np)
    yc = colure.Tensor.from_numpy(y_np)

    for _ in range(5):
        _, loss = co_model(xc, yc)
        loss.backward()
        co_opt.step(zero_grad=True)
    colure.cuda.synchronize()
    colure.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(15):
        _, loss = co_model(xc, yc)
        loss.backward()
        co_opt.step(zero_grad=True)
    colure.cuda.synchronize()
    co_ms = (time.perf_counter() - t0) * 1000 / 15
    co_vram = colure.cuda.max_memory_allocated() / 1e6

    # Colure (Fused + FP16 AMP)
    del co_model, co_opt
    colure.cuda.empty_cache()
    colure.cuda.reset_peak_memory_stats()
    co_amp = colure.nn.ColureLLM(vocab_size, dim, n_layers, n_heads, ffn_dim, use_checkpoint=False)
    co_amp_opt = colure.optim.AdamW(co_amp.parameters(), lr=3e-4)
    for _ in range(5):
        with colure.amp.autocast(True):
            _, loss = co_amp(xc, yc)
        loss.backward()
        co_amp_opt.step(zero_grad=True)
    colure.cuda.synchronize()
    colure.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(15):
        with colure.amp.autocast(True):
            _, loss = co_amp(xc, yc)
        loss.backward()
        co_amp_opt.step(zero_grad=True)
    colure.cuda.synchronize()
    amp_ms = (time.perf_counter() - t0) * 1000 / 15
    amp_vram = colure.cuda.max_memory_allocated() / 1e6

    # Colure (Fused + FP16 AMP + CUDA Graph Replay)
    def _amp_graph_step():
        with colure.amp.autocast(True):
            _, l_g = co_amp(xc, yc)
        l_g.backward()
        co_amp_opt.step(zero_grad=True)

    colure.cuda.reset_peak_memory_stats()
    co_graph = colure.cuda.capture_step(_amp_graph_step, warmup=2)
    for _ in range(3):
        co_graph.replay()
    colure.cuda.synchronize()
    colure.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(15):
        co_graph.replay()
    colure.cuda.synchronize()
    graph_ms = (time.perf_counter() - t0) * 1000 / 15
    graph_vram = colure.cuda.max_memory_allocated() / 1e6
    co_graph.destroy()

    # Colure (Activation Checkpointing)
    del co_amp, co_amp_opt
    colure.cuda.empty_cache()
    colure.cuda.reset_peak_memory_stats()
    co_ckpt = colure.nn.ColureLLM(vocab_size, dim, n_layers, n_heads, ffn_dim, use_checkpoint=True)
    co_ckpt_opt = colure.optim.AdamW(co_ckpt.parameters(), lr=3e-4)
    for _ in range(5):
        _, loss = co_ckpt(xc, yc)
        loss.backward()
        co_ckpt_opt.step(zero_grad=True)
    colure.cuda.synchronize()
    colure.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(15):
        _, loss = co_ckpt(xc, yc)
        loss.backward()
        co_ckpt_opt.step(zero_grad=True)
    colure.cuda.synchronize()
    ckpt_ms = (time.perf_counter() - t0) * 1000 / 15
    ckpt_vram = colure.cuda.max_memory_allocated() / 1e6

    print(f"  Model: {pt_params/1e6:.1f}M params | Batch={B}x{T} ({tokens_per_step} tok/step)")
    print(f"  PyTorch Eager:        {pt_ms:7.2f} ms/step ({tokens_per_step/(pt_ms/1e3):7.0f} tok/s) | Peak VRAM: {pt_vram:6.1f} MB")
    print(f"  PyTorch BF16 AMP:     {pt_bf16_ms:7.2f} ms/step ({tokens_per_step/(pt_bf16_ms/1e3):7.0f} tok/s) | Peak VRAM: {pt_bf16_vram:6.1f} MB")
    print(f"  Colure (Fused):       {co_ms:7.2f} ms/step ({tokens_per_step/(co_ms/1e3):7.0f} tok/s) | Peak VRAM: {co_vram:6.1f} MB  ({pt_ms/co_ms:.2f}x speed, {pt_vram/co_vram:.2f}x less VRAM)")
    print(f"  Colure (Fused+FP16):  {amp_ms:7.2f} ms/step ({tokens_per_step/(amp_ms/1e3):7.0f} tok/s) | Peak VRAM: {amp_vram:6.1f} MB  ({pt_ms/amp_ms:.2f}x speed, {pt_vram/amp_vram:.2f}x less VRAM)")
    print(f"  Colure (FP16+Graph):  {graph_ms:7.2f} ms/step ({tokens_per_step/(graph_ms/1e3):7.0f} tok/s) | Peak VRAM: {graph_vram:6.1f} MB  ({pt_ms/graph_ms:.2f}x speed, {pt_vram/graph_vram:.2f}x less VRAM)")
    print(f"  Colure (Checkpointed):{ckpt_ms:7.2f} ms/step ({tokens_per_step/(ckpt_ms/1e3):7.0f} tok/s) | Peak VRAM: {ckpt_vram:6.1f} MB  ({pt_vram/ckpt_vram:.2f}x less VRAM)")


def bench_quantized_decode():
    print("\n" + "=" * 78)
    print("BENCHMARK 3: LLM Decode Projection (M=1, K=2048, N=8192) — FP32 vs INT8 vs INT4")
    print("=" * 78)

    M, K, N = 1, 2048, 8192
    x_np = np.random.randn(M, K).astype(np.float32)
    w_np = np.random.randn(N, K).astype(np.float32) * 0.02

    # PyTorch FP32 Linear
    xt = torch.tensor(x_np, device="cuda")
    wt = torch.tensor(w_np, device="cuda")
    for _ in range(10):
        _ = F.linear(xt, wt)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(200):
        _ = F.linear(xt, wt)
    torch.cuda.synchronize()
    pt_ms = (time.perf_counter() - t0) * 1000 / 200
    fp32_mb = w_np.nbytes / 1e6

    # Colure INT8 Fused Dequant GEMV
    xc = colure.Tensor.from_numpy(x_np)
    wc = colure.Tensor.from_numpy(w_np)
    q8 = colure.quant.QuantizedLinear(wc, bits=8)
    for _ in range(10):
        _ = q8(xc)
    colure.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(200):
        _ = q8(xc)
    colure.cuda.synchronize()
    q8_ms = (time.perf_counter() - t0) * 1000 / 200
    q8_mb = q8.nbytes_weights() / 1e6

    # Colure INT4 Fused Dequant GEMV
    q4 = colure.quant.QuantizedLinear(wc, bits=4, group_size=64)
    for _ in range(10):
        _ = q4(xc)
    colure.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(200):
        _ = q4(xc)
    colure.cuda.synchronize()
    q4_ms = (time.perf_counter() - t0) * 1000 / 200
    q4_mb = q4.nbytes_weights() / 1e6

    print(f"  PyTorch FP32 Linear:       {pt_ms:6.3f} ms | Weight VRAM: {fp32_mb:5.2f} MB (1.00x)")
    print(f"  Colure INT8 Fused GEMV:    {q8_ms:6.3f} ms | Weight VRAM: {q8_mb:5.2f} MB ({fp32_mb/q8_mb:.2f}x smaller, {pt_ms/q8_ms:.2f}x faster)")
    print(f"  Colure INT4 Fused GEMV:    {q4_ms:6.3f} ms | Weight VRAM: {q4_mb:5.2f} MB ({fp32_mb/q4_mb:.2f}x smaller, {pt_ms/q4_ms:.2f}x faster)")


def bench_householder_deltanet():
    print("\n" + "=" * 78)
    print("BENCHMARK 4: Signed Householder-Gated DeltaNet (Fwd+Bwd) — Colure vs PyTorch")
    print("=" * 78)
    BH, T, D, C = 16, 512, 64, 64
    q_np = np.random.randn(BH, T, D).astype(np.float32) * 0.5
    k_np = np.random.randn(BH, T, D).astype(np.float32) * 0.5
    v_np = np.random.randn(BH, T, D).astype(np.float32) * 0.5
    a_np = np.random.uniform(0.8, 0.99, size=(BH, T)).astype(np.float32)
    b_np = np.random.uniform(0.2, 1.8, size=(BH, T)).astype(np.float32)
    do_np = np.random.randn(BH, T, D).astype(np.float32) * 0.5

    # PyTorch sequential DeltaNet
    def pt_dn(q, k, v, alphas, betas):
        M = torch.zeros((BH, D, D), device="cuda", dtype=torch.float32)
        outs = []
        for t in range(T):
            qh = q[:, t] * torch.rsqrt((q[:, t] ** 2).sum(-1, keepdim=True) + 1e-5)
            kh = k[:, t] * torch.rsqrt((k[:, t] ** 2).sum(-1, keepdim=True) + 1e-5)
            o_t = torch.bmm(qh.unsqueeze(1), M).squeeze(1)
            vh = torch.bmm(kh.unsqueeze(1), M).squeeze(1)
            a_t = alphas[:, t].unsqueeze(-1)
            b_t = betas[:, t].unsqueeze(-1)
            e_t = v[:, t] - a_t * vh
            M = a_t.unsqueeze(-1) * M + torch.bmm((b_t * kh).unsqueeze(-1), e_t.unsqueeze(1))
            outs.append(o_t)
        return torch.stack(outs, dim=1)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    qt = torch.tensor(q_np, device="cuda", requires_grad=True)
    kt = torch.tensor(k_np, device="cuda", requires_grad=True)
    vt = torch.tensor(v_np, device="cuda", requires_grad=True)
    at = torch.tensor(a_np, device="cuda", requires_grad=True)
    bt = torch.tensor(b_np, device="cuda", requires_grad=True)
    dot = torch.tensor(do_np, device="cuda")

    pt_dn(qt, kt, vt, at, bt).backward(dot)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(3):
        qt.grad = kt.grad = vt.grad = at.grad = bt.grad = None
        pt_dn(qt, kt, vt, at, bt).backward(dot)
    torch.cuda.synchronize()
    pt_ms = (time.perf_counter() - t0) * 1000 / 3
    pt_vram = torch.cuda.max_memory_allocated() / 1e6
    del qt, kt, vt, at, bt, dot
    torch.cuda.empty_cache()

    # Colure O(1)-SMEM Chunk-Checkpointed DeltaNet
    colure.cuda.empty_cache()
    colure.cuda.reset_peak_memory_stats()
    qc = colure.Tensor.from_numpy(q_np, requires_grad=True)
    kc = colure.Tensor.from_numpy(k_np, requires_grad=True)
    vc = colure.Tensor.from_numpy(v_np, requires_grad=True)
    ac = colure.Tensor.from_numpy(a_np, requires_grad=True)
    bc = colure.Tensor.from_numpy(b_np, requires_grad=True)
    doc = colure.Tensor.from_numpy(do_np)

    for _ in range(2):
        qc.grad = kc.grad = vc.grad = ac.grad = bc.grad = None
        colure.householder_deltanet(qc, kc, vc, ac, bc, chunk_size=C).backward(doc)
    colure.cuda.synchronize()
    colure.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(10):
        qc.grad = kc.grad = vc.grad = ac.grad = bc.grad = None
        colure.householder_deltanet(qc, kc, vc, ac, bc, chunk_size=C).backward(doc)
    colure.cuda.synchronize()
    co_ms = (time.perf_counter() - t0) * 1000 / 10
    co_vram = colure.cuda.max_memory_allocated() / 1e6

    print(
        f"  DeltaNet [BH={BH},T={T},D={D}]: "
        f"PyTorch {pt_ms:7.2f} ms ({pt_vram:6.1f} MB) | "
        f"Colure {co_ms:6.2f} ms ({co_vram:5.1f} MB) -> "
        f"{pt_ms/co_ms:.1f}x faster, {pt_vram/co_vram:.1f}x less VRAM"
    )


def bench_long_context_wy_vs_sdpa():
    print("\n" + "=" * 78)
    print("BENCHMARK 5: Long-Context Scaling (Fwd) — Colure WY DeltaNet vs PyTorch BF16 SDPA")
    print("=" * 78)
    BH, D, C = 16, 64, 64
    for T in (1024, 4096, 8192, 16384):
        q_np = np.random.randn(BH, T, D).astype(np.float32) * 0.3
        k_np = np.random.randn(BH, T, D).astype(np.float32) * 0.3
        v_np = np.random.randn(BH, T, D).astype(np.float32) * 0.3
        a_np = np.random.uniform(0.9, 0.99, size=(BH, T)).astype(np.float32)
        b_np = np.random.uniform(0.2, 1.8, size=(BH, T)).astype(np.float32)

        # PyTorch BF16 Flash/cuDNN SDPA
        qt = torch.tensor(q_np, device="cuda", dtype=torch.bfloat16).unsqueeze(0)
        kt = torch.tensor(k_np, device="cuda", dtype=torch.bfloat16).unsqueeze(0)
        vt = torch.tensor(v_np, device="cuda", dtype=torch.bfloat16).unsqueeze(0)
        for _ in range(2):
            _ = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 10 if T <= 4096 else 5
        for _ in range(iters):
            _ = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True)
        torch.cuda.synchronize()
        sdpa_ms = (time.perf_counter() - t0) * 1000 / iters
        del qt, kt, vt
        torch.cuda.empty_cache()

        # Colure Chunkwise WY Tensor-Core DeltaNet
        qc = colure.Tensor.from_numpy(q_np)
        kc = colure.Tensor.from_numpy(k_np)
        vc = colure.Tensor.from_numpy(v_np)
        ac = colure.Tensor.from_numpy(a_np)
        bc = colure.Tensor.from_numpy(b_np)
        with colure.no_grad():
            for _ in range(2):
                _ = colure.householder_deltanet(qc, kc, vc, ac, bc, chunk_size=C, use_wy=True)
            colure.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = colure.householder_deltanet(qc, kc, vc, ac, bc, chunk_size=C, use_wy=True)
            colure.cuda.synchronize()
        wy_ms = (time.perf_counter() - t0) * 1000 / iters
        del qc, kc, vc, ac, bc
        colure.cuda.empty_cache()

        # Colure Block-Tiled FP16 Tensor-Core FlashAttention-2
        q_fa_np = np.ascontiguousarray(q_np.transpose(1, 0, 2).reshape(1, T, BH, D))
        k_fa_np = np.ascontiguousarray(k_np.transpose(1, 0, 2).reshape(1, T, BH, D))
        v_fa_np = np.ascontiguousarray(v_np.transpose(1, 0, 2).reshape(1, T, BH, D))
        qfa = colure.Tensor.from_numpy(q_fa_np)
        kfa = colure.Tensor.from_numpy(k_fa_np)
        vfa = colure.Tensor.from_numpy(v_fa_np)
        fa_iters = 10 if T <= 4096 else 3
        with colure.no_grad():
            for _ in range(2):
                _ = colure.flash_attention(qfa, kfa, vfa, causal=True)
            colure.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(fa_iters):
                _ = colure.flash_attention(qfa, kfa, vfa, causal=True)
            colure.cuda.synchronize()
        fa_ms = (time.perf_counter() - t0) * 1000 / fa_iters
        del qfa, kfa, vfa
        colure.cuda.empty_cache()

        print(
            f"  T={T:5d} [BH={BH},D={D}]: "
            f"PyTorch BF16 SDPA {sdpa_ms:6.2f} ms | "
            f"FlashAttn2 {fa_ms:6.2f} ms | "
            f"WY DeltaNet {wy_ms:6.2f} ms -> WY {sdpa_ms/wy_ms:.2f}x"
        )


def bench_dynamic_jit_fusion():
    print("\n" + "=" * 78)
    print("BENCHMARK 6: Dynamic NVRTC Graph Fusion — Colure JIT vs Eager PyTorch")
    print("=" * 78)
    shape = (16, 512, 1024)
    a_np = np.random.randn(*shape).astype(np.float32)
    b_np = np.random.randn(*shape).astype(np.float32)
    c_np = np.random.randn(*shape).astype(np.float32)
    d_np = np.random.randn(*shape).astype(np.float32)

    at = torch.tensor(a_np, device="cuda")
    bt = torch.tensor(b_np, device="cuda")
    ct = torch.tensor(c_np, device="cuda")
    dt = torch.tensor(d_np, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    for _ in range(5):
        _ = (at + bt) * F.silu(ct) - 0.5 * dt
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        _ = (at + bt) * F.silu(ct) - 0.5 * dt
    torch.cuda.synchronize()
    pt_ms = (time.perf_counter() - t0) * 1000 / 50
    pt_vram = torch.cuda.max_memory_allocated() / 1e6
    del at, bt, ct, dt
    torch.cuda.empty_cache()

    ac = colure.Tensor.from_numpy(a_np)
    bc = colure.Tensor.from_numpy(b_np)
    cc = colure.Tensor.from_numpy(c_np)
    dc = colure.Tensor.from_numpy(d_np)
    colure.cuda.reset_peak_memory_stats()
    expr = "(x0 + x1) * silu(x2) - 0.5f * x3"
    for _ in range(5):
        _ = colure.jit.fused_expr(expr, ac, bc, cc, dc)
    colure.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        _ = colure.jit.fused_expr(expr, ac, bc, cc, dc)
    colure.cuda.synchronize()
    co_ms = (time.perf_counter() - t0) * 1000 / 50
    co_vram = colure.cuda.max_memory_allocated() / 1e6
    print(
        f"  Fused 4-op chain [16,512,1024]: "
        f"PyTorch {pt_ms:6.3f} ms ({pt_vram:5.1f} MB) | "
        f"Colure JIT {co_ms:6.3f} ms ({co_vram:5.1f} MB) -> "
        f"{pt_ms/co_ms:.2f}x faster, {pt_vram/co_vram:.2f}x less VRAM"
    )


def bench_conv2d():
    print("\n" + "=" * 78)
    print("BENCHMARK 7: Native GPU Conv2d (Fwd+Bwd) — [32, 64, 56, 56] -> 128 ch, 3x3")
    print("=" * 78)
    B, Cin, Cout, H, W = 32, 64, 128, 56, 56
    x_np = np.random.randn(B, Cin, H, W).astype(np.float32) * 0.1
    dy_np = np.random.randn(B, Cout, H, W).astype(np.float32) * 0.1

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    pt_conv = nn.Conv2d(Cin, Cout, kernel_size=3, stride=1, padding=1, bias=True).cuda()
    xt = torch.tensor(x_np, device="cuda", requires_grad=True)
    dyt = torch.tensor(dy_np, device="cuda")
    for _ in range(5):
        xt.grad = None
        pt_conv.zero_grad(set_to_none=True)
        pt_conv(xt).backward(dyt)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(20):
        xt.grad = None
        pt_conv.zero_grad(set_to_none=True)
        pt_conv(xt).backward(dyt)
    torch.cuda.synchronize()
    pt_ms = (time.perf_counter() - t0) * 1000 / 20
    pt_vram = torch.cuda.max_memory_allocated() / 1e6
    del pt_conv, xt, dyt
    torch.cuda.empty_cache()

    colure.cuda.empty_cache()
    colure.cuda.reset_peak_memory_stats()
    co_conv = colure.nn.Conv2d(Cin, Cout, kernel_size=3, stride=1, padding=1, bias=True)
    xc = colure.Tensor.from_numpy(x_np, requires_grad=True)
    dyc = colure.Tensor.from_numpy(dy_np)
    for _ in range(5):
        xc.grad = None
        co_conv.weight.grad = None
        co_conv.bias.grad = None
        co_conv(xc).backward(dyc)
    colure.cuda.synchronize()
    colure.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(20):
        xc.grad = None
        co_conv.weight.grad = None
        co_conv.bias.grad = None
        co_conv(xc).backward(dyc)
    colure.cuda.synchronize()
    co_ms = (time.perf_counter() - t0) * 1000 / 20
    co_vram = colure.cuda.max_memory_allocated() / 1e6

    colure.cuda.reset_peak_memory_stats()
    for _ in range(5):
        xc.grad = None
        co_conv.weight.grad = None
        co_conv.bias.grad = None
        with colure.amp.autocast(True):
            co_conv(xc).backward(dyc)
    colure.cuda.synchronize()
    colure.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(20):
        xc.grad = None
        co_conv.weight.grad = None
        co_conv.bias.grad = None
        with colure.amp.autocast(True):
            co_conv(xc).backward(dyc)
    colure.cuda.synchronize()
    amp_ms = (time.perf_counter() - t0) * 1000 / 20
    amp_vram = colure.cuda.max_memory_allocated() / 1e6

    print(f"  PyTorch Conv2d (TF32):    {pt_ms:6.2f} ms | Peak VRAM: {pt_vram:6.1f} MB")
    print(f"  Colure Conv2d (TF32):     {co_ms:6.2f} ms | Peak VRAM: {co_vram:6.1f} MB  ({pt_ms/co_ms:.2f}x speed, {pt_vram/co_vram:.2f}x less VRAM)")
    print(f"  Colure Conv2d (FP16 AMP): {amp_ms:6.2f} ms | Peak VRAM: {amp_vram:6.1f} MB  ({pt_ms/amp_ms:.2f}x speed, {pt_vram/amp_vram:.2f}x less VRAM)")


def bench_triple_backend():
    print("\n" + "=" * 78)
    print("BENCHMARK 8: Triple-Backend Parity (CUDA vs WGPU Vulkan/DX12 vs 24-Thread CPU)")
    print("=" * 78)
    B, T, D = 8, 512, 1024
    H = 2816
    x_np = np.random.randn(B, T, D).astype(np.float32)
    w_np = np.ones(D, dtype=np.float32)
    g_np = np.random.randn(B, T, H).astype(np.float32)
    u_np = np.random.randn(B, T, H).astype(np.float32)

    backends = ["cuda"]
    if colure._core.lib.colure_has_wgpu():
        backends.append("wgpu")
    backends.append("cpu")

    rms_ref = None
    swi_ref = None
    try:
        for dev in backends:
            colure.set_device(dev)
            info = colure.cuda.device_info()
            xc = colure.Tensor.from_numpy(x_np)
            wc = colure.Tensor.from_numpy(w_np)
            gc_t = colure.Tensor.from_numpy(g_np)
            uc_t = colure.Tensor.from_numpy(u_np)
            iters = 30 if dev == "cuda" else 3
            with colure.no_grad():
                _ = colure.rmsnorm(xc, wc)
                colure.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(iters):
                    yr = colure.rmsnorm(xc, wc)
                colure.cuda.synchronize()
                rms_ms = (time.perf_counter() - t0) * 1000 / iters
                yr_np = yr.numpy()

                _ = colure.swiglu(gc_t, uc_t)
                colure.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(iters):
                    ys = colure.swiglu(gc_t, uc_t)
                colure.cuda.synchronize()
                swi_ms = (time.perf_counter() - t0) * 1000 / iters
                ys_np = ys.numpy()

            if rms_ref is None:
                rms_ref, swi_ref = yr_np, ys_np
                diff_str = "ref"
            else:
                dr = float(np.max(np.abs(yr_np - rms_ref)))
                ds = float(np.max(np.abs(ys_np - swi_ref)))
                diff_str = f"max_diff rms={dr:.2e}, swi={ds:.2e}"
            print(
                f"  {dev.upper():<5s} | RMSNorm {rms_ms:7.3f} ms | SwiGLU {swi_ms:7.3f} ms | "
                f"{diff_str} | {info['name']}"
            )
    finally:
        colure.set_device("cuda")


if __name__ == "__main__":
    info = colure.cuda.device_info()
    print(f"GPU: {info['name']} | Compute Capability {info['compute_capability'][0]}.{info['compute_capability'][1]} | {info['sm_count']} SMs")
    bench_fused_ops()
    bench_llm_training()
    bench_quantized_decode()
    bench_householder_deltanet()
    bench_long_context_wy_vs_sdpa()
    bench_dynamic_jit_fusion()
    bench_conv2d()
    bench_triple_backend()
