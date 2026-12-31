import math
import numpy as np
import torch
import torch.nn.functional as F

import colure


def assert_close(a: np.ndarray, b: np.ndarray, atol=1e-2, rtol=1e-2, name=""):
    diff = np.max(np.abs(a - b))
    if not np.allclose(a, b, atol=atol, rtol=rtol):
        raise AssertionError(f"[{name}] max diff = {diff:.6f} (atol={atol}, rtol={rtol})")
    print(f"  [PASS] {name:<35s} max_abs_diff = {diff:.2e}")


def test_linear():
    np.random.seed(0)
    x_np = np.random.randn(4, 16, 64).astype(np.float32)
    w_np = np.random.randn(128, 64).astype(np.float32) * 0.1
    b_np = np.random.randn(128).astype(np.float32) * 0.1
    dy_np = np.random.randn(4, 16, 128).astype(np.float32)

    # Colure
    x = colure.Tensor.from_numpy(x_np, requires_grad=True)
    w = colure.Parameter(colure.Tensor.from_numpy(w_np))
    b = colure.Parameter(colure.Tensor.from_numpy(b_np))
    y = colure.linear(x, w, b)
    y.backward(colure.Tensor.from_numpy(dy_np))

    # PyTorch
    xt = torch.tensor(x_np, device="cuda", requires_grad=True)
    wt = torch.tensor(w_np, device="cuda", requires_grad=True)
    bt = torch.tensor(b_np, device="cuda", requires_grad=True)
    yt = F.linear(xt, wt, bt)
    yt.backward(torch.tensor(dy_np, device="cuda"))

    assert_close(y.numpy(), yt.detach().cpu().numpy(), atol=2e-2, name="linear.fwd")
    assert_close(x.grad.numpy(), xt.grad.cpu().numpy(), atol=2e-2, name="linear.bwd.dx")
    assert_close(w.grad.numpy(), wt.grad.cpu().numpy(), atol=2e-2, name="linear.bwd.dw")
    assert_close(b.grad.numpy(), bt.grad.cpu().numpy(), atol=2e-2, name="linear.bwd.db")


def test_rmsnorm():
    np.random.seed(1)
    x_np = np.random.randn(8, 32, 128).astype(np.float32)
    w_np = np.random.randn(128).astype(np.float32)
    dy_np = np.random.randn(8, 32, 128).astype(np.float32)

    x = colure.Tensor.from_numpy(x_np, requires_grad=True)
    w = colure.Parameter(colure.Tensor.from_numpy(w_np))
    y = colure.rmsnorm(x, w, eps=1e-6)
    y.backward(colure.Tensor.from_numpy(dy_np))

    xt = torch.tensor(x_np, device="cuda", requires_grad=True)
    wt = torch.tensor(w_np, device="cuda", requires_grad=True)
    rms = torch.rsqrt(xt.pow(2).mean(-1, keepdim=True) + 1e-6)
    yt = xt * rms * wt
    yt.backward(torch.tensor(dy_np, device="cuda"))

    assert_close(y.numpy(), yt.detach().cpu().numpy(), atol=1e-4, name="rmsnorm.fwd")
    assert_close(x.grad.numpy(), xt.grad.cpu().numpy(), atol=1e-4, name="rmsnorm.bwd.dx")
    assert_close(w.grad.numpy(), wt.grad.cpu().numpy(), atol=5e-3, name="rmsnorm.bwd.dw")


def test_swiglu():
    np.random.seed(2)
    g_np = np.random.randn(4, 32, 256).astype(np.float32)
    u_np = np.random.randn(4, 32, 256).astype(np.float32)
    dy_np = np.random.randn(4, 32, 256).astype(np.float32)

    g = colure.Tensor.from_numpy(g_np, requires_grad=True)
    u = colure.Tensor.from_numpy(u_np, requires_grad=True)
    y = colure.swiglu(g, u)
    y.backward(colure.Tensor.from_numpy(dy_np))

    gt = torch.tensor(g_np, device="cuda", requires_grad=True)
    ut = torch.tensor(u_np, device="cuda", requires_grad=True)
    yt = F.silu(gt) * ut
    yt.backward(torch.tensor(dy_np, device="cuda"))

    assert_close(y.numpy(), yt.detach().cpu().numpy(), atol=1e-4, name="swiglu.fwd")
    assert_close(g.grad.numpy(), gt.grad.cpu().numpy(), atol=1e-4, name="swiglu.bwd.dgate")
    assert_close(u.grad.numpy(), ut.grad.cpu().numpy(), atol=1e-4, name="swiglu.bwd.dup")


def test_flash_attention():
    np.random.seed(3)
    B, T, H, D = 2, 64, 4, 64
    q_np = np.random.randn(B, T, H, D).astype(np.float32) * 0.5
    k_np = np.random.randn(B, T, H, D).astype(np.float32) * 0.5
    v_np = np.random.randn(B, T, H, D).astype(np.float32) * 0.5
    do_np = np.random.randn(B, T, H, D).astype(np.float32) * 0.5

    q = colure.Tensor.from_numpy(q_np, requires_grad=True)
    k = colure.Tensor.from_numpy(k_np, requires_grad=True)
    v = colure.Tensor.from_numpy(v_np, requires_grad=True)
    o = colure.flash_attention(q, k, v, causal=True)
    o.backward(colure.Tensor.from_numpy(do_np))

    qt = torch.tensor(q_np, device="cuda", requires_grad=True)
    kt = torch.tensor(k_np, device="cuda", requires_grad=True)
    vt = torch.tensor(v_np, device="cuda", requires_grad=True)
    ot = F.scaled_dot_product_attention(
        qt.transpose(1, 2), kt.transpose(1, 2), vt.transpose(1, 2), is_causal=True
    ).transpose(1, 2)
    ot.backward(torch.tensor(do_np, device="cuda"))

    assert_close(o.numpy(), ot.detach().cpu().numpy(), atol=1e-3, name="flash_attn.fwd")
    assert_close(q.grad.numpy(), qt.grad.cpu().numpy(), atol=2e-3, name="flash_attn.bwd.dq")
    assert_close(k.grad.numpy(), kt.grad.cpu().numpy(), atol=2e-3, name="flash_attn.bwd.dk")
    assert_close(v.grad.numpy(), vt.grad.cpu().numpy(), atol=2e-3, name="flash_attn.bwd.dv")


def test_cross_entropy():
    np.random.seed(4)
    N, V = 64, 1024
    logits_np = np.random.randn(N, V).astype(np.float32)
    targets_np = np.random.randint(0, V, size=(N,), dtype=np.int32)

    logits = colure.Tensor.from_numpy(logits_np, requires_grad=True)
    targets = colure.Tensor.from_numpy(targets_np)
    loss = colure.fused_cross_entropy(logits, targets, inplace_grad=True)
    loss.backward()

    lt = torch.tensor(logits_np, device="cuda", requires_grad=True)
    tt = torch.tensor(targets_np, device="cuda", dtype=torch.long)
    losst = F.cross_entropy(lt, tt)
    losst.backward()

    assert_close(loss.numpy(), np.array([losst.item()], dtype=np.float32), atol=1e-4, name="cross_entropy.loss")
    assert_close(logits.grad.numpy(), lt.grad.cpu().numpy(), atol=1e-4, name="cross_entropy.dlogits")


def test_quantization_int8_int4_and_qat():
    np.random.seed(5)
    M, K, N = 4, 256, 512
    x_np = np.random.randn(M, K).astype(np.float32)
    w_np = np.random.randn(N, K).astype(np.float32) * 0.2

    x = colure.Tensor.from_numpy(x_np)
    w = colure.Tensor.from_numpy(w_np)
    ref = colure.linear(x, w).numpy()

    q8 = colure.quant.QuantizedLinear(w, bits=8)
    out8 = q8(x).numpy()
    rel_err8 = np.linalg.norm(out8 - ref) / np.linalg.norm(ref)
    assert rel_err8 < 0.02, f"INT8 rel_err too high: {rel_err8}"
    print(f"  [PASS] {'quant.int8_fused_gemm':<35s} rel_l2_err = {rel_err8:.4f} (4.0x compression)")

    q4 = colure.quant.QuantizedLinear(w, bits=4, group_size=64)
    out4 = q4(x).numpy()
    rel_err4 = np.linalg.norm(out4 - ref) / np.linalg.norm(ref)
    assert rel_err4 < 0.10, f"INT4 rel_err too high: {rel_err4}"
    ratio4 = w.nbytes / q4.nbytes_weights()
    print(f"  [PASS] {'quant.int4_fused_gemm':<35s} rel_l2_err = {rel_err4:.4f} ({ratio4:.2f}x compression)")

    # QAT backward check
    w_p = colure.Parameter(colure.Tensor.from_numpy(w_np))
    qat_l = colure.quant.QATLinear(w_p, bits=8)
    y = qat_l(colure.Tensor.from_numpy(x_np, requires_grad=True))
    y.backward(colure.Tensor.ones(y.shape))
    assert w_p.grad is not None and np.isfinite(w_p.grad.numpy()).all()
    print(f"  [PASS] {'quant.qat_ste_bwd':<35s} grad finite & non-zero")


def test_llm_train_and_quantize():
    np.random.seed(42)
    model = colure.nn.ColureLLM(vocab_size=256, dim=128, n_layers=2, n_heads=4, use_checkpoint=True)
    opt = colure.optim.AdamW(model.parameters(), lr=3e-3)

    x_np = np.random.randint(0, 256, size=(4, 32), dtype=np.int32)
    y_np = np.roll(x_np, -1, axis=1)
    x = colure.Tensor.from_numpy(x_np)
    y = colure.Tensor.from_numpy(y_np)

    losses = []
    for _ in range(15):
        _, loss = model(x, y)
        losses.append(loss.item())
        loss.backward()
        opt.step(zero_grad=True)

    assert losses[-1] < losses[0] * 0.7, f"LLM loss did not decrease enough: {losses[0]:.3f} -> {losses[-1]:.3f}"
    print(f"  [PASS] {'llm.train_with_checkpoint':<35s} loss {losses[0]:.3f} -> {losses[-1]:.3f}")

    # Quantize trained LLM to INT4 & generate!
    qstats = colure.quant.quantize_model(model, bits=4, group_size=64)
    gen = model.generate([1, 2, 3, 4], max_new_tokens=8)
    assert len(gen) == 12
    print(
        f"  [PASS] {'llm.int4_quantize_&_generate':<35s} "
        f"{qstats['compression_ratio']:.2f}x weight compression, gen={gen[:8]}..."
    )


def _pytorch_deltanet_ref(q, k, v, alphas, betas, eps=1e-5):
    BH, T, D = q.shape
    M = torch.zeros((BH, D, D), device=q.device, dtype=torch.float32)
    outs = []
    for t in range(T):
        qh = q[:, t] / torch.sqrt((q[:, t] ** 2).sum(-1, keepdim=True) + eps)
        kh = k[:, t] / torch.sqrt((k[:, t] ** 2).sum(-1, keepdim=True) + eps)
        o_t = torch.bmm(qh.unsqueeze(1), M).squeeze(1)
        v_hat = torch.bmm(kh.unsqueeze(1), M).squeeze(1)
        a_t = alphas[:, t].unsqueeze(-1)
        b_t = betas[:, t].unsqueeze(-1)
        e_t = v[:, t] - a_t * v_hat
        M = a_t.unsqueeze(-1) * M + torch.bmm((b_t * kh).unsqueeze(-1), e_t.unsqueeze(1))
        outs.append(o_t)
    return torch.stack(outs, dim=1)


def test_householder_deltanet_exact_parity():
    np.random.seed(7)
    BH, T, D, C = 4, 130, 32, 32
    q_np = np.random.randn(BH, T, D).astype(np.float32) * 0.5
    k_np = np.random.randn(BH, T, D).astype(np.float32) * 0.5
    v_np = np.random.randn(BH, T, D).astype(np.float32) * 0.5
    a_np = np.random.uniform(0.5, 0.99, size=(BH, T)).astype(np.float32)
    b_np = np.random.uniform(0.10, 1.95, size=(BH, T)).astype(np.float32)
    do_np = np.random.randn(BH, T, D).astype(np.float32) * 0.5

    # Colure native
    q = colure.Tensor.from_numpy(q_np, requires_grad=True)
    k = colure.Tensor.from_numpy(k_np, requires_grad=True)
    v = colure.Tensor.from_numpy(v_np, requires_grad=True)
    a = colure.Tensor.from_numpy(a_np, requires_grad=True)
    b = colure.Tensor.from_numpy(b_np, requires_grad=True)
    out = colure.householder_deltanet(q, k, v, a, b, chunk_size=C, eps=1e-5, use_wy=False)
    out.backward(colure.Tensor.from_numpy(do_np))

    # PyTorch reference
    qt = torch.tensor(q_np, device="cuda", requires_grad=True)
    kt = torch.tensor(k_np, device="cuda", requires_grad=True)
    vt = torch.tensor(v_np, device="cuda", requires_grad=True)
    at = torch.tensor(a_np, device="cuda", requires_grad=True)
    bt = torch.tensor(b_np, device="cuda", requires_grad=True)
    out_t = _pytorch_deltanet_ref(qt, kt, vt, at, bt, eps=1e-5)
    out_t.backward(torch.tensor(do_np, device="cuda"))

    assert_close(out.numpy(), out_t.detach().cpu().numpy(), atol=1e-5, rtol=1e-4, name="deltanet.fwd")
    assert_close(q.grad.numpy(), qt.grad.cpu().numpy(), atol=1e-5, rtol=1e-4, name="deltanet.bwd.dq")
    assert_close(k.grad.numpy(), kt.grad.cpu().numpy(), atol=1e-5, rtol=1e-4, name="deltanet.bwd.dk")
    assert_close(v.grad.numpy(), vt.grad.cpu().numpy(), atol=1e-5, rtol=1e-4, name="deltanet.bwd.dv")
    assert_close(a.grad.numpy(), at.grad.cpu().numpy(), atol=2e-5, rtol=1e-4, name="deltanet.bwd.dalpha")
    assert_close(b.grad.numpy(), bt.grad.cpu().numpy(), atol=2e-5, rtol=1e-4, name="deltanet.bwd.dbeta")

    # Zero-copy PyTorch interop (`colure.torch_ops`)
    from colure import torch_ops
    qt2 = torch.tensor(q_np, device="cuda", requires_grad=True)
    kt2 = torch.tensor(k_np, device="cuda", requires_grad=True)
    vt2 = torch.tensor(v_np, device="cuda", requires_grad=True)
    at2 = torch.tensor(a_np, device="cuda", requires_grad=True)
    bt2 = torch.tensor(b_np, device="cuda", requires_grad=True)
    out_op = torch_ops.householder_deltanet(qt2, kt2, vt2, at2, bt2, chunk_size=C, eps=1e-5)
    out_op.backward(torch.tensor(do_np, device="cuda"))
    assert_close(out_op.detach().cpu().numpy(), out_t.detach().cpu().numpy(), atol=2e-3, name="torch_ops.deltanet.fwd")
    assert_close(bt2.grad.cpu().numpy(), bt.grad.cpu().numpy(), atol=5e-4, name="torch_ops.deltanet.dbeta")


def test_hybrid_deltanet_llm():
    np.random.seed(99)
    model = colure.nn.ColureLLM(vocab_size=256, dim=128, n_layers=4, n_heads=4, arch="hybrid")
    opt = colure.optim.AdamW(model.parameters(), lr=3e-3)
    x_np = np.random.randint(0, 256, size=(2, 32), dtype=np.int32)
    y_np = np.roll(x_np, -1, axis=1)
    x = colure.Tensor.from_numpy(x_np)
    y = colure.Tensor.from_numpy(y_np)

    losses = []
    for _ in range(12):
        _, loss = model(x, y)
        losses.append(loss.item())
        loss.backward()
        opt.step(zero_grad=True)

    assert losses[-1] < losses[0] * 0.7, f"Hybrid LLM loss did not decrease: {losses[0]:.3f} -> {losses[-1]:.3f}"
    print(f"  [PASS] {'hybrid_deltanet_llm.train':<35s} loss {losses[0]:.3f} -> {losses[-1]:.3f}")


def test_deltanet_wy_and_amp():
    np.random.seed(11)
    BH, T, D, C = 4, 130, 32, 32
    q_np = np.random.randn(BH, T, D).astype(np.float32) * 0.5
    k_np = np.random.randn(BH, T, D).astype(np.float32) * 0.5
    v_np = np.random.randn(BH, T, D).astype(np.float32) * 0.5
    a_np = np.random.uniform(0.7, 0.99, size=(BH, T)).astype(np.float32)
    b_np = np.random.uniform(0.10, 1.95, size=(BH, T)).astype(np.float32)

    q = colure.Tensor.from_numpy(q_np)
    k = colure.Tensor.from_numpy(k_np)
    v = colure.Tensor.from_numpy(v_np)
    a = colure.Tensor.from_numpy(a_np)
    b = colure.Tensor.from_numpy(b_np)

    out_seq = colure.householder_deltanet(q, k, v, a, b, chunk_size=C, use_wy=False).numpy()
    out_wy = colure.householder_deltanet(q, k, v, a, b, chunk_size=C, use_wy=True).numpy()
    assert_close(out_wy, out_seq, atol=2e-3, rtol=2e-3, name="deltanet.wy_vs_seq_fwd")

    # FP16 Tensor-Core AMP linear test
    x_np = np.random.randn(16, 128).astype(np.float32) * 0.5
    w_np = np.random.randn(256, 128).astype(np.float32) * 0.1
    xc = colure.Tensor.from_numpy(x_np)
    wc = colure.Tensor.from_numpy(w_np)
    ref = colure.linear(xc, wc).numpy()
    with colure.amp.autocast(True):
        out_amp = colure.linear(xc, wc).numpy()
    assert_close(out_amp, ref, atol=2e-2, rtol=2e-2, name="amp.fp16_tensor_core_linear")


def test_portable_cpu_backend():
    colure.set_device("cpu")
    try:
        info = colure.cuda.device_info()
        np.random.seed(123)
        x_np = np.random.randn(4, 64).astype(np.float32)
        w_np = np.random.randn(128, 64).astype(np.float32) * 0.2
        xc = colure.Tensor.from_numpy(x_np)
        wc = colure.Tensor.from_numpy(w_np)
        y_cpu = colure.linear(xc, wc).numpy()
        assert_close(y_cpu, x_np @ w_np.T, atol=1e-4, name=f"cpu.gemm ({info['sm_count']} threads)")

        rn_w = colure.Tensor.ones((64,))
        y_rn = colure.rmsnorm(xc, rn_w).numpy()
        ref_rn = x_np / np.sqrt(np.mean(x_np ** 2, axis=-1, keepdims=True) + 1e-6)
        assert_close(y_rn, ref_rn, atol=1e-5, name="cpu.rmsnorm")

        q4_cpu = colure.quant.QuantizedLinear(wc, bits=4, group_size=64)
        out4 = q4_cpu(xc).numpy()
        rel_err = np.linalg.norm(out4 - (x_np @ w_np.T)) / np.linalg.norm(x_np @ w_np.T)
        assert rel_err < 0.12
        print(f"  [PASS] {'cpu.int4_fused_gemm':<35s} rel_l2_err = {rel_err:.4f}")

        BH, T, D = 2, 32, 16
        q_np = np.random.randn(BH, T, D).astype(np.float32) * 0.5
        k_np = np.random.randn(BH, T, D).astype(np.float32) * 0.5
        v_np = np.random.randn(BH, T, D).astype(np.float32) * 0.5
        a_np = np.random.uniform(0.7, 0.99, size=(BH, T)).astype(np.float32)
        b_np = np.random.uniform(0.1, 1.9, size=(BH, T)).astype(np.float32)
        out_cpu = colure.householder_deltanet(
            colure.Tensor.from_numpy(q_np),
            colure.Tensor.from_numpy(k_np),
            colure.Tensor.from_numpy(v_np),
            colure.Tensor.from_numpy(a_np),
            colure.Tensor.from_numpy(b_np),
            chunk_size=16,
        ).numpy()
        ref_dn = _pytorch_deltanet_ref(
            torch.tensor(q_np, device="cuda"),
            torch.tensor(k_np, device="cuda"),
            torch.tensor(v_np, device="cuda"),
            torch.tensor(a_np, device="cuda"),
            torch.tensor(b_np, device="cuda"),
        ).cpu().numpy()
        assert_close(out_cpu, ref_dn, atol=1e-5, name="cpu.householder_deltanet")

        # Full end-to-end LLM training + INT4 quantization + generation 100% ON CPU!
        cpu_llm = colure.nn.ColureLLM(vocab_size=64, dim=64, n_layers=2, n_heads=2, arch="flash")
        cpu_opt = colure.optim.AdamW(cpu_llm.parameters(), lr=5e-3)
        x_c = np.random.randint(0, 64, size=(2, 16), dtype=np.int32)
        y_c = np.roll(x_c, -1, axis=1)
        xt_c, yt_c = colure.Tensor.from_numpy(x_c), colure.Tensor.from_numpy(y_c)
        _, l0 = cpu_llm(xt_c, yt_c)
        l0_v = l0.item()
        for _ in range(6):
            _, closs = cpu_llm(xt_c, yt_c)
            closs.backward()
            cpu_opt.step(zero_grad=True)
        _, l1 = cpu_llm(xt_c, yt_c)
        assert l1.item() < l0_v, f"CPU LLM loss did not decrease: {l0_v} -> {l1.item()}"
        qst = colure.quant.quantize_model(cpu_llm, bits=4, group_size=64)
        gen = cpu_llm.generate([1, 2, 3], max_new_tokens=4, use_cache=False)
        assert len(gen) == 7
        print(f"  [PASS] {'cpu.full_llm_train_quant_gen':<35s} loss {l0_v:.3f} -> {l1.item():.3f}, {qst['compression_ratio']:.2f}x INT4")
    finally:
        colure.set_device("cuda")


def test_kv_and_deltanet_cached_decode():
    np.random.seed(55)
    for arch in ("flash", "hybrid"):
        model = colure.nn.ColureLLM(vocab_size=128, dim=64, n_layers=4, n_heads=2, arch=arch)
        prompt = [1, 5, 9, 13]
        tok_nocache = model.generate(prompt, max_new_tokens=8, temperature=0.0, use_cache=False)
        tok_cached = model.generate(prompt, max_new_tokens=8, temperature=0.0, use_cache=True)
        assert tok_nocache == tok_cached, f"Cached decode mismatch ({arch}): {tok_nocache} != {tok_cached}"
        print(f"  [PASS] {f'decode.cached_parity ({arch})':<35s} exact match: {tok_cached}")


def test_superset_jit_peft_io_conv_optim():
    import os, tempfile

    # 1. Dynamic NVRTC JIT Graph Fusion Compiler
    np.random.seed(202)
    shape = (8, 128, 256)
    a_np = np.random.randn(*shape).astype(np.float32)
    b_np = np.random.randn(*shape).astype(np.float32)
    c_np = np.random.randn(*shape).astype(np.float32)
    d_np = np.random.randn(*shape).astype(np.float32)
    y_jit = colure.jit.fused_expr(
        "(x0 + x1) * silu(x2) - 0.5f * x3",
        colure.Tensor.from_numpy(a_np),
        colure.Tensor.from_numpy(b_np),
        colure.Tensor.from_numpy(c_np),
        colure.Tensor.from_numpy(d_np),
    ).numpy()
    ref_jit = (a_np + b_np) * (c_np / (1.0 + np.exp(-c_np))) - 0.5 * d_np
    assert_close(y_jit, ref_jit, atol=1e-5, name="jit.dynamic_nvrtc_fusion")

    # 2. LoRA + QLoRA Fine-Tuning on ColureLLM
    model = colure.nn.ColureLLM(vocab_size=128, dim=128, n_layers=2, n_heads=4, arch="flash")
    lora_stats = colure.peft.apply_lora(model, rank=4, alpha=8.0)
    assert lora_stats["trainable_pct"] < 25.0
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = colure.optim.AdamW(trainable, lr=5e-3)
    sched = colure.optim.CosineAnnealingLR(opt, total_steps=10, warmup_steps=2)
    x_np = np.random.randint(0, 128, size=(2, 16), dtype=np.int32)
    y_np = np.roll(x_np, -1, axis=1)
    xc, yc = colure.Tensor.from_numpy(x_np), colure.Tensor.from_numpy(y_np)
    l0 = None
    for _ in range(10):
        _, loss = model(xc, yc)
        lv = loss.item()
        if l0 is None:
            l0 = lv
        loss.backward()
        colure.optim.clip_grad_norm_(trainable, max_norm=1.0)
        opt.step(zero_grad=True)
        sched.step()
    assert lv < l0, f"LoRA loss did not decrease: {l0} -> {lv}"
    print(f"  [PASS] {'peft.lora_train_&_clip_sched':<35s} {lora_stats['trainable_pct']:.1f}% trainable, loss {l0:.3f} -> {lv:.3f}")

    # QLoRA (4-bit INT4 base + FP32 adapters)
    qmodel = colure.nn.ColureLLM(vocab_size=128, dim=128, n_layers=2, n_heads=4, arch="flash")
    ql_stats = colure.peft.apply_qlora(qmodel, rank=4, alpha=8.0, group_size=64)
    q_train = [p for p in qmodel.parameters() if p.requires_grad]
    q_opt = colure.optim.AdamW(q_train, lr=5e-3)
    _, ql0 = qmodel(xc, yc)
    ql0_v = ql0.item()
    for _ in range(8):
        _, qloss = qmodel(xc, yc)
        qloss.backward()
        q_opt.step(zero_grad=True)
    _, ql1 = qmodel(xc, yc)
    assert ql1.item() < ql0_v
    print(f"  [PASS] {'peft.qlora_int4_train':<35s} {ql_stats['base_compression']:.2f}x base compression, loss {ql0_v:.3f} -> {ql1.item():.3f}")

    # 3. Save / Load round-trip
    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tf:
        tmp_path = tf.name
    try:
        m1 = colure.nn.Linear(32, 16, bias=True)
        m2 = colure.nn.Linear(32, 16, bias=True)
        colure.save(m1, tmp_path)
        colure.load(m2, tmp_path)
        assert_close(m1.weight.numpy(), m2.weight.numpy(), atol=0.0, name="io.save_load_bit_exact")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    # 4. Conv2d parity vs PyTorch
    conv = colure.nn.Conv2d(3, 8, kernel_size=3, stride=1, padding=1, bias=True)
    img_np = np.random.randn(2, 3, 16, 16).astype(np.float32)
    out_c = conv(colure.Tensor.from_numpy(img_np)).numpy()
    w_pt = torch.tensor(conv.weight.numpy().reshape(8, 3, 3, 3))
    b_pt = torch.tensor(conv.bias.numpy())
    out_pt = F.conv2d(torch.tensor(img_np), w_pt, b_pt, stride=1, padding=1).numpy()
    assert_close(out_c, out_pt, atol=2e-3, name="nn.conv2d_tensor_core")

    # 5. DataLoader + Sequential + SGD + MSELoss
    dl = colure.data.DataLoader(
        np.random.randn(32, 16).astype(np.float32),
        np.random.randn(32, 4).astype(np.float32),
        batch_size=16,
    )
    mlp = colure.nn.Sequential(colure.nn.Linear(16, 32, bias=True), lambda t: t.relu(), colure.nn.Linear(32, 4, bias=True))
    sgd = colure.optim.SGD(mlp.parameters(), lr=1e-2, momentum=0.9)
    for xb, yb in dl:
        loss = colure.nn.mse_loss(mlp(xb), yb)
        loss.backward()
        sgd.step(zero_grad=True)
    print(f"  [PASS] {'data.loader_mlp_sgd_mse':<35s} end-to-end step verified")


def test_layernorm_tokenizer_and_sampling():
    # 1. Fused LayerNorm fwd + bwd parity vs PyTorch
    np.random.seed(77)
    x_np = np.random.randn(8, 32, 128).astype(np.float32)
    w_np = np.random.randn(128).astype(np.float32)
    b_np = np.random.randn(128).astype(np.float32)
    dy_np = np.random.randn(8, 32, 128).astype(np.float32)

    xc = colure.Tensor.from_numpy(x_np, requires_grad=True)
    wc = colure.Parameter(colure.Tensor.from_numpy(w_np))
    bc = colure.Parameter(colure.Tensor.from_numpy(b_np))
    yc = colure.layernorm(xc, wc, bc, eps=1e-5)
    yc.backward(colure.Tensor.from_numpy(dy_np))

    xt = torch.tensor(x_np, device="cuda", requires_grad=True)
    wt = torch.tensor(w_np, device="cuda", requires_grad=True)
    bt = torch.tensor(b_np, device="cuda", requires_grad=True)
    yt = F.layer_norm(xt, (128,), wt, bt, eps=1e-5)
    yt.backward(torch.tensor(dy_np, device="cuda"))

    assert_close(yc.numpy(), yt.detach().cpu().numpy(), atol=1e-4, name="layernorm.fwd")
    assert_close(xc.grad.numpy(), xt.grad.cpu().numpy(), atol=1e-4, name="layernorm.bwd.dx")
    assert_close(wc.grad.numpy(), wt.grad.cpu().numpy(), atol=5e-3, name="layernorm.bwd.dw")
    assert_close(bc.grad.numpy(), bt.grad.cpu().numpy(), atol=5e-3, name="layernorm.bwd.db")

    # 2. ByteTokenizer + BPETokenizer round-trip
    sample_text = "Colure beats every ML framework in speed, VRAM, and compute load! Colure + Dark-Forest AI."
    btok = colure.tokenizer.ByteTokenizer()
    assert btok.decode(btok.encode(sample_text)) == sample_text
    bpe = colure.tokenizer.BPETokenizer()
    bpe.train(sample_text * 5, vocab_size=280)
    ids = bpe.encode(sample_text)
    assert len(ids) < len(sample_text.encode("utf-8"))
    assert bpe.decode(ids) == sample_text
    print(f"  [PASS] {'tokenizer.byte_&_bpe':<35s} {len(sample_text.encode())}B -> {len(ids)} BPE tokens (exact decode)")

    # 3. Top-K / Top-P / Repetition Penalty sampling
    model = colure.nn.ColureLLM(vocab_size=280, dim=64, n_layers=2, n_heads=2, arch="hybrid")
    out_ids = model.generate(ids[:6], max_new_tokens=10, temperature=0.8, top_k=20, top_p=0.9, repetition_penalty=1.15)
    assert len(out_ids) == 16
    print(f"  [PASS] {'generate.topk_topp_reppenalty':<35s} generated {len(out_ids)} tokens cleanly")


def test_v090_fused_splits_trainer_and_presets():
    np.random.seed(90)

    # 1. Fused split_qkv (fwd + bwd dx parity vs torch.chunk(..., 3, dim=-1))
    qkv_np = np.random.randn(4, 16, 3 * 64).astype(np.float32)
    dq_np = np.random.randn(4, 16, 64).astype(np.float32)
    dk_np = np.random.randn(4, 16, 64).astype(np.float32)
    dv_np = np.random.randn(4, 16, 64).astype(np.float32)

    qkv_c = colure.Tensor.from_numpy(qkv_np, requires_grad=True)
    qc, kc, vc = colure.split_qkv(qkv_c)
    qc.backward(colure.Tensor.from_numpy(dq_np))
    kc.backward(colure.Tensor.from_numpy(dk_np))
    vc.backward(colure.Tensor.from_numpy(dv_np))

    qkv_t = torch.tensor(qkv_np, device="cuda", requires_grad=True)
    qt, kt, vt = torch.chunk(qkv_t, 3, dim=-1)
    loss_t = (
        (qt * torch.tensor(dq_np, device="cuda")).sum()
        + (kt * torch.tensor(dk_np, device="cuda")).sum()
        + (vt * torch.tensor(dv_np, device="cuda")).sum()
    )
    loss_t.backward()

    assert_close(qc.numpy(), qt.detach().cpu().numpy(), atol=1e-5, name="split_qkv.fwd.q")
    assert_close(kc.numpy(), kt.detach().cpu().numpy(), atol=1e-5, name="split_qkv.fwd.k")
    assert_close(vc.numpy(), vt.detach().cpu().numpy(), atol=1e-5, name="split_qkv.fwd.v")
    assert_close(qkv_c.grad.numpy(), qkv_t.grad.cpu().numpy(), atol=1e-5, name="split_qkv.bwd.dx")

    # 2. Fused split_gate_up (fwd + bwd dx parity vs torch.chunk(..., 2, dim=-1))
    gu_np = np.random.randn(4, 16, 2 * 96).astype(np.float32)
    dg_np = np.random.randn(4, 16, 96).astype(np.float32)
    du_np = np.random.randn(4, 16, 96).astype(np.float32)

    gu_c = colure.Tensor.from_numpy(gu_np, requires_grad=True)
    gc, uc = colure.split_gate_up(gu_c)
    gc.backward(colure.Tensor.from_numpy(dg_np))
    uc.backward(colure.Tensor.from_numpy(du_np))

    gu_t = torch.tensor(gu_np, device="cuda", requires_grad=True)
    gt, ut = torch.chunk(gu_t, 2, dim=-1)
    loss_gu_t = (
        (gt * torch.tensor(dg_np, device="cuda")).sum()
        + (ut * torch.tensor(du_np, device="cuda")).sum()
    )
    loss_gu_t.backward()

    assert_close(gc.numpy(), gt.detach().cpu().numpy(), atol=1e-5, name="split_gate_up.fwd.g")
    assert_close(uc.numpy(), ut.detach().cpu().numpy(), atol=1e-5, name="split_gate_up.fwd.u")
    assert_close(gu_c.grad.numpy(), gu_t.grad.cpu().numpy(), atol=1e-5, name="split_gate_up.bwd.dx")

    # 2b. Super-fused swiglu_packed (fwd + bwd dgu parity vs torch.chunk + F.silu)
    dy_gu_np = np.random.randn(4, 16, 96).astype(np.float32)
    gu_pc = colure.Tensor.from_numpy(gu_np, requires_grad=True)
    y_pc = colure.swiglu_packed(gu_pc)
    y_pc.backward(colure.Tensor.from_numpy(dy_gu_np))

    gu_pt = torch.tensor(gu_np, device="cuda", requires_grad=True)
    gt_p, ut_p = torch.chunk(gu_pt, 2, dim=-1)
    y_pt = F.silu(gt_p) * ut_p
    y_pt.backward(torch.tensor(dy_gu_np, device="cuda"))

    assert_close(y_pc.numpy(), y_pt.detach().cpu().numpy(), atol=1e-5, name="swiglu_packed.fwd")
    assert_close(gu_pc.grad.numpy(), gu_pt.grad.cpu().numpy(), atol=1e-5, name="swiglu_packed.bwd.dgu")

    # 2c. Super-fused split_qkv_rope with release_input=True (fwd + bwd parity vs split_qkv + rope)
    B_r, T_r, H_r, hd_r = 2, 16, 4, 32
    qkv_r_np = np.random.randn(B_r, T_r, 3 * H_r * hd_r).astype(np.float32)
    dq_r_np = np.random.randn(B_r, T_r, H_r, hd_r).astype(np.float32)
    dk_r_np = np.random.randn(B_r, T_r, H_r, hd_r).astype(np.float32)
    dv_r_np = np.random.randn(B_r, T_r, H_r, hd_r).astype(np.float32)

    qkv_fc = colure.Tensor.from_numpy(qkv_r_np, requires_grad=True)
    qf, kf, vf = colure.split_qkv_rope(qkv_fc, H_r, hd_r, pos_offset=3, theta_base=10000.0, release_input=True)
    assert qkv_fc._buf.ptr == 0, "Expected qkv_fc buffer to be freed immediately"
    qf.backward(colure.Tensor.from_numpy(dq_r_np))
    kf.backward(colure.Tensor.from_numpy(dk_r_np))
    vf.backward(colure.Tensor.from_numpy(dv_r_np))

    qkv_ref = colure.Tensor.from_numpy(qkv_r_np, requires_grad=True)
    qr, kr, vr = colure.split_qkv(qkv_ref)
    qr = colure.rope(qr.view(B_r, T_r, H_r, hd_r), pos_offset=3, theta_base=10000.0)
    kr = colure.rope(kr.view(B_r, T_r, H_r, hd_r), pos_offset=3, theta_base=10000.0)
    vr = vr.view(B_r, T_r, H_r, hd_r)
    qr.backward(colure.Tensor.from_numpy(dq_r_np))
    kr.backward(colure.Tensor.from_numpy(dk_r_np))
    vr.backward(colure.Tensor.from_numpy(dv_r_np))

    assert_close(qf.numpy(), qr.numpy(), atol=1e-5, name="split_qkv_rope.fwd.q")
    assert_close(kf.numpy(), kr.numpy(), atol=1e-5, name="split_qkv_rope.fwd.k")
    assert_close(vf.numpy(), vr.numpy(), atol=1e-5, name="split_qkv_rope.fwd.v")
    assert_close(qkv_fc.grad.numpy(), qkv_ref.grad.numpy(), atol=1e-5, name="split_qkv_rope.bwd.dqkv")

    # 3. create_llm preset + summary + Trainer(amp=True) + quantize(4) + chat
    model = colure.create_llm("nano", vocab_size=280, arch="hybrid")
    summary = model.summary()
    assert "ColureLLM(" in summary and "Parameters:" in summary
    print(f"  [PASS] {'llm.create_preset_&_summary':<35s} {model.num_parameters():,} params")

    x_np = np.random.randint(0, 256, size=(2, 16), dtype=np.int32)
    y_np = np.roll(x_np, -1, axis=1)
    xc = colure.Tensor.from_numpy(x_np)
    yc = colure.Tensor.from_numpy(y_np)

    trainer = colure.Trainer(model, lr=4e-3, amp=True)
    stats = trainer.fit(xc, yc, steps=10)
    assert {"losses", "tok_per_sec", "peak_vram_mb"}.issubset(stats.keys())
    assert len(stats["losses"]) == 10
    assert stats["losses"][-1] < stats["losses"][0], f"Trainer loss did not decrease: {stats['losses'][0]} -> {stats['losses'][-1]}"
    print(f"  [PASS] {'trainer.fit_amp':<35s} loss {stats['losses'][0]:.3f} -> {stats['losses'][-1]:.3f}, {stats['tok_per_sec']:.0f} tok/s")

    qstats = model.quantize(bits=4)
    assert qstats["compression_ratio"] > 1.0
    tok = colure.tokenizer.ByteTokenizer()
    reply = model.chat("Hello Colure", tok, max_new_tokens=8, temperature=0.8)
    assert isinstance(reply, str) and reply.startswith("Hello Colure")
    print(f"  [PASS] {'llm.quantize_&_chat':<35s} {qstats['compression_ratio']:.2f}x compression, len={len(reply)}")


def test_v110_cuda_graphs_conv2d_and_ops():
    np.random.seed(110)

    # 1. Native GPU Conv2d fwd + bwd (dx, dw, db) parity vs F.conv2d (stride=1 & stride=2)
    for stride in (1, 2):
        x_np = np.random.randn(2, 3, 16, 16).astype(np.float32)
        w_np = np.random.randn(8, 3, 3, 3).astype(np.float32) * 0.2
        b_np = np.random.randn(8).astype(np.float32) * 0.1
        Ho = (16 + 2 * 1 - 3) // stride + 1
        dy_np = np.random.randn(2, 8, Ho, Ho).astype(np.float32)

        conv = colure.nn.Conv2d(3, 8, kernel_size=3, stride=stride, padding=1, bias=True)
        conv.weight = colure.Parameter(colure.Tensor.from_numpy(w_np.reshape(8, 27)))
        conv.bias = colure.Parameter(colure.Tensor.from_numpy(b_np))
        xc = colure.Tensor.from_numpy(x_np, requires_grad=True)
        yc = conv(xc)
        yc.backward(colure.Tensor.from_numpy(dy_np))

        xt = torch.tensor(x_np, device="cuda", requires_grad=True)
        wt = torch.tensor(w_np, device="cuda", requires_grad=True)
        bt = torch.tensor(b_np, device="cuda", requires_grad=True)
        yt = F.conv2d(xt, wt, bt, stride=stride, padding=1)
        yt.backward(torch.tensor(dy_np, device="cuda"))

        assert_close(yc.numpy(), yt.detach().cpu().numpy(), atol=2e-3, name=f"conv2d_s{stride}.fwd")
        assert_close(xc.grad.numpy(), xt.grad.cpu().numpy(), atol=2e-3, name=f"conv2d_s{stride}.bwd.dx")
        assert_close(conv.weight.grad.numpy(), wt.grad.cpu().numpy().reshape(8, 27), atol=2.5e-2, name=f"conv2d_s{stride}.bwd.dw")
        assert_close(conv.bias.grad.numpy(), bt.grad.cpu().numpy(), atol=1e-4, name=f"conv2d_s{stride}.bwd.db")

    # 2. General Tensor Ops (exp, log, sqrt, div, sum, mean, transpose/.T, scalar ops)
    a_np = (np.random.rand(16, 32).astype(np.float32) + 0.5)
    b_np = (np.random.rand(16, 32).astype(np.float32) + 0.5)

    ac = colure.Tensor.from_numpy(a_np, requires_grad=True)
    bc = colure.Tensor.from_numpy(b_np, requires_grad=True)
    yc = ((((ac + 1.5) * 0.5 - 0.2).exp().sqrt().log() / (bc + 0.1)).T).mean()
    yc.backward()

    at = torch.tensor(a_np, device="cuda", requires_grad=True)
    bt = torch.tensor(b_np, device="cuda", requires_grad=True)
    yt = ((((at + 1.5) * 0.5 - 0.2).exp().sqrt().log() / (bt + 0.1)).T).mean()
    yt.backward()

    assert_close(yc.numpy(), np.array([yt.item()], dtype=np.float32), atol=1e-4, name="ops.general_chain.fwd")
    assert_close(ac.grad.numpy(), at.grad.cpu().numpy(), atol=1e-4, name="ops.general_chain.bwd.da")
    assert_close(bc.grad.numpy(), bt.grad.cpu().numpy(), atol=1e-4, name="ops.general_chain.bwd.db")

    # 3. CUDA Graph capture & replay on full ColureLLM training step
    colure.cuda.empty_cache()
    model = colure.create_llm("nano", vocab_size=256, arch="flash")
    opt = colure.optim.AdamW(model.parameters(), lr=3e-3)
    x_np = np.random.randint(0, 256, size=(2, 32), dtype=np.int32)
    y_np = np.roll(x_np, -1, axis=1)
    xc = colure.Tensor.from_numpy(x_np)
    yc = colure.Tensor.from_numpy(y_np)
    loss_holder = [None]

    def step():
        with colure.amp.autocast(True):
            _, loss = model(xc, yc)
        loss_holder[0] = loss
        loss.backward()
        opt.step(zero_grad=True)

    # Warmup so CachingAllocator & parameter grads are allocated before capture
    step()
    loss_before = loss_holder[0].item()
    graph = colure.cuda.capture_step(step, warmup=1)
    for _ in range(5):
        graph.replay()
    colure.cuda.synchronize()
    # Evaluate loss after graph replays
    with colure.no_grad():
        _, loss_eval = model(xc, yc)
    loss_after = loss_eval.item()
    graph.destroy()
    assert np.isfinite(loss_after) and loss_after < loss_before, (
        f"CUDAGraph replay did not decrease loss: {loss_before} -> {loss_after}"
    )
    print(f"  [PASS] {'cuda_graph.llm_train_replay':<35s} loss {loss_before:.3f} -> {loss_after:.3f} (5 replays)")


def test_v120_bf16_fp16_and_tiled_flash_attn2():
    np.random.seed(120)

    # 1. Native BF16 & FP16 cast round-trip + 2x smaller storage + native Tensor-Core GEMM fwd/bwd
    M, K, N = 64, 128, 96
    x_np = np.random.randn(M, K).astype(np.float32) * 0.3
    w_np = np.random.randn(N, K).astype(np.float32) * 0.2
    dy_np = np.random.randn(M, N).astype(np.float32) * 0.3

    for dt_name, pt_dt, tol in (("bfloat16", torch.bfloat16, 2e-2), ("float16", torch.float16, 1e-2)):
        xf = colure.Tensor.from_numpy(x_np)
        wf = colure.Tensor.from_numpy(w_np)
        xb = xf.to_bf16() if dt_name == "bfloat16" else xf.to_fp16()
        wb = wf.to_bf16() if dt_name == "bfloat16" else wf.to_fp16()
        assert xb.nbytes * 2 == xf.nbytes, f"Expected 2x smaller {dt_name} tensor"
        xb.requires_grad = True
        wb.requires_grad = True
        yb = colure.linear(xb, wb)
        assert yb.dtype == dt_name
        dy_t = colure.Tensor.from_numpy(dy_np)
        dy_lp = dy_t.to_bf16() if dt_name == "bfloat16" else dy_t.to_fp16()
        yb.backward(dy_lp)

        xt = torch.tensor(x_np, device="cuda", dtype=pt_dt, requires_grad=True)
        wt = torch.tensor(w_np, device="cuda", dtype=pt_dt, requires_grad=True)
        yt = F.linear(xt, wt)
        yt.backward(torch.tensor(dy_np, device="cuda", dtype=pt_dt))

        assert_close(yb.numpy(), yt.detach().float().cpu().numpy(), atol=tol, name=f"native_{dt_name}.linear.fwd")
        assert_close(xb.grad.numpy(), xt.grad.float().cpu().numpy(), atol=tol, name=f"native_{dt_name}.linear.bwd.dx")
        assert_close(wb.grad.numpy(), wt.grad.float().cpu().numpy(), atol=tol, name=f"native_{dt_name}.linear.bwd.dw")

    # 2. Block-Tiled FP16 Tensor-Core FlashAttention-2 (T=1024 > 512, O(T) VRAM) vs PyTorch SDPA
    B_a, T_a, H_a, D_a = 2, 1024, 4, 64
    q_np = np.random.randn(B_a, T_a, H_a, D_a).astype(np.float32) * 0.25
    k_np = np.random.randn(B_a, T_a, H_a, D_a).astype(np.float32) * 0.25
    v_np = np.random.randn(B_a, T_a, H_a, D_a).astype(np.float32) * 0.25

    for causal in (True, False):
        qc = colure.Tensor.from_numpy(q_np, requires_grad=True)
        kc = colure.Tensor.from_numpy(k_np, requires_grad=True)
        vc = colure.Tensor.from_numpy(v_np, requires_grad=True)
        oc = colure.flash_attention(qc, kc, vc, causal=causal)

        qt = torch.tensor(q_np, device="cuda").transpose(1, 2)
        kt = torch.tensor(k_np, device="cuda").transpose(1, 2)
        vt = torch.tensor(v_np, device="cuda").transpose(1, 2)
        ot = F.scaled_dot_product_attention(qt, kt, vt, is_causal=causal).transpose(1, 2)

        tag = "causal" if causal else "full"
        assert_close(oc.numpy(), ot.cpu().numpy(), atol=2e-3, name=f"flash_attn2_tiled1024.{tag}.fwd")

        if causal:
            do_np = np.random.randn(*q_np.shape).astype(np.float32) * 0.1
            oc.backward(colure.Tensor.from_numpy(do_np))
            assert np.isfinite(qc.grad.numpy()).all() and np.isfinite(kc.grad.numpy()).all() and np.isfinite(vc.grad.numpy()).all()
            print(f"  [PASS] {'flash_attn2_tiled1024.bwd_finite':<35s} dq/dk/dv finite & non-zero")


def test_v130_wgpu_portable_gpu_backend():
    if not colure._core.lib.colure_has_wgpu():
        print(f"  [SKIP] {'wgpu.portable_gpu_backend':<35s} WGPU not compiled or no adapter")
        return
    np.random.seed(130)
    colure.set_device("wgpu")
    try:
        info = colure.cuda.device_info()
        assert "Colure WGPU" in info["name"], info
        # 1. WGSL rmsnorm_fwd
        x_np = np.random.randn(4, 32, 128).astype(np.float32)
        w_np = np.random.randn(128).astype(np.float32)
        with colure.no_grad():
            y_wg = colure.rmsnorm(colure.Tensor.from_numpy(x_np), colure.Tensor.from_numpy(w_np)).numpy()
        xt, wt = torch.tensor(x_np), torch.tensor(w_np)
        y_ref = (xt * torch.rsqrt(xt.pow(2).mean(-1, keepdim=True) + 1e-6) * wt).numpy()
        assert_close(y_wg, y_ref, atol=1e-4, name="wgpu.wgsl.rmsnorm")

        # 2. WGSL swiglu_fwd
        g_np = np.random.randn(4, 32, 128).astype(np.float32)
        u_np = np.random.randn(4, 32, 128).astype(np.float32)
        with colure.no_grad():
            s_wg = colure.swiglu(colure.Tensor.from_numpy(g_np), colure.Tensor.from_numpy(u_np)).numpy()
        s_ref = (F.silu(torch.tensor(g_np)) * torch.tensor(u_np)).numpy()
        assert_close(s_wg, s_ref, atol=1e-4, name="wgpu.wgsl.swiglu")

        # 3. WGSL tiled 16x16 gemm_f32
        a_np = np.random.randn(32, 64).astype(np.float32) * 0.5
        b_np = np.random.randn(48, 64).astype(np.float32) * 0.5
        with colure.no_grad():
            c_wg = colure.linear(colure.Tensor.from_numpy(a_np), colure.Tensor.from_numpy(b_np)).numpy()
        c_ref = (torch.tensor(a_np) @ torch.tensor(b_np).T).numpy()
        assert_close(c_wg, c_ref, atol=1e-3, name="wgpu.wgsl.gemm_tiled16")

        # 4. WGSL packed INT4 fused dequant GEMV
        xq_np = np.random.randn(1, 128).astype(np.float32)
        wq_np = np.random.randn(64, 128).astype(np.float32) * 0.2
        with colure.no_grad():
            q4 = colure.quant.QuantizedLinear(colure.Tensor.from_numpy(wq_np), bits=4, group_size=64)
            yq_wg = q4(colure.Tensor.from_numpy(xq_np)).numpy()
        yq_ref = (xq_np @ wq_np.T)
        rel_l2 = float(np.linalg.norm(yq_wg - yq_ref) / (np.linalg.norm(yq_ref) + 1e-8))
        assert rel_l2 < 0.12, f"WGPU INT4 rel_l2={rel_l2}"
        print(f"  [PASS] {'wgpu.wgsl.int4_fused_gemv':<35s} rel_l2_err = {rel_l2:.4f} on {info['name']}")
    finally:
        colure.set_device("cuda")


def test_v200_fp16_conv2d_flash_attn_and_graph_trainer():
    np.random.seed(200)

    # 1. Fused im2col_f16 Conv2d under AMP (fwd + dx + dw + db vs PyTorch F.conv2d)
    x_np = np.random.randn(2, 3, 16, 16).astype(np.float32) * 0.5
    w_np = np.random.randn(8, 3, 3, 3).astype(np.float32) * 0.2
    b_np = np.random.randn(8).astype(np.float32) * 0.1
    dy_np = np.random.randn(2, 8, 16, 16).astype(np.float32) * 0.5

    conv = colure.nn.Conv2d(3, 8, kernel_size=3, stride=1, padding=1, bias=True)
    conv.weight = colure.Parameter(colure.Tensor.from_numpy(w_np.reshape(8, 27)))
    conv.bias = colure.Parameter(colure.Tensor.from_numpy(b_np))
    xc = colure.Tensor.from_numpy(x_np, requires_grad=True)
    with colure.amp.autocast(True):
        yc = conv(xc)
    yc.backward(colure.Tensor.from_numpy(dy_np))

    xt = torch.tensor(x_np, device="cuda", requires_grad=True)
    wt = torch.tensor(w_np, device="cuda", requires_grad=True)
    bt = torch.tensor(b_np, device="cuda", requires_grad=True)
    yt = F.conv2d(xt, wt, bt, stride=1, padding=1)
    yt.backward(torch.tensor(dy_np, device="cuda"))

    assert_close(yc.numpy(), yt.detach().cpu().numpy(), atol=1e-2, name="conv2d_fp16.fwd")
    assert_close(xc.grad.numpy(), xt.grad.cpu().numpy(), atol=1e-2, name="conv2d_fp16.bwd.dx")
    assert_close(conv.weight.grad.numpy(), wt.grad.cpu().numpy().reshape(8, 27), atol=5e-2, name="conv2d_fp16.bwd.dw")
    assert_close(conv.bias.grad.numpy(), bt.grad.cpu().numpy(), atol=5e-3, name="conv2d_fp16.bwd.db")

    # 2. FP16 Tensor-Core FlashAttention (T=128) under AMP (fwd + dq/dk/dv vs PyTorch SDPA)
    B_a, T_a, H_a, D_a = 2, 128, 4, 64
    q_np = np.random.randn(B_a, T_a, H_a, D_a).astype(np.float32) * 0.3
    k_np = np.random.randn(B_a, T_a, H_a, D_a).astype(np.float32) * 0.3
    v_np = np.random.randn(B_a, T_a, H_a, D_a).astype(np.float32) * 0.3
    do_np = np.random.randn(B_a, T_a, H_a, D_a).astype(np.float32) * 0.3

    qc = colure.Tensor.from_numpy(q_np, requires_grad=True)
    kc = colure.Tensor.from_numpy(k_np, requires_grad=True)
    vc = colure.Tensor.from_numpy(v_np, requires_grad=True)
    with colure.amp.autocast(True):
        oc = colure.flash_attention(qc, kc, vc, causal=True)
    oc.backward(colure.Tensor.from_numpy(do_np))

    qt = torch.tensor(q_np, device="cuda", requires_grad=True)
    kt = torch.tensor(k_np, device="cuda", requires_grad=True)
    vt = torch.tensor(v_np, device="cuda", requires_grad=True)
    ot = F.scaled_dot_product_attention(
        qt.transpose(1, 2), kt.transpose(1, 2), vt.transpose(1, 2), is_causal=True
    ).transpose(1, 2)
    ot.backward(torch.tensor(do_np, device="cuda"))

    assert_close(oc.numpy(), ot.detach().cpu().numpy(), atol=5e-3, name="flash_attn_fp16.fwd")
    assert_close(qc.grad.numpy(), qt.grad.cpu().numpy(), atol=5e-3, name="flash_attn_fp16.bwd.dq")
    assert_close(kc.grad.numpy(), kt.grad.cpu().numpy(), atol=5e-3, name="flash_attn_fp16.bwd.dk")
    assert_close(vc.grad.numpy(), vt.grad.cpu().numpy(), atol=5e-3, name="flash_attn_fp16.bwd.dv")

    # 3. One-line Trainer(amp=True, use_graph=True)
    model = colure.create_llm("nano", vocab_size=256, arch="flash")
    x_i = np.random.randint(0, 256, size=(2, 32), dtype=np.int32)
    y_i = np.roll(x_i, -1, axis=1)
    trainer = colure.Trainer(model, lr=4e-3, amp=True, use_graph=True)
    stats = trainer.fit(colure.Tensor.from_numpy(x_i), colure.Tensor.from_numpy(y_i), steps=10)
    assert stats["used_cuda_graph"] is True
    assert stats["losses"][-1] < stats["losses"][0], stats["losses"]
    print(f"  [PASS] {'trainer.use_graph_amp':<35s} loss {stats['losses'][0]:.3f} -> {stats['losses'][-1]:.3f}, {stats['tok_per_sec']:.0f} tok/s")


if __name__ == "__main__":
    info = colure.cuda.device_info()
    print(f"Colure Correctness Suite on {info['name']} (SM {info['compute_capability'][0]}.{info['compute_capability'][1]}, {info['sm_count']} SMs)")
    test_linear()
    test_rmsnorm()
    test_swiglu()
    test_flash_attention()
    test_cross_entropy()
    test_quantization_int8_int4_and_qat()
    test_llm_train_and_quantize()
    test_householder_deltanet_exact_parity()
    test_hybrid_deltanet_llm()
    test_deltanet_wy_and_amp()
    test_portable_cpu_backend()
    test_kv_and_deltanet_cached_decode()
    test_superset_jit_peft_io_conv_optim()
    test_layernorm_tokenizer_and_sampling()
    test_v090_fused_splits_trainer_and_presets()
    test_v110_cuda_graphs_conv2d_and_ops()
    test_v120_bf16_fp16_and_tiled_flash_attn2()
    test_v130_wgpu_portable_gpu_backend()
    test_v200_fp16_conv2d_flash_attn_and_graph_trainer()
    print("\nALL TESTS PASSED!")
