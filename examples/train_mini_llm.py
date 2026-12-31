"""
End-to-End Colure v0.7.0 Showcase:
1. Train a BPE Tokenizer on text
2. Build a Hybrid Signed Householder-Gated DeltaNet + FlashAttention ColureLLM
3. Train with FP16 Tensor-Core AMP + Fused AdamW + CosineAnnealingLR + Grad Clipping
4. Save checkpoint -> Quantize to packed INT4 (6.4x smaller) -> Generate with KV-cache & O(1) DeltaNet state!
"""
import os
import tempfile
import numpy as np
import colure

CORPUS = (
    "Colure is the pure-AI successor to Dark-Forest. "
    "It combines Signed Householder-Gated DeltaNet, Tiled FlashAttention, "
    "Dynamic NVRTC JIT Graph Fusion, INT4 and INT8 quantization, LoRA and QLoRA, "
    "and a portable multi-core Rust CPU backend with zero CUDA lock-in. "
) * 8


def main():
    info = colure.cuda.device_info()
    print(f"Running Colure v0.7.0 End-to-End Demo on {info['name']}")

    # 1. Train BPE Tokenizer
    tok = colure.tokenizer.BPETokenizer()
    tok.train(CORPUS, vocab_size=320)
    ids = tok.encode(CORPUS)
    print(f"1. BPE Tokenizer trained: vocab={tok.vocab_size}, corpus compressed {len(CORPUS.encode())}B -> {len(ids)} tokens")

    # 2. Build Hybrid DeltaNet + FlashAttention LLM
    seq_len = 64
    batch = 4
    starts = np.linspace(0, len(ids) - seq_len - 2, batch, dtype=int)
    x_np = np.stack([ids[s : s + seq_len] for s in starts]).astype(np.int32)
    y_np = np.stack([ids[s + 1 : s + seq_len + 1] for s in starts]).astype(np.int32)

    model = colure.nn.ColureLLM(
        vocab_size=tok.vocab_size, dim=128, n_layers=4, n_heads=4, arch="hybrid", use_checkpoint=True
    )
    opt = colure.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=0.01)
    sched = colure.optim.CosineAnnealingLR(opt, total_steps=25, warmup_steps=3)
    print(f"2. Built Hybrid ColureLLM ({model.num_parameters()/1e6:.2f}M params, 3:1 DeltaNet+FlashAttention)")

    # 3. Train with FP16 Tensor-Core AMP + Fused AdamW
    xc, yc = colure.Tensor.from_numpy(x_np), colure.Tensor.from_numpy(y_np)
    for step in range(1, 26):
        with colure.amp.autocast(True):
            _, loss = model(xc, yc)
        loss.backward()
        colure.optim.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step(zero_grad=True)
        lr = sched.step()
        if step in (1, 10, 25):
            print(f"   step {step:2d}/25 | loss = {loss.item():.4f} | lr = {lr:.5f} | peak VRAM = {colure.cuda.max_memory_allocated()/1e6:.1f} MB")

    # 4. Save checkpoint & Quantize to Packed INT4
    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tf:
        ckpt_path = tf.name
    try:
        n_tensors = colure.save(model, ckpt_path)
        print(f"3. Saved {n_tensors} tensors to {os.path.basename(ckpt_path)}")
    finally:
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)

    qstats = colure.quant.quantize_model(model, bits=4, group_size=64)
    print(
        f"4. Quantized {qstats['layers_quantized']} Linear layers to INT4: "
        f"{qstats['fp32_weight_mb']:.2f} MB -> {qstats['quant_weight_mb']:.2f} MB "
        f"({qstats['compression_ratio']:.2f}x smaller)"
    )

    # 5. Generate with KV-cache + O(1) DeltaNet State + Top-K/Top-P Sampling
    prompt = "Colure is the pure-AI"
    prompt_ids = tok.encode(prompt)
    gen_ids = model.generate(prompt_ids, max_new_tokens=24, temperature=0.7, top_k=20, top_p=0.9, use_cache=True)
    print(f"5. Generated text:\n   >>> {tok.decode(gen_ids)}")


if __name__ == "__main__":
    main()
