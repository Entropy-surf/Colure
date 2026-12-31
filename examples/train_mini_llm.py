"""
End-to-End Colure v1.0.0 Showcase:
1. Train a BPE Tokenizer on text
2. Build a Hybrid Signed Householder-Gated DeltaNet + FlashAttention LLM with one line (`create_llm`)
3. Train with FP16 Tensor-Core AMP using `colure.Trainer`
4. Save checkpoint -> Quantize to packed INT4 (6.4x smaller) -> Chat with KV-cache & O(1) DeltaNet state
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
    print(f"Running Colure v{colure.__version__} End-to-End Demo on {info['name']}")

    # 1. Train BPE Tokenizer
    tok = colure.tokenizer.BPETokenizer()
    tok.train(CORPUS, vocab_size=320)
    ids = tok.encode(CORPUS)
    print(f"1. BPE Tokenizer trained: vocab={tok.vocab_size}, corpus compressed {len(CORPUS.encode())}B -> {len(ids)} tokens")

    # 2. Build Hybrid DeltaNet + FlashAttention LLM in one line
    seq_len = 64
    batch = 4
    starts = np.linspace(0, len(ids) - seq_len - 2, batch, dtype=int)
    x_np = np.stack([ids[s : s + seq_len] for s in starts]).astype(np.int32)
    y_np = np.stack([ids[s + 1 : s + seq_len + 1] for s in starts]).astype(np.int32)

    model = colure.create_llm("nano", vocab_size=tok.vocab_size, arch="hybrid", use_checkpoint=True)
    print(f"2. Built model:\n{model.summary()}")

    # 3. Train with FP16 Tensor-Core AMP + Fused AdamW + Cosine LR via Trainer
    xc, yc = colure.Tensor.from_numpy(x_np), colure.Tensor.from_numpy(y_np)
    trainer = colure.Trainer(model, lr=4e-3, weight_decay=0.01, amp=True, grad_clip=1.0, warmup_steps=3)
    stats = trainer.fit(xc, yc, steps=25, log_every=5)
    print(
        f"3. Training complete: loss {stats['losses'][0]:.4f} -> {stats['losses'][-1]:.4f} | "
        f"{stats['tok_per_sec']:.0f} tok/s | peak VRAM {stats['peak_vram_mb']:.1f} MB"
    )

    # 4. Save checkpoint & Quantize to Packed INT4
    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tf:
        ckpt_path = tf.name
    try:
        n_tensors = model.save(ckpt_path)
        print(f"4. Saved {n_tensors} tensors to {os.path.basename(ckpt_path)}")
    finally:
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)

    qstats = model.quantize(bits=4, group_size=64)
    print(
        f"5. Quantized {qstats['layers_quantized']} Linear layers to INT4: "
        f"{qstats['fp32_weight_mb']:.2f} MB -> {qstats['quant_weight_mb']:.2f} MB "
        f"({qstats['compression_ratio']:.2f}x smaller)"
    )

    # 5. Chat with KV-cache + O(1) DeltaNet State + Top-K/Top-P Sampling
    reply = model.chat("Colure is the pure-AI", tok, max_new_tokens=24, temperature=0.7, top_k=20, top_p=0.9)
    print(f"6. Generated reply:\n   >>> {reply}")


if __name__ == "__main__":
    main()
