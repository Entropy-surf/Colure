# Colure v0.7.0

**Colure** is the pure-AI successor to [Dark-Forest](https://github.com/Entropy-surf/Dark-Forest) — engineered as a **zero-CUDA-lock-in, hardware-roofline ML framework** that unites the best capabilities of modern ML ecosystems in one cohesive **Rust + JIT CUDA + Multi-Core CPU + WGSL** engine with a Pythonic API:

- **Zero CUDA Lock-In**: Optional `--features cuda` backend, a **complete multi-threaded Rust CPU engine** capable of full LLM training, autograd, INT4/INT8 quantization & generation with zero GPU (`colure.set_device("cuda" | "cpu" | "auto")`), and portable **WGSL compute shaders** (`shaders/*.wgsl`) for Vulkan / DX12 / Metal.
- **Next-Gen Sequence Modeling**: **Chunkwise Tensor-Core WY Signed Householder-Gated DeltaNet** ($\beta \in (0, 2)$, $O(T)$ linear time, $O(1)$ decode state — **beats PyTorch BF16 Flash/cuDNN SDPA at 16K context!**) + zero-atomic $O(T)$-VRAM **Tiled FlashAttention** + **Hybrid LLMs** (`arch="flash" | "deltanet" | "hybrid"`).
- **Dynamic NVRTC Graph Fusion Compiler** (`colure.jit.fused_expr`): Compiles arbitrary elementwise math expressions into single cached CUDA kernels on the fly (**3.02× faster, 1.50× less VRAM** than eager PyTorch).
- **First-Class Quantization & PEFT**: Per-channel **INT8**, group-wise packed **INT4** (**6.4× smaller weights**), 128-bit vectorized fused dequant GEMV/GEMM, **QAT (STE)**, **LoRA** (with `.merge()`), and **QLoRA** (4-bit INT4 base + FP32 adapters).
- **Complete Deep Learning Stack**: Deterministic zero-cycle reverse-mode autograd, **FP16 Tensor-Core AMP** (`colure.amp.autocast()` + `GradScaler`), **KV-cache + $O(1)$ DeltaNet cached decode**, Top-K / Top-P (Nucleus) & repetition-penalty sampling, native fused `LayerNorm` & `RMSNorm`, **Byte & trainable BPE Tokenizers** (`colure.tokenizer`), Activation Checkpointing (`colure.checkpoint`), Fused `AdamW`, `SGD`, `CosineAnnealingLR`, `clip_grad_norm_`, `Conv2d`, `Sequential`, `DataLoader`, binary `colure.save`/`colure.load`, and zero-copy PyTorch interop (`colure.torch_ops`).

## Quick Start

```powershell
# 1. Build the Rust + CUDA/CPU core (0 warnings)
cmd /c '"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul && cargo build --release'

# 2. Run all 51 correctness & parity tests (CUDA + 24-thread CPU + PyTorch parity)
$env:PYTHONPATH = "."
python tests/test_colure.py

# 3. Run the full End-to-End Hybrid LLM Demo (BPE -> AMP Train -> Save -> INT4 -> Generate)
python examples/train_mini_llm.py

# 4. Run all 6 head-to-head roofline benchmarks vs PyTorch
python benchmarks/bench_vs_pytorch.py
```

## Verified Benchmarks (RTX 5070 Laptop GPU SM 12.0 + 24-Thread CPU)

All **44/44** tests pass with exact gradient parity (`1.16e-10` to `9.54e-7` vs PyTorch autograd).

| Benchmark | PyTorch | **Colure v0.4.0** | Advantage |
|---|---|---|---|
| **Householder DeltaNet** `[BH=16, T=512, D=64]` (Fwd+Bwd) | 739.82 ms / 181.4 MB | **16.60 ms / 38.1 MB** | **44.6× faster, 4.8× less VRAM** |
| **Long-Context 16K** `[BH=16, T=16384, D=64]` (Fwd) | 58.6–62.6 ms (BF16 SDPA) | **34.5–46.1 ms** (WY DeltaNet) | **1.36×–1.70× faster than BF16 SDPA** |
| **Dynamic NVRTC JIT Fusion** (4-op chain `[16,512,1024]`) | 2.054 ms / 252.3 MB | **0.679 ms / 167.8 MB** | **3.02× faster, 1.50× less VRAM** |
| **INT8 Fused Decode GEMV** `[1, 2048] × [8192, 2048]` | 0.331 ms / 67.11 MB (FP32) | **0.027 ms / 16.81 MB** | **12.22× faster, 3.99× less VRAM** |
| **INT4 Fused Decode GEMV** `[1, 2048] × [8192, 2048]` | 0.331 ms / 67.11 MB (FP32) | **0.106 ms / 10.49 MB** | **3.12× faster, 6.40× less VRAM** |
| **SwiGLU** `[8, 512, 2816]` | 1.077 ms / 218.1 MB | **0.656 ms / 172.0 MB** | **1.64× faster, 1.27× less VRAM** |
| **CrossEntropy Fwd+Bwd** `[1024, 32000]` | 4.102 ms / 528.5 MB | **2.602 ms / 393.2 MB** | **1.58× faster, 1.34× less VRAM** |
| **RMSNorm** `[8, 512, 1024]` | 0.388 ms / 67.1 MB | **0.283 ms / 50.3 MB** | **1.37× faster, 1.33× less VRAM** |
| **27.7M LLM Train Peak VRAM** (`B=4, T=256`) | 768.2 MB | **748.5 MB** (Fused) / **552.8 MB** (Ckpt) | **Up to 1.39× less VRAM** |
