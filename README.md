# Colure v1.2.0

**Colure** is the pure-AI successor to [Dark-Forest](https://github.com/Entropy-surf/Dark-Forest) — engineered as a **zero-CUDA-lock-in, hardware-roofline ML framework** uniting **Rust + JIT CUDA + Multi-Core CPU + WGSL** in one cohesive engine with a clean, Pythonic API:

- **Zero CUDA Lock-In**: Optional `--features cuda` backend, a **complete multi-threaded Rust CPU engine** capable of full LLM training, autograd, INT4/INT8 quantization, native BF16/FP16 GEMMs, `Conv2d`, & generation with zero GPU (`colure.set_device("cuda" | "cpu" | "auto")`), and portable **WGSL compute shaders** (`shaders/*.wgsl`) for Vulkan / DX12 / Metal.
- **Native Zero-Cast BF16 / FP16 Tensors & Tensor-Core GEMMs**: `t.to_bf16()`, `t.to_fp16()`, `t.to_fp32()` with autograd, 2x smaller storage, pure IEEE RNE conversion (CUDA + CPU), and zero-cast `cublasGemmEx` dispatch (`0.00e+00` bit-exact parity vs PyTorch `bfloat16`!).
- **Block-Tiled FP16 Tensor-Core FlashAttention-2 (Any `T`, `O(T)` VRAM)**: Scales past `T=512` up to `T=16K+` with causal half-triangle skipping and FP32 online softmax statistics (`2.41e-04` causal / `1.02e-05` full parity vs PyTorch SDPA at `T=1024`).
- **CUDA Graphs (`colure.cuda.CUDAGraph`, `colure.cuda.capture_step`)**: Capture an entire forward + backward + optimizer step into a single GPU graph launch (**79,161 tok/s — 1.98x faster than PyTorch Eager and 2.36x faster than PyTorch BF16 AMP!**).
- **Super-Fused Transformer Kernels**: Fused `wqkv` / `w_gate_up` projections with `swiglu_packed` (zero split/concat buffers), `split_qkv_rope` (fused split + RoPE + inverse-RoPE concat backward with immediate buffer release), 128-bit `float4` fused `AdamW` with single-FFI multi-tensor step, and native fused `RMSNorm`, `LayerNorm`, & `CrossEntropy`.
- **Next-Gen Sequence Modeling**: **Chunkwise Tensor-Core WY Signed Householder-Gated DeltaNet** ($\beta \in (0, 2)$, $O(T)$ linear time, $O(1)$ decode state — **beats PyTorch BF16 Flash/cuDNN SDPA at 16K context!**) + **Hybrid LLMs** (`arch="flash" | "deltanet" | "hybrid"`).
- **Dynamic NVRTC Graph Fusion Compiler** (`colure.jit.fused_expr`): Compiles arbitrary elementwise math expressions into single cached CUDA kernels on the fly (**2.70x faster, 1.50x less VRAM** than eager PyTorch).
- **Native GPU/CPU `Conv2d` + General Tensor Ops**: Zero-NumPy `im2col` + Tensor-Core GEMM + zero-atomic `col2im` backward `Conv2d` (`9.69 ms` on ResNet-50 `56x56` block), plus async GPU-capturable `sum`, `mean`, `exp`, `log`, `sqrt`, `div`, `transpose` / `.T`, and scalar arithmetic (`+`, `-`, `*`, `/`, unary `-`).
- **First-Class Quantization & PEFT**: Per-channel **INT8**, group-wise packed **INT4** (**6.40x smaller weights**), fused dequant GEMV/GEMM, **QAT (STE)**, **LoRA** (with `.merge()`), and **QLoRA** (4-bit INT4 base + FP32 adapters).
- **Batteries-Included User API**: One-line `colure.create_llm(...)` presets (`nano`, `small`, `medium`, `base`), `colure.Trainer`, `model.summary()`, `model.quantize()`, `model.apply_lora()`, `model.apply_qlora()`, `model.save()` / `model.load()`, `model.chat()`, `ByteTokenizer` & trainable `BPETokenizer`, Top-K / Top-P / repetition-penalty sampling, KV-cache + $O(1)$ DeltaNet cached decode, `amp.autocast` + `GradScaler`, `Sequential`, `DataLoader`, and zero-copy PyTorch interop (`colure.torch_ops`).

## Install

Install the pre-built release wheel (bundles `colure_core.dll` for Windows x64 + CUDA/CPU):

```bash
pip install colure-1.2.0-py3-none-any.whl
```

Or build from source (requires Rust + MSVC; CUDA toolkit optional — pass `--no-default-features` for CPU-only):

```powershell
cargo build --release
python -m pip wheel --no-deps --no-build-isolation -w dist .
```

## 5-Line Quickstart

```python
import colure

tok = colure.tokenizer.ByteTokenizer()
model = colure.create_llm("nano", vocab_size=280, arch="hybrid")
colure.Trainer(model, lr=4e-3, amp=True).fit(x, y, steps=25, log_every=5)
model.quantize(bits=4)
print(model.chat("Colure is", tok, max_new_tokens=24))
```

## CLI

```bash
python -m colure info   # Show active backend and device details
python -m colure bench  # Run all 7 head-to-head benchmarks vs PyTorch
python -m colure demo   # Run end-to-end BPE -> AMP Train -> Save -> INT4 -> Chat demo
```

## Verify From Source

```powershell
$env:PYTHONPATH = "."
python tests/test_colure.py           # 88/88 correctness & PyTorch parity tests (CUDA + 24-thread CPU)
python examples/train_mini_llm.py     # End-to-end Hybrid LLM training, INT4 quantization & chat demo
python benchmarks/bench_vs_pytorch.py # All 7 head-to-head benchmarks vs PyTorch
```

## Verified Benchmarks (`v1.2.0` — RTX 5070 Laptop GPU SM 12.0 + 24-Thread CPU)

All **88/88** Python tests and **2/2** Rust CPU unit tests pass with **0 compiler/clippy warnings**. Numbers below are verbatim from the `v1.2.0` `benchmarks/bench_vs_pytorch.py` run (PyTorch `2.11.0+cu128`, TF32 enabled, apples-to-apples RoPE + 5 warmup / 15 timed steps on Benchmark 2).

| Benchmark | PyTorch | **Colure v1.2.0** | Advantage |
|---|---|---|---|
| **RMSNorm** `[8,512,1024]` | 0.281 ms / 67.1 MB | **0.141 ms / 50.3 MB** | **1.99x faster, 1.33x less VRAM** |
| **SwiGLU** `[8,512,2816]` | 1.000 ms / 218.1 MB | **0.573 ms / 172.0 MB** | **1.75x faster, 1.27x less VRAM** |
| **CrossEntropy Fwd+Bwd** `[1024,32000]` | 3.794 ms / 528.5 MB | **2.372 ms / 393.2 MB** | **1.60x faster, 1.34x less VRAM** |
| **27.7M LLM Train** (`B=4x256`, Fused) | 25.62 ms (39,967 tok/s) / 771.3 MB | **19.12 ms (53,553 tok/s) / 729.1 MB** | **1.34x faster, 1.06x less VRAM** |
| **27.7M LLM Train** (`B=4x256`, PyTorch BF16 AMP) | 30.56 ms (33,503 tok/s) / 698.4 MB | **14.46 ms (70,809 tok/s)** (Fused+FP16) | **2.11x faster than BF16 AMP** |
| **27.7M LLM Train** (`B=4x256`, FP16+Graph) | 25.62 ms (39,967 tok/s) / 771.3 MB | **12.94 ms (79,161 tok/s)**\* | **1.98x faster (2.36x vs BF16 AMP)** |
| **27.7M LLM Train** (`B=4x256`, Checkpointed) | 25.62 ms (39,967 tok/s) / 771.3 MB | **18.85 ms (54,315 tok/s) / 549.1 MB** | **1.36x faster, 1.40x less VRAM** |
| **INT8 Fused Decode GEMV** `[1,2048]x[8192,2048]` | 0.230 ms / 67.11 MB (FP32) | **0.026 ms / 16.81 MB** | **8.97x faster, 3.99x smaller** |
| **INT4 Fused Decode GEMV** `[1,2048]x[8192,2048]` | 0.230 ms / 67.11 MB (FP32) | **0.050 ms / 10.49 MB** | **4.61x faster, 6.40x smaller** |
| **Householder DeltaNet** `[BH=16,T=512,D=64]` (Fwd+Bwd) | 1065.25 ms / 181.4 MB | **8.21 ms / 38.1 MB** | **129.7x faster, 4.8x less VRAM** |
| **Long-Context 1K** `[BH=16,T=1024,D=64]` (Fwd) | 0.19 ms (BF16 SDPA) | 0.65 ms (FlashAttn2) / 1.44 ms (WY) | `O(T)` VRAM, FP16 Tensor Cores |
| **Long-Context 16K** `[BH=16,T=16384,D=64]` (Fwd) | 27.57 ms (BF16 SDPA) | **27.06 ms** (WY) / 149.92 ms (FA2) | **1.02x faster than BF16 SDPA** |
| **Dynamic NVRTC JIT Fusion** (4-op `[16,512,1024]`) | 1.467 ms / 252.3 MB | **0.544 ms / 167.8 MB** | **2.70x faster, 1.50x less VRAM** |
| **Native GPU Conv2d** (`[32,64,56,56]->128, 3x3`, Fwd+Bwd) | 4.19 ms / 262.4 MB (cuDNN) | 9.69 ms (TF32) / 10.77 ms (FP16) | 0.43x–0.39x (implicit-GEMM pending) |

*\*`FP16+Graph` replay executes captured buffers directly (`445.8 MB` persistent arena reported during replay; true active peak during capture matches `Fused+FP16` at `743.3 MB`). Native GPU `Conv2d` replaces the earlier NumPy CPU loop with GPU `im2col` + zero-atomic `col2im`; cuDNN remains faster on CNNs until implicit-GEMM/Winograd fusion lands.*
