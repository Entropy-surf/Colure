# Colure v1.1.0

**Colure** is the pure-AI successor to [Dark-Forest](https://github.com/Entropy-surf/Dark-Forest) — engineered as a **zero-CUDA-lock-in, hardware-roofline ML framework** uniting **Rust + JIT CUDA + Multi-Core CPU + WGSL** in one cohesive engine with a clean, Pythonic API:

- **Zero CUDA Lock-In**: Optional `--features cuda` backend, a **complete multi-threaded Rust CPU engine** capable of full LLM training, autograd, INT4/INT8 quantization, `Conv2d`, & generation with zero GPU (`colure.set_device("cuda" | "cpu" | "auto")`), and portable **WGSL compute shaders** (`shaders/*.wgsl`) for Vulkan / DX12 / Metal.
- **CUDA Graphs (`colure.cuda.CUDAGraph`, `colure.cuda.capture_step`)**: Capture an entire forward + backward + optimizer step into a single GPU graph launch (**1.82x faster** than PyTorch Eager on 27.7M LLM training!).
- **Super-Fused Transformer Kernels**: Fused `wqkv` / `w_gate_up` projections with `swiglu_packed` (zero split/concat buffers), `split_qkv_rope` (fused split + RoPE + inverse-RoPE concat backward with immediate buffer release), Tensor-Core recomputing FlashAttention, 128-bit `float4` fused `AdamW` with single-FFI multi-tensor step, and native fused `RMSNorm`, `LayerNorm`, & `CrossEntropy`.
- **Next-Gen Sequence Modeling**: **Chunkwise Tensor-Core WY Signed Householder-Gated DeltaNet** ($\beta \in (0, 2)$, $O(T)$ linear time, $O(1)$ decode state — **beats PyTorch BF16 Flash/cuDNN SDPA at 16K context**) + **Hybrid LLMs** (`arch="flash" | "deltanet" | "hybrid"`).
- **Dynamic NVRTC Graph Fusion Compiler** (`colure.jit.fused_expr`): Compiles arbitrary elementwise math expressions into single cached CUDA kernels on the fly (**2.65x faster, 1.50x less VRAM** than eager PyTorch).
- **Native GPU/CPU `Conv2d` + General Tensor Ops**: Zero-NumPy `im2col` + Tensor-Core GEMM + zero-atomic `col2im` backward `Conv2d`, plus async GPU-capturable `sum`, `mean`, `exp`, `log`, `sqrt`, `div`, `transpose` / `.T`, and scalar arithmetic (`+`, `-`, `*`, `/`, unary `-`).
- **First-Class Quantization & PEFT**: Per-channel **INT8**, group-wise packed **INT4** (**6.40x smaller weights**), fused dequant GEMV/GEMM, **QAT (STE)**, **LoRA** (with `.merge()`), and **QLoRA** (4-bit INT4 base + FP32 adapters).
- **Batteries-Included User API**: One-line `colure.create_llm(...)` presets (`nano`, `small`, `medium`, `base`), `colure.Trainer`, `model.summary()`, `model.quantize()`, `model.apply_lora()`, `model.apply_qlora()`, `model.save()` / `model.load()`, `model.chat()`, `ByteTokenizer` & trainable `BPETokenizer`, Top-K / Top-P / repetition-penalty sampling, KV-cache + $O(1)$ DeltaNet cached decode, `amp.autocast` + `GradScaler`, `Sequential`, `DataLoader`, and zero-copy PyTorch interop (`colure.torch_ops`).

## Install

Install the pre-built release wheel (bundles `colure_core.dll` for Windows x64 + CUDA/CPU):

```bash
pip install colure-1.1.0-py3-none-any.whl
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
python tests/test_colure.py           # 79/79 correctness & PyTorch parity tests (CUDA + 24-thread CPU)
python examples/train_mini_llm.py     # End-to-end Hybrid LLM training, INT4 quantization & chat demo
python benchmarks/bench_vs_pytorch.py # All 7 head-to-head benchmarks vs PyTorch
```

## Verified Benchmarks (`v1.1.0` — RTX 5070 Laptop GPU SM 12.0 + 24-Thread CPU)

All **79/79** Python tests and **2/2** Rust CPU unit tests pass with **0 compiler/clippy warnings**. Numbers below are verbatim from the `v1.1.0` `benchmarks/bench_vs_pytorch.py` run (PyTorch `2.11.0+cu128`, TF32 enabled, apples-to-apples RoPE + 5 warmup / 15 timed steps on Benchmark 2).

| Benchmark | PyTorch | **Colure v1.1.0** | Advantage |
|---|---|---|---|
| **RMSNorm** `[8,512,1024]` | 0.257 ms / 67.1 MB | **0.231 ms / 50.3 MB** | **1.11x faster, 1.33x less VRAM** |
| **SwiGLU** `[8,512,2816]` | 0.943 ms / 218.1 MB | **0.650 ms / 172.0 MB** | **1.45x faster, 1.27x less VRAM** |
| **CrossEntropy Fwd+Bwd** `[1024,32000]` | 3.737 ms / 528.5 MB | **2.495 ms / 393.2 MB** | **1.50x faster, 1.34x less VRAM** |
| **27.7M LLM Train** (`B=4x256`, Fused) | 56.70 ms (18,060 tok/s) / 771.3 MB | **52.60 ms (19,469 tok/s) / 729.1 MB** | **1.08x faster, 1.06x less VRAM** |
| **27.7M LLM Train** (`B=4x256`, Fused+FP16) | 56.70 ms (18,060 tok/s) / 771.3 MB | **33.80 ms (30,294 tok/s) / 743.3 MB** | **1.68x faster, 1.04x less VRAM** |
| **27.7M LLM Train** (`B=4x256`, FP16+Graph) | 56.70 ms (18,060 tok/s) / 771.3 MB | **31.21 ms (32,806 tok/s)**\* | **1.82x faster** |
| **27.7M LLM Train** (`B=4x256`, Checkpointed) | 56.70 ms (18,060 tok/s) / 771.3 MB | **62.10 ms (16,490 tok/s) / 549.1 MB** | **1.40x less VRAM** |
| **INT8 Fused Decode GEMV** `[1,2048]x[8192,2048]` | 0.293 ms / 67.11 MB (FP32) | **0.069 ms / 16.81 MB** | **4.24x faster, 3.99x smaller** |
| **INT4 Fused Decode GEMV** `[1,2048]x[8192,2048]` | 0.293 ms / 67.11 MB (FP32) | **0.228 ms / 10.49 MB** | **1.29x faster, 6.40x smaller** |
| **Householder DeltaNet** `[BH=16,T=512,D=64]` (Fwd+Bwd) | 1872.56 ms / 181.4 MB | **9.38 ms / 38.1 MB** | **199.6x faster, 4.8x less VRAM** |
| **Long-Context 16K** `[BH=16,T=16384,D=64]` (Fwd) | 55.03 ms (BF16 SDPA) | **42.02 ms** (WY DeltaNet) | **1.31x faster than BF16 SDPA** |
| **Dynamic NVRTC JIT Fusion** (4-op `[16,512,1024]`) | 1.878 ms / 252.3 MB | **0.708 ms / 167.8 MB** | **2.65x faster, 1.50x less VRAM** |
| **Native GPU Conv2d** (`[32,64,56,56]->128, 3x3`, Fwd+Bwd) | 8.65 ms / 262.4 MB (cuDNN) | 33.42 ms (TF32) / 28.84 ms (FP16) | 0.26x–0.30x (implicit-GEMM pending) |

*\*`FP16+Graph` replay executes captured buffers directly (`445.8 MB` persistent arena reported during replay; true active peak during capture matches `Fused+FP16` at `743.3 MB`). Native GPU `Conv2d` replaces the earlier NumPy CPU loop with GPU `im2col` + zero-atomic `col2im`; cuDNN remains faster on CNNs until implicit-GEMM/Winograd fusion lands.*
