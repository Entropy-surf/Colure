# Colure v2.0.0

**Colure** is the pure-AI successor to [Dark-Forest](https://github.com/Entropy-surf/Dark-Forest) — a **zero-CUDA-lock-in, triple-backend (`cuda` | `wgpu` | `cpu`), hardware-roofline ML framework** uniting **Rust + JIT CUDA + Portable WGPU (Vulkan / DX12 / Metal) + Multi-Core CPU** with a clean, Pythonic API:

- **True Triple Backend (`colure.set_device("cuda" | "wgpu" | "cpu" | "auto")`)**:
  - **CUDA** (`--features cuda`, default): JIT NVRTC kernels, cuBLAS TF32/FP16/BF16 Tensor Cores, CUDA Graphs.
  - **WGPU** (`--features wgpu-backend`): Live hardware **Vulkan / DirectX 12 / Metal** runtime executing portable WGSL shaders (`shaders/rmsnorm.wgsl`, `shaders/swiglu.wgsl`, `shaders/gemm.wgsl`, `shaders/int4_gemv.wgsl`) with transparent CPU fallback — verified live on Vulkan (`rms=9.54e-07`, `swiglu=0.00e+00` vs CUDA!).
  - **Multi-Core CPU** (`--no-default-features`, zero dependencies): Full multi-threaded Rust CPU engine supporting LLM training, autograd, INT4/INT8 quantization, native BF16/FP16 GEMMs, `Conv2d`, & generation with zero GPU.
- **84,051 tok/s on 27.7M LLM Training** (`B=4x256`, `FP16+Graph`): **2.25x faster than PyTorch Eager** (`37,391 tok/s`) and **1.80x faster than PyTorch BF16 AMP** (`46,814 tok/s`).
- **One-Line CUDA-Graph Training**: `colure.Trainer(model, lr=4e-3, amp=True, use_graph=True).fit(x, y, steps=25)`.
- **Super-Fused Transformer Kernels**: Fused `wqkv` / `w_gate_up` projections with `swiglu_packed` (zero split/concat buffers), `split_qkv_rope` (with immediate buffer release), **FP16 Tensor-Core FlashAttention** (`T <= 512` fwd+bwd) + **Block-Tiled FP16 FlashAttention-2** (`T > 512`, `O(T)` VRAM up to 16K+), 128-bit `float4` fused `AdamW` (single-FFI multi-tensor step), and native fused `RMSNorm`, `LayerNorm`, & `CrossEntropy`.
- **Native Zero-Cast BF16 / FP16 Tensors & Tensor-Core GEMMs**: `t.to_bf16()`, `t.to_fp16()`, `t.to_fp32()` with autograd, 2x smaller storage, pure IEEE RNE conversion (CUDA + CPU), and zero-cast `cublasGemmEx` dispatch (`0.00e+00` bit-exact parity vs PyTorch `bfloat16`).
- **Next-Gen Sequence Modeling**: **Chunkwise FP16 Tensor-Core WY Signed Householder-Gated DeltaNet** ($\beta \in (0, 2)$, $O(T)$ linear time, $O(1)$ decode state — **82.4x faster, 4.5x less VRAM** vs eager PyTorch) + **Hybrid LLMs** (`arch="flash" | "deltanet" | "hybrid"`).
- **Dynamic NVRTC Graph Fusion Compiler** (`colure.jit.fused_expr`): Compiles arbitrary elementwise expressions into single cached CUDA kernels (**2.71x faster, 1.50x less VRAM**).
- **Fused FP16 `im2col_f16` GPU/CPU `Conv2d` + General Tensor Ops**: Zero-NumPy `im2col_f16` + Tensor-Core GEMM + zero-atomic `col2im` backward (**7.97 ms / 578.8 MB** on ResNet-50 `56x56` block — `1.70x` faster and `-231 MB` less VRAM than `v1.3.0`), plus async GPU-capturable `sum`, `mean`, `exp`, `log`, `sqrt`, `div`, `transpose` / `.T`, and scalar arithmetic.
- **First-Class Quantization & PEFT**: Per-channel **INT8** (**10.95x faster, 3.99x smaller**), group-wise packed **INT4** (**4.58x faster, 6.40x smaller**), **QAT (STE)**, **LoRA** (with `.merge()`), and **QLoRA** (4-bit INT4 base + FP32 adapters).
- **Batteries-Included User API**: `colure.create_llm(...)` presets (`nano`, `small`, `medium`, `base`), `colure.Trainer`, `.summary()`, `.quantize()`, `.apply_lora()`, `.apply_qlora()`, `.save()` / `.load()`, `.chat()`, `ByteTokenizer` & trainable `BPETokenizer`, Top-K / Top-P / repetition-penalty sampling, KV-cache + $O(1)$ DeltaNet cached decode, `amp.autocast` + `GradScaler`, `Sequential`, `DataLoader`, and zero-copy PyTorch interop (`colure.torch_ops`).

## Install

Install the pre-built triple-backend release wheel (bundles `colure_core.dll` for Windows x64 with **CUDA + WGPU (Vulkan/DX12) + Multi-Core CPU**):

```bash
pip install colure-2.0.0-py3-none-any.whl
```

Or build from source:

```powershell
# Full triple backend (CUDA + WGPU Vulkan/DX12 + CPU)
cargo build --release --features "cuda wgpu-backend"

# Zero-dependency portable CPU-only build
cargo build --release --no-default-features

python -m pip wheel --no-deps --no-build-isolation -w dist .
```

## 5-Line Quickstart

```python
import colure

colure.set_device("auto")  # Picks cuda -> wgpu (Vulkan/DX12/Metal) -> cpu
tok = colure.tokenizer.ByteTokenizer()
model = colure.create_llm("nano", vocab_size=280, arch="hybrid")
colure.Trainer(model, lr=4e-3, amp=True, use_graph=True).fit(x, y, steps=25, log_every=5)
model.quantize(bits=4)
print(model.chat("Colure is", tok, max_new_tokens=24))
```

## CLI

```bash
python -m colure info   # Show active & available backends (cuda, wgpu, cpu)
python -m colure bench  # Run all 8 head-to-head & triple-backend benchmarks
python -m colure demo   # Run end-to-end BPE -> AMP Train -> Save -> INT4 -> Chat demo
```

## Verify From Source

```powershell
$env:PYTHONPATH = "."
python tests/test_colure.py           # 101/101 tests (CUDA + Vulkan WGPU + 24-thread CPU)
python examples/train_mini_llm.py     # End-to-end Hybrid LLM training, INT4 quantization & chat demo
python benchmarks/bench_vs_pytorch.py # All 8 benchmarks vs PyTorch & across all 3 backends
```

## Verified Benchmarks (`v2.0.0` — RTX 5070 Laptop GPU SM 12.0 / Vulkan + 24-Thread CPU)

All **101/101** Python tests and **2/2** Rust CPU unit tests pass with **0 compiler/clippy warnings**. Numbers below are verbatim from the `v2.0.0` `benchmarks/bench_vs_pytorch.py` run (PyTorch `2.11.0+cu128`, TF32 enabled, apples-to-apples RoPE + 5 warmup / 15 timed steps on Benchmark 2).

| Benchmark | PyTorch | **Colure v2.0.0** | Advantage |
|---|---|---|---|
| **RMSNorm** `[8,512,1024]` | 0.253 ms / 67.1 MB | **0.155 ms / 50.3 MB** | **1.64x faster, 1.33x less VRAM** |
| **SwiGLU** `[8,512,2816]` | 0.874 ms / 218.1 MB | **0.502 ms / 172.0 MB** | **1.74x faster, 1.27x less VRAM** |
| **CrossEntropy Fwd+Bwd** `[1024,32000]` | 3.129 ms / 528.5 MB | **1.871 ms / 393.2 MB** | **1.67x faster, 1.34x less VRAM** |
| **27.7M LLM Train** (`B=4x256`, Fused) | 27.39 ms (37,391 tok/s) / 771.3 MB | **15.90 ms (64,395 tok/s) / 729.1 MB** | **1.72x faster, 1.06x less VRAM** |
| **27.7M LLM Train** (`B=4x256`, Fused+FP16) | 21.87 ms (46,814 tok/s, BF16 AMP) | **14.82 ms (69,076 tok/s) / 743.3 MB** | **1.85x vs Eager, 1.48x vs BF16 AMP** |
| **27.7M LLM Train** (`B=4x256`, FP16+Graph) | 27.39 ms (37,391 tok/s) / 771.3 MB | **12.18 ms (84,051 tok/s)**\* | **2.25x vs Eager, 1.80x vs BF16 AMP** |
| **27.7M LLM Train** (`B=4x256`, Checkpointed) | 27.39 ms (37,391 tok/s) / 771.3 MB | **17.80 ms (57,512 tok/s) / 549.1 MB** | **1.54x faster, 1.40x less VRAM** |
| **INT8 Fused Decode GEMV** `[1,2048]x[8192,2048]` | 0.258 ms / 67.11 MB (FP32) | **0.024 ms / 16.81 MB** | **10.95x faster, 3.99x smaller** |
| **INT4 Fused Decode GEMV** `[1,2048]x[8192,2048]` | 0.258 ms / 67.11 MB (FP32) | **0.056 ms / 10.49 MB** | **4.58x faster, 6.40x smaller** |
| **Householder DeltaNet** `[BH=16,T=512,D=64]` (Fwd+Bwd) | 738.72 ms / 181.4 MB | **8.96 ms / 40.2 MB** | **82.4x faster, 4.5x less VRAM** |
| **Long-Context 1K** `[BH=16,T=1024,D=64]` (Fwd) | 0.15 ms (BF16 SDPA) | 0.62 ms (FA2) / 1.42 ms (WY) | `O(T)` VRAM, FP16 Tensor Cores |
| **Long-Context 16K** `[BH=16,T=16384,D=64]` (Fwd) | 24.36 ms (BF16 SDPA) | 24.78 ms (WY) / 133.89 ms (FA2) | Within 2% of BF16 SDPA (1.01–1.39x prior runs) |
| **Dynamic NVRTC JIT Fusion** (4-op `[16,512,1024]`) | 1.303 ms / 252.3 MB | **0.481 ms / 167.8 MB** | **2.71x faster, 1.50x less VRAM** |
| **Native GPU Conv2d** (`[32,64,56,56]->128, 3x3`, Fwd+Bwd) | 3.76 ms / 262.4 MB (cuDNN) | 8.64 ms (TF32) / **7.97 ms (FP16)** | **1.70x faster & -231 MB vs v1.3.0** (`0.47x` vs cuDNN) |

### Triple-Backend Parity (Benchmark 8 — `RMSNorm [8,512,1024]`, `SwiGLU [8,512,2816]`)
| Backend | RMSNorm | SwiGLU | Parity vs CUDA |
|---|---|---|---|
| **CUDA** (SM 12.0) | **0.131 ms** | **0.428 ms** | ref |
| **WGPU** (Vulkan WGSL)\*\* | 8.267 ms | 27.966 ms | `rms=9.54e-07`, `swiglu=0.00e+00` |
| **CPU** (24 threads) | 5.458 ms | 7.302 ms | `rms=3.34e-06`, `swiglu=1.91e-06` |

*\*`FP16+Graph` replay executes captured buffers directly (`445.8 MB` persistent arena reported during replay; true active peak during capture matches `Fused+FP16` at `743.3 MB`).*
*\*\*WGPU per-call timings include full host-to-GPU upload, WGSL compute dispatch, and GPU-to-host readback.*
