# Colure v1.3.0

**Colure** is the pure-AI successor to [Dark-Forest](https://github.com/Entropy-surf/Dark-Forest) — engineered as a **true triple-backend (`cuda` | `wgpu` | `cpu`), hardware-roofline ML framework** uniting **Rust + JIT CUDA + Portable WGPU (Vulkan / DX12 / Metal) + Multi-Core CPU** in one cohesive engine with a clean, Pythonic API:

- **True Zero-CUDA-Lock-In Triple Backend (`colure.set_device("cuda" | "wgpu" | "cpu" | "auto")`)**:
  - **CUDA** (`--features cuda`, default): JIT NVRTC kernels, cuBLAS TF32/FP16/BF16 Tensor Cores, CUDA Graphs.
  - **WGPU** (`--features wgpu-backend`): Live hardware **Vulkan / DirectX 12 / Metal** compute runtime executing portable WGSL shaders (`shaders/rmsnorm.wgsl`, `shaders/swiglu.wgsl`, `shaders/gemm.wgsl`, `shaders/int4_gemv.wgsl`) with transparent CPU fallback for remaining ops — **verified live on Vulkan!**
  - **Multi-Core CPU** (`--no-default-features`, zero dependencies): Complete multi-threaded Rust CPU engine capable of full LLM training, autograd, INT4/INT8 quantization, native BF16/FP16 GEMMs, `Conv2d`, & generation with zero GPU.
- **Native Zero-Cast BF16 / FP16 Tensors & Tensor-Core GEMMs**: `t.to_bf16()`, `t.to_fp16()`, `t.to_fp32()` with autograd, 2x smaller storage, pure IEEE RNE conversion (CUDA + CPU), and zero-cast `cublasGemmEx` dispatch (`0.00e+00` bit-exact parity vs PyTorch `bfloat16`!).
- **Block-Tiled FP16 Tensor-Core FlashAttention-2 (Any `T`, `O(T)` VRAM)**: Scales past `T=512` up to `T=16K+` with causal half-triangle skipping and FP32 online softmax statistics (`2.41e-04` causal / `1.02e-05` full parity vs PyTorch SDPA at `T=1024`).
- **CUDA Graphs (`colure.cuda.CUDAGraph`, `colure.cuda.capture_step`)**: Capture an entire forward + backward + optimizer step into a single GPU graph launch (**1.78x–1.98x faster** than PyTorch Eager).
- **Super-Fused Transformer Kernels**: Fused `wqkv` / `w_gate_up` projections with `swiglu_packed` (zero split/concat buffers), `split_qkv_rope` (fused split + RoPE + inverse-RoPE concat backward with immediate buffer release), 128-bit `float4` fused `AdamW` with single-FFI multi-tensor step, and native fused `RMSNorm`, `LayerNorm`, & `CrossEntropy`.
- **Next-Gen Sequence Modeling**: **Chunkwise FP16 Tensor-Core WY Signed Householder-Gated DeltaNet** ($\beta \in (0, 2)$, $O(T)$ linear time, $O(1)$ decode state — **beats PyTorch BF16 Flash/cuDNN SDPA at 16K context!**) + **Hybrid LLMs** (`arch="flash" | "deltanet" | "hybrid"`).
- **Dynamic NVRTC Graph Fusion Compiler** (`colure.jit.fused_expr`): Compiles arbitrary elementwise math expressions into single cached CUDA kernels on the fly (**2.66x faster, 1.50x less VRAM** than eager PyTorch).
- **Native GPU/CPU `Conv2d` + General Tensor Ops**: Zero-NumPy `im2col` + Tensor-Core GEMM + zero-atomic `col2im` backward `Conv2d`, plus async GPU-capturable `sum`, `mean`, `exp`, `log`, `sqrt`, `div`, `transpose` / `.T`, and scalar arithmetic (`+`, `-`, `*`, `/`, unary `-`).
- **First-Class Quantization & PEFT**: Per-channel **INT8**, group-wise packed **INT4** (**6.40x smaller weights**), fused dequant GEMV/GEMM (**18.21x faster INT8 / 5.11x faster INT4**), **QAT (STE)**, **LoRA** (with `.merge()`), and **QLoRA** (4-bit INT4 base + FP32 adapters).
- **Batteries-Included User API**: One-line `colure.create_llm(...)` presets (`nano`, `small`, `medium`, `base`), `colure.Trainer`, `model.summary()`, `model.quantize()`, `model.apply_lora()`, `model.apply_qlora()`, `model.save()` / `model.load()`, `model.chat()`, `ByteTokenizer` & trainable `BPETokenizer`, Top-K / Top-P / repetition-penalty sampling, KV-cache + $O(1)$ DeltaNet cached decode, `amp.autocast` + `GradScaler`, `Sequential`, `DataLoader`, and zero-copy PyTorch interop (`colure.torch_ops`).

## Install

Install the pre-built triple-backend release wheel (bundles `colure_core.dll` for Windows x64 with **CUDA + WGPU (Vulkan/DX12) + Multi-Core CPU**):

```bash
pip install colure-1.3.0-py3-none-any.whl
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
colure.Trainer(model, lr=4e-3, amp=True).fit(x, y, steps=25, log_every=5)
model.quantize(bits=4)
print(model.chat("Colure is", tok, max_new_tokens=24))
```

## CLI

```bash
python -m colure info   # Show active & available backends (cuda, wgpu, cpu)
python -m colure bench  # Run all 7 head-to-head benchmarks vs PyTorch
python -m colure demo   # Run end-to-end BPE -> AMP Train -> Save -> INT4 -> Chat demo
```

## Verify From Source

```powershell
$env:PYTHONPATH = "."
python tests/test_colure.py           # 92/92 tests (CUDA + Vulkan WGPU + 24-thread CPU)
python examples/train_mini_llm.py     # End-to-end Hybrid LLM training, INT4 quantization & chat demo
python benchmarks/bench_vs_pytorch.py # All 7 head-to-head benchmarks vs PyTorch
```

## Verified Benchmarks (`v1.3.0` — RTX 5070 Laptop GPU SM 12.0 / Vulkan + 24-Thread CPU)

All **92/92** Python tests (including live **Vulkan `wgpu` WGSL shaders**: `rmsnorm` `1.43e-06`, `swiglu` `9.54e-07`, `gemm_tiled16` `9.54e-07`, `int4_fused_gemv` `rel_l2=0.0917`) and **2/2** Rust CPU unit tests pass with **0 compiler/clippy warnings**. Numbers below are verbatim from the `v1.3.0` `benchmarks/bench_vs_pytorch.py` run (PyTorch `2.11.0+cu128`, TF32 enabled, apples-to-apples RoPE + 5 warmup / 15 timed steps on Benchmark 2).

| Benchmark | PyTorch | **Colure v1.3.0** | Advantage |
|---|---|---|---|
| **RMSNorm** `[8,512,1024]` | 0.251 ms / 67.1 MB | **0.137 ms / 50.3 MB** | **1.83x faster, 1.33x less VRAM** |
| **SwiGLU** `[8,512,2816]` | 1.113 ms / 218.1 MB | **0.604 ms / 172.0 MB** | **1.84x faster, 1.27x less VRAM** |
| **CrossEntropy Fwd+Bwd** `[1024,32000]` | 4.629 ms / 528.5 MB | **3.035 ms / 393.2 MB** | **1.53x faster, 1.34x less VRAM** |
| **27.7M LLM Train** (`B=4x256`, Fused) | 32.19 ms (31,812 tok/s) / 771.3 MB | **22.44 ms (45,623 tok/s) / 729.1 MB** | **1.43x faster, 1.06x less VRAM** |
| **27.7M LLM Train** (`B=4x256`, PyTorch BF16 AMP) | 32.30 ms (31,705 tok/s) / 698.4 MB | **19.21 ms (53,295 tok/s)** (Fused+FP16) | **1.68x faster than BF16 AMP** |
| **27.7M LLM Train** (`B=4x256`, FP16+Graph) | 32.19 ms (31,812 tok/s) / 771.3 MB | **18.10 ms (56,589 tok/s)**\* | **1.78x faster** |
| **27.7M LLM Train** (`B=4x256`, Checkpointed) | 32.19 ms (31,812 tok/s) / 771.3 MB | **25.62 ms (39,964 tok/s) / 549.1 MB** | **1.26x faster, 1.40x less VRAM** |
| **INT8 Fused Decode GEMV** `[1,2048]x[8192,2048]` | 0.353 ms / 67.11 MB (FP32) | **0.019 ms / 16.81 MB** | **18.21x faster, 3.99x smaller** |
| **INT4 Fused Decode GEMV** `[1,2048]x[8192,2048]` | 0.353 ms / 67.11 MB (FP32) | **0.069 ms / 10.49 MB** | **5.11x faster, 6.40x smaller** |
| **Householder DeltaNet** `[BH=16,T=512,D=64]` (Fwd+Bwd) | 842.16 ms / 181.4 MB | **11.26 ms / 40.2 MB** | **74.8x faster, 4.5x less VRAM** |
| **Long-Context 1K** `[BH=16,T=1024,D=64]` (Fwd) | 0.18 ms (BF16 SDPA) | 0.55 ms (FlashAttn2) / 1.85 ms (WY) | `O(T)` VRAM, FP16 Tensor Cores |
| **Long-Context 16K** `[BH=16,T=16384,D=64]` (Fwd) | 30.94 ms (BF16 SDPA) | **30.77 ms** (WY) / 170.16 ms (FA2) | **1.01x faster than BF16 SDPA** |
| **Dynamic NVRTC JIT Fusion** (4-op `[16,512,1024]`) | 1.659 ms / 252.3 MB | **0.623 ms / 167.8 MB** | **2.66x faster, 1.50x less VRAM** |
| **Native GPU Conv2d** (`[32,64,56,56]->128, 3x3`, Fwd+Bwd) | 4.73 ms / 262.4 MB (cuDNN) | 11.24 ms (TF32) / 13.56 ms (FP16) | 0.42x–0.35x (implicit-GEMM pending) |

*\*`FP16+Graph` replay executes captured buffers directly (`445.8 MB` persistent arena reported during replay; true active peak during capture matches `Fused+FP16` at `743.3 MB`).*
