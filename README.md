# Colure

**Colure** is the pure-AI successor to [Dark-Forest](https://github.com/Entropy-surf/Dark-Forest) — carrying forward its deterministic, zero-bloat **Rust + JIT CUDA** systems philosophy, **Signed Householder-Gated DeltaNet** linear-time sequence modeling, exact reverse-mode adjoint gradient parity, and zero-copy `torch_ops` interop, while focusing **100% on AI** (no quantum computing): building, training, running, and quantizing modern AI models.

## Why Colure (Successor to Dark-Forest's AI Path)

| Capability | Dark-Forest | **Colure v0.2 (Pure-AI Successor)** |
|---|---|---|
| Core Engine | Rust + CUDA + C99 + Python (QEC + Quantum + AI) | **Zero-CUDA-Lock-In HAL: CUDA (optional feature) + Native Multi-Core Rust CPU + Portable WGSL Shaders** |
| Sequence Modeling | Signed Householder-Gated DeltaNet ($\beta \in (0, 2)$) | **Chunkwise Tensor-Core WY Householder-Gated DeltaNet + Tiled FlashAttention + Hybrid LLMs** |
| Precision & Speed | FP32 / TF32 | **TF32 + FP16 Tensor-Core AMP (`colure.amp.autocast()`) + 128-bit `uint4` INT4/INT8 Fused GEMV** |
| Full Framework | Standalone kernels + `torch_ops` | **End-to-end Autograd, `colure.nn`, Fused `AdamW`, Activation Checkpointing, `colure.torch_ops`** |
| Quantization | — | **Per-channel INT8, Group-wise Packed INT4 (6.4× smaller), Fused Dequant GEMV/GEMM, & QAT (STE)** |
| Memory Management | Per-kernel static buffers | **256B-aligned Caching Arena VRAM Allocator + zero-refcycle deterministic reclamation** |

## Architecture

- **Rust Core (`colure_core`, `src/`)**:
  - **Caching Arena VRAM Allocator** ([allocator.rs](src/cuda/allocator.rs)): 256-byte aligned best-fit block reuse with zero `cuMemAlloc`/`cuMemFree` thrashing and exact active/peak/reserved telemetry.
  - **NVRTC Runtime JIT Compiler** ([jit.rs](src/cuda/jit.rs)): Compiles specialized CUDA C++ kernels on the fly for the host GPU's exact compute capability (e.g., Blackwell `sm_120`).
  - **Fused CUDA Kernels** (`src/kernels/`):
    - **Signed Householder-Gated DeltaNet** ([deltanet.rs](src/kernels/deltanet.rs)): $O(1)$-SMEM chunk-checkpointed forward & exact reverse-mode adjoint backward ($\alpha_t \in (0, 1)$, $\beta_t \in (0, 2)$).
    - **Transformer Primitives** ([transformer.rs](src/kernels/transformer.rs)): Fused `RMSNorm` (+ residual), in-place `RoPE`, fused `SwiGLU`, zero-atomic $O(T)$-VRAM tiled **FlashAttention**, and vectorized `float4` **in-place Cross-Entropy + Softmax Gradient**.
    - **Quantization** ([quant.rs](src/kernels/quant.rs)): INT8 & packed INT4 (8× INT4 per `uint32`) quantization, fused dequant-GEMM/GEMV kernels, and QAT Straight-Through Estimator.
    - **Fused AdamW** ([optimizer.rs](src/kernels/optimizer.rs)): Single-kernel parameter/moment update with integrated `zero_grad`.
- **Python SDK (`colure/`)**:
  - `colure.Tensor` & zero-cycle iterative reverse-mode autograd ([tensor.py](colure/tensor.py))
  - `colure.nn`: `ColureLLM(arch="flash" | "deltanet" | "hybrid")`, `HouseholderDeltaNetLayer`, `FlashCausalAttention`, `SwiGLU`, `RMSNorm`, `Linear`, `Embedding` ([nn.py](colure/nn.py))
  - `colure.quant`: `QuantizedLinear`, `QATLinear`, `quantize_model()`, `prepare_qat()` ([quant.py](colure/quant.py))
  - `colure.torch_ops`: Zero-copy PyTorch `autograd.Function` drop-in ops via `data_ptr()` ([torch_ops.py](colure/torch_ops.py))

## Quick Start

```powershell
# 1. Build the Rust + CUDA core
cmd /c '"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul && cargo build --release'

# 2. Verify exact gradient parity & correctness vs PyTorch (30/30 tests)
$env:PYTHONPATH = "."
python tests/test_colure.py

# 3. Run honest in-VRAM benchmarks vs PyTorch
python benchmarks/bench_vs_pytorch.py
```

```python
import numpy as np
import colure

# Build a Hybrid Signed Householder-Gated DeltaNet + FlashAttention LLM
model = colure.nn.ColureLLM(
    vocab_size=8192, dim=512, n_layers=8, n_heads=8,
    arch="hybrid", use_checkpoint=True,
)
opt = colure.optim.AdamW(model.parameters(), lr=3e-4)

# Train
x = colure.Tensor.from_numpy(np.random.randint(0, 8192, (4, 256), dtype=np.int32))
y = colure.Tensor.from_numpy(np.roll(x.numpy(), -1, axis=1))
_, loss = model(x, y)
loss.backward()
opt.step(zero_grad=True)

# Quantize to packed INT4 (6.4x weight compression) and generate
stats = colure.quant.quantize_model(model, bits=4, group_size=64)
tokens = model.generate([1, 2, 3, 4], max_new_tokens=32)
```

## Exact Gradient Parity & In-VRAM Benchmarks (RTX 5070 Laptop GPU, SM 12.0)

### Exact Gradient Parity vs PyTorch 2.11+cu128 Autograd
- **Signed Householder-Gated DeltaNet** (`BH=4, T=130, D=32, C=32, β ∈ [0.10, 1.95]`): `Out: 2.38e-7`, `dQ: 2.98e-7`, `dK: 2.98e-7`, `dV: 2.38e-7`, `dAlpha: 7.15e-7`, `dBeta: 3.58e-7`
- **FlashAttention** (`B=2, T=64, H=4, D=64`): `O: 2.98e-7`, `dQ: 3.03e-7`, `dK: 2.38e-7`, `dV: 7.15e-7`
- **Fused Cross-Entropy**: `loss: 4.77e-7`, `dLogits: 1.16e-10`

### Head-to-Head Speed & VRAM Benchmarks

| Benchmark | PyTorch Eager | **Colure** | Advantage |
|---|---|---|---|
| **Householder DeltaNet** `[BH=16, T=512, D=64]` (Fwd+Bwd) | 726.99 ms / 181.4 MB | **16.96 ms / 35.8 MB** | **42.9× faster, 5.1× less VRAM** |
| **CrossEntropy Fwd+Bwd** `[1024, 32000]` | 4.160 ms / 528.5 MB | **1.856 ms / 393.2 MB** | **2.24× faster, 1.34× less VRAM** |
| **SwiGLU** `[8, 512, 2816]` | 0.991 ms / 218.1 MB | **0.594 ms / 172.0 MB** | **1.67× faster, 1.27× less VRAM** |
| **RMSNorm** `[8, 512, 1024]` | 0.391 ms / 67.1 MB | **0.319 ms / 50.3 MB** | **1.22× faster, 1.33× less VRAM** |
| **27.7M LLM Train Peak VRAM** (`B=4, T=256`) | 768.2 MB | **748.5 MB** (Fused) / **552.8 MB** (Ckpt) | **Up to 1.39× less VRAM** |
| **INT8 Decode GEMV** `[1, 2048] × [8192, 2048]` | 0.286 ms / 67.11 MB (FP32) | **0.029 ms / 16.81 MB** | **9.92× faster, 3.99× less VRAM** |
| **INT4 Decode GEMV** `[1, 2048] × [8192, 2048]` | 0.286 ms / 67.11 MB (FP32) | **0.049 ms / 10.49 MB** | **5.83× faster, 6.40× less VRAM** |
