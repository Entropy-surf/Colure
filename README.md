# Colure v1.0.0

**Colure** is the pure-AI successor to [Dark-Forest](https://github.com/Entropy-surf/Dark-Forest) — engineered as a **zero-CUDA-lock-in, hardware-roofline ML framework** uniting **Rust + JIT CUDA + Multi-Core CPU + WGSL** in one cohesive engine with a clean, Pythonic API:

- **Zero CUDA Lock-In**: Optional `--features cuda` backend, a **complete multi-threaded Rust CPU engine** capable of full LLM training, autograd, INT4/INT8 quantization & generation with zero GPU (`colure.set_device("cuda" | "cpu" | "auto")`), and portable **WGSL compute shaders** (`shaders/*.wgsl`) for Vulkan / DX12 / Metal.
- **Super-Fused Transformer Kernels**: Fused `wqkv` / `w_gate_up` projections with `swiglu_packed` (zero split/concat buffers), `split_qkv_rope` (fused split + RoPE + inverse-RoPE concat backward with immediate buffer release), Tensor-Core recomputing FlashAttention, 128-bit `float4` fused `AdamW` with single-FFI multi-tensor step, and native fused `RMSNorm`, `LayerNorm`, & `CrossEntropy`.
- **Next-Gen Sequence Modeling**: **Chunkwise Tensor-Core WY Signed Householder-Gated DeltaNet** ($\beta \in (0, 2)$, $O(T)$ linear time, $O(1)$ decode state — **beats PyTorch BF16 Flash/cuDNN SDPA at 16K context**) + **Hybrid LLMs** (`arch="flash" | "deltanet" | "hybrid"`).
- **Dynamic NVRTC Graph Fusion Compiler** (`colure.jit.fused_expr`): Compiles arbitrary elementwise math expressions into single cached CUDA kernels on the fly (**2.77x faster, 1.50x less VRAM** than eager PyTorch).
- **First-Class Quantization & PEFT**: Per-channel **INT8**, group-wise packed **INT4** (**6.40x smaller weights**), fused dequant GEMV/GEMM, **QAT (STE)**, **LoRA** (with `.merge()`), and **QLoRA** (4-bit INT4 base + FP32 adapters).
- **Batteries-Included User API**: One-line `colure.create_llm(...)` presets (`nano`, `small`, `medium`, `base`), `colure.Trainer`, `model.summary()`, `model.quantize()`, `model.apply_lora()`, `model.apply_qlora()`, `model.save()` / `model.load()`, `model.chat()`, `ByteTokenizer` & trainable `BPETokenizer`, Top-K / Top-P / repetition-penalty sampling, KV-cache + $O(1)$ DeltaNet cached decode, `amp.autocast` + `GradScaler`, `Conv2d`, `Sequential`, `DataLoader`, and zero-copy PyTorch interop (`colure.torch_ops`).

## Install

Install the pre-built release wheel (bundles `colure_core.dll` for Windows x64 + CUDA/CPU):

```bash
pip install colure-1.0.0-py3-none-any.whl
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
python -m colure bench  # Run all 6 head-to-head benchmarks vs PyTorch
python -m colure demo   # Run end-to-end BPE -> AMP Train -> Save -> INT4 -> Chat demo
```

## Verify From Source

```powershell
$env:PYTHONPATH = "."
python tests/test_colure.py           # 67/67 correctness & PyTorch parity tests (CUDA + 24-thread CPU)
python examples/train_mini_llm.py     # End-to-end Hybrid LLM training, INT4 quantization & chat demo
python benchmarks/bench_vs_pytorch.py # All 6 head-to-head benchmarks vs PyTorch
```

## Verified Benchmarks (`v1.0.0` — RTX 5070 Laptop GPU SM 12.0 + 24-Thread CPU)

All **67/67** Python tests and **2/2** Rust CPU unit tests pass with **0 compiler/clippy warnings** (`cargo fmt --all`, `cargo clippy --no-default-features --all-targets -- -D warnings`, `cargo test --no-default-features`, `cargo build --release`). Numbers below are verbatim from the standalone `v1.0.0` `benchmarks/bench_vs_pytorch.py` run (PyTorch `2.11.0+cu128`, TF32 enabled, apples-to-apples RoPE + 5 warmup / 15 timed steps on Benchmark 2).

| Benchmark | PyTorch | **Colure v1.0.0** | Advantage |
|---|---|---|---|
| **RMSNorm** `[8,512,1024]` | 0.317 ms / 67.1 MB | **0.213 ms / 50.3 MB** | **1.49x faster, 1.33x less VRAM** |
| **SwiGLU** `[8,512,2816]` | 0.997 ms / 218.1 MB | **0.606 ms / 172.0 MB** | **1.65x faster, 1.27x less VRAM** |
| **CrossEntropy Fwd+Bwd** `[1024,32000]` | 3.705 ms / 528.5 MB | **2.377 ms / 393.2 MB** | **1.56x faster, 1.34x less VRAM** |
| **27.7M LLM Train** (`B=4x256`, Fused) | 56.33 ms (18,179 tok/s) / 771.3 MB | **47.33 ms (21,634 tok/s) / 729.1 MB** | **1.19x faster, 1.06x less VRAM** |
| **27.7M LLM Train** (`B=4x256`, Fused+FP16) | 56.33 ms (18,179 tok/s) / 771.3 MB | **31.14 ms (32,881 tok/s) / 743.3 MB** | **1.81x faster, 1.04x less VRAM** |
| **27.7M LLM Train** (`B=4x256`, Checkpointed) | 56.33 ms (18,179 tok/s) / 771.3 MB | **61.21 ms (16,730 tok/s) / 549.1 MB** | **1.40x less VRAM** |
| **INT8 Fused Decode GEMV** `[1,2048]x[8192,2048]` | 0.280 ms / 67.11 MB (FP32) | **0.049 ms / 16.81 MB** | **5.78x faster, 3.99x smaller** |
| **INT4 Fused Decode GEMV** `[1,2048]x[8192,2048]` | 0.280 ms / 67.11 MB (FP32) | **0.135 ms / 10.49 MB** | **2.07x faster, 6.40x smaller** |
| **Householder DeltaNet** `[BH=16,T=512,D=64]` (Fwd+Bwd) | 1949.37 ms / 181.4 MB | **9.31 ms / 38.1 MB** | **209.5x faster, 4.8x less VRAM** |
| **Long-Context 16K** `[BH=16,T=16384,D=64]` (Fwd) | 53.14 ms (BF16 SDPA) | **41.62 ms** (WY DeltaNet) | **1.28x faster than BF16 SDPA** |
| **Dynamic NVRTC JIT Fusion** (4-op `[16,512,1024]`) | 1.847 ms / 252.3 MB | **0.666 ms / 167.8 MB** | **2.77x faster, 1.50x less VRAM** |

*Note: Absolute latencies scale with laptop GPU power/clock state while memory footprints and relative speedups remain consistent (e.g. under peak clock during `v0.9.0`, Colure Fused reached 24.64 ms / 41,555 tok/s vs PyTorch's 29.63 ms / 34,557 tok/s).*
