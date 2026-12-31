import ctypes
import os
from pathlib import Path

# Register CUDA bin directories on Windows so nvrtc/cublas DLLs resolve automatically
if os.name == "nt":
    cuda_path = os.environ.get(
        "CUDA_PATH",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5",
    )
    for sub in (r"bin\x64", "bin"):
        p = Path(cuda_path) / sub
        if p.is_dir():
            os.add_dll_directory(str(p))

_PKG_DIR = Path(__file__).resolve().parent
_ROOT = _PKG_DIR.parent
_DLL_CANDIDATES = [
    _PKG_DIR / "colure_core.dll",
    _PKG_DIR / "libcolure_core.so",
    _PKG_DIR / "libcolure_core.dylib",
    _ROOT / "target" / "release" / "colure_core.dll",
    _ROOT / "target" / "debug" / "colure_core.dll",
    _ROOT / "target" / "release" / "libcolure_core.so",
    _ROOT / "target" / "release" / "libcolure_core.dylib",
]

_DLL_PATH = next((p for p in _DLL_CANDIDATES if p.exists()), None)
if _DLL_PATH is None:
    raise FileNotFoundError(
        "Could not find compiled colure_core library. Run `cargo build --release` first."
    )

lib = ctypes.CDLL(str(_DLL_PATH))

c_ptr = ctypes.c_uint64
c_void_p = ctypes.c_void_p
c_size_t = ctypes.c_size_t
c_int = ctypes.c_int
c_int64 = ctypes.c_int64
c_float = ctypes.c_float
c_uint64 = ctypes.c_uint64

# Signatures
lib.colure_last_error.restype = ctypes.c_char_p
lib.colure_init.restype = c_int
lib.colure_sync.restype = c_int
lib.colure_has_cuda.restype = c_int
lib.colure_set_backend.argtypes = [c_int]
lib.colure_set_backend.restype = c_int
lib.colure_get_backend.restype = c_int

lib.colure_device_info.argtypes = [
    ctypes.c_char_p, c_int,
    ctypes.POINTER(c_int), ctypes.POINTER(c_int), ctypes.POINTER(c_int),
]
lib.colure_device_info.restype = c_int

lib.colure_alloc.argtypes = [c_size_t]
lib.colure_alloc.restype = c_ptr
lib.colure_free.argtypes = [c_ptr]
lib.colure_free.restype = None
lib.colure_empty_cache.restype = c_int
lib.colure_reset_peak_mem.restype = c_int

lib.colure_mem_stats.argtypes = [
    ctypes.POINTER(c_uint64), ctypes.POINTER(c_uint64),
    ctypes.POINTER(c_uint64), ctypes.POINTER(c_uint64),
    ctypes.POINTER(c_uint64), ctypes.POINTER(c_uint64),
]
lib.colure_mem_stats.restype = c_int

lib.colure_htod.argtypes = [c_ptr, c_void_p, c_size_t]
lib.colure_htod.restype = c_int
lib.colure_dtoh.argtypes = [c_void_p, c_ptr, c_size_t]
lib.colure_dtoh.restype = c_int
lib.colure_dtod.argtypes = [c_ptr, c_ptr, c_size_t]
lib.colure_dtod.restype = c_int
lib.colure_zero.argtypes = [c_ptr, c_size_t]
lib.colure_zero.restype = c_int

lib.colure_gemm_f32.argtypes = [
    c_ptr, c_ptr, c_ptr, c_int, c_int, c_int, c_int, c_int, c_float, c_float
]
lib.colure_gemm_f32.restype = c_int

lib.colure_gemm_fp16_tc.argtypes = [
    c_ptr, c_ptr, c_ptr, c_int, c_int, c_int, c_int, c_int, c_float, c_float
]
lib.colure_gemm_fp16_tc.restype = c_int

lib.colure_rmsnorm_fwd.argtypes = [c_ptr, c_ptr, c_ptr, c_ptr, c_int, c_int, c_float]
lib.colure_rmsnorm_fwd.restype = c_int
lib.colure_rmsnorm_residual_fwd.argtypes = [
    c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_int, c_int, c_float
]
lib.colure_rmsnorm_residual_fwd.restype = c_int
lib.colure_rmsnorm_bwd.argtypes = [c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_int, c_int]
lib.colure_rmsnorm_bwd.restype = c_int

lib.colure_rope_inplace.argtypes = [c_ptr, c_int, c_int, c_int, c_int, c_int, c_float, c_int]
lib.colure_rope_inplace.restype = c_int
lib.colure_rope.argtypes = [c_ptr, c_ptr, c_int, c_int, c_int, c_int, c_int, c_float, c_int]
lib.colure_rope.restype = c_int

lib.colure_swiglu_fwd.argtypes = [c_ptr, c_ptr, c_ptr, c_int64]
lib.colure_swiglu_fwd.restype = c_int
lib.colure_swiglu_bwd.argtypes = [c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_int64]
lib.colure_swiglu_bwd.restype = c_int

lib.colure_flash_attn_fwd.argtypes = [
    c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_int, c_int, c_int, c_int, c_float, c_int
]
lib.colure_flash_attn_fwd.restype = c_int
lib.colure_flash_attn_bwd.argtypes = [
    c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_ptr,
    c_int, c_int, c_int, c_int, c_float, c_int
]
lib.colure_flash_attn_bwd.restype = c_int

lib.colure_fused_cross_entropy.argtypes = [
    c_ptr, c_ptr, c_ptr, c_ptr, c_int, c_int, c_float
]
lib.colure_fused_cross_entropy.restype = c_int

lib.colure_embedding_fwd.argtypes = [c_ptr, c_ptr, c_ptr, c_int, c_int]
lib.colure_embedding_fwd.restype = c_int
lib.colure_embedding_bwd.argtypes = [c_ptr, c_ptr, c_ptr, c_int, c_int]
lib.colure_embedding_bwd.restype = c_int

lib.colure_add_f32.argtypes = [c_ptr, c_ptr, c_ptr, c_int64]
lib.colure_add_f32.restype = c_int
lib.colure_sub_f32.argtypes = [c_ptr, c_ptr, c_ptr, c_int64]
lib.colure_sub_f32.restype = c_int
lib.colure_mul_f32.argtypes = [c_ptr, c_ptr, c_ptr, c_int64]
lib.colure_mul_f32.restype = c_int
lib.colure_axpy_f32.argtypes = [c_ptr, c_ptr, c_float, c_int64]
lib.colure_axpy_f32.restype = c_int
lib.colure_unary_f32.argtypes = [c_int, c_ptr, c_ptr, c_int64]
lib.colure_unary_f32.restype = c_int
lib.colure_unary_bwd_f32.argtypes = [c_int, c_ptr, c_ptr, c_ptr, c_int64]
lib.colure_unary_bwd_f32.restype = c_int
lib.colure_add_bias.argtypes = [c_ptr, c_ptr, c_int, c_int]
lib.colure_add_bias.restype = c_int
lib.colure_sum_rows.argtypes = [c_ptr, c_ptr, c_int, c_int]
lib.colure_sum_rows.restype = c_int

lib.colure_fused_adamw.argtypes = [
    c_ptr, c_ptr, c_ptr, c_ptr, c_int64,
    c_float, c_float, c_float, c_float, c_float, c_float, c_float, c_float, c_int
]
lib.colure_fused_adamw.restype = c_int

lib.colure_fused_adamw_multi.argtypes = [
    c_int,
    ctypes.POINTER(c_ptr),
    ctypes.POINTER(c_ptr),
    ctypes.POINTER(c_ptr),
    ctypes.POINTER(c_ptr),
    ctypes.POINTER(c_int64),
    ctypes.POINTER(c_float),
    c_float, c_float, c_float, c_float, c_float, c_float, c_float, c_int,
]
lib.colure_fused_adamw_multi.restype = c_int

lib.colure_quantize_int8.argtypes = [c_ptr, c_ptr, c_ptr, c_int, c_int]
lib.colure_quantize_int8.restype = c_int
lib.colure_fused_int8_gemm.argtypes = [c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_int, c_int, c_int]
lib.colure_fused_int8_gemm.restype = c_int

lib.colure_quantize_int4.argtypes = [c_ptr, c_ptr, c_ptr, c_ptr, c_int, c_int, c_int]
lib.colure_quantize_int4.restype = c_int
lib.colure_fused_int4_gemm.argtypes = [
    c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_int, c_int, c_int, c_int
]
lib.colure_fused_int4_gemm.restype = c_int

lib.colure_qat_fake_quant.argtypes = [
    c_int, c_ptr, c_ptr, c_ptr, c_float, c_float, c_float, c_int64
]
lib.colure_qat_fake_quant.restype = c_int

lib.colure_permute_bthd_bhtd.argtypes = [c_ptr, c_ptr, c_int, c_int, c_int, c_int, c_int]
lib.colure_permute_bthd_bhtd.restype = c_int

lib.colure_householder_deltanet_fwd.argtypes = [
    c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_ptr,
    c_int, c_int, c_int, c_int, c_float,
]
lib.colure_householder_deltanet_fwd.restype = c_int

lib.colure_householder_deltanet_wy_fwd.argtypes = [
    c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_ptr,
    c_int, c_int, c_int, c_int, c_float,
]
lib.colure_householder_deltanet_wy_fwd.restype = c_int

lib.colure_householder_deltanet_bwd.argtypes = [
    c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_ptr,
    c_ptr, c_ptr, c_ptr, c_ptr, c_ptr,
    c_int, c_int, c_int, c_int, c_float,
]
lib.colure_householder_deltanet_bwd.restype = c_int

lib.colure_householder_deltanet_step.argtypes = [
    c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_int, c_int, c_float
]
lib.colure_householder_deltanet_step.restype = c_int

lib.colure_kv_cache_update.argtypes = [
    c_ptr, c_ptr, c_ptr, c_ptr, c_int, c_int, c_int, c_int, c_int, c_int
]
lib.colure_kv_cache_update.restype = c_int

lib.colure_flash_attn_decode.argtypes = [
    c_ptr, c_ptr, c_ptr, c_ptr, c_int, c_int, c_int, c_int, c_int, c_float
]
lib.colure_flash_attn_decode.restype = c_int

lib.colure_jit_fused_elem.argtypes = [
    ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(c_ptr), c_int, c_ptr, c_int64
]
lib.colure_jit_fused_elem.restype = c_int

lib.colure_layernorm_fwd.argtypes = [
    c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_int, c_int, c_float
]
lib.colure_layernorm_fwd.restype = c_int

lib.colure_layernorm_bwd.argtypes = [
    c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_ptr, c_int, c_int
]
lib.colure_layernorm_bwd.restype = c_int

lib.colure_split_3.argtypes = [c_ptr, c_ptr, c_ptr, c_ptr, c_int, c_int]
lib.colure_split_3.restype = c_int
lib.colure_concat_3.argtypes = [c_ptr, c_ptr, c_ptr, c_ptr, c_int, c_int]
lib.colure_concat_3.restype = c_int
lib.colure_split_2.argtypes = [c_ptr, c_ptr, c_ptr, c_int, c_int]
lib.colure_split_2.restype = c_int
lib.colure_concat_2.argtypes = [c_ptr, c_ptr, c_ptr, c_int, c_int]
lib.colure_concat_2.restype = c_int

lib.colure_swiglu_packed_fwd.argtypes = [c_ptr, c_ptr, c_int, c_int]
lib.colure_swiglu_packed_fwd.restype = c_int
lib.colure_swiglu_packed_bwd.argtypes = [c_ptr, c_ptr, c_ptr, c_int, c_int]
lib.colure_swiglu_packed_bwd.restype = c_int
lib.colure_split_qkv_rope.argtypes = [
    c_ptr, c_ptr, c_ptr, c_ptr, c_int, c_int, c_int, c_int, c_int, c_float
]
lib.colure_split_qkv_rope.restype = c_int
lib.colure_concat_qkv_rope_bwd.argtypes = [
    c_ptr, c_ptr, c_ptr, c_ptr, c_int, c_int, c_int, c_int, c_int, c_float
]
lib.colure_concat_qkv_rope_bwd.restype = c_int

# CUDA Graphs
lib.colure_graph_begin_capture.argtypes = []
lib.colure_graph_begin_capture.restype = c_int
lib.colure_graph_end_capture.argtypes = [ctypes.POINTER(c_uint64)]
lib.colure_graph_end_capture.restype = c_int
lib.colure_graph_abort_capture.argtypes = []
lib.colure_graph_abort_capture.restype = c_int
lib.colure_graph_launch.argtypes = [c_uint64]
lib.colure_graph_launch.restype = c_int
lib.colure_graph_destroy.argtypes = [c_uint64]
lib.colure_graph_destroy.restype = c_int

# General Tensor Ops & Native GPU Conv2d
lib.colure_scale_f32.argtypes = [c_ptr, c_float, c_ptr, c_int64]
lib.colure_scale_f32.restype = c_int
lib.colure_fill_f32.argtypes = [c_ptr, c_float, c_int64]
lib.colure_fill_f32.restype = c_int
lib.colure_fill_from_scalar_f32.argtypes = [c_ptr, c_float, c_ptr, c_int64]
lib.colure_fill_from_scalar_f32.restype = c_int
lib.colure_add_scalar_f32.argtypes = [c_ptr, c_float, c_ptr, c_int64]
lib.colure_add_scalar_f32.restype = c_int
lib.colure_div_f32.argtypes = [c_ptr, c_ptr, c_ptr, c_int64]
lib.colure_div_f32.restype = c_int
lib.colure_exp_f32.argtypes = [c_ptr, c_ptr, c_int64]
lib.colure_exp_f32.restype = c_int
lib.colure_log_f32.argtypes = [c_ptr, c_ptr, c_int64]
lib.colure_log_f32.restype = c_int
lib.colure_sqrt_f32.argtypes = [c_ptr, c_ptr, c_int64]
lib.colure_sqrt_f32.restype = c_int
lib.colure_transpose_2d_f32.argtypes = [c_ptr, c_ptr, c_int, c_int]
lib.colure_transpose_2d_f32.restype = c_int
lib.colure_reduce_sum_f32.argtypes = [c_ptr, c_ptr, c_int64]
lib.colure_reduce_sum_f32.restype = c_int
lib.colure_im2col_f32.argtypes = [
    c_ptr, c_ptr, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int
]
lib.colure_im2col_f32.restype = c_int
lib.colure_im2col_f16.argtypes = [
    c_ptr, c_ptr, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int
]
lib.colure_im2col_f16.restype = c_int
lib.colure_col2im_f32.argtypes = [
    c_ptr, c_ptr, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int
]
lib.colure_col2im_f32.restype = c_int
lib.colure_nhwc_to_nchw_f32.argtypes = [c_ptr, c_ptr, c_int, c_int, c_int]
lib.colure_nhwc_to_nchw_f32.restype = c_int
lib.colure_nchw_to_nhwc_f32.argtypes = [c_ptr, c_ptr, c_int, c_int, c_int]
lib.colure_nchw_to_nhwc_f32.restype = c_int

# Native BF16 / FP16 Cast & Tensor-Core GEMM
lib.colure_cast_f32_to_f16.argtypes = [c_ptr, c_ptr, c_int64]
lib.colure_cast_f32_to_f16.restype = c_int
lib.colure_cast_f16_to_f32.argtypes = [c_ptr, c_ptr, c_int64]
lib.colure_cast_f16_to_f32.restype = c_int
lib.colure_cast_f32_to_bf16.argtypes = [c_ptr, c_ptr, c_int64]
lib.colure_cast_f32_to_bf16.restype = c_int
lib.colure_cast_bf16_to_f32.argtypes = [c_ptr, c_ptr, c_int64]
lib.colure_cast_bf16_to_f32.restype = c_int
lib.colure_gemm_bf16.argtypes = [
    c_ptr, c_ptr, c_ptr, c_int, c_int, c_int, c_int, c_int, c_float, c_float, c_int
]
lib.colure_gemm_bf16.restype = c_int
lib.colure_gemm_fp16.argtypes = [
    c_ptr, c_ptr, c_ptr, c_int, c_int, c_int, c_int, c_int, c_float, c_float, c_int
]
lib.colure_gemm_fp16.restype = c_int
lib.colure_has_wgpu.argtypes = []
lib.colure_has_wgpu.restype = c_int


def check(code: int, op: str = "") -> None:
    if code != 0:
        err = lib.colure_last_error()
        msg = err.decode("utf-8", errors="replace") if err else f"error code {code}"
        raise RuntimeError(f"Colure CUDA error ({op}): {msg}")


def init() -> None:
    check(lib.colure_init(), "init")


def device_info() -> dict:
    init()
    buf = ctypes.create_string_buffer(256)
    maj, mn, sm = c_int(), c_int(), c_int()
    check(lib.colure_device_info(buf, 256, ctypes.byref(maj), ctypes.byref(mn), ctypes.byref(sm)), "device_info")
    return {
        "name": buf.value.decode("utf-8", errors="replace"),
        "compute_capability": (maj.value, mn.value),
        "sm_count": sm.value,
    }


def memory_stats() -> dict:
    a, pa, r, pr, hits, allocs = c_uint64(), c_uint64(), c_uint64(), c_uint64(), c_uint64(), c_uint64()
    check(
        lib.colure_mem_stats(
            ctypes.byref(a), ctypes.byref(pa),
            ctypes.byref(r), ctypes.byref(pr),
            ctypes.byref(hits), ctypes.byref(allocs),
        ),
        "mem_stats",
    )
    return {
        "active_bytes": a.value,
        "peak_active_bytes": pa.value,
        "reserved_bytes": r.value,
        "peak_reserved_bytes": pr.value,
        "cache_hits": hits.value,
        "total_allocs": allocs.value,
    }


def synchronize() -> None:
    check(lib.colure_sync(), "sync")


def empty_cache() -> None:
    check(lib.colure_empty_cache(), "empty_cache")


def reset_peak_memory_stats() -> None:
    check(lib.colure_reset_peak_mem(), "reset_peak_mem")


def set_device(device: str) -> str:
    dev = device.lower()
    if dev == "auto":
        if lib.colure_has_cuda():
            mode = 0
        elif lib.colure_has_wgpu():
            mode = 2
        else:
            mode = 1
    elif dev == "cuda":
        mode = 0
    elif dev == "cpu":
        mode = 1
    elif dev == "wgpu":
        mode = 2
    else:
        raise ValueError(f"Unknown device '{device}' (expected 'cuda', 'wgpu', 'cpu', or 'auto')")
    check(lib.colure_set_backend(mode), "set_device")
    return get_device()


def get_device() -> str:
    mode = lib.colure_get_backend()
    if mode == 2:
        return "wgpu"
    if mode == 1:
        return "cpu"
    return "cuda"
