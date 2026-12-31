use std::os::raw::c_void;

use crate::cuda::context::CudaRuntime;
use crate::cuda::ffi::*;
use crate::kernels::ensure_all_kernels;

#[inline]
fn div_ceil(a: u64, b: u64) -> u32 {
    ((a + b - 1) / b) as u32
}

/// Row-major GEMM using cuBLAS Tensor Cores (TF32):
/// C[M, N] = alpha * opA(A) @ opB(B) + beta * C[M, N]
pub fn gemm_f32(
    rt: &CudaRuntime,
    a: CUdeviceptr,
    b: CUdeviceptr,
    c: CUdeviceptr,
    m: i32,
    n: i32,
    k: i32,
    trans_a: bool,
    trans_b: bool,
    alpha: f32,
    beta: f32,
) -> Result<(), String> {
    let (op_b, lda) = if trans_b {
        (CUBLAS_OP_T, k)
    } else {
        (CUBLAS_OP_N, n)
    };
    let (op_a, ldb) = if trans_a {
        (CUBLAS_OP_T, m)
    } else {
        (CUBLAS_OP_N, k)
    };
    let ldc = n;

    check_cublas(
        unsafe {
            cublasGemmEx(
                rt.cublas,
                op_b,
                op_a,
                n,
                m,
                k,
                &alpha as *const f32 as *const c_void,
                b as *const c_void,
                CUDA_R_32F,
                lda,
                a as *const c_void,
                CUDA_R_32F,
                ldb,
                &beta as *const f32 as *const c_void,
                c as *mut c_void,
                CUDA_R_32F,
                ldc,
                CUBLAS_COMPUTE_32F_FAST_TF32,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        },
        "cublasGemmEx(f32_tf32)",
    )
}

pub fn rmsnorm_fwd(
    rt: &mut CudaRuntime,
    x: CUdeviceptr,
    w: CUdeviceptr,
    y: CUdeviceptr,
    rstd: CUdeviceptr,
    n: i32,
    d: i32,
    eps: f32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("rmsnorm_fwd_f32").unwrap();
    let threads = (d.min(1024) as u32).next_power_of_two().clamp(32, 1024);
    let mut x = x;
    let mut w = w;
    let mut y = y;
    let mut rstd = rstd;
    let mut n = n;
    let mut d = d;
    let mut eps = eps;
    let mut params: [*mut c_void; 7] = [
        &mut x as *mut _ as *mut c_void,
        &mut w as *mut _ as *mut c_void,
        &mut y as *mut _ as *mut c_void,
        &mut rstd as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut d as *mut _ as *mut c_void,
        &mut eps as *mut _ as *mut c_void,
    ];
    rt.launch(func, (n as u32, 1, 1), (threads, 1, 1), 0, &mut params)
}

pub fn rmsnorm_residual_fwd(
    rt: &mut CudaRuntime,
    x: CUdeviceptr,
    residual: CUdeviceptr,
    w: CUdeviceptr,
    h_out: CUdeviceptr,
    y_out: CUdeviceptr,
    rstd: CUdeviceptr,
    n: i32,
    d: i32,
    eps: f32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("rmsnorm_residual_fwd_f32").unwrap();
    let threads = (d.min(1024) as u32).next_power_of_two().clamp(32, 1024);
    let mut x = x;
    let mut residual = residual;
    let mut w = w;
    let mut h_out = h_out;
    let mut y_out = y_out;
    let mut rstd = rstd;
    let mut n = n;
    let mut d = d;
    let mut eps = eps;
    let mut params: [*mut c_void; 9] = [
        &mut x as *mut _ as *mut c_void,
        &mut residual as *mut _ as *mut c_void,
        &mut w as *mut _ as *mut c_void,
        &mut h_out as *mut _ as *mut c_void,
        &mut y_out as *mut _ as *mut c_void,
        &mut rstd as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut d as *mut _ as *mut c_void,
        &mut eps as *mut _ as *mut c_void,
    ];
    rt.launch(func, (n as u32, 1, 1), (threads, 1, 1), 0, &mut params)
}

pub fn rmsnorm_bwd(
    rt: &mut CudaRuntime,
    dy: CUdeviceptr,
    x: CUdeviceptr,
    w: CUdeviceptr,
    rstd: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    n: i32,
    d: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("rmsnorm_bwd_f32").unwrap();
    let threads = (d.min(1024) as u32).next_power_of_two().clamp(32, 1024);
    let mut dy = dy;
    let mut x = x;
    let mut w = w;
    let mut rstd = rstd;
    let mut dx = dx;
    let mut dw = dw;
    let mut n = n;
    let mut d = d;
    let mut params: [*mut c_void; 8] = [
        &mut dy as *mut _ as *mut c_void,
        &mut x as *mut _ as *mut c_void,
        &mut w as *mut _ as *mut c_void,
        &mut rstd as *mut _ as *mut c_void,
        &mut dx as *mut _ as *mut c_void,
        &mut dw as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut d as *mut _ as *mut c_void,
    ];
    rt.launch(func, (n as u32, 1, 1), (threads, 1, 1), 0, &mut params)
}

pub fn rope(
    rt: &mut CudaRuntime,
    x_in: CUdeviceptr,
    x_out: CUdeviceptr,
    b: i32,
    t: i32,
    h: i32,
    d: i32,
    pos_offset: i32,
    theta_base: f32,
    is_backward: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("rope_f32").unwrap();
    let total = (b as u64) * (t as u64) * (h as u64) * ((d / 2) as u64);
    let threads = 256u32;
    let blocks = div_ceil(total, threads as u64);
    let mut x_in = x_in;
    let mut x_out = x_out;
    let mut b = b;
    let mut t = t;
    let mut h = h;
    let mut d = d;
    let mut pos_offset = pos_offset;
    let mut theta_base = theta_base;
    let mut is_backward = is_backward;
    let mut params: [*mut c_void; 9] = [
        &mut x_in as *mut _ as *mut c_void,
        &mut x_out as *mut _ as *mut c_void,
        &mut b as *mut _ as *mut c_void,
        &mut t as *mut _ as *mut c_void,
        &mut h as *mut _ as *mut c_void,
        &mut d as *mut _ as *mut c_void,
        &mut pos_offset as *mut _ as *mut c_void,
        &mut theta_base as *mut _ as *mut c_void,
        &mut is_backward as *mut _ as *mut c_void,
    ];
    rt.launch(func, (blocks, 1, 1), (threads, 1, 1), 0, &mut params)
}

pub fn swiglu_fwd(
    rt: &mut CudaRuntime,
    gate: CUdeviceptr,
    up: CUdeviceptr,
    out: CUdeviceptr,
    n: i64,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("swiglu_fwd_f32").unwrap();
    let threads = 256u32;
    let blocks = div_ceil(n as u64, threads as u64);
    let mut gate = gate;
    let mut up = up;
    let mut out = out;
    let mut n = n;
    let mut params: [*mut c_void; 4] = [
        &mut gate as *mut _ as *mut c_void,
        &mut up as *mut _ as *mut c_void,
        &mut out as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
    ];
    rt.launch(func, (blocks, 1, 1), (threads, 1, 1), 0, &mut params)
}

pub fn swiglu_bwd(
    rt: &mut CudaRuntime,
    dout: CUdeviceptr,
    gate: CUdeviceptr,
    up: CUdeviceptr,
    dgate: CUdeviceptr,
    dup: CUdeviceptr,
    n: i64,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("swiglu_bwd_f32").unwrap();
    let threads = 256u32;
    let blocks = div_ceil(n as u64, threads as u64);
    let mut dout = dout;
    let mut gate = gate;
    let mut up = up;
    let mut dgate = dgate;
    let mut dup = dup;
    let mut n = n;
    let mut params: [*mut c_void; 6] = [
        &mut dout as *mut _ as *mut c_void,
        &mut gate as *mut _ as *mut c_void,
        &mut up as *mut _ as *mut c_void,
        &mut dgate as *mut _ as *mut c_void,
        &mut dup as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
    ];
    rt.launch(func, (blocks, 1, 1), (threads, 1, 1), 0, &mut params)
}

pub fn flash_attn_fwd(
    rt: &mut CudaRuntime,
    q: CUdeviceptr,
    k: CUdeviceptr,
    v: CUdeviceptr,
    o: CUdeviceptr,
    l: CUdeviceptr,
    b: i32,
    t: i32,
    h: i32,
    d: i32,
    scale: f32,
    causal: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let is_causal = causal & 1;
    let use_fp16 = (causal & 2) != 0;

    // Tensor-Core recomputing FlashAttention fast path for T <= 512 (zero persistent T*T VRAM!)
    if t <= 512 {
        let bh = b * h;
        let td_elems = (bh as usize) * (t as usize) * (d as usize);
        let tt_elems = (bh as usize) * (t as usize) * (t as usize);
        let td_bytes = td_elems * 4;
        let tt_bytes = tt_elems * 4;
        let q_h = rt.allocator.alloc(td_bytes)?;
        let k_h = rt.allocator.alloc(td_bytes)?;
        let v_h = rt.allocator.alloc(td_bytes)?;
        let o_h = rt.allocator.alloc(td_bytes)?;
        let mut s_buf = rt.allocator.alloc(tt_bytes)?;

        let mut res = permute_bthd_bhtd(rt, q, q_h, b, t, h, d, 0);
        if res.is_ok() {
            res = permute_bthd_bhtd(rt, k, k_h, b, t, h, d, 0);
        }
        if res.is_ok() {
            res = permute_bthd_bhtd(rt, v, v_h, b, t, h, d, 0);
        }

        let stride_td = (t as i64) * (d as i64);
        let stride_tt = (t as i64) * (t as i64);
        let zero: f32 = 0.0;
        let one: f32 = 1.0;

        if use_fp16 {
            let q_f16 = rt.allocator.alloc(td_elems * 2)?;
            let k_f16 = rt.allocator.alloc(td_elems * 2)?;
            let v_f16 = rt.allocator.alloc(td_elems * 2)?;
            let p_f16 = rt.allocator.alloc(tt_elems * 2)?;
            if res.is_ok() {
                res = cast_f32_to_f16(rt, q_h, q_f16, td_elems as i64);
            }
            if res.is_ok() {
                res = cast_f32_to_f16(rt, k_h, k_f16, td_elems as i64);
            }
            if res.is_ok() {
                res = cast_f32_to_f16(rt, v_h, v_f16, td_elems as i64);
            }
            if res.is_ok() {
                res = check_cublas(
                    unsafe {
                        cublasGemmStridedBatchedEx(
                            rt.cublas,
                            CUBLAS_OP_T,
                            CUBLAS_OP_N,
                            t,
                            t,
                            d,
                            &scale as *const f32 as *const c_void,
                            k_f16 as *const c_void,
                            CUDA_R_16F,
                            d,
                            stride_td,
                            q_f16 as *const c_void,
                            CUDA_R_16F,
                            d,
                            stride_td,
                            &zero as *const f32 as *const c_void,
                            s_buf as *mut c_void,
                            CUDA_R_32F,
                            t,
                            stride_tt,
                            bh,
                            CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                        )
                    },
                    "fa_fp16_fwd_qk",
                );
            }
            if res.is_ok() {
                let f_sm = rt.kernels.get("causal_softmax_inplace_f32").unwrap();
                let threads = (t.min(256) as u32).next_power_of_two().clamp(32, 256);
                let mut l_p = l;
                let mut bh_i = bh;
                let mut t_i = t;
                let mut c_i = is_causal;
                let mut params: [*mut c_void; 5] = [
                    &mut s_buf as *mut _ as *mut c_void,
                    &mut l_p as *mut _ as *mut c_void,
                    &mut bh_i as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut c_i as *mut _ as *mut c_void,
                ];
                res = rt.launch(
                    f_sm,
                    (t as u32, bh as u32, 1),
                    (threads, 1, 1),
                    0,
                    &mut params,
                );
            }
            if res.is_ok() {
                res = cast_f32_to_f16(rt, s_buf, p_f16, tt_elems as i64);
            }
            if res.is_ok() {
                res = check_cublas(
                    unsafe {
                        cublasGemmStridedBatchedEx(
                            rt.cublas,
                            CUBLAS_OP_N,
                            CUBLAS_OP_N,
                            d,
                            t,
                            t,
                            &one as *const f32 as *const c_void,
                            v_f16 as *const c_void,
                            CUDA_R_16F,
                            d,
                            stride_td,
                            p_f16 as *const c_void,
                            CUDA_R_16F,
                            t,
                            stride_tt,
                            &zero as *const f32 as *const c_void,
                            o_h as *mut c_void,
                            CUDA_R_32F,
                            d,
                            stride_td,
                            bh,
                            CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                        )
                    },
                    "fa_fp16_fwd_pv",
                );
            }
            rt.allocator.free(q_f16);
            rt.allocator.free(k_f16);
            rt.allocator.free(v_f16);
            rt.allocator.free(p_f16);
        } else {
            // S = scale * Q_h @ K_h^T (TF32)
            if res.is_ok() {
                res = check_cublas(
                    unsafe {
                        cublasGemmStridedBatchedEx(
                            rt.cublas,
                            CUBLAS_OP_T,
                            CUBLAS_OP_N,
                            t,
                            t,
                            d,
                            &scale as *const f32 as *const c_void,
                            k_h as *const c_void,
                            CUDA_R_32F,
                            d,
                            stride_td,
                            q_h as *const c_void,
                            CUDA_R_32F,
                            d,
                            stride_td,
                            &zero as *const f32 as *const c_void,
                            s_buf as *mut c_void,
                            CUDA_R_32F,
                            t,
                            stride_tt,
                            bh,
                            CUBLAS_COMPUTE_32F_FAST_TF32,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                        )
                    },
                    "fa_tc_fwd_qk",
                );
            }

            // In-place causal softmax: S -> P, save L = logsumexp
            if res.is_ok() {
                let f_sm = rt.kernels.get("causal_softmax_inplace_f32").unwrap();
                let threads = (t.min(256) as u32).next_power_of_two().clamp(32, 256);
                let mut l_p = l;
                let mut bh_i = bh;
                let mut t_i = t;
                let mut c_i = is_causal;
                let mut params: [*mut c_void; 5] = [
                    &mut s_buf as *mut _ as *mut c_void,
                    &mut l_p as *mut _ as *mut c_void,
                    &mut bh_i as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut c_i as *mut _ as *mut c_void,
                ];
                res = rt.launch(
                    f_sm,
                    (t as u32, bh as u32, 1),
                    (threads, 1, 1),
                    0,
                    &mut params,
                );
            }

            // O_h = P @ V_h (TF32)
            if res.is_ok() {
                res = check_cublas(
                    unsafe {
                        cublasGemmStridedBatchedEx(
                            rt.cublas,
                            CUBLAS_OP_N,
                            CUBLAS_OP_N,
                            d,
                            t,
                            t,
                            &one as *const f32 as *const c_void,
                            v_h as *const c_void,
                            CUDA_R_32F,
                            d,
                            stride_td,
                            s_buf as *const c_void,
                            CUDA_R_32F,
                            t,
                            stride_tt,
                            &zero as *const f32 as *const c_void,
                            o_h as *mut c_void,
                            CUDA_R_32F,
                            d,
                            stride_td,
                            bh,
                            CUBLAS_COMPUTE_32F_FAST_TF32,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                        )
                    },
                    "fa_tc_fwd_pv",
                );
            }
        }

        if res.is_ok() {
            res = permute_bthd_bhtd(rt, o_h, o, b, t, h, d, 1);
        }

        rt.allocator.free(q_h);
        rt.allocator.free(k_h);
        rt.allocator.free(v_h);
        rt.allocator.free(o_h);
        rt.allocator.free(s_buf);
        return res;
    }

    // Block-Tiled FP16 Tensor-Core FlashAttention-2 for ANY T > 512 (O(T) VRAM!)
    const BC: i32 = 256;
    let bh = b * h;
    let td_elems = (bh as usize) * (t as usize) * (d as usize);
    let td_f32_bytes = td_elems * 4;
    let td_f16_bytes = td_elems * 2;
    let ml_bytes = (bh as usize) * (t as usize) * 4;
    let tile_elems = (bh as usize) * (t as usize) * (BC as usize);

    let q_h = rt.allocator.alloc(td_f32_bytes)?;
    let k_h = rt.allocator.alloc(td_f32_bytes)?;
    let v_h = rt.allocator.alloc(td_f32_bytes)?;
    let q_f16 = rt.allocator.alloc(td_f16_bytes)?;
    let k_f16 = rt.allocator.alloc(td_f16_bytes)?;
    let v_f16 = rt.allocator.alloc(td_f16_bytes)?;

    let mut res = permute_bthd_bhtd(rt, q, q_h, b, t, h, d, 0);
    if res.is_ok() {
        res = permute_bthd_bhtd(rt, k, k_h, b, t, h, d, 0);
    }
    if res.is_ok() {
        res = permute_bthd_bhtd(rt, v, v_h, b, t, h, d, 0);
    }
    if res.is_ok() {
        res = cast_f32_to_f16(rt, q_h, q_f16, td_elems as i64);
    }
    if res.is_ok() {
        res = cast_f32_to_f16(rt, k_h, k_f16, td_elems as i64);
    }
    if res.is_ok() {
        res = cast_f32_to_f16(rt, v_h, v_f16, td_elems as i64);
    }
    // Free FP32 permuted Q/K/V immediately to halve peak VRAM!
    rt.allocator.free(q_h);
    rt.allocator.free(k_h);
    rt.allocator.free(v_h);

    let o_h = rt.allocator.alloc(td_f32_bytes)?;
    let m_buf = rt.allocator.alloc(ml_bytes)?;
    let l_buf = rt.allocator.alloc(ml_bytes)?;
    let mut s_tile = rt.allocator.alloc(tile_elems * 4)?;
    let mut p_tile_f16 = rt.allocator.alloc(tile_elems * 2)?;

    if res.is_ok() {
        res = rt.zero(o_h, td_f32_bytes);
    }
    if res.is_ok() {
        res = fill_f32(rt, m_buf, -1e30f32, (bh as i64) * (t as i64));
    }
    if res.is_ok() {
        res = rt.zero(l_buf, ml_bytes);
    }

    let f_sm = rt
        .kernels
        .get("flash_attn_tile_softmax_f32_to_f16")
        .unwrap();
    let f_fin = rt
        .kernels
        .get("flash_attn_finalize_bhtd_to_bthd_f32")
        .unwrap();
    let stride_td = (t as i64) * (d as i64);
    let zero: f32 = 0.0;
    let one: f32 = 1.0;

    if res.is_ok() {
        let mut k_start = 0i32;
        while k_start < t {
            let k_len = (t - k_start).min(BC);
            let q_start = if is_causal != 0 { k_start } else { 0 };
            let q_len = t - q_start;
            let q_f16_off = q_f16 + (q_start as u64) * (d as u64) * 2;
            let k_f16_off = k_f16 + (k_start as u64) * (d as u64) * 2;
            let v_f16_off = v_f16 + (k_start as u64) * (d as u64) * 2;
            let o_h_off = o_h + (q_start as u64) * (d as u64) * 4;
            let stride_sp = (q_len as i64) * (k_len as i64);

            // S_tile[bh, 0..q_len, 0..k_len] = scale * Q_f16 @ K_f16^T
            res = check_cublas(
                unsafe {
                    cublasGemmStridedBatchedEx(
                        rt.cublas,
                        CUBLAS_OP_T,
                        CUBLAS_OP_N,
                        k_len,
                        q_len,
                        d,
                        &scale as *const f32 as *const c_void,
                        k_f16_off as *const c_void,
                        CUDA_R_16F,
                        d,
                        stride_td,
                        q_f16_off as *const c_void,
                        CUDA_R_16F,
                        d,
                        stride_td,
                        &zero as *const f32 as *const c_void,
                        s_tile as *mut c_void,
                        CUDA_R_32F,
                        k_len,
                        stride_sp,
                        bh,
                        CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                    )
                },
                "fa2_tile_qk_fp16",
            );
            if res.is_err() {
                break;
            }

            // Online softmax (FP32 stats) -> P_tile (FP16) + rescale O_h
            let mut m_p = m_buf;
            let mut l_p = l_buf;
            let mut oh_p = o_h;
            let mut bh_i = bh;
            let mut t_i = t;
            let mut d_i = d;
            let mut qs_i = q_start;
            let mut ql_i = q_len;
            let mut ks_i = k_start;
            let mut kl_i = k_len;
            let mut c_i = is_causal;
            let mut p_sm: [*mut c_void; 13] = [
                &mut s_tile as *mut _ as *mut c_void,
                &mut p_tile_f16 as *mut _ as *mut c_void,
                &mut m_p as *mut _ as *mut c_void,
                &mut l_p as *mut _ as *mut c_void,
                &mut oh_p as *mut _ as *mut c_void,
                &mut bh_i as *mut _ as *mut c_void,
                &mut t_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut qs_i as *mut _ as *mut c_void,
                &mut ql_i as *mut _ as *mut c_void,
                &mut ks_i as *mut _ as *mut c_void,
                &mut kl_i as *mut _ as *mut c_void,
                &mut c_i as *mut _ as *mut c_void,
            ];
            res = rt.launch(
                f_sm,
                (q_len as u32, bh as u32, 1),
                (256, 1, 1),
                0,
                &mut p_sm,
            );
            if res.is_err() {
                break;
            }

            // O_h[bh, q_start..T, D] += P_tile_f16 @ V_f16
            res = check_cublas(
                unsafe {
                    cublasGemmStridedBatchedEx(
                        rt.cublas,
                        CUBLAS_OP_N,
                        CUBLAS_OP_N,
                        d,
                        q_len,
                        k_len,
                        &one as *const f32 as *const c_void,
                        v_f16_off as *const c_void,
                        CUDA_R_16F,
                        d,
                        stride_td,
                        p_tile_f16 as *const c_void,
                        CUDA_R_16F,
                        k_len,
                        stride_sp,
                        &one as *const f32 as *const c_void,
                        o_h_off as *mut c_void,
                        CUDA_R_32F,
                        d,
                        stride_td,
                        bh,
                        CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                    )
                },
                "fa2_tile_pv_fp16",
            );
            if res.is_err() {
                break;
            }
            k_start += BC;
        }
    }

    if res.is_ok() {
        let mut oh_p = o_h;
        let mut m_p = m_buf;
        let mut l_p = l_buf;
        let mut o_out = o;
        let mut l_out = l;
        let mut b_i = b;
        let mut t_i = t;
        let mut h_i = h;
        let mut d_i = d;
        let mut p_fin: [*mut c_void; 9] = [
            &mut oh_p as *mut _ as *mut c_void,
            &mut m_p as *mut _ as *mut c_void,
            &mut l_p as *mut _ as *mut c_void,
            &mut o_out as *mut _ as *mut c_void,
            &mut l_out as *mut _ as *mut c_void,
            &mut b_i as *mut _ as *mut c_void,
            &mut t_i as *mut _ as *mut c_void,
            &mut h_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
        ];
        res = rt.launch(
            f_fin,
            (div_ceil(td_elems as u64, 256), 1, 1),
            (256, 1, 1),
            0,
            &mut p_fin,
        );
    }

    rt.allocator.free(q_f16);
    rt.allocator.free(k_f16);
    rt.allocator.free(v_f16);
    rt.allocator.free(o_h);
    rt.allocator.free(m_buf);
    rt.allocator.free(l_buf);
    rt.allocator.free(s_tile);
    rt.allocator.free(p_tile_f16);
    res
}

pub fn flash_attn_bwd(
    rt: &mut CudaRuntime,
    q: CUdeviceptr,
    k: CUdeviceptr,
    v: CUdeviceptr,
    o: CUdeviceptr,
    do_ptr: CUdeviceptr,
    l: CUdeviceptr,
    dq: CUdeviceptr,
    dk: CUdeviceptr,
    dv: CUdeviceptr,
    b: i32,
    t: i32,
    h: i32,
    d: i32,
    scale: f32,
    causal: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;

    // Tensor-Core recomputing FlashAttention backward fast path for T <= 512
    if t <= 512 {
        let is_causal = causal & 1;
        let use_fp16 = (causal & 2) != 0;
        let bh = b * h;
        let td_elems = (bh as usize) * (t as usize) * (d as usize);
        let tt_elems = (bh as usize) * (t as usize) * (t as usize);
        let td_bytes = td_elems * 4;
        let tt_bytes = tt_elems * 4;
        let q_h = rt.allocator.alloc(td_bytes)?;
        let k_h = rt.allocator.alloc(td_bytes)?;
        let v_h = rt.allocator.alloc(td_bytes)?;
        let do_h = rt.allocator.alloc(td_bytes)?;
        let dq_h = rt.allocator.alloc(td_bytes)?;
        let dk_h = rt.allocator.alloc(td_bytes)?;
        let dv_h = rt.allocator.alloc(td_bytes)?;
        let mut s_buf = rt.allocator.alloc(tt_bytes)?;
        let mut dp_buf = rt.allocator.alloc(tt_bytes)?;

        let mut res = permute_bthd_bhtd(rt, q, q_h, b, t, h, d, 0);
        if res.is_ok() {
            res = permute_bthd_bhtd(rt, k, k_h, b, t, h, d, 0);
        }
        if res.is_ok() {
            res = permute_bthd_bhtd(rt, v, v_h, b, t, h, d, 0);
        }
        if res.is_ok() {
            res = permute_bthd_bhtd(rt, do_ptr, do_h, b, t, h, d, 0);
        }

        let stride_td = (t as i64) * (d as i64);
        let stride_tt = (t as i64) * (t as i64);
        let zero: f32 = 0.0;
        let one: f32 = 1.0;

        if use_fp16 {
            let q_f16 = rt.allocator.alloc(td_elems * 2)?;
            let k_f16 = rt.allocator.alloc(td_elems * 2)?;
            let v_f16 = rt.allocator.alloc(td_elems * 2)?;
            let do_f16 = rt.allocator.alloc(td_elems * 2)?;
            let p_f16 = rt.allocator.alloc(tt_elems * 2)?;
            let ds_f16 = rt.allocator.alloc(tt_elems * 2)?;
            if res.is_ok() {
                res = cast_f32_to_f16(rt, q_h, q_f16, td_elems as i64);
            }
            if res.is_ok() {
                res = cast_f32_to_f16(rt, k_h, k_f16, td_elems as i64);
            }
            if res.is_ok() {
                res = cast_f32_to_f16(rt, v_h, v_f16, td_elems as i64);
            }
            if res.is_ok() {
                res = cast_f32_to_f16(rt, do_h, do_f16, td_elems as i64);
            }
            if res.is_ok() {
                res = check_cublas(
                    unsafe {
                        cublasGemmStridedBatchedEx(
                            rt.cublas,
                            CUBLAS_OP_T,
                            CUBLAS_OP_N,
                            t,
                            t,
                            d,
                            &scale as *const f32 as *const c_void,
                            k_f16 as *const c_void,
                            CUDA_R_16F,
                            d,
                            stride_td,
                            q_f16 as *const c_void,
                            CUDA_R_16F,
                            d,
                            stride_td,
                            &zero as *const f32 as *const c_void,
                            s_buf as *mut c_void,
                            CUDA_R_32F,
                            t,
                            stride_tt,
                            bh,
                            CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                        )
                    },
                    "fa_fp16_bwd_s",
                );
            }
            if res.is_ok() {
                res = check_cublas(
                    unsafe {
                        cublasGemmStridedBatchedEx(
                            rt.cublas,
                            CUBLAS_OP_T,
                            CUBLAS_OP_N,
                            t,
                            t,
                            d,
                            &one as *const f32 as *const c_void,
                            v_f16 as *const c_void,
                            CUDA_R_16F,
                            d,
                            stride_td,
                            do_f16 as *const c_void,
                            CUDA_R_16F,
                            d,
                            stride_td,
                            &zero as *const f32 as *const c_void,
                            dp_buf as *mut c_void,
                            CUDA_R_32F,
                            t,
                            stride_tt,
                            bh,
                            CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                        )
                    },
                    "fa_fp16_bwd_dp",
                );
            }
            if res.is_ok() {
                let f_smb = rt.kernels.get("causal_softmax_bwd_f32").unwrap();
                let threads = (t.min(256) as u32).next_power_of_two().clamp(32, 256);
                let mut l_p = l;
                let mut bh_i = bh;
                let mut t_i = t;
                let mut sc_f = scale;
                let mut c_i = is_causal;
                let mut params: [*mut c_void; 7] = [
                    &mut s_buf as *mut _ as *mut c_void,
                    &mut dp_buf as *mut _ as *mut c_void,
                    &mut l_p as *mut _ as *mut c_void,
                    &mut bh_i as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut sc_f as *mut _ as *mut c_void,
                    &mut c_i as *mut _ as *mut c_void,
                ];
                res = rt.launch(
                    f_smb,
                    (t as u32, bh as u32, 1),
                    (threads, 1, 1),
                    0,
                    &mut params,
                );
            }
            if res.is_ok() {
                res = cast_f32_to_f16(rt, s_buf, p_f16, tt_elems as i64);
            }
            if res.is_ok() {
                res = cast_f32_to_f16(rt, dp_buf, ds_f16, tt_elems as i64);
            }
            if res.is_ok() {
                res = check_cublas(
                    unsafe {
                        cublasGemmStridedBatchedEx(
                            rt.cublas,
                            CUBLAS_OP_N,
                            CUBLAS_OP_T,
                            d,
                            t,
                            t,
                            &one as *const f32 as *const c_void,
                            do_f16 as *const c_void,
                            CUDA_R_16F,
                            d,
                            stride_td,
                            p_f16 as *const c_void,
                            CUDA_R_16F,
                            t,
                            stride_tt,
                            &zero as *const f32 as *const c_void,
                            dv_h as *mut c_void,
                            CUDA_R_32F,
                            d,
                            stride_td,
                            bh,
                            CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                        )
                    },
                    "fa_fp16_bwd_dv",
                );
            }
            if res.is_ok() {
                res = check_cublas(
                    unsafe {
                        cublasGemmStridedBatchedEx(
                            rt.cublas,
                            CUBLAS_OP_N,
                            CUBLAS_OP_N,
                            d,
                            t,
                            t,
                            &one as *const f32 as *const c_void,
                            k_f16 as *const c_void,
                            CUDA_R_16F,
                            d,
                            stride_td,
                            ds_f16 as *const c_void,
                            CUDA_R_16F,
                            t,
                            stride_tt,
                            &zero as *const f32 as *const c_void,
                            dq_h as *mut c_void,
                            CUDA_R_32F,
                            d,
                            stride_td,
                            bh,
                            CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                        )
                    },
                    "fa_fp16_bwd_dq",
                );
            }
            if res.is_ok() {
                res = check_cublas(
                    unsafe {
                        cublasGemmStridedBatchedEx(
                            rt.cublas,
                            CUBLAS_OP_N,
                            CUBLAS_OP_T,
                            d,
                            t,
                            t,
                            &one as *const f32 as *const c_void,
                            q_f16 as *const c_void,
                            CUDA_R_16F,
                            d,
                            stride_td,
                            ds_f16 as *const c_void,
                            CUDA_R_16F,
                            t,
                            stride_tt,
                            &zero as *const f32 as *const c_void,
                            dk_h as *mut c_void,
                            CUDA_R_32F,
                            d,
                            stride_td,
                            bh,
                            CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                        )
                    },
                    "fa_fp16_bwd_dk",
                );
            }
            rt.allocator.free(q_f16);
            rt.allocator.free(k_f16);
            rt.allocator.free(v_f16);
            rt.allocator.free(do_f16);
            rt.allocator.free(p_f16);
            rt.allocator.free(ds_f16);

            if res.is_ok() {
                res = permute_bthd_bhtd(rt, dq_h, dq, b, t, h, d, 1);
            }
            if res.is_ok() {
                res = permute_bthd_bhtd(rt, dk_h, dk, b, t, h, d, 1);
            }
            if res.is_ok() {
                res = permute_bthd_bhtd(rt, dv_h, dv, b, t, h, d, 1);
            }

            rt.allocator.free(q_h);
            rt.allocator.free(k_h);
            rt.allocator.free(v_h);
            rt.allocator.free(do_h);
            rt.allocator.free(dq_h);
            rt.allocator.free(dk_h);
            rt.allocator.free(dv_h);
            rt.allocator.free(s_buf);
            rt.allocator.free(dp_buf);
            return res;
        }

        // Recompute S = scale * Q_h @ K_h^T -> s_buf (TF32)
        if res.is_ok() {
            res = check_cublas(
                unsafe {
                    cublasGemmStridedBatchedEx(
                        rt.cublas,
                        CUBLAS_OP_T,
                        CUBLAS_OP_N,
                        t,
                        t,
                        d,
                        &scale as *const f32 as *const c_void,
                        k_h as *const c_void,
                        CUDA_R_32F,
                        d,
                        stride_td,
                        q_h as *const c_void,
                        CUDA_R_32F,
                        d,
                        stride_td,
                        &zero as *const f32 as *const c_void,
                        s_buf as *mut c_void,
                        CUDA_R_32F,
                        t,
                        stride_tt,
                        bh,
                        CUBLAS_COMPUTE_32F_FAST_TF32,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                    )
                },
                "fa_tc_bwd_s",
            );
        }

        // dP = dO_h @ V_h^T -> dp_buf
        if res.is_ok() {
            res = check_cublas(
                unsafe {
                    cublasGemmStridedBatchedEx(
                        rt.cublas,
                        CUBLAS_OP_T,
                        CUBLAS_OP_N,
                        t,
                        t,
                        d,
                        &one as *const f32 as *const c_void,
                        v_h as *const c_void,
                        CUDA_R_32F,
                        d,
                        stride_td,
                        do_h as *const c_void,
                        CUDA_R_32F,
                        d,
                        stride_td,
                        &zero as *const f32 as *const c_void,
                        dp_buf as *mut c_void,
                        CUDA_R_32F,
                        t,
                        stride_tt,
                        bh,
                        CUBLAS_COMPUTE_32F_FAST_TF32,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                    )
                },
                "fa_tc_bwd_dp",
            );
        }

        // In-place softmax backward: s_buf -> P, dp_buf -> dS
        if res.is_ok() {
            let f_smb = rt.kernels.get("causal_softmax_bwd_f32").unwrap();
            let threads = (t.min(256) as u32).next_power_of_two().clamp(32, 256);
            let mut l_p = l;
            let mut bh_i = bh;
            let mut t_i = t;
            let mut sc_f = scale;
            let mut c_i = is_causal;
            let mut params: [*mut c_void; 7] = [
                &mut s_buf as *mut _ as *mut c_void,
                &mut dp_buf as *mut _ as *mut c_void,
                &mut l_p as *mut _ as *mut c_void,
                &mut bh_i as *mut _ as *mut c_void,
                &mut t_i as *mut _ as *mut c_void,
                &mut sc_f as *mut _ as *mut c_void,
                &mut c_i as *mut _ as *mut c_void,
            ];
            res = rt.launch(
                f_smb,
                (t as u32, bh as u32, 1),
                (threads, 1, 1),
                0,
                &mut params,
            );
        }

        // dV_h = P^T @ dO_h
        if res.is_ok() {
            res = check_cublas(
                unsafe {
                    cublasGemmStridedBatchedEx(
                        rt.cublas,
                        CUBLAS_OP_N,
                        CUBLAS_OP_T,
                        d,
                        t,
                        t,
                        &one as *const f32 as *const c_void,
                        do_h as *const c_void,
                        CUDA_R_32F,
                        d,
                        stride_td,
                        s_buf as *const c_void,
                        CUDA_R_32F,
                        t,
                        stride_tt,
                        &zero as *const f32 as *const c_void,
                        dv_h as *mut c_void,
                        CUDA_R_32F,
                        d,
                        stride_td,
                        bh,
                        CUBLAS_COMPUTE_32F_FAST_TF32,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                    )
                },
                "fa_tc_bwd_dv",
            );
        }

        // dQ_h = dS @ K_h
        if res.is_ok() {
            res = check_cublas(
                unsafe {
                    cublasGemmStridedBatchedEx(
                        rt.cublas,
                        CUBLAS_OP_N,
                        CUBLAS_OP_N,
                        d,
                        t,
                        t,
                        &one as *const f32 as *const c_void,
                        k_h as *const c_void,
                        CUDA_R_32F,
                        d,
                        stride_td,
                        dp_buf as *const c_void,
                        CUDA_R_32F,
                        t,
                        stride_tt,
                        &zero as *const f32 as *const c_void,
                        dq_h as *mut c_void,
                        CUDA_R_32F,
                        d,
                        stride_td,
                        bh,
                        CUBLAS_COMPUTE_32F_FAST_TF32,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                    )
                },
                "fa_tc_bwd_dq",
            );
        }

        // dK_h = dS^T @ Q_h
        if res.is_ok() {
            res = check_cublas(
                unsafe {
                    cublasGemmStridedBatchedEx(
                        rt.cublas,
                        CUBLAS_OP_N,
                        CUBLAS_OP_T,
                        d,
                        t,
                        t,
                        &one as *const f32 as *const c_void,
                        q_h as *const c_void,
                        CUDA_R_32F,
                        d,
                        stride_td,
                        dp_buf as *const c_void,
                        CUDA_R_32F,
                        t,
                        stride_tt,
                        &zero as *const f32 as *const c_void,
                        dk_h as *mut c_void,
                        CUDA_R_32F,
                        d,
                        stride_td,
                        bh,
                        CUBLAS_COMPUTE_32F_FAST_TF32,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                    )
                },
                "fa_tc_bwd_dk",
            );
        }

        if res.is_ok() {
            res = permute_bthd_bhtd(rt, dq_h, dq, b, t, h, d, 1);
        }
        if res.is_ok() {
            res = permute_bthd_bhtd(rt, dk_h, dk, b, t, h, d, 1);
        }
        if res.is_ok() {
            res = permute_bthd_bhtd(rt, dv_h, dv, b, t, h, d, 1);
        }

        rt.allocator.free(q_h);
        rt.allocator.free(k_h);
        rt.allocator.free(v_h);
        rt.allocator.free(do_h);
        rt.allocator.free(dq_h);
        rt.allocator.free(dk_h);
        rt.allocator.free(dv_h);
        rt.allocator.free(s_buf);
        rt.allocator.free(dp_buf);
        return res;
    }

    let func_dq = rt.kernels.get("flash_attn_bwd_dq_f32").unwrap();
    let func_dkv = rt.kernels.get("flash_attn_bwd_dkv_f32").unwrap();
    let warps_per_block = 4u32;
    let grid_x = div_ceil(t as u64, warps_per_block as u64);

    // Tiny O(B*H*T) scratch buffer for Di = dot(dO, O)
    let d_buf_bytes = (b as usize) * (h as usize) * (t as usize) * 4;
    let mut d_buf = rt.allocator.alloc(d_buf_bytes)?;

    let mut q = q;
    let mut k = k;
    let mut v = v;
    let mut o = o;
    let mut do_ptr = do_ptr;
    let mut l = l;
    let mut dq = dq;
    let mut dk = dk;
    let mut dv = dv;
    let mut b = b;
    let mut t = t;
    let mut h = h;
    let mut d = d;
    let mut scale = scale;
    let mut causal = causal;

    let params_dq: [*mut c_void; 13] = [
        &mut q as *mut _ as *mut c_void,
        &mut k as *mut _ as *mut c_void,
        &mut v as *mut _ as *mut c_void,
        &mut o as *mut _ as *mut c_void,
        &mut do_ptr as *mut _ as *mut c_void,
        &mut l as *mut _ as *mut c_void,
        &mut d_buf as *mut _ as *mut c_void,
        &mut dq as *mut _ as *mut c_void,
        &mut b as *mut _ as *mut c_void,
        &mut t as *mut _ as *mut c_void,
        &mut h as *mut _ as *mut c_void,
        &mut d as *mut _ as *mut c_void,
        &mut scale as *mut _ as *mut c_void,
    ];
    // Wait: flash_attn_bwd_dq_f32 has 14 args (includes causal)
    let mut params_dq_full: [*mut c_void; 14] = [
        params_dq[0],
        params_dq[1],
        params_dq[2],
        params_dq[3],
        params_dq[4],
        params_dq[5],
        params_dq[6],
        params_dq[7],
        params_dq[8],
        params_dq[9],
        params_dq[10],
        params_dq[11],
        params_dq[12],
        &mut causal as *mut _ as *mut c_void,
    ];
    rt.launch(
        func_dq,
        (grid_x, h as u32, b as u32),
        (32, warps_per_block, 1),
        0,
        &mut params_dq_full,
    )?;

    let mut params_dkv: [*mut c_void; 14] = [
        &mut q as *mut _ as *mut c_void,
        &mut k as *mut _ as *mut c_void,
        &mut v as *mut _ as *mut c_void,
        &mut do_ptr as *mut _ as *mut c_void,
        &mut l as *mut _ as *mut c_void,
        &mut d_buf as *mut _ as *mut c_void,
        &mut dk as *mut _ as *mut c_void,
        &mut dv as *mut _ as *mut c_void,
        &mut b as *mut _ as *mut c_void,
        &mut t as *mut _ as *mut c_void,
        &mut h as *mut _ as *mut c_void,
        &mut d as *mut _ as *mut c_void,
        &mut scale as *mut _ as *mut c_void,
        &mut causal as *mut _ as *mut c_void,
    ];
    let res = rt.launch(
        func_dkv,
        (grid_x, h as u32, b as u32),
        (32, warps_per_block, 1),
        0,
        &mut params_dkv,
    );
    rt.allocator.free(d_buf);
    res
}

pub fn fused_cross_entropy(
    rt: &mut CudaRuntime,
    logits: CUdeviceptr,
    targets: CUdeviceptr,
    losses: CUdeviceptr,
    dlogits: CUdeviceptr,
    n: i32,
    v: i32,
    grad_scale: f32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("fused_cross_entropy_f32").unwrap();
    let threads = (v.min(1024) as u32).next_power_of_two().clamp(32, 1024);
    let mut logits = logits;
    let mut targets = targets;
    let mut losses = losses;
    let mut dlogits = dlogits;
    let mut n = n;
    let mut v = v;
    let mut grad_scale = grad_scale;
    let mut params: [*mut c_void; 7] = [
        &mut logits as *mut _ as *mut c_void,
        &mut targets as *mut _ as *mut c_void,
        &mut losses as *mut _ as *mut c_void,
        &mut dlogits as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut v as *mut _ as *mut c_void,
        &mut grad_scale as *mut _ as *mut c_void,
    ];
    rt.launch(func, (n as u32, 1, 1), (threads, 1, 1), 0, &mut params)
}

pub fn embedding_fwd(
    rt: &mut CudaRuntime,
    indices: CUdeviceptr,
    weight: CUdeviceptr,
    out: CUdeviceptr,
    n: i32,
    d: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("embedding_fwd_f32").unwrap();
    let total = (n as u64) * (d as u64);
    let threads = 256u32;
    let blocks = div_ceil(total, threads as u64);
    let mut indices = indices;
    let mut weight = weight;
    let mut out = out;
    let mut n = n;
    let mut d = d;
    let mut params: [*mut c_void; 5] = [
        &mut indices as *mut _ as *mut c_void,
        &mut weight as *mut _ as *mut c_void,
        &mut out as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut d as *mut _ as *mut c_void,
    ];
    rt.launch(func, (blocks, 1, 1), (threads, 1, 1), 0, &mut params)
}

pub fn embedding_bwd(
    rt: &mut CudaRuntime,
    indices: CUdeviceptr,
    dout: CUdeviceptr,
    dweight: CUdeviceptr,
    n: i32,
    d: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("embedding_bwd_f32").unwrap();
    let total = (n as u64) * (d as u64);
    let threads = 256u32;
    let blocks = div_ceil(total, threads as u64);
    let mut indices = indices;
    let mut dout = dout;
    let mut dweight = dweight;
    let mut n = n;
    let mut d = d;
    let mut params: [*mut c_void; 5] = [
        &mut indices as *mut _ as *mut c_void,
        &mut dout as *mut _ as *mut c_void,
        &mut dweight as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut d as *mut _ as *mut c_void,
    ];
    rt.launch(func, (blocks, 1, 1), (threads, 1, 1), 0, &mut params)
}

pub fn elementwise_binary(
    rt: &mut CudaRuntime,
    kernel_name: &str,
    a: CUdeviceptr,
    b: CUdeviceptr,
    out: CUdeviceptr,
    n: i64,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt
        .kernels
        .get(kernel_name)
        .ok_or_else(|| format!("Unknown kernel {}", kernel_name))?;
    let threads = 256u32;
    let blocks = div_ceil(n as u64, threads as u64);
    let mut a = a;
    let mut b = b;
    let mut out = out;
    let mut n = n;
    let mut params: [*mut c_void; 4] = [
        &mut a as *mut _ as *mut c_void,
        &mut b as *mut _ as *mut c_void,
        &mut out as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
    ];
    rt.launch(func, (blocks, 1, 1), (threads, 1, 1), 0, &mut params)
}

pub fn elementwise_unary(
    rt: &mut CudaRuntime,
    kernel_name: &str,
    x: CUdeviceptr,
    out: CUdeviceptr,
    n: i64,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt
        .kernels
        .get(kernel_name)
        .ok_or_else(|| format!("Unknown kernel {}", kernel_name))?;
    let threads = 256u32;
    let blocks = div_ceil(n as u64, threads as u64);
    let mut x = x;
    let mut out = out;
    let mut n = n;
    let mut params: [*mut c_void; 3] = [
        &mut x as *mut _ as *mut c_void,
        &mut out as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
    ];
    rt.launch(func, (blocks, 1, 1), (threads, 1, 1), 0, &mut params)
}

pub fn axpy_f32(
    rt: &mut CudaRuntime,
    y: CUdeviceptr,
    x: CUdeviceptr,
    alpha: f32,
    n: i64,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("axpy_f32").unwrap();
    let threads = 256u32;
    let blocks = div_ceil(n as u64, threads as u64);
    let mut y = y;
    let mut x = x;
    let mut alpha = alpha;
    let mut n = n;
    let mut params: [*mut c_void; 4] = [
        &mut y as *mut _ as *mut c_void,
        &mut x as *mut _ as *mut c_void,
        &mut alpha as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
    ];
    rt.launch(func, (blocks, 1, 1), (threads, 1, 1), 0, &mut params)
}

pub fn add_bias(
    rt: &mut CudaRuntime,
    y: CUdeviceptr,
    bias: CUdeviceptr,
    n: i32,
    d: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("add_bias_f32").unwrap();
    let total = (n as u64) * (d as u64);
    let threads = 256u32;
    let blocks = div_ceil(total, threads as u64);
    let mut y = y;
    let mut bias = bias;
    let mut n = n;
    let mut d = d;
    let mut params: [*mut c_void; 4] = [
        &mut y as *mut _ as *mut c_void,
        &mut bias as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut d as *mut _ as *mut c_void,
    ];
    rt.launch(func, (blocks, 1, 1), (threads, 1, 1), 0, &mut params)
}

pub fn sum_rows(
    rt: &mut CudaRuntime,
    x: CUdeviceptr,
    out: CUdeviceptr,
    n: i32,
    d: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("sum_rows_f32").unwrap();
    let threads = 256u32;
    let blocks = div_ceil(d as u64, threads as u64);
    let mut x = x;
    let mut out = out;
    let mut n = n;
    let mut d = d;
    let mut params: [*mut c_void; 4] = [
        &mut x as *mut _ as *mut c_void,
        &mut out as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut d as *mut _ as *mut c_void,
    ];
    rt.launch(func, (blocks, 1, 1), (threads, 1, 1), 0, &mut params)
}

pub fn fused_adamw(
    rt: &mut CudaRuntime,
    param: CUdeviceptr,
    grad: CUdeviceptr,
    m: CUdeviceptr,
    v: CUdeviceptr,
    n: i64,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    inv_bc1: f32,
    inv_bc2: f32,
    grad_scale: f32,
    zero_grad: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("fused_adamw_f32").unwrap();
    let threads = 256u32;
    let work_items = if (n & 3) == 0 { n >> 2 } else { n };
    let blocks = div_ceil(work_items as u64, threads as u64);
    let mut param = param;
    let mut grad = grad;
    let mut m = m;
    let mut v = v;
    let mut n = n;
    let mut lr = lr;
    let mut beta1 = beta1;
    let mut beta2 = beta2;
    let mut eps = eps;
    let mut weight_decay = weight_decay;
    let mut inv_bc1 = inv_bc1;
    let mut inv_bc2 = inv_bc2;
    let mut grad_scale = grad_scale;
    let mut zero_grad = zero_grad;
    let mut params: [*mut c_void; 14] = [
        &mut param as *mut _ as *mut c_void,
        &mut grad as *mut _ as *mut c_void,
        &mut m as *mut _ as *mut c_void,
        &mut v as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut lr as *mut _ as *mut c_void,
        &mut beta1 as *mut _ as *mut c_void,
        &mut beta2 as *mut _ as *mut c_void,
        &mut eps as *mut _ as *mut c_void,
        &mut weight_decay as *mut _ as *mut c_void,
        &mut inv_bc1 as *mut _ as *mut c_void,
        &mut inv_bc2 as *mut _ as *mut c_void,
        &mut grad_scale as *mut _ as *mut c_void,
        &mut zero_grad as *mut _ as *mut c_void,
    ];
    rt.launch(func, (blocks, 1, 1), (threads, 1, 1), 0, &mut params)
}

pub fn quantize_int8_rowwise(
    rt: &mut CudaRuntime,
    w: CUdeviceptr,
    w_q: CUdeviceptr,
    scales: CUdeviceptr,
    n: i32,
    k: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("quantize_int8_rowwise_f32").unwrap();
    let threads = (k.min(1024) as u32).next_power_of_two().clamp(32, 1024);
    let mut w = w;
    let mut w_q = w_q;
    let mut scales = scales;
    let mut n = n;
    let mut k = k;
    let mut params: [*mut c_void; 5] = [
        &mut w as *mut _ as *mut c_void,
        &mut w_q as *mut _ as *mut c_void,
        &mut scales as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut k as *mut _ as *mut c_void,
    ];
    rt.launch(func, (n as u32, 1, 1), (threads, 1, 1), 0, &mut params)
}

pub fn fused_int8_gemm(
    rt: &mut CudaRuntime,
    x: CUdeviceptr,
    w_q: CUdeviceptr,
    scales: CUdeviceptr,
    bias: CUdeviceptr,
    y: CUdeviceptr,
    m: i32,
    n: i32,
    k: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("fused_int8_gemm_f32").unwrap();
    let warps = 4u32;
    let grid_x = div_ceil(n as u64, warps as u64);
    let mut x = x;
    let mut w_q = w_q;
    let mut scales = scales;
    let mut bias = bias;
    let mut y = y;
    let mut m = m;
    let mut n = n;
    let mut k = k;
    let mut params: [*mut c_void; 8] = [
        &mut x as *mut _ as *mut c_void,
        &mut w_q as *mut _ as *mut c_void,
        &mut scales as *mut _ as *mut c_void,
        &mut bias as *mut _ as *mut c_void,
        &mut y as *mut _ as *mut c_void,
        &mut m as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut k as *mut _ as *mut c_void,
    ];
    rt.launch(func, (grid_x, m as u32, 1), (32, warps, 1), 0, &mut params)
}

pub fn quantize_int4_groupwise(
    rt: &mut CudaRuntime,
    w: CUdeviceptr,
    w_q: CUdeviceptr,
    scales: CUdeviceptr,
    zeros: CUdeviceptr,
    n: i32,
    k: i32,
    g: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("quantize_int4_groupwise_f32").unwrap();
    let num_groups = (k / g) as u32;
    let mut w = w;
    let mut w_q = w_q;
    let mut scales = scales;
    let mut zeros = zeros;
    let mut n = n;
    let mut k = k;
    let mut g = g;
    let mut params: [*mut c_void; 7] = [
        &mut w as *mut _ as *mut c_void,
        &mut w_q as *mut _ as *mut c_void,
        &mut scales as *mut _ as *mut c_void,
        &mut zeros as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut k as *mut _ as *mut c_void,
        &mut g as *mut _ as *mut c_void,
    ];
    rt.launch(func, (num_groups, n as u32, 1), (32, 1, 1), 0, &mut params)
}

pub fn fused_int4_gemm(
    rt: &mut CudaRuntime,
    x: CUdeviceptr,
    w_q: CUdeviceptr,
    scales: CUdeviceptr,
    zeros: CUdeviceptr,
    bias: CUdeviceptr,
    y: CUdeviceptr,
    m: i32,
    n: i32,
    k: i32,
    g: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("fused_int4_gemm_f32").unwrap();
    let warps = 4u32;
    let grid_x = div_ceil(n as u64, warps as u64);
    let mut x = x;
    let mut w_q = w_q;
    let mut scales = scales;
    let mut zeros = zeros;
    let mut bias = bias;
    let mut y = y;
    let mut m = m;
    let mut n = n;
    let mut k = k;
    let mut g = g;
    let mut params: [*mut c_void; 10] = [
        &mut x as *mut _ as *mut c_void,
        &mut w_q as *mut _ as *mut c_void,
        &mut scales as *mut _ as *mut c_void,
        &mut zeros as *mut _ as *mut c_void,
        &mut bias as *mut _ as *mut c_void,
        &mut y as *mut _ as *mut c_void,
        &mut m as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut k as *mut _ as *mut c_void,
        &mut g as *mut _ as *mut c_void,
    ];
    rt.launch(func, (grid_x, m as u32, 1), (32, warps, 1), 0, &mut params)
}

pub fn qat_fake_quant(
    rt: &mut CudaRuntime,
    is_bwd: bool,
    a: CUdeviceptr,
    b: CUdeviceptr,
    out: CUdeviceptr,
    scale: f32,
    qmin: f32,
    qmax: f32,
    n: i64,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let threads = 256u32;
    let blocks = div_ceil(n as u64, threads as u64);
    if !is_bwd {
        let func = rt.kernels.get("qat_fake_quant_fwd_f32").unwrap();
        let mut a = a;
        let mut out = out;
        let mut scale = scale;
        let mut qmin = qmin;
        let mut qmax = qmax;
        let mut n = n;
        let mut params: [*mut c_void; 6] = [
            &mut a as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
            &mut qmin as *mut _ as *mut c_void,
            &mut qmax as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        rt.launch(func, (blocks, 1, 1), (threads, 1, 1), 0, &mut params)
    } else {
        let func = rt.kernels.get("qat_fake_quant_bwd_f32").unwrap();
        let mut a = a;
        let mut b = b;
        let mut out = out;
        let mut scale = scale;
        let mut qmin = qmin;
        let mut qmax = qmax;
        let mut n = n;
        let mut params: [*mut c_void; 7] = [
            &mut a as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
            &mut qmin as *mut _ as *mut c_void,
            &mut qmax as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        rt.launch(func, (blocks, 1, 1), (threads, 1, 1), 0, &mut params)
    }
}

pub fn permute_bthd_bhtd(
    rt: &mut CudaRuntime,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    b: i32,
    t: i32,
    h: i32,
    d: i32,
    inverse: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("permute_bthd_bhtd_f32").unwrap();
    let total = (b as u64) * (t as u64) * (h as u64) * (d as u64);
    let threads = 256u32;
    let blocks = div_ceil(total, threads as u64);
    let mut src = src;
    let mut dst = dst;
    let mut b = b;
    let mut t = t;
    let mut h = h;
    let mut d = d;
    let mut inverse = inverse;
    let mut params: [*mut c_void; 7] = [
        &mut src as *mut _ as *mut c_void,
        &mut dst as *mut _ as *mut c_void,
        &mut b as *mut _ as *mut c_void,
        &mut t as *mut _ as *mut c_void,
        &mut h as *mut _ as *mut c_void,
        &mut d as *mut _ as *mut c_void,
        &mut inverse as *mut _ as *mut c_void,
    ];
    rt.launch(func, (blocks, 1, 1), (threads, 1, 1), 0, &mut params)
}

pub fn householder_deltanet_fwd(
    rt: &mut CudaRuntime,
    q: CUdeviceptr,
    k: CUdeviceptr,
    v: CUdeviceptr,
    alphas: CUdeviceptr,
    betas: CUdeviceptr,
    out: CUdeviceptr,
    m_ckpt: CUdeviceptr,
    bh: i32,
    t: i32,
    d: i32,
    c: i32,
    eps: f32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("householder_deltanet_fwd_f32").unwrap();
    let smem_bytes = (((d * d + 3 * d + 32) as usize) * 4) as u32;
    let mut q = q;
    let mut k = k;
    let mut v = v;
    let mut alphas = alphas;
    let mut betas = betas;
    let mut out = out;
    let mut m_ckpt = m_ckpt;
    let mut bh = bh;
    let mut t = t;
    let mut d = d;
    let mut c = c;
    let mut eps = eps;
    let mut params: [*mut c_void; 12] = [
        &mut q as *mut _ as *mut c_void,
        &mut k as *mut _ as *mut c_void,
        &mut v as *mut _ as *mut c_void,
        &mut alphas as *mut _ as *mut c_void,
        &mut betas as *mut _ as *mut c_void,
        &mut out as *mut _ as *mut c_void,
        &mut m_ckpt as *mut _ as *mut c_void,
        &mut bh as *mut _ as *mut c_void,
        &mut t as *mut _ as *mut c_void,
        &mut d as *mut _ as *mut c_void,
        &mut c as *mut _ as *mut c_void,
        &mut eps as *mut _ as *mut c_void,
    ];
    rt.launch(
        func,
        (bh as u32, 1, 1),
        (d as u32, 1, 1),
        smem_bytes,
        &mut params,
    )
}

pub fn householder_deltanet_bwd(
    rt: &mut CudaRuntime,
    q: CUdeviceptr,
    k: CUdeviceptr,
    v: CUdeviceptr,
    alphas: CUdeviceptr,
    betas: CUdeviceptr,
    dout: CUdeviceptr,
    m_ckpt: CUdeviceptr,
    dq: CUdeviceptr,
    dk: CUdeviceptr,
    dv: CUdeviceptr,
    dalphas: CUdeviceptr,
    dbetas: CUdeviceptr,
    bh: i32,
    t: i32,
    d: i32,
    c: i32,
    eps: f32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("householder_deltanet_bwd_f32").unwrap();
    let smem_bytes = (((2 * d * d + 7 * d + 32) as usize) * 4) as u32;
    let replay_bytes = (bh as usize) * (c as usize) * (d as usize) * (d as usize) * 4;
    let mut m_replay = rt.allocator.alloc(replay_bytes)?;

    let mut q = q;
    let mut k = k;
    let mut v = v;
    let mut alphas = alphas;
    let mut betas = betas;
    let mut dout = dout;
    let mut m_ckpt = m_ckpt;
    let mut dq = dq;
    let mut dk = dk;
    let mut dv = dv;
    let mut dalphas = dalphas;
    let mut dbetas = dbetas;
    let mut bh = bh;
    let mut t = t;
    let mut d = d;
    let mut c = c;
    let mut eps = eps;
    let mut params: [*mut c_void; 18] = [
        &mut q as *mut _ as *mut c_void,
        &mut k as *mut _ as *mut c_void,
        &mut v as *mut _ as *mut c_void,
        &mut alphas as *mut _ as *mut c_void,
        &mut betas as *mut _ as *mut c_void,
        &mut dout as *mut _ as *mut c_void,
        &mut m_ckpt as *mut _ as *mut c_void,
        &mut m_replay as *mut _ as *mut c_void,
        &mut dq as *mut _ as *mut c_void,
        &mut dk as *mut _ as *mut c_void,
        &mut dv as *mut _ as *mut c_void,
        &mut dalphas as *mut _ as *mut c_void,
        &mut dbetas as *mut _ as *mut c_void,
        &mut bh as *mut _ as *mut c_void,
        &mut t as *mut _ as *mut c_void,
        &mut d as *mut _ as *mut c_void,
        &mut c as *mut _ as *mut c_void,
        &mut eps as *mut _ as *mut c_void,
    ];
    let res = rt.launch(
        func,
        (bh as u32, 1, 1),
        (d as u32, 1, 1),
        smem_bytes,
        &mut params,
    );
    rt.allocator.free(m_replay);
    res
}

/// FP16 Tensor-Core GEMM with FP32 accumulation (2x FLOPS & 2x less HBM bandwidth on Blackwell!)
/// Inputs A, B are FP32 on GPU -> cast to FP16 on-the-fly in scratch arena -> cublasGemmEx(CUDA_R_16F) -> FP32 output C
pub fn gemm_fp16_tc(
    rt: &mut CudaRuntime,
    a: CUdeviceptr,
    b: CUdeviceptr,
    c: CUdeviceptr,
    m: i32,
    n: i32,
    k: i32,
    trans_a: bool,
    trans_b: bool,
    alpha: f32,
    beta: f32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let cast_to_f16 = rt.kernels.get("cast_f32_to_f16").unwrap();

    let a_elems = (m as i64) * (k as i64);
    let b_elems = (k as i64) * (n as i64);
    let mut a_f16 = rt.allocator.alloc((a_elems as usize) * 2)?;
    let mut b_f16 = rt.allocator.alloc((b_elems as usize) * 2)?;

    let threads = 256u32;
    let mut a_src = a;
    let mut n_a = a_elems;
    let mut p_a: [*mut c_void; 3] = [
        &mut a_src as *mut _ as *mut c_void,
        &mut a_f16 as *mut _ as *mut c_void,
        &mut n_a as *mut _ as *mut c_void,
    ];
    rt.launch(
        cast_to_f16,
        (div_ceil(a_elems as u64, 256), 1, 1),
        (threads, 1, 1),
        0,
        &mut p_a,
    )?;

    let mut b_src = b;
    let mut n_b = b_elems;
    let mut p_b: [*mut c_void; 3] = [
        &mut b_src as *mut _ as *mut c_void,
        &mut b_f16 as *mut _ as *mut c_void,
        &mut n_b as *mut _ as *mut c_void,
    ];
    rt.launch(
        cast_to_f16,
        (div_ceil(b_elems as u64, 256), 1, 1),
        (threads, 1, 1),
        0,
        &mut p_b,
    )?;

    let (op_b, lda) = if trans_b {
        (CUBLAS_OP_T, k)
    } else {
        (CUBLAS_OP_N, n)
    };
    let (op_a, ldb) = if trans_a {
        (CUBLAS_OP_T, m)
    } else {
        (CUBLAS_OP_N, k)
    };

    let res = check_cublas(
        unsafe {
            cublasGemmEx(
                rt.cublas,
                op_b,
                op_a,
                n,
                m,
                k,
                &alpha as *const f32 as *const c_void,
                b_f16 as *const c_void,
                CUDA_R_16F,
                lda,
                a_f16 as *const c_void,
                CUDA_R_16F,
                ldb,
                &beta as *const f32 as *const c_void,
                c as *mut c_void,
                CUDA_R_32F,
                n,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        },
        "cublasGemmEx(fp16_tc)",
    );

    rt.allocator.free(a_f16);
    rt.allocator.free(b_f16);
    res
}

/// Roofline Chunkwise Parallel WY Tensor-Core Signed Householder-Gated DeltaNet Forward!
/// Uses cuBLAS Strided Batched Tensor Core GEMMs for K@K^T, Q@K^T, T@Bv, T@Bk, Q@M, and Aqk@W!
pub fn householder_deltanet_wy_fwd(
    rt: &mut CudaRuntime,
    q: CUdeviceptr,
    k: CUdeviceptr,
    v: CUdeviceptr,
    alphas: CUdeviceptr,
    betas: CUdeviceptr,
    out: CUdeviceptr,
    m_ckpt: CUdeviceptr,
    bh: i32,
    t: i32,
    d: i32,
    c: i32,
    eps: f32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let f_norm = rt.kernels.get("deltanet_wy_norm_gate_f32").unwrap();
    let f_tri = rt.kernels.get("deltanet_wy_tri_inv_f32").unwrap();
    let f_save_decay = rt.kernels.get("deltanet_wy_save_decay_f32").unwrap();
    let f_copy_chunk = rt.kernels.get("deltanet_wy_copy_chunk_f32").unwrap();
    let f_unpack = rt.kernels.get("deltanet_wy_unpack_f32").unwrap();

    let num_chunks = (t + c - 1) / c;
    let total_chunks = (bh as usize) * (num_chunks as usize);
    let cd_bytes = total_chunks * (c as usize) * (d as usize) * 4;
    let cc_bytes = total_chunks * (c as usize) * (c as usize) * 4;
    let dd_bytes = total_chunks * (d as usize) * (d as usize) * 4;
    let c_bytes = total_chunks * (c as usize) * 4;
    let decay_bytes = total_chunks * 4;

    let mut qh_buf = rt.allocator.alloc(cd_bytes)?;
    let mut kh_buf = rt.allocator.alloc(cd_bytes)?;
    let mut bv_buf = rt.allocator.alloc(cd_bytes)?;
    let mut bk_buf = rt.allocator.alloc(cd_bytes)?;
    let mut q_scaled = rt.allocator.alloc(cd_bytes)?;
    let mut k_decayed = rt.allocator.alloc(cd_bytes)?;
    let mut u_buf = rt.allocator.alloc(cd_bytes)?;
    let wkey_buf = rt.allocator.alloc(cd_bytes)?;
    let mut w_buf = rt.allocator.alloc(cd_bytes)?;
    let mut tmat_buf = rt.allocator.alloc(cc_bytes)?;
    let mut aqk_buf = rt.allocator.alloc(cc_bytes)?;
    let mut g_cum_buf = rt.allocator.alloc(c_bytes)?;
    let mut beta_buf = rt.allocator.alloc(c_bytes)?;
    let mut chunk_decay = rt.allocator.alloc(decay_bytes)?;
    let mut o_padded = rt.allocator.alloc(cd_bytes)?;
    let own_m_states = m_ckpt == 0;
    let mut m_states = if own_m_states {
        rt.allocator.alloc(dd_bytes)?
    } else {
        m_ckpt
    };

    let one: f32 = 1.0;
    let zero: f32 = 0.0;
    let mut q_p = q;
    let mut k_p = k;
    let mut v_p = v;
    let mut a_p = alphas;
    let mut b_p = betas;
    let mut bh_i = bh;
    let mut t_i = t;
    let mut d_i = d;
    let mut c_i = c;
    let mut eps_f = eps;

    // 1. Normalize Q/K & compute cumulative log-decays in parallel across all chunks
    let mut p_norm: [*mut c_void; 19] = [
        &mut q_p as *mut _ as *mut c_void,
        &mut k_p as *mut _ as *mut c_void,
        &mut v_p as *mut _ as *mut c_void,
        &mut a_p as *mut _ as *mut c_void,
        &mut b_p as *mut _ as *mut c_void,
        &mut qh_buf as *mut _ as *mut c_void,
        &mut kh_buf as *mut _ as *mut c_void,
        &mut bv_buf as *mut _ as *mut c_void,
        &mut bk_buf as *mut _ as *mut c_void,
        &mut q_scaled as *mut _ as *mut c_void,
        &mut k_decayed as *mut _ as *mut c_void,
        &mut g_cum_buf as *mut _ as *mut c_void,
        &mut beta_buf as *mut _ as *mut c_void,
        &mut chunk_decay as *mut _ as *mut c_void,
        &mut bh_i as *mut _ as *mut c_void,
        &mut t_i as *mut _ as *mut c_void,
        &mut d_i as *mut _ as *mut c_void,
        &mut c_i as *mut _ as *mut c_void,
        &mut eps_f as *mut _ as *mut c_void,
    ];
    let mut res = rt.launch(
        f_norm,
        (num_chunks as u32, bh as u32, 1),
        (c as u32, 1, 1),
        0,
        &mut p_norm,
    );

    // 2. Tensor-Core Strided Batched GEMM: KK = Kh[C, D] @ Kh[C, D]^T  (row-major -> col-major Kh^T @ Kh)
    if res.is_ok() {
        res = check_cublas(
            unsafe {
                cublasGemmStridedBatchedEx(
                    rt.cublas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    c,
                    c,
                    d,
                    &one as *const f32 as *const c_void,
                    kh_buf as *const c_void,
                    CUDA_R_32F,
                    d,
                    (c * d) as i64,
                    kh_buf as *const c_void,
                    CUDA_R_32F,
                    d,
                    (c * d) as i64,
                    &zero as *const f32 as *const c_void,
                    tmat_buf as *mut c_void,
                    CUDA_R_32F,
                    c,
                    (c * c) as i64,
                    total_chunks as i32,
                    CUBLAS_COMPUTE_32F_FAST_TF32,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )
            },
            "wy_kk_gemm",
        );
    }

    // 3. FP16 Tensor-Core Strided Batched GEMM: QK = Qh[C, D] @ Kh[C, D]^T
    let cd_elems = total_chunks * (c as usize) * (d as usize);
    let cc_elems = total_chunks * (c as usize) * (c as usize);
    let dd_elems = total_chunks * (d as usize) * (d as usize);
    let f16_scratch_bytes = cd_elems.max(cc_elems).max(dd_elems) * 2;
    let tmp_a_f16 = rt.allocator.alloc(f16_scratch_bytes)?;
    let tmp_b_f16 = rt.allocator.alloc(f16_scratch_bytes)?;

    if res.is_ok() {
        res = cast_f32_to_f16(rt, kh_buf, tmp_a_f16, cd_elems as i64);
    }
    if res.is_ok() {
        res = cast_f32_to_f16(rt, qh_buf, tmp_b_f16, cd_elems as i64);
    }
    if res.is_ok() {
        res = check_cublas(
            unsafe {
                cublasGemmStridedBatchedEx(
                    rt.cublas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    c,
                    c,
                    d,
                    &one as *const f32 as *const c_void,
                    tmp_a_f16 as *const c_void,
                    CUDA_R_16F,
                    d,
                    (c * d) as i64,
                    tmp_b_f16 as *const c_void,
                    CUDA_R_16F,
                    d,
                    (c * d) as i64,
                    &zero as *const f32 as *const c_void,
                    aqk_buf as *mut c_void,
                    CUDA_R_32F,
                    c,
                    (c * c) as i64,
                    total_chunks as i32,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )
            },
            "wy_qk_gemm",
        );
    }

    // 4. Mask, decay & unit-lower-triangular inversion T = (I + L)^{-1} in SMEM (all chunks parallel!)
    if res.is_ok() {
        let mut tc_i = total_chunks as i32;
        let mut p_tri: [*mut c_void; 6] = [
            &mut tmat_buf as *mut _ as *mut c_void,
            &mut aqk_buf as *mut _ as *mut c_void,
            &mut g_cum_buf as *mut _ as *mut c_void,
            &mut beta_buf as *mut _ as *mut c_void,
            &mut tc_i as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
        ];
        res = rt.launch(
            f_tri,
            (total_chunks as u32, 1, 1),
            (c as u32, 1, 1),
            0,
            &mut p_tri,
        );
    }

    // 5. FP16 Tensor-Core Strided Batched GEMM: U = T[C, C] @ Bv[C, D] and Wkey = T[C, C] @ Bk[C, D]
    if res.is_ok() {
        res = cast_f32_to_f16(rt, tmat_buf, tmp_a_f16, cc_elems as i64);
    }
    if res.is_ok() {
        res = cast_f32_to_f16(rt, bv_buf, tmp_b_f16, cd_elems as i64);
    }
    if res.is_ok() {
        res = check_cublas(
            unsafe {
                cublasGemmStridedBatchedEx(
                    rt.cublas,
                    CUBLAS_OP_N,
                    CUBLAS_OP_N,
                    d,
                    c,
                    c,
                    &one as *const f32 as *const c_void,
                    tmp_b_f16 as *const c_void,
                    CUDA_R_16F,
                    d,
                    (c * d) as i64,
                    tmp_a_f16 as *const c_void,
                    CUDA_R_16F,
                    c,
                    (c * c) as i64,
                    &zero as *const f32 as *const c_void,
                    u_buf as *mut c_void,
                    CUDA_R_32F,
                    d,
                    (c * d) as i64,
                    total_chunks as i32,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )
            },
            "wy_u_gemm",
        );
    }
    if res.is_ok() {
        res = cast_f32_to_f16(rt, bk_buf, tmp_b_f16, cd_elems as i64);
    }
    if res.is_ok() {
        res = check_cublas(
            unsafe {
                cublasGemmStridedBatchedEx(
                    rt.cublas,
                    CUBLAS_OP_N,
                    CUBLAS_OP_N,
                    d,
                    c,
                    c,
                    &one as *const f32 as *const c_void,
                    tmp_b_f16 as *const c_void,
                    CUDA_R_16F,
                    d,
                    (c * d) as i64,
                    tmp_a_f16 as *const c_void,
                    CUDA_R_16F,
                    c,
                    (c * c) as i64,
                    &zero as *const f32 as *const c_void,
                    wkey_buf as *mut c_void,
                    CUDA_R_32F,
                    d,
                    (c * d) as i64,
                    total_chunks as i32,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )
            },
            "wy_wkey_gemm",
        );
    }

    // 6. Tensor-Core Strided Batched Inter-Chunk State Propagation (Blackwell TF32 Tensor Cores!)
    let m_cur_bytes = (bh as usize) * (d as usize) * (d as usize) * 4;
    let mut m_cur = rt.allocator.alloc(m_cur_bytes)?;
    if res.is_ok() {
        res = rt.zero(m_cur, m_cur_bytes);
    }
    if res.is_ok() {
        let neg_one: f32 = -1.0;
        let stride_cd = (num_chunks as i64) * (c as i64) * (d as i64);
        let stride_dd = (d as i64) * (d as i64);
        let mut nc_i = num_chunks;
        let mut dd_i = d * d;
        let mut cd_i = c * d;

        for chunk in 0..num_chunks {
            let chunk_byte_off = (chunk as u64) * (c as u64) * (d as u64) * 4;
            let mut c_cur = chunk;

            // 6a. Copy U[bh, chunk] -> W[bh, chunk]
            let mut p_cp: [*mut c_void; 6] = [
                &mut u_buf as *mut _ as *mut c_void,
                &mut w_buf as *mut _ as *mut c_void,
                &mut bh_i as *mut _ as *mut c_void,
                &mut nc_i as *mut _ as *mut c_void,
                &mut c_cur as *mut _ as *mut c_void,
                &mut cd_i as *mut _ as *mut c_void,
            ];
            res = rt.launch(f_copy_chunk, (bh as u32, 1, 1), (256, 1, 1), 0, &mut p_cp);
            if res.is_err() {
                break;
            }

            // 6b. Tensor-Core GEMM: W[bh, chunk] = U[bh, chunk] - Wkey[bh, chunk] @ M_cur[bh]
            // Row-major: C[C, D] = -1 * A[C, D] @ B[D, D] + 1 * C[C, D]
            // Col-major: C^T[D, C] = -1 * B^T[D, D] @ A^T[D, C] + 1 * C^T[D, C]
            res = check_cublas(
                unsafe {
                    cublasGemmStridedBatchedEx(
                        rt.cublas,
                        CUBLAS_OP_N,
                        CUBLAS_OP_N,
                        d,
                        c,
                        d,
                        &neg_one as *const f32 as *const c_void,
                        m_cur as *const c_void,
                        CUDA_R_32F,
                        d,
                        stride_dd,
                        (wkey_buf + chunk_byte_off) as *const c_void,
                        CUDA_R_32F,
                        d,
                        stride_cd,
                        &one as *const f32 as *const c_void,
                        (w_buf + chunk_byte_off) as *mut c_void,
                        CUDA_R_32F,
                        d,
                        stride_cd,
                        bh,
                        CUBLAS_COMPUTE_32F_FAST_TF32,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                    )
                },
                "wy_rec_w_gemm",
            );
            if res.is_err() {
                break;
            }

            // 6c. Save M_cur -> M_states[bh, chunk] and scale M_cur *= Chunk_decay[bh, chunk]
            let mut p_sd: [*mut c_void; 7] = [
                &mut m_cur as *mut _ as *mut c_void,
                &mut m_states as *mut _ as *mut c_void,
                &mut chunk_decay as *mut _ as *mut c_void,
                &mut bh_i as *mut _ as *mut c_void,
                &mut nc_i as *mut _ as *mut c_void,
                &mut c_cur as *mut _ as *mut c_void,
                &mut dd_i as *mut _ as *mut c_void,
            ];
            res = rt.launch(f_save_decay, (bh as u32, 1, 1), (256, 1, 1), 0, &mut p_sd);
            if res.is_err() {
                break;
            }

            // 6d. Tensor-Core GEMM: M_cur[bh] += K_decayed[bh, chunk]^T @ W[bh, chunk]
            // Row-major: M[D, D] += K[C, D]^T @ W[C, D]
            // Col-major: M^T[D, D] += W^T[D, C] @ (K^T)^T[C, D]
            res = check_cublas(
                unsafe {
                    cublasGemmStridedBatchedEx(
                        rt.cublas,
                        CUBLAS_OP_N,
                        CUBLAS_OP_T,
                        d,
                        d,
                        c,
                        &one as *const f32 as *const c_void,
                        (w_buf + chunk_byte_off) as *const c_void,
                        CUDA_R_32F,
                        d,
                        stride_cd,
                        (k_decayed + chunk_byte_off) as *const c_void,
                        CUDA_R_32F,
                        d,
                        stride_cd,
                        &one as *const f32 as *const c_void,
                        m_cur as *mut c_void,
                        CUDA_R_32F,
                        d,
                        stride_dd,
                        bh,
                        CUBLAS_COMPUTE_32F_FAST_TF32,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                    )
                },
                "wy_rec_m_gemm",
            );
            if res.is_err() {
                break;
            }
        }
    }
    rt.allocator.free(m_cur);

    // 7. FP16 Tensor-Core Strided Batched GEMM: O_padded = Q_scaled @ M_states + Aqk @ W
    if res.is_ok() {
        res = cast_f32_to_f16(rt, m_states, tmp_a_f16, dd_elems as i64);
    }
    if res.is_ok() {
        res = cast_f32_to_f16(rt, q_scaled, tmp_b_f16, cd_elems as i64);
    }
    if res.is_ok() {
        res = check_cublas(
            unsafe {
                cublasGemmStridedBatchedEx(
                    rt.cublas,
                    CUBLAS_OP_N,
                    CUBLAS_OP_N,
                    d,
                    c,
                    d,
                    &one as *const f32 as *const c_void,
                    tmp_a_f16 as *const c_void,
                    CUDA_R_16F,
                    d,
                    (d * d) as i64,
                    tmp_b_f16 as *const c_void,
                    CUDA_R_16F,
                    d,
                    (c * d) as i64,
                    &zero as *const f32 as *const c_void,
                    o_padded as *mut c_void,
                    CUDA_R_32F,
                    d,
                    (c * d) as i64,
                    total_chunks as i32,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )
            },
            "wy_inter_chunk_gemm",
        );
    }
    if res.is_ok() {
        res = cast_f32_to_f16(rt, w_buf, tmp_a_f16, cd_elems as i64);
    }
    if res.is_ok() {
        res = cast_f32_to_f16(rt, aqk_buf, tmp_b_f16, cc_elems as i64);
    }
    if res.is_ok() {
        res = check_cublas(
            unsafe {
                cublasGemmStridedBatchedEx(
                    rt.cublas,
                    CUBLAS_OP_N,
                    CUBLAS_OP_N,
                    d,
                    c,
                    c,
                    &one as *const f32 as *const c_void,
                    tmp_a_f16 as *const c_void,
                    CUDA_R_16F,
                    d,
                    (c * d) as i64,
                    tmp_b_f16 as *const c_void,
                    CUDA_R_16F,
                    c,
                    (c * c) as i64,
                    &one as *const f32 as *const c_void,
                    o_padded as *mut c_void,
                    CUDA_R_32F,
                    d,
                    (c * d) as i64,
                    total_chunks as i32,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )
            },
            "wy_intra_chunk_gemm",
        );
    }
    rt.allocator.free(tmp_a_f16);
    rt.allocator.free(tmp_b_f16);

    // 8. Unpack O_padded -> Out [BH, T, D]
    if res.is_ok() {
        let total_elems = (bh as u64) * (t as u64) * (d as u64);
        let mut out_p = out;
        let mut nc_i = num_chunks;
        let mut p_unp: [*mut c_void; 7] = [
            &mut o_padded as *mut _ as *mut c_void,
            &mut out_p as *mut _ as *mut c_void,
            &mut bh_i as *mut _ as *mut c_void,
            &mut nc_i as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
            &mut t_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
        ];
        res = rt.launch(
            f_unpack,
            (div_ceil(total_elems, 256), 1, 1),
            (256, 1, 1),
            0,
            &mut p_unp,
        );
    }

    rt.allocator.free(qh_buf);
    rt.allocator.free(kh_buf);
    rt.allocator.free(bv_buf);
    rt.allocator.free(bk_buf);
    rt.allocator.free(q_scaled);
    rt.allocator.free(k_decayed);
    rt.allocator.free(u_buf);
    rt.allocator.free(wkey_buf);
    rt.allocator.free(w_buf);
    rt.allocator.free(tmat_buf);
    rt.allocator.free(aqk_buf);
    rt.allocator.free(g_cum_buf);
    rt.allocator.free(beta_buf);
    rt.allocator.free(chunk_decay);
    rt.allocator.free(o_padded);
    if own_m_states {
        rt.allocator.free(m_states);
    }
    res
}

pub fn householder_deltanet_step(
    rt: &mut CudaRuntime,
    q: CUdeviceptr,
    k: CUdeviceptr,
    v: CUdeviceptr,
    alphas: CUdeviceptr,
    betas: CUdeviceptr,
    m_state: CUdeviceptr,
    out: CUdeviceptr,
    bh: i32,
    d: i32,
    eps: f32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("householder_deltanet_step_f32").unwrap();
    let mut q = q;
    let mut k = k;
    let mut v = v;
    let mut alphas = alphas;
    let mut betas = betas;
    let mut m_state = m_state;
    let mut out = out;
    let mut bh = bh;
    let mut d = d;
    let mut eps = eps;
    let mut params: [*mut c_void; 10] = [
        &mut q as *mut _ as *mut c_void,
        &mut k as *mut _ as *mut c_void,
        &mut v as *mut _ as *mut c_void,
        &mut alphas as *mut _ as *mut c_void,
        &mut betas as *mut _ as *mut c_void,
        &mut m_state as *mut _ as *mut c_void,
        &mut out as *mut _ as *mut c_void,
        &mut bh as *mut _ as *mut c_void,
        &mut d as *mut _ as *mut c_void,
        &mut eps as *mut _ as *mut c_void,
    ];
    rt.launch(func, (bh as u32, 1, 1), (d as u32, 1, 1), 0, &mut params)
}

pub fn kv_cache_update(
    rt: &mut CudaRuntime,
    k_new: CUdeviceptr,
    v_new: CUdeviceptr,
    k_cache: CUdeviceptr,
    v_cache: CUdeviceptr,
    b: i32,
    t_new: i32,
    max_t: i32,
    pos_offset: i32,
    h: i32,
    d: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("kv_cache_update_f32").unwrap();
    let total = (b as u64) * (t_new as u64) * (h as u64) * (d as u64);
    let mut k_new = k_new;
    let mut v_new = v_new;
    let mut k_cache = k_cache;
    let mut v_cache = v_cache;
    let mut b = b;
    let mut t_new = t_new;
    let mut max_t = max_t;
    let mut pos_offset = pos_offset;
    let mut h = h;
    let mut d = d;
    let mut params: [*mut c_void; 10] = [
        &mut k_new as *mut _ as *mut c_void,
        &mut v_new as *mut _ as *mut c_void,
        &mut k_cache as *mut _ as *mut c_void,
        &mut v_cache as *mut _ as *mut c_void,
        &mut b as *mut _ as *mut c_void,
        &mut t_new as *mut _ as *mut c_void,
        &mut max_t as *mut _ as *mut c_void,
        &mut pos_offset as *mut _ as *mut c_void,
        &mut h as *mut _ as *mut c_void,
        &mut d as *mut _ as *mut c_void,
    ];
    rt.launch(
        func,
        (div_ceil(total, 256), 1, 1),
        (256, 1, 1),
        0,
        &mut params,
    )
}

pub fn flash_attn_decode(
    rt: &mut CudaRuntime,
    q: CUdeviceptr,
    k_cache: CUdeviceptr,
    v_cache: CUdeviceptr,
    o: CUdeviceptr,
    b: i32,
    max_t: i32,
    cur_len: i32,
    h: i32,
    d: i32,
    scale: f32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("flash_attn_decode_f32").unwrap();
    let mut q = q;
    let mut k_cache = k_cache;
    let mut v_cache = v_cache;
    let mut o = o;
    let mut b = b;
    let mut max_t = max_t;
    let mut cur_len = cur_len;
    let mut h = h;
    let mut d = d;
    let mut scale = scale;
    let mut params: [*mut c_void; 10] = [
        &mut q as *mut _ as *mut c_void,
        &mut k_cache as *mut _ as *mut c_void,
        &mut v_cache as *mut _ as *mut c_void,
        &mut o as *mut _ as *mut c_void,
        &mut b as *mut _ as *mut c_void,
        &mut max_t as *mut _ as *mut c_void,
        &mut cur_len as *mut _ as *mut c_void,
        &mut h as *mut _ as *mut c_void,
        &mut d as *mut _ as *mut c_void,
        &mut scale as *mut _ as *mut c_void,
    ];
    rt.launch(func, (h as u32, b as u32, 1), (32, 1, 1), 0, &mut params)
}

/// Dynamic NVRTC Elementwise Graph Fusion Compiler (Tinygrad / torch.compile style!)
/// Compiles any C++ expression over `x0..x{k-1}` into a single cached CUDA kernel.
pub fn jit_fused_elementwise(
    rt: &mut CudaRuntime,
    name: &str,
    expr: &str,
    inputs: &[CUdeviceptr],
    out: CUdeviceptr,
    n: i64,
) -> Result<(), String> {
    if rt.kernels.get(name).is_none() {
        let mut arg_decls = String::new();
        let mut loads = String::new();
        for idx in 0..inputs.len() {
            arg_decls.push_str(&format!("const float* __restrict__ in{}, ", idx));
            loads.push_str(&format!("    float x{} = in{}[i];\n", idx, idx));
        }
        let src = format!(
            r#"
__device__ __forceinline__ float silu(float x) {{ return x / (1.0f + __expf(-x)); }}
__device__ __forceinline__ float relu(float x) {{ return fmaxf(x, 0.0f); }}
__device__ __forceinline__ float sigmoid(float x) {{ return 1.0f / (1.0f + __expf(-x)); }}
__device__ __forceinline__ float gelu(float x) {{ return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x))); }}
extern "C" __global__ void {name}({arg_decls}float* __restrict__ out, long long n) {{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {{
{loads}        out[i] = ({expr});
    }}
}}
"#,
            name = name,
            arg_decls = arg_decls,
            loads = loads,
            expr = expr
        );
        rt.kernels.compile_and_register(&src, &[name])?;
    }
    let func = rt.kernels.get(name).unwrap();
    let mut ptrs: Vec<CUdeviceptr> = inputs.to_vec();
    let mut out_p = out;
    let mut n_i = n;
    let mut params: Vec<*mut c_void> = Vec::with_capacity(inputs.len() + 2);
    for p in ptrs.iter_mut() {
        params.push(p as *mut CUdeviceptr as *mut c_void);
    }
    params.push(&mut out_p as *mut CUdeviceptr as *mut c_void);
    params.push(&mut n_i as *mut i64 as *mut c_void);
    rt.launch(
        func,
        (div_ceil(n as u64, 256), 1, 1),
        (256, 1, 1),
        0,
        &mut params,
    )
}

pub fn layernorm_fwd(
    rt: &mut CudaRuntime,
    x: CUdeviceptr,
    w: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    mean_out: CUdeviceptr,
    rstd_out: CUdeviceptr,
    n: i32,
    d: i32,
    eps: f32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("layernorm_fwd_f32").unwrap();
    let threads = (d.min(1024) as u32).next_power_of_two().clamp(32, 1024);
    let mut x = x;
    let mut w = w;
    let mut b = b;
    let mut y = y;
    let mut mean_out = mean_out;
    let mut rstd_out = rstd_out;
    let mut n = n;
    let mut d = d;
    let mut eps = eps;
    let mut params: [*mut c_void; 9] = [
        &mut x as *mut _ as *mut c_void,
        &mut w as *mut _ as *mut c_void,
        &mut b as *mut _ as *mut c_void,
        &mut y as *mut _ as *mut c_void,
        &mut mean_out as *mut _ as *mut c_void,
        &mut rstd_out as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut d as *mut _ as *mut c_void,
        &mut eps as *mut _ as *mut c_void,
    ];
    rt.launch(func, (n as u32, 1, 1), (threads, 1, 1), 0, &mut params)
}

pub fn layernorm_bwd(
    rt: &mut CudaRuntime,
    dy: CUdeviceptr,
    x: CUdeviceptr,
    w: CUdeviceptr,
    mean_in: CUdeviceptr,
    rstd_in: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    db: CUdeviceptr,
    n: i32,
    d: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("layernorm_bwd_f32").unwrap();
    let threads = (d.min(1024) as u32).next_power_of_two().clamp(32, 1024);
    let mut dy = dy;
    let mut x = x;
    let mut w = w;
    let mut mean_in = mean_in;
    let mut rstd_in = rstd_in;
    let mut dx = dx;
    let mut dw = dw;
    let mut db = db;
    let mut n = n;
    let mut d = d;
    let mut params: [*mut c_void; 10] = [
        &mut dy as *mut _ as *mut c_void,
        &mut x as *mut _ as *mut c_void,
        &mut w as *mut _ as *mut c_void,
        &mut mean_in as *mut _ as *mut c_void,
        &mut rstd_in as *mut _ as *mut c_void,
        &mut dx as *mut _ as *mut c_void,
        &mut dw as *mut _ as *mut c_void,
        &mut db as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut d as *mut _ as *mut c_void,
    ];
    rt.launch(func, (n as u32, 1, 1), (threads, 1, 1), 0, &mut params)
}

pub fn split_3(
    rt: &mut CudaRuntime,
    src: CUdeviceptr,
    o0: CUdeviceptr,
    o1: CUdeviceptr,
    o2: CUdeviceptr,
    n: i32,
    d: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("split_3_f32").unwrap();
    let total = (n as u64) * (d as u64);
    let mut src = src;
    let mut o0 = o0;
    let mut o1 = o1;
    let mut o2 = o2;
    let mut n = n;
    let mut d = d;
    let mut params: [*mut c_void; 6] = [
        &mut src as *mut _ as *mut c_void,
        &mut o0 as *mut _ as *mut c_void,
        &mut o1 as *mut _ as *mut c_void,
        &mut o2 as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut d as *mut _ as *mut c_void,
    ];
    rt.launch(
        func,
        (div_ceil(total, 256), 1, 1),
        (256, 1, 1),
        0,
        &mut params,
    )
}

pub fn concat_3(
    rt: &mut CudaRuntime,
    i0: CUdeviceptr,
    i1: CUdeviceptr,
    i2: CUdeviceptr,
    dst: CUdeviceptr,
    n: i32,
    d: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("concat_3_f32").unwrap();
    let total = (n as u64) * (d as u64);
    let mut i0 = i0;
    let mut i1 = i1;
    let mut i2 = i2;
    let mut dst = dst;
    let mut n = n;
    let mut d = d;
    let mut params: [*mut c_void; 6] = [
        &mut i0 as *mut _ as *mut c_void,
        &mut i1 as *mut _ as *mut c_void,
        &mut i2 as *mut _ as *mut c_void,
        &mut dst as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut d as *mut _ as *mut c_void,
    ];
    rt.launch(
        func,
        (div_ceil(total, 256), 1, 1),
        (256, 1, 1),
        0,
        &mut params,
    )
}

pub fn split_2(
    rt: &mut CudaRuntime,
    src: CUdeviceptr,
    o0: CUdeviceptr,
    o1: CUdeviceptr,
    n: i32,
    d: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("split_2_f32").unwrap();
    let total = (n as u64) * (d as u64);
    let mut src = src;
    let mut o0 = o0;
    let mut o1 = o1;
    let mut n = n;
    let mut d = d;
    let mut params: [*mut c_void; 5] = [
        &mut src as *mut _ as *mut c_void,
        &mut o0 as *mut _ as *mut c_void,
        &mut o1 as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut d as *mut _ as *mut c_void,
    ];
    rt.launch(
        func,
        (div_ceil(total, 256), 1, 1),
        (256, 1, 1),
        0,
        &mut params,
    )
}

pub fn concat_2(
    rt: &mut CudaRuntime,
    i0: CUdeviceptr,
    i1: CUdeviceptr,
    dst: CUdeviceptr,
    n: i32,
    d: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("concat_2_f32").unwrap();
    let total = (n as u64) * (d as u64);
    let mut i0 = i0;
    let mut i1 = i1;
    let mut dst = dst;
    let mut n = n;
    let mut d = d;
    let mut params: [*mut c_void; 5] = [
        &mut i0 as *mut _ as *mut c_void,
        &mut i1 as *mut _ as *mut c_void,
        &mut dst as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut d as *mut _ as *mut c_void,
    ];
    rt.launch(
        func,
        (div_ceil(total, 256), 1, 1),
        (256, 1, 1),
        0,
        &mut params,
    )
}

pub fn swiglu_packed_fwd(
    rt: &mut CudaRuntime,
    gu: CUdeviceptr,
    out: CUdeviceptr,
    n: i32,
    h: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("swiglu_packed_fwd_f32").unwrap();
    let total = (n as u64) * (h as u64);
    let mut gu = gu;
    let mut out = out;
    let mut n = n;
    let mut h = h;
    let mut params: [*mut c_void; 4] = [
        &mut gu as *mut _ as *mut c_void,
        &mut out as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut h as *mut _ as *mut c_void,
    ];
    rt.launch(
        func,
        (div_ceil(total, 256), 1, 1),
        (256, 1, 1),
        0,
        &mut params,
    )
}

pub fn swiglu_packed_bwd(
    rt: &mut CudaRuntime,
    dout: CUdeviceptr,
    gu: CUdeviceptr,
    dgu: CUdeviceptr,
    n: i32,
    h: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("swiglu_packed_bwd_f32").unwrap();
    let total = (n as u64) * (h as u64);
    let mut dout = dout;
    let mut gu = gu;
    let mut dgu = dgu;
    let mut n = n;
    let mut h = h;
    let mut params: [*mut c_void; 5] = [
        &mut dout as *mut _ as *mut c_void,
        &mut gu as *mut _ as *mut c_void,
        &mut dgu as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
        &mut h as *mut _ as *mut c_void,
    ];
    rt.launch(
        func,
        (div_ceil(total, 256), 1, 1),
        (256, 1, 1),
        0,
        &mut params,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn split_qkv_rope(
    rt: &mut CudaRuntime,
    qkv: CUdeviceptr,
    q: CUdeviceptr,
    k: CUdeviceptr,
    v: CUdeviceptr,
    b: i32,
    t: i32,
    h: i32,
    hd: i32,
    pos_offset: i32,
    theta_base: f32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("split_qkv_rope_f32").unwrap();
    let total = (b as u64) * (t as u64) * (h as u64) * ((hd / 2) as u64);
    let mut qkv = qkv;
    let mut q = q;
    let mut k = k;
    let mut v = v;
    let mut b = b;
    let mut t = t;
    let mut h = h;
    let mut hd = hd;
    let mut pos_offset = pos_offset;
    let mut theta_base = theta_base;
    let mut params: [*mut c_void; 10] = [
        &mut qkv as *mut _ as *mut c_void,
        &mut q as *mut _ as *mut c_void,
        &mut k as *mut _ as *mut c_void,
        &mut v as *mut _ as *mut c_void,
        &mut b as *mut _ as *mut c_void,
        &mut t as *mut _ as *mut c_void,
        &mut h as *mut _ as *mut c_void,
        &mut hd as *mut _ as *mut c_void,
        &mut pos_offset as *mut _ as *mut c_void,
        &mut theta_base as *mut _ as *mut c_void,
    ];
    rt.launch(
        func,
        (div_ceil(total, 256), 1, 1),
        (256, 1, 1),
        0,
        &mut params,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn concat_qkv_rope_bwd(
    rt: &mut CudaRuntime,
    dq: CUdeviceptr,
    dk: CUdeviceptr,
    dv: CUdeviceptr,
    dqkv: CUdeviceptr,
    b: i32,
    t: i32,
    h: i32,
    hd: i32,
    pos_offset: i32,
    theta_base: f32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("concat_qkv_rope_bwd_f32").unwrap();
    let total = (b as u64) * (t as u64) * (h as u64) * ((hd / 2) as u64);
    let mut dq = dq;
    let mut dk = dk;
    let mut dv = dv;
    let mut dqkv = dqkv;
    let mut b = b;
    let mut t = t;
    let mut h = h;
    let mut hd = hd;
    let mut pos_offset = pos_offset;
    let mut theta_base = theta_base;
    let mut params: [*mut c_void; 10] = [
        &mut dq as *mut _ as *mut c_void,
        &mut dk as *mut _ as *mut c_void,
        &mut dv as *mut _ as *mut c_void,
        &mut dqkv as *mut _ as *mut c_void,
        &mut b as *mut _ as *mut c_void,
        &mut t as *mut _ as *mut c_void,
        &mut h as *mut _ as *mut c_void,
        &mut hd as *mut _ as *mut c_void,
        &mut pos_offset as *mut _ as *mut c_void,
        &mut theta_base as *mut _ as *mut c_void,
    ];
    rt.launch(
        func,
        (div_ceil(total, 256), 1, 1),
        (256, 1, 1),
        0,
        &mut params,
    )
}

pub fn scale_f32(
    rt: &mut CudaRuntime,
    x: CUdeviceptr,
    s: f32,
    out: CUdeviceptr,
    n: i64,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("scale_f32").unwrap();
    let mut x = x;
    let mut s = s;
    let mut out = out;
    let mut n = n;
    let mut params: [*mut c_void; 4] = [
        &mut x as *mut _ as *mut c_void,
        &mut s as *mut _ as *mut c_void,
        &mut out as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
    ];
    rt.launch(
        func,
        (div_ceil(n as u64, 256), 1, 1),
        (256, 1, 1),
        0,
        &mut params,
    )
}

pub fn fill_f32(rt: &mut CudaRuntime, out: CUdeviceptr, val: f32, n: i64) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("fill_f32").unwrap();
    let mut out = out;
    let mut val = val;
    let mut n = n;
    let mut params: [*mut c_void; 3] = [
        &mut out as *mut _ as *mut c_void,
        &mut val as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
    ];
    rt.launch(
        func,
        (div_ceil(n as u64, 256), 1, 1),
        (256, 1, 1),
        0,
        &mut params,
    )
}

pub fn fill_from_scalar_f32(
    rt: &mut CudaRuntime,
    s: CUdeviceptr,
    mul: f32,
    out: CUdeviceptr,
    n: i64,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("fill_from_scalar_f32").unwrap();
    let mut s = s;
    let mut mul = mul;
    let mut out = out;
    let mut n = n;
    let mut params: [*mut c_void; 4] = [
        &mut s as *mut _ as *mut c_void,
        &mut mul as *mut _ as *mut c_void,
        &mut out as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
    ];
    rt.launch(
        func,
        (div_ceil(n as u64, 256), 1, 1),
        (256, 1, 1),
        0,
        &mut params,
    )
}

pub fn add_scalar_f32(
    rt: &mut CudaRuntime,
    x: CUdeviceptr,
    val: f32,
    out: CUdeviceptr,
    n: i64,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("add_scalar_f32").unwrap();
    let mut x = x;
    let mut val = val;
    let mut out = out;
    let mut n = n;
    let mut params: [*mut c_void; 4] = [
        &mut x as *mut _ as *mut c_void,
        &mut val as *mut _ as *mut c_void,
        &mut out as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
    ];
    rt.launch(
        func,
        (div_ceil(n as u64, 256), 1, 1),
        (256, 1, 1),
        0,
        &mut params,
    )
}

pub fn div_f32(
    rt: &mut CudaRuntime,
    a: CUdeviceptr,
    b: CUdeviceptr,
    out: CUdeviceptr,
    n: i64,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("div_f32").unwrap();
    let mut a = a;
    let mut b = b;
    let mut out = out;
    let mut n = n;
    let mut params: [*mut c_void; 4] = [
        &mut a as *mut _ as *mut c_void,
        &mut b as *mut _ as *mut c_void,
        &mut out as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
    ];
    rt.launch(
        func,
        (div_ceil(n as u64, 256), 1, 1),
        (256, 1, 1),
        0,
        &mut params,
    )
}

pub fn unary_elem_f32(
    rt: &mut CudaRuntime,
    kernel_name: &str,
    x: CUdeviceptr,
    out: CUdeviceptr,
    n: i64,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get(kernel_name).unwrap();
    let mut x = x;
    let mut out = out;
    let mut n = n;
    let mut params: [*mut c_void; 3] = [
        &mut x as *mut _ as *mut c_void,
        &mut out as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
    ];
    rt.launch(
        func,
        (div_ceil(n as u64, 256), 1, 1),
        (256, 1, 1),
        0,
        &mut params,
    )
}

pub fn transpose_2d_f32(
    rt: &mut CudaRuntime,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    m: i32,
    n: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("transpose_2d_f32").unwrap();
    let total = (m as u64) * (n as u64);
    let mut src = src;
    let mut dst = dst;
    let mut m = m;
    let mut n = n;
    let mut params: [*mut c_void; 4] = [
        &mut src as *mut _ as *mut c_void,
        &mut dst as *mut _ as *mut c_void,
        &mut m as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
    ];
    rt.launch(
        func,
        (div_ceil(total, 256), 1, 1),
        (256, 1, 1),
        0,
        &mut params,
    )
}

pub fn reduce_sum_f32(
    rt: &mut CudaRuntime,
    x: CUdeviceptr,
    out: CUdeviceptr,
    n: i64,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    rt.zero(out, 4)?;
    let func = rt.kernels.get("reduce_sum_f32").unwrap();
    let blocks = div_ceil(n as u64, 256).clamp(1, 256);
    let mut x = x;
    let mut out = out;
    let mut n = n;
    let mut params: [*mut c_void; 3] = [
        &mut x as *mut _ as *mut c_void,
        &mut out as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
    ];
    rt.launch(func, (blocks, 1, 1), (256, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn im2col_f32(
    rt: &mut CudaRuntime,
    x: CUdeviceptr,
    cols: CUdeviceptr,
    b: i32,
    c: i32,
    h: i32,
    w: i32,
    kh: i32,
    kw: i32,
    stride: i32,
    pad: i32,
    ho: i32,
    wo: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("im2col_f32").unwrap();
    let total = (b as u64) * (ho as u64) * (wo as u64) * (c as u64) * (kh as u64) * (kw as u64);
    let mut x = x;
    let mut cols = cols;
    let mut b = b;
    let mut c = c;
    let mut h = h;
    let mut w = w;
    let mut kh = kh;
    let mut kw = kw;
    let mut stride = stride;
    let mut pad = pad;
    let mut ho = ho;
    let mut wo = wo;
    let mut params: [*mut c_void; 12] = [
        &mut x as *mut _ as *mut c_void,
        &mut cols as *mut _ as *mut c_void,
        &mut b as *mut _ as *mut c_void,
        &mut c as *mut _ as *mut c_void,
        &mut h as *mut _ as *mut c_void,
        &mut w as *mut _ as *mut c_void,
        &mut kh as *mut _ as *mut c_void,
        &mut kw as *mut _ as *mut c_void,
        &mut stride as *mut _ as *mut c_void,
        &mut pad as *mut _ as *mut c_void,
        &mut ho as *mut _ as *mut c_void,
        &mut wo as *mut _ as *mut c_void,
    ];
    rt.launch(
        func,
        (div_ceil(total, 256), 1, 1),
        (256, 1, 1),
        0,
        &mut params,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn im2col_f16(
    rt: &mut CudaRuntime,
    x: CUdeviceptr,
    cols_f16: CUdeviceptr,
    b: i32,
    c: i32,
    h: i32,
    w: i32,
    kh: i32,
    kw: i32,
    stride: i32,
    pad: i32,
    ho: i32,
    wo: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("im2col_f16").unwrap();
    let total = (b as u64) * (ho as u64) * (wo as u64) * (c as u64) * (kh as u64) * (kw as u64);
    let mut x = x;
    let mut cols_f16 = cols_f16;
    let mut b = b;
    let mut c = c;
    let mut h = h;
    let mut w = w;
    let mut kh = kh;
    let mut kw = kw;
    let mut stride = stride;
    let mut pad = pad;
    let mut ho = ho;
    let mut wo = wo;
    let mut params: [*mut c_void; 12] = [
        &mut x as *mut _ as *mut c_void,
        &mut cols_f16 as *mut _ as *mut c_void,
        &mut b as *mut _ as *mut c_void,
        &mut c as *mut _ as *mut c_void,
        &mut h as *mut _ as *mut c_void,
        &mut w as *mut _ as *mut c_void,
        &mut kh as *mut _ as *mut c_void,
        &mut kw as *mut _ as *mut c_void,
        &mut stride as *mut _ as *mut c_void,
        &mut pad as *mut _ as *mut c_void,
        &mut ho as *mut _ as *mut c_void,
        &mut wo as *mut _ as *mut c_void,
    ];
    rt.launch(
        func,
        (div_ceil(total, 256), 1, 1),
        (256, 1, 1),
        0,
        &mut params,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn col2im_f32(
    rt: &mut CudaRuntime,
    dcols: CUdeviceptr,
    dx: CUdeviceptr,
    b: i32,
    c: i32,
    h: i32,
    w: i32,
    kh: i32,
    kw: i32,
    stride: i32,
    pad: i32,
    ho: i32,
    wo: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get("col2im_f32").unwrap();
    let total = (b as u64) * (c as u64) * (h as u64) * (w as u64);
    let mut dcols = dcols;
    let mut dx = dx;
    let mut b = b;
    let mut c = c;
    let mut h = h;
    let mut w = w;
    let mut kh = kh;
    let mut kw = kw;
    let mut stride = stride;
    let mut pad = pad;
    let mut ho = ho;
    let mut wo = wo;
    let mut params: [*mut c_void; 12] = [
        &mut dcols as *mut _ as *mut c_void,
        &mut dx as *mut _ as *mut c_void,
        &mut b as *mut _ as *mut c_void,
        &mut c as *mut _ as *mut c_void,
        &mut h as *mut _ as *mut c_void,
        &mut w as *mut _ as *mut c_void,
        &mut kh as *mut _ as *mut c_void,
        &mut kw as *mut _ as *mut c_void,
        &mut stride as *mut _ as *mut c_void,
        &mut pad as *mut _ as *mut c_void,
        &mut ho as *mut _ as *mut c_void,
        &mut wo as *mut _ as *mut c_void,
    ];
    rt.launch(
        func,
        (div_ceil(total, 256), 1, 1),
        (256, 1, 1),
        0,
        &mut params,
    )
}

pub fn layout_conv_f32(
    rt: &mut CudaRuntime,
    kernel_name: &str,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    b: i32,
    hw: i32,
    c: i32,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get(kernel_name).unwrap();
    let total = (b as u64) * (hw as u64) * (c as u64);
    let mut src = src;
    let mut dst = dst;
    let mut b = b;
    let mut hw = hw;
    let mut c = c;
    let mut params: [*mut c_void; 5] = [
        &mut src as *mut _ as *mut c_void,
        &mut dst as *mut _ as *mut c_void,
        &mut b as *mut _ as *mut c_void,
        &mut hw as *mut _ as *mut c_void,
        &mut c as *mut _ as *mut c_void,
    ];
    rt.launch(
        func,
        (div_ceil(total, 256), 1, 1),
        (256, 1, 1),
        0,
        &mut params,
    )
}

fn launch_cast(
    rt: &mut CudaRuntime,
    kernel_name: &str,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    n: i64,
) -> Result<(), String> {
    ensure_all_kernels(rt)?;
    let func = rt.kernels.get(kernel_name).unwrap();
    let mut src = src;
    let mut dst = dst;
    let mut n = n;
    let mut params: [*mut c_void; 3] = [
        &mut src as *mut _ as *mut c_void,
        &mut dst as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
    ];
    rt.launch(
        func,
        (div_ceil(n as u64, 256), 1, 1),
        (256, 1, 1),
        0,
        &mut params,
    )
}

pub fn cast_f32_to_f16(
    rt: &mut CudaRuntime,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    n: i64,
) -> Result<(), String> {
    launch_cast(rt, "cast_f32_to_f16", src, dst, n)
}

pub fn cast_f16_to_f32(
    rt: &mut CudaRuntime,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    n: i64,
) -> Result<(), String> {
    launch_cast(rt, "cast_f16_to_f32", src, dst, n)
}

pub fn cast_f32_to_bf16(
    rt: &mut CudaRuntime,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    n: i64,
) -> Result<(), String> {
    launch_cast(rt, "cast_f32_to_bf16", src, dst, n)
}

pub fn cast_bf16_to_f32(
    rt: &mut CudaRuntime,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    n: i64,
) -> Result<(), String> {
    launch_cast(rt, "cast_bf16_to_f32", src, dst, n)
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_lowp_native(
    rt: &CudaRuntime,
    a: CUdeviceptr,
    b: CUdeviceptr,
    c: CUdeviceptr,
    m: i32,
    n: i32,
    k: i32,
    trans_a: bool,
    trans_b: bool,
    alpha: f32,
    beta: f32,
    is_bf16: bool,
    out_is_16: bool,
) -> Result<(), String> {
    let (op_b, lda) = if trans_b {
        (CUBLAS_OP_T, k)
    } else {
        (CUBLAS_OP_N, n)
    };
    let (op_a, ldb) = if trans_a {
        (CUBLAS_OP_T, m)
    } else {
        (CUBLAS_OP_N, k)
    };
    let ldc = n;
    let in_type = if is_bf16 { CUDA_R_16BF } else { CUDA_R_16F };
    let out_type = if out_is_16 { in_type } else { CUDA_R_32F };

    check_cublas(
        unsafe {
            cublasGemmEx(
                rt.cublas,
                op_b,
                op_a,
                n,
                m,
                k,
                &alpha as *const f32 as *const c_void,
                b as *const c_void,
                in_type,
                lda,
                a as *const c_void,
                in_type,
                ldb,
                &beta as *const f32 as *const c_void,
                c as *mut c_void,
                out_type,
                ldc,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        },
        if is_bf16 {
            "cublasGemmEx(bf16_native)"
        } else {
            "cublasGemmEx(fp16_native)"
        },
    )
}
