#![allow(
    clippy::too_many_arguments,
    clippy::not_unsafe_ptr_arg_deref,
    clippy::missing_safety_doc,
    clippy::needless_return,
    unused_variables
)]

mod cpu;
#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
mod kernels;
#[cfg(feature = "cuda")]
mod ops;

use std::cell::RefCell;
use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_void};
use std::sync::atomic::{AtomicI32, Ordering};

#[cfg(feature = "cuda")]
use cuda::context::get_runtime;
#[cfg(feature = "cuda")]
use cuda::ffi::CUdeviceptr;
#[cfg(not(feature = "cuda"))]
type CUdeviceptr = u64;

// Backend selector: 0 = CUDA, 1 = Multi-threaded Rust CPU
static BACKEND_MODE: AtomicI32 = AtomicI32::new(if cfg!(feature = "cuda") { 0 } else { 1 });

#[inline]
fn is_cpu() -> bool {
    BACKEND_MODE.load(Ordering::Relaxed) == 1 || !cfg!(feature = "cuda")
}

#[no_mangle]
pub extern "C" fn colure_has_cuda() -> c_int {
    if cfg!(feature = "cuda") {
        1
    } else {
        0
    }
}

#[no_mangle]
pub extern "C" fn colure_set_backend(mode: c_int) -> c_int {
    if mode == 0 && !cfg!(feature = "cuda") {
        return set_error(
            "Colure was compiled without CUDA support; use CPU backend (mode=1)".to_string(),
        );
    }
    if mode != 0 && mode != 1 {
        return set_error(format!(
            "Invalid backend mode {} (expected 0=CUDA, 1=CPU)",
            mode
        ));
    }
    BACKEND_MODE.store(mode, Ordering::Relaxed);
    0
}

#[no_mangle]
pub extern "C" fn colure_get_backend() -> c_int {
    if is_cpu() {
        1
    } else {
        0
    }
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_error(err: String) -> c_int {
    LAST_ERROR.with(|e| {
        *e.borrow_mut() =
            CString::new(err.replace('\0', " ")).unwrap_or_else(|_| CString::new("error").unwrap());
    });
    -1
}

#[cfg(feature = "cuda")]
macro_rules! wrap {
    ($body:expr) => {{
        let res: Result<(), String> = (|| $body)();
        match res {
            Ok(()) => 0,
            Err(e) => set_error(e),
        }
    }};
}

macro_rules! cuda_only {
    ($body:expr) => {{
        #[cfg(feature = "cuda")]
        {
            wrap!($body)
        }
        #[cfg(not(feature = "cuda"))]
        {
            set_error("This op requires the CUDA feature".to_string())
        }
    }};
}

#[no_mangle]
pub extern "C" fn colure_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn colure_init() -> c_int {
    if is_cpu() {
        return 0;
    }
    #[cfg(feature = "cuda")]
    return wrap!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        kernels::ensure_all_kernels(&mut rt)?;
        Ok(())
    });
    #[cfg(not(feature = "cuda"))]
    0
}

#[no_mangle]
pub extern "C" fn colure_device_info(
    name_buf: *mut c_char,
    name_len: c_int,
    cc_major: *mut c_int,
    cc_minor: *mut c_int,
    sm_count: *mut c_int,
) -> c_int {
    if is_cpu() {
        let name = format!(
            "Colure Native Multi-Core CPU ({} threads)",
            cpu::num_threads()
        );
        if !name_buf.is_null() && name_len > 0 {
            let bytes = name.as_bytes();
            let copy_len = bytes.len().min((name_len - 1) as usize);
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), name_buf as *mut u8, copy_len);
                *name_buf.add(copy_len) = 0;
            }
        }
        unsafe {
            if !cc_major.is_null() {
                *cc_major = 0;
            }
            if !cc_minor.is_null() {
                *cc_minor = 0;
            }
            if !sm_count.is_null() {
                *sm_count = cpu::num_threads() as c_int;
            }
        }
        return 0;
    }
    #[cfg(feature = "cuda")]
    return wrap!({
        let rt_lock = get_runtime()?;
        let rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        if !name_buf.is_null() && name_len > 0 {
            let bytes = rt.device_name.as_bytes();
            let copy_len = bytes.len().min((name_len - 1) as usize);
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), name_buf as *mut u8, copy_len);
                *name_buf.add(copy_len) = 0;
            }
        }
        unsafe {
            if !cc_major.is_null() {
                *cc_major = rt.cc_major;
            }
            if !cc_minor.is_null() {
                *cc_minor = rt.cc_minor;
            }
            if !sm_count.is_null() {
                *sm_count = rt.sm_count;
            }
        }
        Ok(())
    });
    #[cfg(not(feature = "cuda"))]
    0
}

#[no_mangle]
pub extern "C" fn colure_sync() -> c_int {
    if is_cpu() {
        return 0;
    }
    #[cfg(feature = "cuda")]
    return wrap!({
        let rt_lock = get_runtime()?;
        let rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        rt.sync()
    });
    #[cfg(not(feature = "cuda"))]
    0
}

#[no_mangle]
pub extern "C" fn colure_alloc(bytes: usize) -> CUdeviceptr {
    if is_cpu() {
        return match cpu::get_cpu_alloc().lock() {
            Ok(mut a) => match a.alloc(bytes) {
                Ok(ptr) => ptr,
                Err(e) => {
                    set_error(e);
                    0
                }
            },
            Err(_) => {
                set_error("cpu alloc mutex poisoned".to_string());
                0
            }
        };
    }
    #[cfg(feature = "cuda")]
    match get_runtime() {
        Ok(rt_lock) => match rt_lock.lock() {
            Ok(mut rt) => {
                let _ = rt.ensure_current();
                match rt.allocator.alloc(bytes) {
                    Ok(ptr) => ptr,
                    Err(e) => {
                        set_error(e);
                        0
                    }
                }
            }
            Err(_) => {
                set_error("mutex poisoned".to_string());
                0
            }
        },
        Err(e) => {
            set_error(e);
            0
        }
    }
    #[cfg(not(feature = "cuda"))]
    0
}

#[no_mangle]
pub extern "C" fn colure_free(ptr: CUdeviceptr) {
    if ptr == 0 {
        return;
    }
    if is_cpu() {
        if let Ok(mut a) = cpu::get_cpu_alloc().lock() {
            a.free(ptr);
        }
        return;
    }
    #[cfg(feature = "cuda")]
    if let Ok(rt_lock) = get_runtime() {
        if let Ok(mut rt) = rt_lock.lock() {
            rt.allocator.free(ptr);
        }
    }
}

#[no_mangle]
pub extern "C" fn colure_empty_cache() -> c_int {
    if is_cpu() {
        return 0;
    }
    #[cfg(feature = "cuda")]
    return wrap!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        rt.sync()?;
        rt.allocator.empty_cache();
        Ok(())
    });
    #[cfg(not(feature = "cuda"))]
    0
}

#[no_mangle]
pub extern "C" fn colure_mem_stats(
    active: *mut u64,
    peak_active: *mut u64,
    reserved: *mut u64,
    peak_reserved: *mut u64,
    cache_hits: *mut u64,
    total_allocs: *mut u64,
) -> c_int {
    if is_cpu() {
        if let Ok(a) = cpu::get_cpu_alloc().lock() {
            unsafe {
                if !active.is_null() {
                    *active = a.active_bytes as u64;
                }
                if !peak_active.is_null() {
                    *peak_active = a.peak_active_bytes as u64;
                }
                if !reserved.is_null() {
                    *reserved = a.active_bytes as u64;
                }
                if !peak_reserved.is_null() {
                    *peak_reserved = a.peak_active_bytes as u64;
                }
                if !cache_hits.is_null() {
                    *cache_hits = 0;
                }
                if !total_allocs.is_null() {
                    *total_allocs = 0;
                }
            }
        }
        return 0;
    }
    #[cfg(feature = "cuda")]
    return wrap!({
        let rt_lock = get_runtime()?;
        let rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        unsafe {
            if !active.is_null() {
                *active = rt.allocator.active_bytes as u64;
            }
            if !peak_active.is_null() {
                *peak_active = rt.allocator.peak_active_bytes as u64;
            }
            if !reserved.is_null() {
                *reserved = rt.allocator.reserved_bytes as u64;
            }
            if !peak_reserved.is_null() {
                *peak_reserved = rt.allocator.peak_reserved_bytes as u64;
            }
            if !cache_hits.is_null() {
                *cache_hits = rt.allocator.cache_hits;
            }
            if !total_allocs.is_null() {
                *total_allocs = rt.allocator.total_allocs;
            }
        }
        Ok(())
    });
    #[cfg(not(feature = "cuda"))]
    0
}

#[no_mangle]
pub extern "C" fn colure_reset_peak_mem() -> c_int {
    if is_cpu() {
        if let Ok(mut a) = cpu::get_cpu_alloc().lock() {
            a.reset_peak();
        }
        return 0;
    }
    #[cfg(feature = "cuda")]
    return wrap!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.allocator.reset_peak_stats();
        Ok(())
    });
    #[cfg(not(feature = "cuda"))]
    0
}

#[no_mangle]
pub extern "C" fn colure_htod(dst: CUdeviceptr, src: *const c_void, bytes: usize) -> c_int {
    if is_cpu() {
        if bytes > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, bytes);
            }
        }
        return 0;
    }
    #[cfg(feature = "cuda")]
    return wrap!({
        let rt_lock = get_runtime()?;
        let rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        rt.htod(dst, src, bytes)
    });
    #[cfg(not(feature = "cuda"))]
    0
}

#[no_mangle]
pub extern "C" fn colure_dtoh(dst: *mut c_void, src: CUdeviceptr, bytes: usize) -> c_int {
    if is_cpu() {
        if bytes > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, bytes);
            }
        }
        return 0;
    }
    #[cfg(feature = "cuda")]
    return wrap!({
        let rt_lock = get_runtime()?;
        let rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        rt.dtoh(dst, src, bytes)
    });
    #[cfg(not(feature = "cuda"))]
    0
}

#[no_mangle]
pub extern "C" fn colure_dtod(dst: CUdeviceptr, src: CUdeviceptr, bytes: usize) -> c_int {
    if is_cpu() {
        if bytes > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, bytes);
            }
        }
        return 0;
    }
    #[cfg(feature = "cuda")]
    return wrap!({
        let rt_lock = get_runtime()?;
        let rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        rt.dtod(dst, src, bytes)
    });
    #[cfg(not(feature = "cuda"))]
    0
}

#[no_mangle]
pub extern "C" fn colure_zero(dst: CUdeviceptr, bytes: usize) -> c_int {
    if is_cpu() {
        if bytes > 0 {
            unsafe {
                std::ptr::write_bytes(dst as *mut u8, 0, bytes);
            }
        }
        return 0;
    }
    #[cfg(feature = "cuda")]
    return wrap!({
        let rt_lock = get_runtime()?;
        let rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        rt.zero(dst, bytes)
    });
    #[cfg(not(feature = "cuda"))]
    0
}

#[no_mangle]
pub extern "C" fn colure_gemm_f32(
    a: CUdeviceptr,
    b: CUdeviceptr,
    c: CUdeviceptr,
    m: c_int,
    n: c_int,
    k: c_int,
    trans_a: c_int,
    trans_b: c_int,
    alpha: f32,
    beta: f32,
) -> c_int {
    if is_cpu() {
        cpu::gemm_f32(
            a,
            b,
            c,
            m as usize,
            n as usize,
            k as usize,
            trans_a != 0,
            trans_b != 0,
            alpha,
            beta,
        );
        return 0;
    }
    #[cfg(feature = "cuda")]
    return wrap!({
        let rt_lock = get_runtime()?;
        let rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::gemm_f32(
            &rt,
            a,
            b,
            c,
            m,
            n,
            k,
            trans_a != 0,
            trans_b != 0,
            alpha,
            beta,
        )
    });
    #[cfg(not(feature = "cuda"))]
    0
}

#[no_mangle]
pub extern "C" fn colure_gemm_fp16_tc(
    a: CUdeviceptr,
    b: CUdeviceptr,
    c: CUdeviceptr,
    m: c_int,
    n: c_int,
    k: c_int,
    trans_a: c_int,
    trans_b: c_int,
    alpha: f32,
    beta: f32,
) -> c_int {
    if is_cpu() {
        cpu::gemm_f32(
            a,
            b,
            c,
            m as usize,
            n as usize,
            k as usize,
            trans_a != 0,
            trans_b != 0,
            alpha,
            beta,
        );
        return 0;
    }
    #[cfg(feature = "cuda")]
    return wrap!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::gemm_fp16_tc(
            &mut rt,
            a,
            b,
            c,
            m,
            n,
            k,
            trans_a != 0,
            trans_b != 0,
            alpha,
            beta,
        )
    });
    #[cfg(not(feature = "cuda"))]
    0
}

#[no_mangle]
pub extern "C" fn colure_rmsnorm_fwd(
    x: CUdeviceptr,
    w: CUdeviceptr,
    y: CUdeviceptr,
    rstd: CUdeviceptr,
    n: c_int,
    d: c_int,
    eps: f32,
) -> c_int {
    if is_cpu() {
        cpu::rmsnorm_fwd(x, w, y, rstd, n as usize, d as usize, eps);
        return 0;
    }
    #[cfg(feature = "cuda")]
    return wrap!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::rmsnorm_fwd(&mut rt, x, w, y, rstd, n, d, eps)
    });
    #[cfg(not(feature = "cuda"))]
    0
}

#[no_mangle]
pub extern "C" fn colure_rmsnorm_residual_fwd(
    x: CUdeviceptr,
    residual: CUdeviceptr,
    w: CUdeviceptr,
    h_out: CUdeviceptr,
    y_out: CUdeviceptr,
    rstd: CUdeviceptr,
    n: c_int,
    d: c_int,
    eps: f32,
) -> c_int {
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::rmsnorm_residual_fwd(&mut rt, x, residual, w, h_out, y_out, rstd, n, d, eps)
    })
}

#[no_mangle]
pub extern "C" fn colure_rmsnorm_bwd(
    dy: CUdeviceptr,
    x: CUdeviceptr,
    w: CUdeviceptr,
    rstd: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    n: c_int,
    d: c_int,
) -> c_int {
    if is_cpu() {
        cpu::rmsnorm_bwd(dy, x, w, rstd, dx, dw, n as usize, d as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::rmsnorm_bwd(&mut rt, dy, x, w, rstd, dx, dw, n, d)
    })
}

#[no_mangle]
pub extern "C" fn colure_rope(
    x_in: CUdeviceptr,
    x_out: CUdeviceptr,
    b: c_int,
    t: c_int,
    h: c_int,
    d: c_int,
    pos_offset: c_int,
    theta_base: f32,
    is_backward: c_int,
) -> c_int {
    if is_cpu() {
        cpu::rope(
            x_in,
            x_out,
            b as usize,
            t as usize,
            h as usize,
            d as usize,
            pos_offset,
            theta_base,
            is_backward != 0,
        );
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::rope(
            &mut rt,
            x_in,
            x_out,
            b,
            t,
            h,
            d,
            pos_offset,
            theta_base,
            is_backward,
        )
    })
}

#[no_mangle]
pub extern "C" fn colure_rope_inplace(
    x: CUdeviceptr,
    b: c_int,
    t: c_int,
    h: c_int,
    d: c_int,
    pos_offset: c_int,
    theta_base: f32,
    is_backward: c_int,
) -> c_int {
    colure_rope(x, x, b, t, h, d, pos_offset, theta_base, is_backward)
}

#[no_mangle]
pub extern "C" fn colure_swiglu_fwd(
    gate: CUdeviceptr,
    up: CUdeviceptr,
    out: CUdeviceptr,
    n: i64,
) -> c_int {
    if is_cpu() {
        cpu::swiglu_fwd(gate, up, out, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::swiglu_fwd(&mut rt, gate, up, out, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_swiglu_bwd(
    dout: CUdeviceptr,
    gate: CUdeviceptr,
    up: CUdeviceptr,
    dgate: CUdeviceptr,
    dup: CUdeviceptr,
    n: i64,
) -> c_int {
    if is_cpu() {
        cpu::swiglu_bwd(dout, gate, up, dgate, dup, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::swiglu_bwd(&mut rt, dout, gate, up, dgate, dup, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_flash_attn_fwd(
    q: CUdeviceptr,
    k: CUdeviceptr,
    v: CUdeviceptr,
    o: CUdeviceptr,
    l: CUdeviceptr,
    b: c_int,
    t: c_int,
    h: c_int,
    d: c_int,
    scale: f32,
    causal: c_int,
) -> c_int {
    if is_cpu() {
        cpu::flash_attn_fwd(
            q,
            k,
            v,
            o,
            l,
            b as usize,
            t as usize,
            h as usize,
            d as usize,
            scale,
            causal != 0,
        );
        return 0;
    }
    if is_cpu() {
        cpu::flash_attn_fwd(
            q,
            k,
            v,
            o,
            l,
            b as usize,
            t as usize,
            h as usize,
            d as usize,
            scale,
            causal != 0,
        );
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::flash_attn_fwd(&mut rt, q, k, v, o, l, b, t, h, d, scale, causal)
    })
}

#[no_mangle]
pub extern "C" fn colure_flash_attn_bwd(
    q: CUdeviceptr,
    k: CUdeviceptr,
    v: CUdeviceptr,
    o: CUdeviceptr,
    do_ptr: CUdeviceptr,
    l: CUdeviceptr,
    dq: CUdeviceptr,
    dk: CUdeviceptr,
    dv: CUdeviceptr,
    b: c_int,
    t: c_int,
    h: c_int,
    d: c_int,
    scale: f32,
    causal: c_int,
) -> c_int {
    if is_cpu() {
        cpu::flash_attn_bwd(
            q,
            k,
            v,
            o,
            do_ptr,
            l,
            dq,
            dk,
            dv,
            b as usize,
            t as usize,
            h as usize,
            d as usize,
            scale,
            causal != 0,
        );
        return 0;
    }
    if is_cpu() {
        cpu::flash_attn_bwd(
            q,
            k,
            v,
            o,
            do_ptr,
            l,
            dq,
            dk,
            dv,
            b as usize,
            t as usize,
            h as usize,
            d as usize,
            scale,
            causal != 0,
        );
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::flash_attn_bwd(
            &mut rt, q, k, v, o, do_ptr, l, dq, dk, dv, b, t, h, d, scale, causal,
        )
    })
}

#[no_mangle]
pub extern "C" fn colure_fused_cross_entropy(
    logits: CUdeviceptr,
    targets: CUdeviceptr,
    losses: CUdeviceptr,
    dlogits: CUdeviceptr,
    n: c_int,
    v: c_int,
    grad_scale: f32,
) -> c_int {
    if is_cpu() {
        cpu::fused_cross_entropy(
            logits, targets, losses, dlogits, n as usize, v as usize, grad_scale,
        );
        return 0;
    }
    if is_cpu() {
        cpu::fused_cross_entropy(
            logits, targets, losses, dlogits, n as usize, v as usize, grad_scale,
        );
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::fused_cross_entropy(&mut rt, logits, targets, losses, dlogits, n, v, grad_scale)
    })
}

#[no_mangle]
pub extern "C" fn colure_embedding_fwd(
    indices: CUdeviceptr,
    weight: CUdeviceptr,
    out: CUdeviceptr,
    n: c_int,
    d: c_int,
) -> c_int {
    if is_cpu() {
        cpu::embedding_fwd(indices, weight, out, n as usize, d as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::embedding_fwd(&mut rt, indices, weight, out, n, d)
    })
}

#[no_mangle]
pub extern "C" fn colure_embedding_bwd(
    indices: CUdeviceptr,
    dout: CUdeviceptr,
    dweight: CUdeviceptr,
    n: c_int,
    d: c_int,
) -> c_int {
    if is_cpu() {
        cpu::embedding_bwd(indices, dout, dweight, n as usize, d as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::embedding_bwd(&mut rt, indices, dout, dweight, n, d)
    })
}

#[no_mangle]
pub extern "C" fn colure_add_f32(
    a: CUdeviceptr,
    b: CUdeviceptr,
    out: CUdeviceptr,
    n: i64,
) -> c_int {
    if is_cpu() {
        cpu::add_f32(a, b, out, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::elementwise_binary(&mut rt, "add_f32", a, b, out, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_sub_f32(
    a: CUdeviceptr,
    b: CUdeviceptr,
    out: CUdeviceptr,
    n: i64,
) -> c_int {
    if is_cpu() {
        cpu::sub_f32(a, b, out, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::elementwise_binary(&mut rt, "sub_f32", a, b, out, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_mul_f32(
    a: CUdeviceptr,
    b: CUdeviceptr,
    out: CUdeviceptr,
    n: i64,
) -> c_int {
    if is_cpu() {
        cpu::mul_f32(a, b, out, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::elementwise_binary(&mut rt, "mul_f32", a, b, out, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_axpy_f32(y: CUdeviceptr, x: CUdeviceptr, alpha: f32, n: i64) -> c_int {
    if is_cpu() {
        cpu::axpy_f32(y, x, alpha, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::axpy_f32(&mut rt, y, x, alpha, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_unary_f32(
    op_id: c_int,
    x: CUdeviceptr,
    out: CUdeviceptr,
    n: i64,
) -> c_int {
    if is_cpu() {
        cpu::unary_fwd(op_id, x, out, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        let name = match op_id {
            0 => "silu_fwd_f32",
            1 => "gelu_fwd_f32",
            2 => "relu_fwd_f32",
            3 => "sigmoid_fwd_f32",
            4 => "sigmoid2_fwd_f32",
            _ => return Err(format!("Unknown unary op_id {}", op_id)),
        };
        ops::elementwise_unary(&mut rt, name, x, out, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_unary_bwd_f32(
    op_id: c_int,
    dy: CUdeviceptr,
    x: CUdeviceptr,
    dx: CUdeviceptr,
    n: i64,
) -> c_int {
    if is_cpu() {
        cpu::unary_bwd(op_id, dy, x, dx, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        let name = match op_id {
            0 => "silu_bwd_f32",
            1 => "gelu_bwd_f32",
            2 => "relu_bwd_f32",
            3 => "sigmoid_bwd_f32",
            4 => "sigmoid2_bwd_f32",
            _ => return Err(format!("Unknown unary bwd op_id {}", op_id)),
        };
        ops::elementwise_binary(&mut rt, name, dy, x, dx, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_add_bias(y: CUdeviceptr, bias: CUdeviceptr, n: c_int, d: c_int) -> c_int {
    if is_cpu() {
        cpu::add_bias(y, bias, n as usize, d as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::add_bias(&mut rt, y, bias, n, d)
    })
}

#[no_mangle]
pub extern "C" fn colure_sum_rows(x: CUdeviceptr, out: CUdeviceptr, n: c_int, d: c_int) -> c_int {
    if is_cpu() {
        cpu::sum_rows(x, out, n as usize, d as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::sum_rows(&mut rt, x, out, n, d)
    })
}

#[no_mangle]
pub extern "C" fn colure_fused_adamw(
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
    zero_grad: c_int,
) -> c_int {
    if is_cpu() {
        cpu::fused_adamw(
            param,
            grad,
            m,
            v,
            n as usize,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            inv_bc1,
            inv_bc2,
            grad_scale,
            zero_grad != 0,
        );
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::fused_adamw(
            &mut rt,
            param,
            grad,
            m,
            v,
            n,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            inv_bc1,
            inv_bc2,
            grad_scale,
            zero_grad,
        )
    })
}

#[no_mangle]
pub extern "C" fn colure_fused_adamw_multi(
    count: c_int,
    params_ptr: *const CUdeviceptr,
    grads_ptr: *const CUdeviceptr,
    ms_ptr: *const CUdeviceptr,
    vs_ptr: *const CUdeviceptr,
    numels_ptr: *const i64,
    wds_ptr: *const f32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    inv_bc1: f32,
    inv_bc2: f32,
    grad_scale: f32,
    zero_grad: c_int,
) -> c_int {
    let n_tensors = count.max(0) as usize;
    if n_tensors == 0 {
        return 0;
    }
    let params = unsafe { std::slice::from_raw_parts(params_ptr, n_tensors) };
    let grads = unsafe { std::slice::from_raw_parts(grads_ptr, n_tensors) };
    let ms = unsafe { std::slice::from_raw_parts(ms_ptr, n_tensors) };
    let vs = unsafe { std::slice::from_raw_parts(vs_ptr, n_tensors) };
    let numels = unsafe { std::slice::from_raw_parts(numels_ptr, n_tensors) };
    let wds = unsafe { std::slice::from_raw_parts(wds_ptr, n_tensors) };

    if is_cpu() {
        for i in 0..n_tensors {
            cpu::fused_adamw(
                params[i],
                grads[i],
                ms[i],
                vs[i],
                numels[i] as usize,
                lr,
                beta1,
                beta2,
                eps,
                wds[i],
                inv_bc1,
                inv_bc2,
                grad_scale,
                zero_grad != 0,
            );
        }
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        for i in 0..n_tensors {
            ops::fused_adamw(
                &mut rt, params[i], grads[i], ms[i], vs[i], numels[i], lr, beta1, beta2, eps,
                wds[i], inv_bc1, inv_bc2, grad_scale, zero_grad,
            )?;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn colure_quantize_int8(
    w: CUdeviceptr,
    w_q: CUdeviceptr,
    scales: CUdeviceptr,
    n: c_int,
    k: c_int,
) -> c_int {
    if is_cpu() {
        cpu::quantize_int8_rowwise(w, w_q, scales, n as usize, k as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::quantize_int8_rowwise(&mut rt, w, w_q, scales, n, k)
    })
}

#[no_mangle]
pub extern "C" fn colure_fused_int8_gemm(
    x: CUdeviceptr,
    w_q: CUdeviceptr,
    scales: CUdeviceptr,
    bias: CUdeviceptr,
    y: CUdeviceptr,
    m: c_int,
    n: c_int,
    k: c_int,
) -> c_int {
    if is_cpu() {
        cpu::fused_int8_gemm(x, w_q, scales, bias, y, m as usize, n as usize, k as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::fused_int8_gemm(&mut rt, x, w_q, scales, bias, y, m, n, k)
    })
}

#[no_mangle]
pub extern "C" fn colure_quantize_int4(
    w: CUdeviceptr,
    w_q: CUdeviceptr,
    scales: CUdeviceptr,
    zeros: CUdeviceptr,
    n: c_int,
    k: c_int,
    g: c_int,
) -> c_int {
    if is_cpu() {
        cpu::quantize_int4_groupwise(w, w_q, scales, zeros, n as usize, k as usize, g as usize);
        return 0;
    }
    #[cfg(feature = "cuda")]
    return wrap!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::quantize_int4_groupwise(&mut rt, w, w_q, scales, zeros, n, k, g)
    });
    #[cfg(not(feature = "cuda"))]
    0
}

#[no_mangle]
pub extern "C" fn colure_fused_int4_gemm(
    x: CUdeviceptr,
    w_q: CUdeviceptr,
    scales: CUdeviceptr,
    zeros: CUdeviceptr,
    bias: CUdeviceptr,
    y: CUdeviceptr,
    m: c_int,
    n: c_int,
    k: c_int,
    g: c_int,
) -> c_int {
    if is_cpu() {
        cpu::fused_int4_gemm(
            x, w_q, scales, zeros, bias, y, m as usize, n as usize, k as usize, g as usize,
        );
        return 0;
    }
    #[cfg(feature = "cuda")]
    return wrap!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::fused_int4_gemm(&mut rt, x, w_q, scales, zeros, bias, y, m, n, k, g)
    });
    #[cfg(not(feature = "cuda"))]
    0
}

#[no_mangle]
pub extern "C" fn colure_qat_fake_quant(
    is_bwd: c_int,
    a: CUdeviceptr,
    b: CUdeviceptr,
    out: CUdeviceptr,
    scale: f32,
    qmin: f32,
    qmax: f32,
    n: i64,
) -> c_int {
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::qat_fake_quant(&mut rt, is_bwd != 0, a, b, out, scale, qmin, qmax, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_permute_bthd_bhtd(
    src: CUdeviceptr,
    dst: CUdeviceptr,
    b: c_int,
    t: c_int,
    h: c_int,
    d: c_int,
    inverse: c_int,
) -> c_int {
    if is_cpu() {
        cpu::permute_bthd_bhtd(
            src,
            dst,
            b as usize,
            t as usize,
            h as usize,
            d as usize,
            inverse != 0,
        );
        return 0;
    }
    if is_cpu() {
        cpu::permute_bthd_bhtd(
            src,
            dst,
            b as usize,
            t as usize,
            h as usize,
            d as usize,
            inverse != 0,
        );
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::permute_bthd_bhtd(&mut rt, src, dst, b, t, h, d, inverse)
    })
}

#[no_mangle]
pub extern "C" fn colure_householder_deltanet_fwd(
    q: CUdeviceptr,
    k: CUdeviceptr,
    v: CUdeviceptr,
    alphas: CUdeviceptr,
    betas: CUdeviceptr,
    out: CUdeviceptr,
    m_ckpt: CUdeviceptr,
    bh: c_int,
    t: c_int,
    d: c_int,
    c: c_int,
    eps: f32,
) -> c_int {
    if is_cpu() {
        cpu::householder_deltanet_fwd(
            q,
            k,
            v,
            alphas,
            betas,
            out,
            m_ckpt,
            bh as usize,
            t as usize,
            d as usize,
            c as usize,
            eps,
        );
        return 0;
    }
    #[cfg(feature = "cuda")]
    return wrap!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::householder_deltanet_fwd(
            &mut rt, q, k, v, alphas, betas, out, m_ckpt, bh, t, d, c, eps,
        )
    });
    #[cfg(not(feature = "cuda"))]
    0
}

#[no_mangle]
pub extern "C" fn colure_householder_deltanet_wy_fwd(
    q: CUdeviceptr,
    k: CUdeviceptr,
    v: CUdeviceptr,
    alphas: CUdeviceptr,
    betas: CUdeviceptr,
    out: CUdeviceptr,
    m_ckpt: CUdeviceptr,
    bh: c_int,
    t: c_int,
    d: c_int,
    c: c_int,
    eps: f32,
) -> c_int {
    if is_cpu() {
        cpu::householder_deltanet_fwd(
            q,
            k,
            v,
            alphas,
            betas,
            out,
            m_ckpt,
            bh as usize,
            t as usize,
            d as usize,
            c as usize,
            eps,
        );
        return 0;
    }
    #[cfg(feature = "cuda")]
    return wrap!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::householder_deltanet_wy_fwd(
            &mut rt, q, k, v, alphas, betas, out, m_ckpt, bh, t, d, c, eps,
        )
    });
    #[cfg(not(feature = "cuda"))]
    0
}

#[no_mangle]
pub extern "C" fn colure_householder_deltanet_bwd(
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
    bh: c_int,
    t: c_int,
    d: c_int,
    c: c_int,
    eps: f32,
) -> c_int {
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::householder_deltanet_bwd(
            &mut rt, q, k, v, alphas, betas, dout, m_ckpt, dq, dk, dv, dalphas, dbetas, bh, t, d,
            c, eps,
        )
    })
}

#[no_mangle]
pub extern "C" fn colure_householder_deltanet_step(
    q: CUdeviceptr,
    k: CUdeviceptr,
    v: CUdeviceptr,
    alphas: CUdeviceptr,
    betas: CUdeviceptr,
    m_state: CUdeviceptr,
    out: CUdeviceptr,
    bh: c_int,
    d: c_int,
    eps: f32,
) -> c_int {
    #[cfg(feature = "cuda")]
    if !is_cpu() {
        return wrap!({
            let rt_lock = get_runtime()?;
            let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
            rt.ensure_current()?;
            ops::householder_deltanet_step(
                &mut rt, q, k, v, alphas, betas, m_state, out, bh, d, eps,
            )
        });
    }
    set_error("deltanet_step currently requires CUDA backend".to_string())
}

#[no_mangle]
pub extern "C" fn colure_kv_cache_update(
    k_new: CUdeviceptr,
    v_new: CUdeviceptr,
    k_cache: CUdeviceptr,
    v_cache: CUdeviceptr,
    b: c_int,
    t_new: c_int,
    max_t: c_int,
    pos_offset: c_int,
    h: c_int,
    d: c_int,
) -> c_int {
    #[cfg(feature = "cuda")]
    if !is_cpu() {
        return wrap!({
            let rt_lock = get_runtime()?;
            let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
            rt.ensure_current()?;
            ops::kv_cache_update(
                &mut rt, k_new, v_new, k_cache, v_cache, b, t_new, max_t, pos_offset, h, d,
            )
        });
    }
    set_error("kv_cache_update currently requires CUDA backend".to_string())
}

#[no_mangle]
pub extern "C" fn colure_flash_attn_decode(
    q: CUdeviceptr,
    k_cache: CUdeviceptr,
    v_cache: CUdeviceptr,
    o: CUdeviceptr,
    b: c_int,
    max_t: c_int,
    cur_len: c_int,
    h: c_int,
    d: c_int,
    scale: f32,
) -> c_int {
    #[cfg(feature = "cuda")]
    if !is_cpu() {
        return wrap!({
            let rt_lock = get_runtime()?;
            let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
            rt.ensure_current()?;
            ops::flash_attn_decode(
                &mut rt, q, k_cache, v_cache, o, b, max_t, cur_len, h, d, scale,
            )
        });
    }
    set_error("flash_attn_decode currently requires CUDA backend".to_string())
}

#[no_mangle]
pub extern "C" fn colure_jit_fused_elem(
    name: *const c_char,
    expr: *const c_char,
    in_ptrs: *const CUdeviceptr,
    n_inputs: c_int,
    out: CUdeviceptr,
    n: i64,
) -> c_int {
    #[cfg(feature = "cuda")]
    if !is_cpu() {
        return wrap!({
            let name_str = unsafe { std::ffi::CStr::from_ptr(name) }
                .to_str()
                .map_err(|e| e.to_string())?;
            let expr_str = unsafe { std::ffi::CStr::from_ptr(expr) }
                .to_str()
                .map_err(|e| e.to_string())?;
            let inputs = unsafe { std::slice::from_raw_parts(in_ptrs, n_inputs as usize) };
            let rt_lock = get_runtime()?;
            let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
            rt.ensure_current()?;
            ops::jit_fused_elementwise(&mut rt, name_str, expr_str, inputs, out, n)
        });
    }
    set_error("jit_fused_elem currently requires CUDA backend".to_string())
}

#[no_mangle]
pub extern "C" fn colure_layernorm_fwd(
    x: CUdeviceptr,
    w: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    mean_out: CUdeviceptr,
    rstd_out: CUdeviceptr,
    n: c_int,
    d: c_int,
    eps: f32,
) -> c_int {
    if is_cpu() {
        cpu::layernorm_fwd(x, w, b, y, mean_out, rstd_out, n as usize, d as usize, eps);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::layernorm_fwd(&mut rt, x, w, b, y, mean_out, rstd_out, n, d, eps)
    })
}

#[no_mangle]
pub extern "C" fn colure_layernorm_bwd(
    dy: CUdeviceptr,
    x: CUdeviceptr,
    w: CUdeviceptr,
    mean_in: CUdeviceptr,
    rstd_in: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    db: CUdeviceptr,
    n: c_int,
    d: c_int,
) -> c_int {
    if is_cpu() {
        cpu::layernorm_bwd(
            dy, x, w, mean_in, rstd_in, dx, dw, db, n as usize, d as usize,
        );
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::layernorm_bwd(&mut rt, dy, x, w, mean_in, rstd_in, dx, dw, db, n, d)
    })
}

#[no_mangle]
pub extern "C" fn colure_split_3(
    src: CUdeviceptr,
    o0: CUdeviceptr,
    o1: CUdeviceptr,
    o2: CUdeviceptr,
    n: c_int,
    d: c_int,
) -> c_int {
    if is_cpu() {
        cpu::split_3_f32(src, o0, o1, o2, n as usize, d as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::split_3(&mut rt, src, o0, o1, o2, n, d)
    })
}

#[no_mangle]
pub extern "C" fn colure_concat_3(
    i0: CUdeviceptr,
    i1: CUdeviceptr,
    i2: CUdeviceptr,
    dst: CUdeviceptr,
    n: c_int,
    d: c_int,
) -> c_int {
    if is_cpu() {
        cpu::concat_3_f32(i0, i1, i2, dst, n as usize, d as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::concat_3(&mut rt, i0, i1, i2, dst, n, d)
    })
}

#[no_mangle]
pub extern "C" fn colure_split_2(
    src: CUdeviceptr,
    o0: CUdeviceptr,
    o1: CUdeviceptr,
    n: c_int,
    d: c_int,
) -> c_int {
    if is_cpu() {
        cpu::split_2_f32(src, o0, o1, n as usize, d as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::split_2(&mut rt, src, o0, o1, n, d)
    })
}

#[no_mangle]
pub extern "C" fn colure_concat_2(
    i0: CUdeviceptr,
    i1: CUdeviceptr,
    dst: CUdeviceptr,
    n: c_int,
    d: c_int,
) -> c_int {
    if is_cpu() {
        cpu::concat_2_f32(i0, i1, dst, n as usize, d as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::concat_2(&mut rt, i0, i1, dst, n, d)
    })
}

#[no_mangle]
pub extern "C" fn colure_swiglu_packed_fwd(
    gu: CUdeviceptr,
    out: CUdeviceptr,
    n: c_int,
    h: c_int,
) -> c_int {
    if is_cpu() {
        cpu::swiglu_packed_fwd(gu, out, n as usize, h as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::swiglu_packed_fwd(&mut rt, gu, out, n, h)
    })
}

#[no_mangle]
pub extern "C" fn colure_swiglu_packed_bwd(
    dout: CUdeviceptr,
    gu: CUdeviceptr,
    dgu: CUdeviceptr,
    n: c_int,
    h: c_int,
) -> c_int {
    if is_cpu() {
        cpu::swiglu_packed_bwd(dout, gu, dgu, n as usize, h as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::swiglu_packed_bwd(&mut rt, dout, gu, dgu, n, h)
    })
}

#[no_mangle]
pub extern "C" fn colure_split_qkv_rope(
    qkv: CUdeviceptr,
    q: CUdeviceptr,
    k: CUdeviceptr,
    v: CUdeviceptr,
    b: c_int,
    t: c_int,
    h: c_int,
    hd: c_int,
    pos_offset: c_int,
    theta_base: f32,
) -> c_int {
    if is_cpu() {
        cpu::split_qkv_rope(
            qkv,
            q,
            k,
            v,
            b as usize,
            t as usize,
            h as usize,
            hd as usize,
            pos_offset as usize,
            theta_base,
        );
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::split_qkv_rope(&mut rt, qkv, q, k, v, b, t, h, hd, pos_offset, theta_base)
    })
}

#[no_mangle]
pub extern "C" fn colure_concat_qkv_rope_bwd(
    dq: CUdeviceptr,
    dk: CUdeviceptr,
    dv: CUdeviceptr,
    dqkv: CUdeviceptr,
    b: c_int,
    t: c_int,
    h: c_int,
    hd: c_int,
    pos_offset: c_int,
    theta_base: f32,
) -> c_int {
    if is_cpu() {
        cpu::concat_qkv_rope_bwd(
            dq,
            dk,
            dv,
            dqkv,
            b as usize,
            t as usize,
            h as usize,
            hd as usize,
            pos_offset as usize,
            theta_base,
        );
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::concat_qkv_rope_bwd(
            &mut rt, dq, dk, dv, dqkv, b, t, h, hd, pos_offset, theta_base,
        )
    })
}

// ============================================================================
// CUDA Graphs
// ============================================================================
#[no_mangle]
pub extern "C" fn colure_graph_begin_capture() -> c_int {
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        kernels::ensure_all_kernels(&mut rt)?;
        rt.graph_begin_capture()
    })
}

#[no_mangle]
pub extern "C" fn colure_graph_end_capture(out_handle: *mut u64) -> c_int {
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        let handle = rt.graph_end_capture()?;
        if !out_handle.is_null() {
            unsafe {
                *out_handle = handle;
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn colure_graph_abort_capture() -> c_int {
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        rt.graph_abort_capture();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn colure_graph_launch(handle: u64) -> c_int {
    cuda_only!({
        let rt_lock = get_runtime()?;
        let rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        rt.graph_launch(handle)
    })
}

#[no_mangle]
pub extern "C" fn colure_graph_destroy(handle: u64) -> c_int {
    cuda_only!({
        let rt_lock = get_runtime()?;
        let rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        rt.graph_destroy(handle)
    })
}

// ============================================================================
// General Tensor Ops & Native GPU Conv2d
// ============================================================================
#[no_mangle]
pub extern "C" fn colure_scale_f32(x: CUdeviceptr, s: f32, out: CUdeviceptr, n: i64) -> c_int {
    if is_cpu() {
        cpu::scale_f32(x, s, out, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::scale_f32(&mut rt, x, s, out, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_fill_f32(out: CUdeviceptr, val: f32, n: i64) -> c_int {
    if is_cpu() {
        cpu::fill_f32(out, val, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::fill_f32(&mut rt, out, val, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_fill_from_scalar_f32(
    s: CUdeviceptr,
    mul: f32,
    out: CUdeviceptr,
    n: i64,
) -> c_int {
    if is_cpu() {
        cpu::fill_from_scalar_f32(s, mul, out, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::fill_from_scalar_f32(&mut rt, s, mul, out, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_add_scalar_f32(
    x: CUdeviceptr,
    val: f32,
    out: CUdeviceptr,
    n: i64,
) -> c_int {
    if is_cpu() {
        cpu::add_scalar_f32(x, val, out, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::add_scalar_f32(&mut rt, x, val, out, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_div_f32(
    a: CUdeviceptr,
    b: CUdeviceptr,
    out: CUdeviceptr,
    n: i64,
) -> c_int {
    if is_cpu() {
        cpu::div_f32(a, b, out, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::div_f32(&mut rt, a, b, out, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_exp_f32(x: CUdeviceptr, out: CUdeviceptr, n: i64) -> c_int {
    if is_cpu() {
        cpu::exp_f32(x, out, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::unary_elem_f32(&mut rt, "exp_f32", x, out, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_log_f32(x: CUdeviceptr, out: CUdeviceptr, n: i64) -> c_int {
    if is_cpu() {
        cpu::log_f32(x, out, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::unary_elem_f32(&mut rt, "log_f32", x, out, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_sqrt_f32(x: CUdeviceptr, out: CUdeviceptr, n: i64) -> c_int {
    if is_cpu() {
        cpu::sqrt_f32(x, out, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::unary_elem_f32(&mut rt, "sqrt_f32", x, out, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_transpose_2d_f32(
    src: CUdeviceptr,
    dst: CUdeviceptr,
    m: c_int,
    n: c_int,
) -> c_int {
    if is_cpu() {
        cpu::transpose_2d_f32(src, dst, m as usize, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::transpose_2d_f32(&mut rt, src, dst, m, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_reduce_sum_f32(x: CUdeviceptr, out: CUdeviceptr, n: i64) -> c_int {
    if is_cpu() {
        cpu::reduce_sum_f32(x, out, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::reduce_sum_f32(&mut rt, x, out, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_im2col_f32(
    x: CUdeviceptr,
    cols: CUdeviceptr,
    b: c_int,
    c: c_int,
    h: c_int,
    w: c_int,
    kh: c_int,
    kw: c_int,
    stride: c_int,
    pad: c_int,
    ho: c_int,
    wo: c_int,
) -> c_int {
    if is_cpu() {
        cpu::im2col_f32(
            x,
            cols,
            b as usize,
            c as usize,
            h as usize,
            w as usize,
            kh as usize,
            kw as usize,
            stride as usize,
            pad as usize,
            ho as usize,
            wo as usize,
        );
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::im2col_f32(&mut rt, x, cols, b, c, h, w, kh, kw, stride, pad, ho, wo)
    })
}

#[no_mangle]
pub extern "C" fn colure_col2im_f32(
    dcols: CUdeviceptr,
    dx: CUdeviceptr,
    b: c_int,
    c: c_int,
    h: c_int,
    w: c_int,
    kh: c_int,
    kw: c_int,
    stride: c_int,
    pad: c_int,
    ho: c_int,
    wo: c_int,
) -> c_int {
    if is_cpu() {
        cpu::col2im_f32(
            dcols,
            dx,
            b as usize,
            c as usize,
            h as usize,
            w as usize,
            kh as usize,
            kw as usize,
            stride as usize,
            pad as usize,
            ho as usize,
            wo as usize,
        );
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::col2im_f32(&mut rt, dcols, dx, b, c, h, w, kh, kw, stride, pad, ho, wo)
    })
}

#[no_mangle]
pub extern "C" fn colure_nhwc_to_nchw_f32(
    src: CUdeviceptr,
    dst: CUdeviceptr,
    b: c_int,
    hw: c_int,
    c: c_int,
) -> c_int {
    if is_cpu() {
        cpu::nhwc_to_nchw_f32(src, dst, b as usize, hw as usize, c as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::layout_conv_f32(&mut rt, "nhwc_to_nchw_f32", src, dst, b, hw, c)
    })
}

#[no_mangle]
pub extern "C" fn colure_nchw_to_nhwc_f32(
    src: CUdeviceptr,
    dst: CUdeviceptr,
    b: c_int,
    hw: c_int,
    c: c_int,
) -> c_int {
    if is_cpu() {
        cpu::nchw_to_nhwc_f32(src, dst, b as usize, hw as usize, c as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::layout_conv_f32(&mut rt, "nchw_to_nhwc_f32", src, dst, b, hw, c)
    })
}

// ============================================================================
// CUDA Graphs
// ============================================================================
#[no_mangle]
pub extern "C" fn colure_graph_begin_capture() -> c_int {
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        kernels::ensure_all_kernels(&mut rt)?;
        rt.graph_begin_capture()
    })
}

#[no_mangle]
pub extern "C" fn colure_graph_end_capture(out_handle: *mut u64) -> c_int {
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        let handle = rt.graph_end_capture()?;
        if !out_handle.is_null() {
            unsafe {
                *out_handle = handle;
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn colure_graph_abort_capture() -> c_int {
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        rt.graph_abort_capture();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn colure_graph_launch(handle: u64) -> c_int {
    cuda_only!({
        let rt_lock = get_runtime()?;
        let rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        rt.graph_launch(handle)
    })
}

#[no_mangle]
pub extern "C" fn colure_graph_destroy(handle: u64) -> c_int {
    cuda_only!({
        let rt_lock = get_runtime()?;
        let rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        rt.graph_destroy(handle)
    })
}

// ============================================================================
// General Tensor Ops & Native GPU Conv2d
// ============================================================================
#[no_mangle]
pub extern "C" fn colure_scale_f32(x: CUdeviceptr, s: f32, out: CUdeviceptr, n: i64) -> c_int {
    if is_cpu() {
        cpu::scale_f32(x, s, out, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::scale_f32(&mut rt, x, s, out, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_fill_f32(out: CUdeviceptr, val: f32, n: i64) -> c_int {
    if is_cpu() {
        cpu::fill_f32(out, val, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::fill_f32(&mut rt, out, val, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_fill_from_scalar_f32(
    s: CUdeviceptr,
    mul: f32,
    out: CUdeviceptr,
    n: i64,
) -> c_int {
    if is_cpu() {
        cpu::fill_from_scalar_f32(s, mul, out, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::fill_from_scalar_f32(&mut rt, s, mul, out, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_add_scalar_f32(
    x: CUdeviceptr,
    val: f32,
    out: CUdeviceptr,
    n: i64,
) -> c_int {
    if is_cpu() {
        cpu::add_scalar_f32(x, val, out, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::add_scalar_f32(&mut rt, x, val, out, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_div_f32(
    a: CUdeviceptr,
    b: CUdeviceptr,
    out: CUdeviceptr,
    n: i64,
) -> c_int {
    if is_cpu() {
        cpu::div_f32(a, b, out, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::div_f32(&mut rt, a, b, out, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_exp_f32(x: CUdeviceptr, out: CUdeviceptr, n: i64) -> c_int {
    if is_cpu() {
        cpu::exp_f32(x, out, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::unary_elem_f32(&mut rt, "exp_f32", x, out, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_log_f32(x: CUdeviceptr, out: CUdeviceptr, n: i64) -> c_int {
    if is_cpu() {
        cpu::log_f32(x, out, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::unary_elem_f32(&mut rt, "log_f32", x, out, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_sqrt_f32(x: CUdeviceptr, out: CUdeviceptr, n: i64) -> c_int {
    if is_cpu() {
        cpu::sqrt_f32(x, out, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::unary_elem_f32(&mut rt, "sqrt_f32", x, out, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_transpose_2d_f32(
    src: CUdeviceptr,
    dst: CUdeviceptr,
    m: c_int,
    n: c_int,
) -> c_int {
    if is_cpu() {
        cpu::transpose_2d_f32(src, dst, m as usize, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::transpose_2d_f32(&mut rt, src, dst, m, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_reduce_sum_f32(x: CUdeviceptr, out: CUdeviceptr, n: i64) -> c_int {
    if is_cpu() {
        cpu::reduce_sum_f32(x, out, n as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::reduce_sum_f32(&mut rt, x, out, n)
    })
}

#[no_mangle]
pub extern "C" fn colure_im2col_f32(
    x: CUdeviceptr,
    cols: CUdeviceptr,
    b: c_int,
    c: c_int,
    h: c_int,
    w: c_int,
    kh: c_int,
    kw: c_int,
    stride: c_int,
    pad: c_int,
    ho: c_int,
    wo: c_int,
) -> c_int {
    if is_cpu() {
        cpu::im2col_f32(
            x,
            cols,
            b as usize,
            c as usize,
            h as usize,
            w as usize,
            kh as usize,
            kw as usize,
            stride as usize,
            pad as usize,
            ho as usize,
            wo as usize,
        );
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::im2col_f32(&mut rt, x, cols, b, c, h, w, kh, kw, stride, pad, ho, wo)
    })
}

#[no_mangle]
pub extern "C" fn colure_col2im_f32(
    dcols: CUdeviceptr,
    dx: CUdeviceptr,
    b: c_int,
    c: c_int,
    h: c_int,
    w: c_int,
    kh: c_int,
    kw: c_int,
    stride: c_int,
    pad: c_int,
    ho: c_int,
    wo: c_int,
) -> c_int {
    if is_cpu() {
        cpu::col2im_f32(
            dcols,
            dx,
            b as usize,
            c as usize,
            h as usize,
            w as usize,
            kh as usize,
            kw as usize,
            stride as usize,
            pad as usize,
            ho as usize,
            wo as usize,
        );
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::col2im_f32(&mut rt, dcols, dx, b, c, h, w, kh, kw, stride, pad, ho, wo)
    })
}

#[no_mangle]
pub extern "C" fn colure_nhwc_to_nchw_f32(
    src: CUdeviceptr,
    dst: CUdeviceptr,
    b: c_int,
    hw: c_int,
    c: c_int,
) -> c_int {
    if is_cpu() {
        cpu::nhwc_to_nchw_f32(src, dst, b as usize, hw as usize, c as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::layout_conv_f32(&mut rt, "nhwc_to_nchw_f32", src, dst, b, hw, c)
    })
}

#[no_mangle]
pub extern "C" fn colure_nchw_to_nhwc_f32(
    src: CUdeviceptr,
    dst: CUdeviceptr,
    b: c_int,
    hw: c_int,
    c: c_int,
) -> c_int {
    if is_cpu() {
        cpu::nchw_to_nhwc_f32(src, dst, b as usize, hw as usize, c as usize);
        return 0;
    }
    cuda_only!({
        let rt_lock = get_runtime()?;
        let mut rt = rt_lock.lock().map_err(|_| "mutex poisoned".to_string())?;
        rt.ensure_current()?;
        ops::layout_conv_f32(&mut rt, "nchw_to_nhwc_f32", src, dst, b, hw, c)
    })
}
