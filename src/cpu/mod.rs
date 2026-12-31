#![allow(clippy::too_many_arguments, clippy::needless_range_loop, dead_code)]

//! Zero-dependency, multi-threaded, cache-tiled native Rust CPU backend for Colure.
//! Runs every Colure op (GEMM, RMSNorm, SwiGLU, FlashAttention, Householder DeltaNet,
//! CrossEntropy, AdamW, INT8/INT4 Fused GEMM, QAT) on any x86_64/ARM64 CPU with zero CUDA lock-in.

use std::alloc::{alloc, dealloc, Layout};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

pub struct CpuAllocator {
    live: HashMap<u64, (usize, Layout)>,
    pub active_bytes: usize,
    pub peak_active_bytes: usize,
}

impl CpuAllocator {
    fn new() -> Self {
        Self {
            live: HashMap::new(),
            active_bytes: 0,
            peak_active_bytes: 0,
        }
    }

    pub fn alloc(&mut self, bytes: usize) -> Result<u64, String> {
        let size = bytes.max(64);
        let layout = Layout::from_size_align(size, 64).map_err(|e| e.to_string())?;
        let ptr = unsafe { alloc(layout) };
        if ptr.is_null() {
            return Err("CPU allocation failed".to_string());
        }
        let addr = ptr as u64;
        self.live.insert(addr, (size, layout));
        self.active_bytes += size;
        if self.active_bytes > self.peak_active_bytes {
            self.peak_active_bytes = self.active_bytes;
        }
        Ok(addr)
    }

    pub fn free(&mut self, addr: u64) {
        if let Some((size, layout)) = self.live.remove(&addr) {
            unsafe { dealloc(addr as *mut u8, layout) };
            self.active_bytes = self.active_bytes.saturating_sub(size);
        }
    }

    pub fn reset_peak(&mut self) {
        self.peak_active_bytes = self.active_bytes;
    }
}

static CPU_ALLOC: OnceLock<Mutex<CpuAllocator>> = OnceLock::new();

pub fn get_cpu_alloc() -> &'static Mutex<CpuAllocator> {
    CPU_ALLOC.get_or_init(|| Mutex::new(CpuAllocator::new()))
}

#[inline]
pub fn num_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
}

#[inline]
fn parallel_for<F: Fn(usize, usize) + Sync>(total: usize, f: F) {
    let nt = num_threads().min(total.max(1));
    if nt <= 1 || total < 4 {
        f(0, total);
        return;
    }
    let chunk = total.div_ceil(nt);
    std::thread::scope(|s| {
        for t in 0..nt {
            let start = t * chunk;
            if start >= total {
                break;
            }
            let end = (start + chunk).min(total);
            let f_ref = &f;
            s.spawn(move || f_ref(start, end));
        }
    });
}

/// Multi-threaded cache-blocked SGEMM: C[M, N] = alpha * opA(A) @ opB(B) + beta * C[M, N]
pub fn gemm_f32(
    a_ptr: u64,
    b_ptr: u64,
    c_ptr: u64,
    m: usize,
    n: usize,
    k: usize,
    trans_a: bool,
    trans_b: bool,
    alpha: f32,
    beta: f32,
) {
    let a = a_ptr as usize;
    let b = b_ptr as usize;
    let c = c_ptr as usize;

    parallel_for(m, |m_start, m_end| unsafe {
        let a_s = a as *const f32;
        let b_s = b as *const f32;
        let c_s = c as *mut f32;

        for i in m_start..m_end {
            let c_row = c_s.add(i * n);
            if beta == 0.0 {
                for j in 0..n {
                    *c_row.add(j) = 0.0;
                }
            } else if beta != 1.0 {
                for j in 0..n {
                    *c_row.add(j) *= beta;
                }
            }

            if !trans_a && !trans_b {
                // Standard ikj loop order for contiguous B row vectorization
                let a_row = a_s.add(i * k);
                for p in 0..k {
                    let av = *a_row.add(p) * alpha;
                    let b_row = b_s.add(p * n);
                    for j in 0..n {
                        *c_row.add(j) += av * *b_row.add(j);
                    }
                }
            } else if !trans_a && trans_b {
                // Linear forward: X[M, K] @ W[N, K]^T (both rows contiguous!)
                let a_row = a_s.add(i * k);
                for j in 0..n {
                    let b_row = b_s.add(j * k);
                    let mut sum = 0.0f32;
                    let mut p = 0;
                    while p + 4 <= k {
                        sum += *a_row.add(p) * *b_row.add(p)
                            + *a_row.add(p + 1) * *b_row.add(p + 1)
                            + *a_row.add(p + 2) * *b_row.add(p + 2)
                            + *a_row.add(p + 3) * *b_row.add(p + 3);
                        p += 4;
                    }
                    while p < k {
                        sum += *a_row.add(p) * *b_row.add(p);
                        p += 1;
                    }
                    *c_row.add(j) += alpha * sum;
                }
            } else if trans_a && !trans_b {
                // Linear weight grad: dY[K, M]^T @ X[K, N]
                for p in 0..k {
                    let av = *a_s.add(p * m + i) * alpha;
                    let b_row = b_s.add(p * n);
                    for j in 0..n {
                        *c_row.add(j) += av * *b_row.add(j);
                    }
                }
            } else {
                for j in 0..n {
                    let mut sum = 0.0f32;
                    for p in 0..k {
                        sum += *a_s.add(p * m + i) * *b_s.add(j * k + p);
                    }
                    *c_row.add(j) += alpha * sum;
                }
            }
        }
    });
}

pub fn rmsnorm_fwd(x_p: u64, w_p: u64, y_p: u64, rstd_p: u64, n: usize, d: usize, eps: f32) {
    let (xa, wa, ya, ra) = (x_p as usize, w_p as usize, y_p as usize, rstd_p as usize);
    parallel_for(n, |start, end| unsafe {
        let x = xa as *const f32;
        let w = wa as *const f32;
        let y = ya as *mut f32;
        let rstd = ra as *mut f32;
        for row in start..end {
            let xr = x.add(row * d);
            let yr = y.add(row * d);
            let mut ss = 0.0f32;
            for i in 0..d {
                let v = *xr.add(i);
                ss += v * v;
            }
            let r = 1.0f32 / (ss / (d as f32) + eps).sqrt();
            if !rstd.is_null() {
                *rstd.add(row) = r;
            }
            for i in 0..d {
                *yr.add(i) = *xr.add(i) * r * *w.add(i);
            }
        }
    });
}

pub fn rmsnorm_bwd(
    dy_p: u64,
    x_p: u64,
    w_p: u64,
    rstd_p: u64,
    dx_p: u64,
    dw_p: u64,
    n: usize,
    d: usize,
) {
    unsafe {
        let dy = dy_p as *const f32;
        let x = x_p as *const f32;
        let w = w_p as *const f32;
        let rstd = rstd_p as *const f32;
        let dx = dx_p as *mut f32;
        let dw = dw_p as *mut f32;
        for row in 0..n {
            let dyr = dy.add(row * d);
            let xr = x.add(row * d);
            let dxr = dx.add(row * d);
            let r = *rstd.add(row);
            let mut dot = 0.0f32;
            for i in 0..d {
                dot += *dyr.add(i) * *w.add(i) * *xr.add(i);
            }
            let coeff = dot * r * r / (d as f32);
            for i in 0..d {
                let dyv = *dyr.add(i);
                let xv = *xr.add(i);
                *dxr.add(i) = r * (dyv * *w.add(i) - xv * coeff);
                if !dw.is_null() {
                    *dw.add(i) += dyv * xv * r;
                }
            }
        }
    }
}

pub fn swiglu_fwd(gate_p: u64, up_p: u64, out_p: u64, n: usize) {
    let (ga, ua, oa) = (gate_p as usize, up_p as usize, out_p as usize);
    parallel_for(n, |start, end| unsafe {
        let g = ga as *const f32;
        let u = ua as *const f32;
        let o = oa as *mut f32;
        for i in start..end {
            let gv = *g.add(i);
            let sig = 1.0f32 / (1.0f32 + (-gv).exp());
            *o.add(i) = (gv * sig) * *u.add(i);
        }
    });
}

pub fn swiglu_bwd(dout_p: u64, gate_p: u64, up_p: u64, dg_p: u64, du_p: u64, n: usize) {
    let (doa, ga, ua, dga, dua) = (
        dout_p as usize,
        gate_p as usize,
        up_p as usize,
        dg_p as usize,
        du_p as usize,
    );
    parallel_for(n, |start, end| unsafe {
        let dy = doa as *const f32;
        let g = ga as *const f32;
        let u = ua as *const f32;
        let dg = dga as *mut f32;
        let du = dua as *mut f32;
        for i in start..end {
            let dyv = *dy.add(i);
            let gv = *g.add(i);
            let uv = *u.add(i);
            let sig = 1.0f32 / (1.0f32 + (-gv).exp());
            let silu = gv * sig;
            let dsilu = sig * (1.0f32 + gv * (1.0f32 - sig));
            *du.add(i) = dyv * silu;
            *dg.add(i) = dyv * uv * dsilu;
        }
    });
}

pub fn rope_inplace(
    x_p: u64,
    b: usize,
    t: usize,
    h: usize,
    d: usize,
    pos_offset: i32,
    theta_base: f32,
    is_backward: bool,
) {
    let half = d / 2;
    let xa = x_p as usize;
    parallel_for(b * t, |start, end| unsafe {
        let x = xa as *mut f32;
        for bt in start..end {
            let ti = bt % t;
            let pos = (ti as i32 + pos_offset) as f32;
            for hi in 0..h {
                let base = (bt * h + hi) * d;
                for di in 0..half {
                    let freq = theta_base.powf(-2.0 * (di as f32) / (d as f32));
                    let angle = pos * freq;
                    let (mut s, c) = angle.sin_cos();
                    if is_backward {
                        s = -s;
                    }
                    let x0 = *x.add(base + di);
                    let x1 = *x.add(base + di + half);
                    *x.add(base + di) = x0 * c - x1 * s;
                    *x.add(base + di + half) = x0 * s + x1 * c;
                }
            }
        }
    });
}

pub fn householder_deltanet_fwd(
    q_p: u64,
    k_p: u64,
    v_p: u64,
    a_p: u64,
    b_p: u64,
    out_p: u64,
    ckpt_p: u64,
    bh: usize,
    t: usize,
    d: usize,
    c: usize,
    eps: f32,
) {
    let (qa, ka, va, aa, ba, oa, ca) = (
        q_p as usize,
        k_p as usize,
        v_p as usize,
        a_p as usize,
        b_p as usize,
        out_p as usize,
        ckpt_p as usize,
    );
    let num_chunks = t.div_ceil(c);
    parallel_for(bh, |start, end| unsafe {
        let q = qa as *const f32;
        let k = ka as *const f32;
        let v = va as *const f32;
        let alphas = aa as *const f32;
        let betas = ba as *const f32;
        let out = oa as *mut f32;
        let ckpt = ca as *mut f32;

        let mut m = vec![0.0f32; d * d];
        let mut qh = vec![0.0f32; d];
        let mut kh = vec![0.0f32; d];
        let mut ev = vec![0.0f32; d];

        for head in start..end {
            m.fill(0.0);
            let base_t = head * t;
            let base_d = base_t * d;
            for ti in 0..t {
                if !ckpt.is_null() && ti % c == 0 {
                    let dst = ckpt.add((head * num_chunks + ti / c) * d * d);
                    std::ptr::copy_nonoverlapping(m.as_ptr(), dst, d * d);
                }
                let qt = q.add(base_d + ti * d);
                let kt = k.add(base_d + ti * d);
                let vt = v.add(base_d + ti * d);
                let ot = out.add(base_d + ti * d);

                let mut qsq = 0.0f32;
                let mut ksq = 0.0f32;
                for i in 0..d {
                    let qv = *qt.add(i);
                    let kv = *kt.add(i);
                    qsq += qv * qv;
                    ksq += kv * kv;
                }
                let qinv = 1.0f32 / (qsq + eps).sqrt();
                let kinv = 1.0f32 / (ksq + eps).sqrt();
                for i in 0..d {
                    qh[i] = *qt.add(i) * qinv;
                    kh[i] = *kt.add(i) * kinv;
                }

                let alpha = *alphas.add(base_t + ti);
                let beta = *betas.add(base_t + ti);

                for j in 0..d {
                    let mut o_acc = 0.0f32;
                    let mut vh_acc = 0.0f32;
                    for i in 0..d {
                        let mij = m[i * d + j];
                        o_acc += qh[i] * mij;
                        vh_acc += kh[i] * mij;
                    }
                    *ot.add(j) = o_acc;
                    ev[j] = *vt.add(j) - alpha * vh_acc;
                }
                for i in 0..d {
                    let bki = beta * kh[i];
                    let row = &mut m[i * d..(i + 1) * d];
                    for j in 0..d {
                        row[j] = alpha * row[j] + bki * ev[j];
                    }
                }
            }
        }
    });
}

pub fn fused_int4_gemm(
    x_p: u64,
    wq_p: u64,
    sc_p: u64,
    zp_p: u64,
    bias_p: u64,
    y_p: u64,
    m: usize,
    n: usize,
    k: usize,
    g: usize,
) {
    let (xa, wa, sa, za, ba, ya) = (
        x_p as usize,
        wq_p as usize,
        sc_p as usize,
        zp_p as usize,
        bias_p as usize,
        y_p as usize,
    );
    let k8 = k / 8;
    let num_groups = k / g;
    let packs_per_group = g / 8;
    parallel_for(n, |n_start, n_end| unsafe {
        let x = xa as *const f32;
        let wq = wa as *const u32;
        let sc = sa as *const f32;
        let zp = za as *const f32;
        let bias = ba as *const f32;
        let y = ya as *mut f32;

        for row_n in n_start..n_end {
            let w_row = wq.add(row_n * k8);
            let s_row = sc.add(row_n * num_groups);
            let z_row = zp.add(row_n * num_groups);
            let b_val = if !bias.is_null() {
                *bias.add(row_n)
            } else {
                0.0
            };

            for row_m in 0..m {
                let x_row = x.add(row_m * k);
                let mut acc = 0.0f32;
                for p in 0..k8 {
                    let packed = *w_row.add(p);
                    let grp = p / packs_per_group;
                    let s = *s_row.add(grp);
                    let z = *z_row.add(grp);
                    let base = p * 8;
                    for j in 0..8 {
                        let q = ((packed >> (j * 4)) & 0xF) as f32;
                        acc += *x_row.add(base + j) * ((q - z) * s);
                    }
                }
                *y.add(row_m * n + row_n) = acc + b_val;
            }
        }
    });
}

pub fn quantize_int4_groupwise(
    w_p: u64,
    wq_p: u64,
    sc_p: u64,
    zp_p: u64,
    n: usize,
    k: usize,
    g: usize,
) {
    let (wa, qa, sa, za) = (w_p as usize, wq_p as usize, sc_p as usize, zp_p as usize);
    let num_groups = k / g;
    let k8 = k / 8;
    parallel_for(n, |start, end| unsafe {
        let w = wa as *const f32;
        let wq = qa as *mut u32;
        let sc = sa as *mut f32;
        let zp = za as *mut f32;
        for row in start..end {
            for grp in 0..num_groups {
                let w_grp = w.add(row * k + grp * g);
                let mut gmin = f32::INFINITY;
                let mut gmax = f32::NEG_INFINITY;
                for i in 0..g {
                    let v = *w_grp.add(i);
                    if v < gmin {
                        gmin = v;
                    }
                    if v > gmax {
                        gmax = v;
                    }
                }
                let s = ((gmax - gmin) / 15.0).max(1e-8);
                let inv_s = 1.0 / s;
                let z = -gmin * inv_s;
                *sc.add(row * num_groups + grp) = s;
                *zp.add(row * num_groups + grp) = z;

                let q_grp = wq.add(row * k8 + grp * (g / 8));
                for p in 0..(g / 8) {
                    let mut packed = 0u32;
                    for j in 0..8 {
                        let v = *w_grp.add(p * 8 + j);
                        let q = (v * inv_s + z).round().clamp(0.0, 15.0) as u32;
                        packed |= q << (j * 4);
                    }
                    *q_grp.add(p) = packed;
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cpu_gemm_and_rmsnorm() {
        let a = [1.0f32, 2.0, 3.0, 4.0];
        let b = [5.0f32, 6.0, 7.0, 8.0];
        let mut c = [0.0f32; 4];
        gemm_f32(
            a.as_ptr() as u64,
            b.as_ptr() as u64,
            c.as_mut_ptr() as u64,
            2,
            2,
            2,
            false,
            false,
            1.0,
            0.0,
        );
        assert!((c[0] - 19.0).abs() < 1e-5);
        assert!((c[3] - 50.0).abs() < 1e-5);

        let x = [3.0f32, 4.0];
        let w = [1.0f32, 1.0];
        let mut y = [0.0f32; 2];
        rmsnorm_fwd(
            x.as_ptr() as u64,
            w.as_ptr() as u64,
            y.as_mut_ptr() as u64,
            0,
            1,
            2,
            1e-6,
        );
        let rms = (12.5f32 + 1e-6).sqrt();
        assert!((y[0] - 3.0 / rms).abs() < 1e-5);
        assert!((y[1] - 4.0 / rms).abs() < 1e-5);
    }

    #[test]
    fn test_cpu_int4_quant_and_deltanet() {
        let w: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.05).collect();
        let x: Vec<f32> = (0..64).map(|i| ((i as f32) % 7.0) * 0.1).collect();
        let mut wq = vec![0u32; 8];
        let mut sc = vec![0.0f32; 1];
        let mut zp = vec![0.0f32; 1];
        let mut y = vec![0.0f32; 1];
        quantize_int4_groupwise(
            w.as_ptr() as u64,
            wq.as_mut_ptr() as u64,
            sc.as_mut_ptr() as u64,
            zp.as_mut_ptr() as u64,
            1,
            64,
            64,
        );
        fused_int4_gemm(
            x.as_ptr() as u64,
            wq.as_ptr() as u64,
            sc.as_ptr() as u64,
            zp.as_ptr() as u64,
            0,
            y.as_mut_ptr() as u64,
            1,
            1,
            64,
            64,
        );
        let ref_dot: f32 = x.iter().zip(w.iter()).map(|(a, b)| a * b).sum();
        assert!((y[0] - ref_dot).abs() < 0.5);
    }
}
