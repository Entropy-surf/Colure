pub const DELTANET_WY_KERNELS_SRC: &str = r#"
// ============================================================================
// Roofline Chunkwise Parallel WY Tensor-Core Signed Householder-Gated DeltaNet
// ALL O(C*C*D) and O(C*D*D) math runs on Blackwell Tensor Cores via cuBLAS
// Strided Batched GEMMs! Custom CUDA kernels ONLY do O(C*D) normalization/gating
// and O(C^2) unit-lower-triangular inversion.
// ============================================================================

// Kernel 1: Normalize Q, K, compute cumulative log-decay, write Qh, Kh, Bv, Bk, Q_scaled, K_decayed
// Grid: (num_chunks, BH), Block: (C) (C <= 64)
extern "C" __global__ void deltanet_wy_norm_gate_f32(
    const float* __restrict__ Q,         // [BH, T, D]
    const float* __restrict__ K,         // [BH, T, D]
    const float* __restrict__ V,         // [BH, T, D]
    const float* __restrict__ Alphas,    // [BH, T]
    const float* __restrict__ Betas,     // [BH, T]
    float* __restrict__ Qh,              // [BH, num_chunks, C, D]
    float* __restrict__ Kh,              // [BH, num_chunks, C, D]
    float* __restrict__ Bv,              // [BH, num_chunks, C, D]  (beta * v)
    float* __restrict__ Bk,              // [BH, num_chunks, C, D]  (beta * gamma_{t,-1} * k_hat)
    float* __restrict__ Q_scaled,        // [BH, num_chunks, C, D]  (gamma_{t-1,-1} * q_hat)
    float* __restrict__ K_decayed,       // [BH, num_chunks, C, D]  (gamma_{C-1,t} * k_hat)
    float* __restrict__ G_cum_out,       // [BH, num_chunks, C]
    float* __restrict__ Beta_out,        // [BH, num_chunks, C]
    float* __restrict__ Chunk_decay,     // [BH, num_chunks]
    int BH, int T, int D, int C, float eps
) {
    int c_idx = blockIdx.x;
    int bh = blockIdx.y;
    int tid = threadIdx.x; // 0 .. C-1
    int num_chunks = gridDim.x;
    int t_global = c_idx * C + tid;
    bool valid = (t_global < T);

    __shared__ float alpha_s[64];
    __shared__ float g_cum[64];

    long long base_t = (long long)bh * T;
    long long base_d = base_t * D;
    long long chunk_idx = (long long)bh * num_chunks + c_idx;
    long long chunk_cd = chunk_idx * C * D;

    float a_val = valid ? Alphas[base_t + t_global] : 1.0f;
    float b_val = valid ? Betas[base_t + t_global] : 0.0f;
    alpha_s[tid] = a_val;
    Beta_out[chunk_idx * C + tid] = b_val;
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
        for (int i = 0; i < C; ++i) {
            acc += logf(fmaxf(alpha_s[i], 1e-12f));
            g_cum[i] = acc;
        }
        Chunk_decay[chunk_idx] = __expf(acc);
    }
    __syncthreads();

    float g_t = g_cum[tid];
    float g_prev = (tid > 0) ? g_cum[tid - 1] : 0.0f;
    float g_last = g_cum[C - 1];
    G_cum_out[chunk_idx * C + tid] = g_t;

    float gamma_t_m1 = __expf(g_t);
    float gamma_prev_m1 = __expf(g_prev);
    float gamma_last_t = __expf(g_last - g_t);

    float* qh_row = Qh        + chunk_cd + (long long)tid * D;
    float* kh_row = Kh        + chunk_cd + (long long)tid * D;
    float* bv_row = Bv        + chunk_cd + (long long)tid * D;
    float* bk_row = Bk        + chunk_cd + (long long)tid * D;
    float* qs_row = Q_scaled  + chunk_cd + (long long)tid * D;
    float* kd_row = K_decayed + chunk_cd + (long long)tid * D;

    if (valid) {
        const float* qt = Q + base_d + (long long)t_global * D;
        const float* kt = K + base_d + (long long)t_global * D;
        const float* vt = V + base_d + (long long)t_global * D;

        float q_sq = 0.0f;
        float k_sq = 0.0f;
        for (int d = 0; d < D; ++d) {
            float qv = qt[d];
            float kv = kt[d];
            q_sq += qv * qv;
            k_sq += kv * kv;
        }
        float q_inv = rsqrtf(q_sq + eps);
        float k_inv = rsqrtf(k_sq + eps);
        float b_gt = b_val * gamma_t_m1;

        for (int d = 0; d < D; ++d) {
            float qn = qt[d] * q_inv;
            float kn = kt[d] * k_inv;
            qh_row[d] = qn;
            kh_row[d] = kn;
            bv_row[d] = b_val * vt[d];
            bk_row[d] = b_gt * kn;
            qs_row[d] = gamma_prev_m1 * qn;
            kd_row[d] = gamma_last_t * kn;
        }
    } else {
        for (int d = 0; d < D; ++d) {
            qh_row[d] = 0.0f;
            kh_row[d] = 0.0f;
            bv_row[d] = 0.0f;
            bk_row[d] = 0.0f;
            qs_row[d] = 0.0f;
            kd_row[d] = 0.0f;
        }
    }
}

// Kernel 2: Mask & decay KK^T and QK^T (already computed by cuBLAS Tensor Cores!)
// and invert unit lower-triangular (I + L) in-place in SMEM!
// Grid: (total_chunks), Block: (C) (C <= 64)
extern "C" __global__ void deltanet_wy_tri_inv_f32(
    float* __restrict__ KK_to_T,         // [total_chunks, C, C] in: Kh@Kh^T, out: T = (I+L)^{-1}
    float* __restrict__ QK_to_Aqk,       // [total_chunks, C, C] in: Qh@Kh^T, out: masked decayed Aqk
    const float* __restrict__ G_cum,     // [total_chunks, C]
    const float* __restrict__ Betas,     // [total_chunks, C]
    int total_chunks, int C
) {
    int cid = blockIdx.x;
    if (cid >= total_chunks) return;
    int tid = threadIdx.x; // 0 .. C-1

    __shared__ float Tmat[64 * 64]; // 16 KB
    __shared__ float g_s[64];

    g_s[tid] = G_cum[(long long)cid * C + tid];
    float b_val = Betas[(long long)cid * C + tid];
    __syncthreads();

    float g_t = g_s[tid];
    float g_prev = (tid > 0) ? g_s[tid - 1] : 0.0f;
    float* kk_row = KK_to_T   + (long long)cid * C * C + (long long)tid * C;
    float* qk_row = QK_to_Aqk + (long long)cid * C * C + (long long)tid * C;

    for (int s = 0; s < C; ++s) {
        if (s < tid) {
            float gs = g_s[s];
            Tmat[tid * C + s] = b_val * __expf(g_t - gs) * kk_row[s];
            qk_row[s] = __expf(g_prev - gs) * qk_row[s];
        } else {
            Tmat[tid * C + s] = (s == tid) ? 1.0f : 0.0f;
            qk_row[s] = 0.0f;
        }
    }
    __syncthreads();

    // Unit lower-triangular inverse in SMEM (100% parallel across all total_chunks blocks!)
    for (int r = 1; r < C; ++r) {
        if (tid < r) {
            float sum = 0.0f;
            for (int k = tid; k < r; ++k) {
                sum += Tmat[r * C + k] * Tmat[k * C + tid];
            }
            Tmat[r * C + tid] = -sum;
        }
        __syncthreads();
    }

    for (int s = 0; s < C; ++s) {
        kk_row[s] = Tmat[tid * C + s];
    }
}

// Kernel 3: High-Occupancy Inter-Chunk State Propagation (256 threads = 8 warps per head!)
// Grid: (BH), Block: (D, 4) -> 4 warps cooperate across C=64 rows & D=64 cols!
extern "C" __global__ void deltanet_wy_recurrence_f32(
    const float* __restrict__ K_decayed,   // [BH, num_chunks, C, D]
    const float* __restrict__ U_in,        // [BH, num_chunks, C, D]
    const float* __restrict__ Wkey_in,     // [BH, num_chunks, C, D]
    const float* __restrict__ Chunk_decay, // [BH, num_chunks]
    float* __restrict__ M_states,          // [BH, num_chunks, D, D]
    float* __restrict__ W_out,             // [BH, num_chunks, C, D]
    int BH, int num_chunks, int C, int D
) {
    int bh = blockIdx.x;
    if (bh >= BH) return;
    int col = threadIdx.x; // 0 .. D-1
    int wy  = threadIdx.y; // 0 .. 3
    int ny  = blockDim.y;  // 4
    int tid = wy * D + col;
    int nthreads = ny * D;

    __shared__ float M[64 * 64]; // 16 KB
    __shared__ float W_s[64 * 64]; // 16 KB (C=64, D=64)

    for (int i = tid; i < D * D; i += nthreads) M[i] = 0.0f;
    __syncthreads();

    for (int c = 0; c < num_chunks; ++c) {
        long long c_idx = (long long)bh * num_chunks + c;
        float* ms_ptr = M_states + c_idx * D * D;
        for (int i = tid; i < D * D; i += nthreads) {
            ms_ptr[i] = M[i];
        }

        const float* kd_c = K_decayed + c_idx * C * D;
        const float* u_c  = U_in      + c_idx * C * D;
        const float* wk_c = Wkey_in   + c_idx * C * D;
        float* w_c        = W_out     + c_idx * C * D;
        float decay       = Chunk_decay[c_idx];

        // 1. W[s, col] = U[s, col] - sum_i Wkey[s, i] * M[i, col]  (4x parallel over s!)
        for (int s = wy; s < C; s += ny) {
            float dot = 0.0f;
            const float* wk_s = wk_c + (long long)s * D;
            #pragma unroll 8
            for (int i = 0; i < D; ++i) {
                dot = __fmaf_rn(wk_s[i], M[i * D + col], dot);
            }
            float wv = u_c[(long long)s * D + col] - dot;
            W_s[s * D + col] = wv;
            w_c[(long long)s * D + col] = wv;
        }
        __syncthreads();

        // 2. M[i, col] = decay * M[i, col] + sum_s K_decayed[s, i] * W_s[s, col] (4x parallel over i!)
        for (int i = wy; i < D; i += ny) {
            float acc = decay * M[i * D + col];
            #pragma unroll 8
            for (int s = 0; s < C; ++s) {
                acc = __fmaf_rn(kd_c[(long long)s * D + i], W_s[s * D + col], acc);
            }
            M[i * D + col] = acc;
        }
        __syncthreads();
    }
}

// Kernel 4: Unpack padded [BH, num_chunks, C, D] -> [BH, T, D]
extern "C" __global__ void deltanet_wy_unpack_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int BH, int num_chunks, int C, int T, int D
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)BH * T * D;
    if (idx >= total) return;
    int d = idx % D;
    long long tmp = idx / D;
    int t = tmp % T;
    int bh = tmp / T;
    int c = t / C;
    int lt = t % C;
    dst[idx] = src[(((long long)bh * num_chunks + c) * C + lt) * D + d];
}
"#;

pub const DELTANET_WY_KERNEL_NAMES: &[&str] = &[
    "deltanet_wy_norm_gate_f32",
    "deltanet_wy_tri_inv_f32",
    "deltanet_wy_recurrence_f32",
    "deltanet_wy_unpack_f32",
];
