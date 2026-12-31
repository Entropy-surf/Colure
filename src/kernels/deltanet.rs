pub const DELTANET_KERNELS_SRC: &str = r#"
// ============================================================================
// Signed Householder-Gated DeltaNet (Successor to Dark-Forest AI Core)
// Exact O(1)-SMEM Chunk-Checkpointed Forward & Reverse-Mode Adjoint Backward
//
// Recurrence per head (state M in R^{D x D}, alpha in (0,1), beta in (0,2)):
//   q_hat = q / sqrt(||q||^2 + eps),  k_hat = k / sqrt(||k||^2 + eps)
//   o_t   = q_hat^T M_{t-1}
//   v_hat = k_hat^T M_{t-1}
//   e_t   = v_t - alpha_t * v_hat
//   M_t   = alpha_t * M_{t-1} + beta_t * k_hat * e_t^T
// ============================================================================

__device__ __forceinline__ float dn_warp_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float dn_block_sum(float val, float* smem_red) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    val = dn_warp_sum(val);
    if (num_warps == 1) return val;
    if (lane == 0) smem_red[wid] = val;
    __syncthreads();
    float total = 0.0f;
    if (wid == 0) {
        total = (lane < num_warps) ? smem_red[lane] : 0.0f;
        total = dn_warp_sum(total);
        if (lane == 0) smem_red[0] = total;
    }
    __syncthreads();
    return smem_red[0];
}

extern "C" __global__ void householder_deltanet_fwd_f32(
    const float* __restrict__ Q,       // [BH, T, D]
    const float* __restrict__ K,       // [BH, T, D]
    const float* __restrict__ V,       // [BH, T, D]
    const float* __restrict__ Alphas,  // [BH, T]
    const float* __restrict__ Betas,   // [BH, T]
    float* __restrict__ Out,           // [BH, T, D]
    float* __restrict__ M_ckpt,        // [BH, num_chunks, D, D] (nullable in inference)
    int BH, int T, int D, int C, float eps
) {
    int bh = blockIdx.x;
    if (bh >= BH) return;
    int tid = threadIdx.x; // 0 .. D-1

    extern __shared__ float smem[];
    float* M = smem;                     // [D * D]
    float* q_hat = M + D * D;            // [D]
    float* k_hat = q_hat + D;            // [D]
    float* e_vec = k_hat + D;            // [D]
    float* red   = e_vec + D;            // [32]

    // Initialize M = 0
    for (int i = tid; i < D * D; i += D) {
        M[i] = 0.0f;
    }
    __syncthreads();

    int num_chunks = (T + C - 1) / C;
    long long base_t = (long long)bh * T;
    long long base_d = base_t * D;

    for (int t = 0; t < T; ++t) {
        // Save checkpoint at start of each chunk
        if (M_ckpt != nullptr && (t % C == 0)) {
            int c_idx = t / C;
            float* ckpt_ptr = M_ckpt + (((long long)bh * num_chunks + c_idx) * D * D);
            for (int i = tid; i < D * D; i += D) {
                ckpt_ptr[i] = M[i];
            }
        }

        const float* q_t = Q + base_d + (long long)t * D;
        const float* k_t = K + base_d + (long long)t * D;
        const float* v_t = V + base_d + (long long)t * D;
        float* o_t = Out + base_d + (long long)t * D;

        float qv = q_t[tid];
        float kv = k_t[tid];
        float q_norm_sq = dn_block_sum(qv * qv, red);
        float k_norm_sq = dn_block_sum(kv * kv, red);

        q_hat[tid] = qv * rsqrtf(q_norm_sq + eps);
        k_hat[tid] = kv * rsqrtf(k_norm_sq + eps);
        __syncthreads();

        float alpha = Alphas[base_t + t];
        float beta  = Betas[base_t + t];

        // Column `tid` of M: compute o_t[tid] = sum_i q_hat[i] * M[i, tid]
        // and v_hat[tid] = sum_i k_hat[i] * M[i, tid]
        float o_acc = 0.0f;
        float vh_acc = 0.0f;
        for (int i = 0; i < D; ++i) {
            float mij = M[i * D + tid];
            o_acc  += q_hat[i] * mij;
            vh_acc += k_hat[i] * mij;
        }
        o_t[tid] = o_acc;
        float ev = v_t[tid] - alpha * vh_acc;
        e_vec[tid] = ev;
        __syncthreads();

        // Update column `tid` of M: M[i, tid] = alpha * M[i, tid] + beta * k_hat[i] * e_vec[tid]
        float be = beta * ev;
        for (int i = 0; i < D; ++i) {
            M[i * D + tid] = alpha * M[i * D + tid] + k_hat[i] * be;
        }
        __syncthreads();
    }
}

extern "C" __global__ void householder_deltanet_bwd_f32(
    const float* __restrict__ Q,       // [BH, T, D]
    const float* __restrict__ K,       // [BH, T, D]
    const float* __restrict__ V,       // [BH, T, D]
    const float* __restrict__ Alphas,  // [BH, T]
    const float* __restrict__ Betas,   // [BH, T]
    const float* __restrict__ dOut,    // [BH, T, D]
    const float* __restrict__ M_ckpt,  // [BH, num_chunks, D, D]
    float* __restrict__ M_replay,      // [BH, C, D, D] fixed scratch!
    float* __restrict__ dQ,            // [BH, T, D]
    float* __restrict__ dK,            // [BH, T, D]
    float* __restrict__ dV,            // [BH, T, D]
    float* __restrict__ dAlphas,       // [BH, T]
    float* __restrict__ dBetas,        // [BH, T]
    int BH, int T, int D, int C, float eps
) {
    int bh = blockIdx.x;
    if (bh >= BH) return;
    int tid = threadIdx.x; // 0 .. D-1

    extern __shared__ float smem[];
    float* M      = smem;              // [D * D]
    float* dM     = M + D * D;         // [D * D]
    float* q_hat  = dM + D * D;        // [D]
    float* k_hat  = q_hat + D;         // [D]
    float* v_hat  = k_hat + D;         // [D]
    float* e_vec  = v_hat + D;         // [D]
    float* do_vec = e_vec + D;         // [D]
    float* gv_vec = do_vec + D;        // [D]
    float* dvhat  = gv_vec + D;        // [D]
    float* red    = dvhat + D;         // [32]

    for (int i = tid; i < D * D; i += D) {
        dM[i] = 0.0f;
    }
    __syncthreads();

    int num_chunks = (T + C - 1) / C;
    long long base_t = (long long)bh * T;
    long long base_d = base_t * D;
    float* replay_bh = M_replay + (long long)bh * C * D * D;

    for (int c = num_chunks - 1; c >= 0; --c) {
        int t_start = c * C;
        int t_end = t_start + C;
        if (t_end > T) t_end = T;

        // 1. Load checkpoint M_{t_start - 1}
        const float* ckpt_ptr = M_ckpt + (((long long)bh * num_chunks + c) * D * D);
        for (int i = tid; i < D * D; i += D) {
            M[i] = ckpt_ptr[i];
        }
        __syncthreads();

        // 2. Forward replay across chunk, storing M_{t-1} in M_replay[local_t]
        for (int t = t_start; t < t_end; ++t) {
            int lt = t - t_start;
            float* rep_ptr = replay_bh + (long long)lt * D * D;
            for (int i = tid; i < D * D; i += D) {
                rep_ptr[i] = M[i];
            }

            const float* k_t = K + base_d + (long long)t * D;
            const float* v_t = V + base_d + (long long)t * D;
            float kv = k_t[tid];
            float k_norm_sq = dn_block_sum(kv * kv, red);
            k_hat[tid] = kv * rsqrtf(k_norm_sq + eps);
            __syncthreads();

            float alpha = Alphas[base_t + t];
            float beta  = Betas[base_t + t];
            float vh = 0.0f;
            for (int i = 0; i < D; ++i) {
                vh += k_hat[i] * M[i * D + tid];
            }
            float ev = v_t[tid] - alpha * vh;
            float be = beta * ev;
            for (int i = 0; i < D; ++i) {
                M[i * D + tid] = alpha * M[i * D + tid] + k_hat[i] * be;
            }
            __syncthreads();
        }

        // 3. Exact Reverse-Mode Adjoint sweep backwards through chunk
        for (int t = t_end - 1; t >= t_start; --t) {
            int lt = t - t_start;
            const float* rep_ptr = replay_bh + (long long)lt * D * D;
            for (int i = tid; i < D * D; i += D) {
                M[i] = rep_ptr[i]; // M_{t-1}
            }

            const float* q_t  = Q    + base_d + (long long)t * D;
            const float* k_t  = K    + base_d + (long long)t * D;
            const float* v_t  = V    + base_d + (long long)t * D;
            const float* do_t = dOut + base_d + (long long)t * D;

            float qv = q_t[tid];
            float kv = k_t[tid];
            float q_inv_r = rsqrtf(dn_block_sum(qv * qv, red) + eps);
            float k_inv_r = rsqrtf(dn_block_sum(kv * kv, red) + eps);
            float qh = qv * q_inv_r;
            float kh = kv * k_inv_r;

            q_hat[tid]  = qh;
            k_hat[tid]  = kh;
            do_vec[tid] = do_t[tid];
            __syncthreads();

            float alpha = Alphas[base_t + t];
            float beta  = Betas[base_t + t];

            // Recompute v_hat[tid] = (k_hat^T M_{t-1})[tid] and g_v[tid] = (k_hat^T dM)[tid]
            float vh = 0.0f;
            float gv = 0.0f;
            float dm_dot_m = 0.0f;
            for (int i = 0; i < D; ++i) {
                float mij  = M[i * D + tid];
                float dmij = dM[i * D + tid];
                vh += k_hat[i] * mij;
                gv += k_hat[i] * dmij;
                dm_dot_m += dmij * mij;
            }
            float ev = v_t[tid] - alpha * vh;
            v_hat[tid]  = vh;
            e_vec[tid]  = ev;
            gv_vec[tid] = gv;
            dvhat[tid]  = -alpha * beta * gv;

            // dV[t, tid] = beta * gv
            dV[base_d + (long long)t * D + tid] = beta * gv;

            // Reduce dBeta and dAlpha across D
            float dbeta_total  = dn_block_sum(gv * ev, red);
            float dalpha_total = dn_block_sum(dm_dot_m - beta * gv * vh, red);
            if (tid == 0) {
                dBetas[base_t + t]  = dbeta_total;
                dAlphas[base_t + t] = dalpha_total;
            }
            __syncthreads();

            // Row `tid` reductions for dq_hat[tid] and dk_hat[tid]
            float dqh = 0.0f;
            float dkh = 0.0f;
            for (int j = 0; j < D; ++j) {
                float m_tj  = M[tid * D + j];
                float dm_tj = dM[tid * D + j];
                dqh += m_tj * do_vec[j];
                dkh += beta * dm_tj * e_vec[j] + m_tj * dvhat[j];
            }

            // Backprop through L2 normalization for Q and K
            float q_proj = dn_block_sum(qh * dqh, red);
            float k_proj = dn_block_sum(kh * dkh, red);
            dQ[base_d + (long long)t * D + tid] = (dqh - q_proj * qh) * q_inv_r;
            dK[base_d + (long long)t * D + tid] = (dkh - k_proj * kh) * k_inv_r;

            // Propagate dM_{t-1} = alpha * dM + k_hat * dvhat^T + q_hat * do_vec^T
            float dv_t = dvhat[tid];
            float do_v = do_vec[tid];
            for (int i = 0; i < D; ++i) {
                dM[i * D + tid] = alpha * dM[i * D + tid] + k_hat[i] * dv_t + q_hat[i] * do_v;
            }
            __syncthreads();
        }
    }
}
// Single-token O(1)-memory recurrent decode step for Signed Householder-Gated DeltaNet!
// Updates persistent state M[BH, D, D] in-place and produces Out[BH, D] in O(D^2) time.
extern "C" __global__ void householder_deltanet_step_f32(
    const float* __restrict__ Q,       // [BH, D]
    const float* __restrict__ K,       // [BH, D]
    const float* __restrict__ V,       // [BH, D]
    const float* __restrict__ Alphas,  // [BH]
    const float* __restrict__ Betas,   // [BH]
    float* __restrict__ M_state,       // [BH, D, D] (in-place updated!)
    float* __restrict__ Out,           // [BH, D]
    int BH, int D, float eps
) {
    int bh = blockIdx.x;
    if (bh >= BH) return;
    int tid = threadIdx.x; // 0 .. D-1

    __shared__ float q_hat[64];
    __shared__ float k_hat[64];
    __shared__ float red[32];

    const float* q_t = Q + (long long)bh * D;
    const float* k_t = K + (long long)bh * D;
    const float* v_t = V + (long long)bh * D;
    float* m_ptr = M_state + (long long)bh * D * D;
    float* o_t = Out + (long long)bh * D;

    float qv = q_t[tid];
    float kv = k_t[tid];
    q_hat[tid] = qv * rsqrtf(dn_block_sum(qv * qv, red) + eps);
    k_hat[tid] = kv * rsqrtf(dn_block_sum(kv * kv, red) + eps);
    __syncthreads();

    float alpha = Alphas[bh];
    float beta = Betas[bh];

    float o_acc = 0.0f;
    float vh_acc = 0.0f;
    for (int i = 0; i < D; ++i) {
        float mij = m_ptr[i * D + tid];
        o_acc += q_hat[i] * mij;
        vh_acc += k_hat[i] * mij;
    }
    o_t[tid] = o_acc;
    float be = beta * (v_t[tid] - alpha * vh_acc);
    for (int i = 0; i < D; ++i) {
        m_ptr[i * D + tid] = alpha * m_ptr[i * D + tid] + k_hat[i] * be;
    }
}
"#;

pub const DELTANET_KERNEL_NAMES: &[&str] = &[
    "householder_deltanet_fwd_f32",
    "householder_deltanet_bwd_f32",
    "householder_deltanet_step_f32",
];
