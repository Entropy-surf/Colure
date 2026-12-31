pub const TRANSFORMER_KERNELS_SRC: &str = r#"
#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* shared) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) shared[wid] = val;
    __syncthreads();
    int num_warps = (blockDim.x + 31) >> 5;
    val = (threadIdx.x < num_warps) ? shared[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val, float* shared) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) shared[wid] = val;
    __syncthreads();
    int num_warps = (blockDim.x + 31) >> 5;
    val = (threadIdx.x < num_warps) ? shared[lane] : -1e38f;
    if (wid == 0) val = warp_reduce_max(val);
    return val;
}

// ============================================================================
// 1. Fused RMSNorm Forward & Backward (+ Optional Residual Add)
// ============================================================================
extern "C" __global__ void rmsnorm_fwd_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    float* __restrict__ rstd_out,
    int N, int D, float eps
) {
    int row = blockIdx.x;
    if (row >= N) return;
    __shared__ float smem[32];

    const float* x_row = x + (long long)row * D;
    float* y_row = y + (long long)row * D;

    float sum_sq = 0.0f;
    if ((D & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        int D4 = D >> 2;
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            float4 v = x4[i];
            sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            float v = x_row[i];
            sum_sq += v * v;
        }
    }

    sum_sq = block_reduce_sum(sum_sq, smem);
    __shared__ float s_rstd;
    if (threadIdx.x == 0) {
        s_rstd = rsqrtf(sum_sq / (float)D + eps);
        if (rstd_out) rstd_out[row] = s_rstd;
    }
    __syncthreads();
    float rstd = s_rstd;

    if ((D & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(y_row);
        int D4 = D >> 2;
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            float4 xv = x4[i];
            float4 wv = w4[i];
            float4 ov;
            ov.x = xv.x * rstd * wv.x;
            ov.y = xv.y * rstd * wv.y;
            ov.z = xv.z * rstd * wv.z;
            ov.w = xv.w * rstd * wv.w;
            y4[i] = ov;
        }
    } else {
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            y_row[i] = x_row[i] * rstd * w[i];
        }
    }
}

extern "C" __global__ void rmsnorm_residual_fwd_f32(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ w,
    float* __restrict__ h_out,
    float* __restrict__ y_out,
    float* __restrict__ rstd_out,
    int N, int D, float eps
) {
    int row = blockIdx.x;
    if (row >= N) return;
    __shared__ float smem[32];

    const float* x_row = x + (long long)row * D;
    const float* r_row = residual + (long long)row * D;
    float* h_row = h_out + (long long)row * D;
    float* y_row = y_out + (long long)row * D;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float h = x_row[i] + r_row[i];
        h_row[i] = h;
        sum_sq += h * h;
    }

    sum_sq = block_reduce_sum(sum_sq, smem);
    __shared__ float s_rstd;
    if (threadIdx.x == 0) {
        s_rstd = rsqrtf(sum_sq / (float)D + eps);
        if (rstd_out) rstd_out[row] = s_rstd;
    }
    __syncthreads();
    float rstd = s_rstd;

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        y_row[i] = h_row[i] * rstd * w[i];
    }
}

extern "C" __global__ void rmsnorm_bwd_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ rstd_in,
    float* __restrict__ dx,
    float* __restrict__ dw,
    int N, int D
) {
    int row = blockIdx.x;
    if (row >= N) return;
    __shared__ float smem[32];

    const float* dy_row = dy + (long long)row * D;
    const float* x_row = x + (long long)row * D;
    float* dx_row = dx + (long long)row * D;
    float rstd = rstd_in[row];

    float dot = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        dot += dy_row[i] * w[i] * x_row[i];
    }
    dot = block_reduce_sum(dot, smem);
    __shared__ float s_coeff;
    if (threadIdx.x == 0) {
        s_coeff = dot * rstd * rstd / (float)D;
    }
    __syncthreads();
    float coeff = s_coeff;

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float dyv = dy_row[i];
        float xv = x_row[i];
        float wv = w[i];
        dx_row[i] = rstd * (dyv * wv - xv * coeff);
        if (dw) {
            atomicAdd(&dw[i], dyv * xv * rstd);
        }
    }
}

// ============================================================================
// 2. Fused RoPE (Rotary Position Embeddings) Forward & Backward (in-place OR out-of-place!)
// Layout: [B, T, H, D]
// ============================================================================
extern "C" __global__ void rope_f32(
    const float* x_in,
    float* x_out,
    int B, int T, int H, int D,
    int pos_offset,
    float theta_base,
    int is_backward
) {
    int half_d = D >> 1;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * T * H * half_d;
    if (idx >= total) return;

    int d = idx % half_d;
    long long tmp = idx / half_d;
    int h = tmp % H;
    tmp /= H;
    int t = tmp % T;
    int b = tmp / T;

    float pos = (float)(t + pos_offset);
    float freq = powf(theta_base, -2.0f * (float)d / (float)D);
    float angle = pos * freq;
    float c, s;
    __sincosf(angle, &s, &c);
    if (is_backward) s = -s;

    long long base = (((long long)b * T + t) * H + h) * D;
    float x0 = x_in[base + d];
    float x1 = x_in[base + d + half_d];
    x_out[base + d]          = x0 * c - x1 * s;
    x_out[base + d + half_d] = x0 * s + x1 * c;
}

// ============================================================================
// 3. Fused SwiGLU: out = silu(gate) * up (Forward & Backward)
// ============================================================================
extern "C" __global__ void swiglu_fwd_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    long long n
) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float u = up[i];
        float sig = 1.0f / (1.0f + __expf(-g));
        out[i] = (g * sig) * u;
    }
}

extern "C" __global__ void swiglu_bwd_f32(
    const float* __restrict__ dout,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ dgate,
    float* __restrict__ dup,
    long long n
) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float dy = dout[i];
        float g = gate[i];
        float u = up[i];
        float sig = 1.0f / (1.0f + __expf(-g));
        float silu_g = g * sig;
        float dsilu_dg = sig * (1.0f + g * (1.0f - sig));
        dup[i] = dy * silu_g;
        dgate[i] = dy * u * dsilu_dg;
    }
}

// ============================================================================
// 4. Fused FlashAttention (Tiled Online-Softmax Causal Attention)
// Layout: Q, K, V, O: [B, T, H, D]  (zero transpose copies!)
// L: [B, H, T] (logsumexp for backward)
// Supports arbitrary D <= 128, causal masking, O(T) VRAM!
// ============================================================================
extern "C" __global__ void flash_attn_fwd_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    float* __restrict__ L,
    int B, int T, int H, int D,
    float scale,
    int causal
) {
    // Grid: (T, H, B), Block: 32 threads (1 warp per query token for fast warp-shuffle dot products!)
    // Actually: Grid (ceil(T/4), H, B), Block (32, 4) -> 4 warps per block = 128 threads, 4 query tokens per block!
    int warp_id = threadIdx.y;
    int lane = threadIdx.x;
    int q_pos = blockIdx.x * blockDim.y + warp_id;
    int h = blockIdx.y;
    int b = blockIdx.z;
    if (q_pos >= T) return;

    long long bh_stride_t = (long long)H * D;
    long long b_offset = (long long)b * T * bh_stride_t + (long long)h * D;

    const float* q_ptr = Q + b_offset + (long long)q_pos * bh_stride_t;
    float* o_ptr = O + b_offset + (long long)q_pos * bh_stride_t;

    // Each thread holds up to 4 elements of Q and O (supports D <= 128 in registers!)
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int d = lane + k * 32;
        if (d < D) q_reg[k] = q_ptr[d];
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    int k_end = causal ? (q_pos + 1) : T;

    for (int k_pos = 0; k_pos < k_end; ++k_pos) {
        const float* k_ptr = K + b_offset + (long long)k_pos * bh_stride_t;
        const float* v_ptr = V + b_offset + (long long)k_pos * bh_stride_t;

        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int d = lane + k * 32;
            if (d < D) dot += q_reg[k] * k_ptr[d];
        }
        // Warp-reduce dot product and broadcast to all lanes
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * scale;

        float m_new = fmaxf(m_i, score);
        float alpha = __expf(m_i - m_new);
        float p = __expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int d = lane + k * 32;
            if (d < D) {
                o_reg[k] = o_reg[k] * alpha + p * v_ptr[d];
            }
        }
    }

    float inv_l = 1.0f / (l_i + 1e-12f);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int d = lane + k * 32;
        if (d < D) {
            o_ptr[d] = o_reg[k] * inv_l;
        }
    }
    if (lane == 0 && L != nullptr) {
        L[((long long)b * H + h) * T + q_pos] = m_i + logf(l_i + 1e-12f);
    }
}

// FlashAttention Backward Pass 1: Compute dQ (warp per query token, ZERO atomics!)
extern "C" __global__ void flash_attn_bwd_dq_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ O,
    const float* __restrict__ dO,
    const float* __restrict__ L,
    float* __restrict__ D_buf,
    float* __restrict__ dQ,
    int B, int T, int H, int D,
    float scale,
    int causal
) {
    int warp_id = threadIdx.y;
    int lane = threadIdx.x;
    int q_pos = blockIdx.x * blockDim.y + warp_id;
    int h = blockIdx.y;
    int b = blockIdx.z;
    if (q_pos >= T) return;

    long long bh_stride_t = (long long)H * D;
    long long b_offset = (long long)b * T * bh_stride_t + (long long)h * D;

    const float* q_ptr  = Q  + b_offset + (long long)q_pos * bh_stride_t;
    const float* o_ptr  = O  + b_offset + (long long)q_pos * bh_stride_t;
    const float* do_ptr = dO + b_offset + (long long)q_pos * bh_stride_t;
    float* dq_ptr       = dQ + b_offset + (long long)q_pos * bh_stride_t;

    float q_reg[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
    float do_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dq_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float Di = 0.0f;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int d = lane + k * 32;
        if (d < D) {
            q_reg[k]  = q_ptr[d];
            do_reg[k] = do_ptr[d];
            Di += do_reg[k] * o_ptr[d];
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        Di += __shfl_xor_sync(0xffffffff, Di, offset);
    }

    long long l_idx = ((long long)b * H + h) * T + q_pos;
    if (lane == 0) D_buf[l_idx] = Di;
    float lse = L[l_idx];
    int k_end = causal ? (q_pos + 1) : T;

    for (int k_pos = 0; k_pos < k_end; ++k_pos) {
        const float* k_ptr = K + b_offset + (long long)k_pos * bh_stride_t;
        const float* v_ptr = V + b_offset + (long long)k_pos * bh_stride_t;

        float dot_qk = 0.0f;
        float dot_dov = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int d = lane + k * 32;
            if (d < D) {
                dot_qk  += q_reg[k] * k_ptr[d];
                dot_dov += do_reg[k] * v_ptr[d];
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot_qk  += __shfl_xor_sync(0xffffffff, dot_qk, offset);
            dot_dov += __shfl_xor_sync(0xffffffff, dot_dov, offset);
        }

        float p = __expf(dot_qk * scale - lse);
        float ds = p * (dot_dov - Di) * scale;

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int d = lane + k * 32;
            if (d < D) {
                dq_reg[k] += ds * k_ptr[d];
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int d = lane + k * 32;
        if (d < D) {
            dq_ptr[d] = dq_reg[k];
        }
    }
}

// FlashAttention Backward Pass 2: Compute dK and dV (warp per key token, ZERO atomics!)
extern "C" __global__ void flash_attn_bwd_dkv_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ dO,
    const float* __restrict__ L,
    const float* __restrict__ D_buf,
    float* __restrict__ dK,
    float* __restrict__ dV,
    int B, int T, int H, int D,
    float scale,
    int causal
) {
    int warp_id = threadIdx.y;
    int lane = threadIdx.x;
    int k_pos = blockIdx.x * blockDim.y + warp_id;
    int h = blockIdx.y;
    int b = blockIdx.z;
    if (k_pos >= T) return;

    long long bh_stride_t = (long long)H * D;
    long long b_offset = (long long)b * T * bh_stride_t + (long long)h * D;

    const float* k_ptr = K  + b_offset + (long long)k_pos * bh_stride_t;
    const float* v_ptr = V  + b_offset + (long long)k_pos * bh_stride_t;
    float* dk_ptr      = dK + b_offset + (long long)k_pos * bh_stride_t;
    float* dv_ptr      = dV + b_offset + (long long)k_pos * bh_stride_t;

    float k_reg[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
    float v_reg[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
    float dk_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dv_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int d = lane + k * 32;
        if (d < D) {
            k_reg[k] = k_ptr[d];
            v_reg[k] = v_ptr[d];
        }
    }

    int q_start = causal ? k_pos : 0;
    long long l_base = ((long long)b * H + h) * T;

    for (int q_pos = q_start; q_pos < T; ++q_pos) {
        const float* q_ptr  = Q  + b_offset + (long long)q_pos * bh_stride_t;
        const float* do_ptr = dO + b_offset + (long long)q_pos * bh_stride_t;

        float dot_qk = 0.0f;
        float dot_dov = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int d = lane + k * 32;
            if (d < D) {
                dot_qk  += q_ptr[d] * k_reg[k];
                dot_dov += do_ptr[d] * v_reg[k];
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot_qk  += __shfl_xor_sync(0xffffffff, dot_qk, offset);
            dot_dov += __shfl_xor_sync(0xffffffff, dot_dov, offset);
        }

        float lse = L[l_base + q_pos];
        float Di  = D_buf[l_base + q_pos];
        float p = __expf(dot_qk * scale - lse);
        float ds = p * (dot_dov - Di) * scale;

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int d = lane + k * 32;
            if (d < D) {
                dk_reg[k] += ds * q_ptr[d];
                dv_reg[k] += p * do_ptr[d];
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int d = lane + k * 32;
        if (d < D) {
            dk_ptr[d] = dk_reg[k];
            dv_ptr[d] = dv_reg[k];
        }
    }
}

// ============================================================================
// 5. Fused Cross-Entropy Loss + Softmax Gradient (Vectorized float4, IN-PLACE!)
// ============================================================================
extern "C" __global__ void fused_cross_entropy_f32(
    const float* __restrict__ logits,
    const int* __restrict__ targets,
    float* __restrict__ losses,
    float* __restrict__ dlogits,
    int N, int V, float grad_scale
) {
    int row = blockIdx.x;
    if (row >= N) return;
    __shared__ float smem[32];

    const float* x = logits + (long long)row * V;
    int tgt = targets[row];

    // Pass 1: vectorized max
    float max_val = -1e38f;
    if ((V & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        int V4 = V >> 2;
        for (int i = threadIdx.x; i < V4; i += blockDim.x) {
            float4 v = x4[i];
            max_val = fmaxf(max_val, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    } else {
        for (int i = threadIdx.x; i < V; i += blockDim.x) {
            max_val = fmaxf(max_val, x[i]);
        }
    }
    max_val = block_reduce_max(max_val, smem);
    __shared__ float s_max;
    if (threadIdx.x == 0) s_max = max_val;
    __syncthreads();
    max_val = s_max;

    // Pass 2: vectorized sum exp
    float sum_exp = 0.0f;
    if ((V & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        int V4 = V >> 2;
        for (int i = threadIdx.x; i < V4; i += blockDim.x) {
            float4 v = x4[i];
            sum_exp += __expf(v.x - max_val) + __expf(v.y - max_val)
                     + __expf(v.z - max_val) + __expf(v.w - max_val);
        }
    } else {
        for (int i = threadIdx.x; i < V; i += blockDim.x) {
            sum_exp += __expf(x[i] - max_val);
        }
    }
    sum_exp = block_reduce_sum(sum_exp, smem);
    __shared__ float s_sum;
    if (threadIdx.x == 0) {
        s_sum = sum_exp;
        if (tgt >= 0 && tgt < V) {
            losses[row] = (max_val + logf(sum_exp + 1e-12f)) - x[tgt];
        } else {
            losses[row] = 0.0f;
        }
    }
    __syncthreads();
    float inv_sum = 1.0f / (s_sum + 1e-12f);

    // Pass 3: vectorized write dlogits directly (can alias logits for zero extra VRAM!)
    if (dlogits != nullptr) {
        float* dx = dlogits + (long long)row * V;
        float sc = (tgt >= 0 && tgt < V) ? grad_scale : 0.0f;
        if ((V & 3) == 0) {
            const float4* x4 = reinterpret_cast<const float4*>(x);
            float4* dx4 = reinterpret_cast<float4*>(dx);
            int V4 = V >> 2;
            for (int i = threadIdx.x; i < V4; i += blockDim.x) {
                float4 v = x4[i];
                int base = i << 2;
                float4 o;
                o.x = (__expf(v.x - max_val) * inv_sum - (base + 0 == tgt ? 1.0f : 0.0f)) * sc;
                o.y = (__expf(v.y - max_val) * inv_sum - (base + 1 == tgt ? 1.0f : 0.0f)) * sc;
                o.z = (__expf(v.z - max_val) * inv_sum - (base + 2 == tgt ? 1.0f : 0.0f)) * sc;
                o.w = (__expf(v.w - max_val) * inv_sum - (base + 3 == tgt ? 1.0f : 0.0f)) * sc;
                dx4[i] = o;
            }
        } else {
            for (int i = threadIdx.x; i < V; i += blockDim.x) {
                float p = __expf(x[i] - max_val) * inv_sum;
                float g = (i == tgt) ? (p - 1.0f) : p;
                dx[i] = g * sc;
            }
        }
    }
}

// ============================================================================
// 6. Embedding Forward & Backward
// ============================================================================
extern "C" __global__ void embedding_fwd_f32(
    const int* __restrict__ indices,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int N, int D
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * D;
    if (idx >= total) return;
    int row = idx / D;
    int col = idx % D;
    int tok = indices[row];
    out[idx] = weight[(long long)tok * D + col];
}

extern "C" __global__ void embedding_bwd_f32(
    const int* __restrict__ indices,
    const float* __restrict__ dout,
    float* __restrict__ dweight,
    int N, int D
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * D;
    if (idx >= total) return;
    int row = idx / D;
    int col = idx % D;
    int tok = indices[row];
    atomicAdd(&dweight[(long long)tok * D + col], dout[idx]);
}

// ============================================================================
// 7. Bias Add & Bias Grad (Row Sum)
// ============================================================================
extern "C" __global__ void add_bias_f32(
    float* __restrict__ y,
    const float* __restrict__ bias,
    int N, int D
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * D;
    if (idx < total) {
        y[idx] += bias[idx % D];
    }
}

extern "C" __global__ void sum_rows_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    int N, int D
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= D) return;
    float s = 0.0f;
    for (int row = 0; row < N; ++row) {
        s += x[(long long)row * D + col];
    }
    out[col] = s;
}
// ============================================================================
// 8. Incremental KV-Cache Single-Token Decode Attention (Warp-Cooperative)
// Q: [B, 1, H, D], K_cache/V_cache: [B, max_T, H, D], cur_len: valid KV tokens
// ============================================================================
extern "C" __global__ void flash_attn_decode_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K_cache,
    const float* __restrict__ V_cache,
    float* __restrict__ O,
    int B, int max_T, int cur_len, int H, int D, float scale
) {
    int lane = threadIdx.x; // 0..31
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= H || b >= B) return;

    long long stride_t = (long long)H * D;
    const float* q_ptr = Q + ((long long)b * H + h) * D;
    float* o_ptr       = O + ((long long)b * H + h) * D;
    long long kv_base  = (long long)b * max_T * stride_t + (long long)h * D;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int d = lane + k * 32;
        if (d < D) q_reg[k] = q_ptr[d];
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int t = 0; t < cur_len; ++t) {
        const float* k_ptr = K_cache + kv_base + (long long)t * stride_t;
        const float* v_ptr = V_cache + kv_base + (long long)t * stride_t;

        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int d = lane + k * 32;
            if (d < D) dot += q_reg[k] * k_ptr[d];
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * scale;
        float m_new = fmaxf(m_i, score);
        float alpha = __expf(m_i - m_new);
        float p = __expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int d = lane + k * 32;
            if (d < D) o_reg[k] = o_reg[k] * alpha + p * v_ptr[d];
        }
    }

    float inv_l = 1.0f / (l_i + 1e-12f);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int d = lane + k * 32;
        if (d < D) o_ptr[d] = o_reg[k] * inv_l;
    }
}

extern "C" __global__ void kv_cache_update_f32(
    const float* __restrict__ k_new, // [B, T_new, H, D]
    const float* __restrict__ v_new, // [B, T_new, H, D]
    float* __restrict__ k_cache,     // [B, max_T, H, D]
    float* __restrict__ v_cache,     // [B, max_T, H, D]
    int B, int T_new, int max_T, int pos_offset, int H, int D
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * T_new * H * D;
    if (idx >= total) return;
    int hd = H * D;
    int rem = idx % hd;
    long long bt = idx / hd;
    int t = bt % T_new;
    int b = bt / T_new;
    long long dst_idx = ((long long)b * max_T + (pos_offset + t)) * hd + rem;
    k_cache[dst_idx] = k_new[idx];
    v_cache[dst_idx] = v_new[idx];
}

// ============================================================================
// 9. Fused LayerNorm Forward & Backward (Warp-Shuffle Reduction)
// ============================================================================
extern "C" __global__ void layernorm_fwd_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int N, int D, float eps
) {
    int row = blockIdx.x;
    if (row >= N) return;
    __shared__ float smem[32];

    const float* xr = x + (long long)row * D;
    float* yr = y + (long long)row * D;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) sum += xr[i];
    sum = block_reduce_sum(sum, smem);
    __shared__ float s_mean;
    if (threadIdx.x == 0) {
        s_mean = sum / (float)D;
        if (mean_out) mean_out[row] = s_mean;
    }
    __syncthreads();
    float mean = s_mean;

    float var = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float diff = xr[i] - mean;
        var += diff * diff;
    }
    var = block_reduce_sum(var, smem);
    __shared__ float s_rstd;
    if (threadIdx.x == 0) {
        s_rstd = rsqrtf(var / (float)D + eps);
        if (rstd_out) rstd_out[row] = s_rstd;
    }
    __syncthreads();
    float rstd = s_rstd;

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float norm = (xr[i] - mean) * rstd;
        float val = norm * w[i];
        if (b) val += b[i];
        yr[i] = val;
    }
}

extern "C" __global__ void layernorm_bwd_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    float* __restrict__ dx,
    float* __restrict__ dw,
    float* __restrict__ db,
    int N, int D
) {
    int row = blockIdx.x;
    if (row >= N) return;
    __shared__ float smem[32];

    const float* dyr = dy + (long long)row * D;
    const float* xr  = x  + (long long)row * D;
    float* dxr       = dx + (long long)row * D;
    float mean = mean_in[row];
    float rstd = rstd_in[row];

    float sum1 = 0.0f;
    float sum2 = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float d = dyr[i] * w[i];
        float xhat = (xr[i] - mean) * rstd;
        sum1 += d;
        sum2 += d * xhat;
    }
    sum1 = block_reduce_sum(sum1, smem);
    __shared__ float s_sum1;
    if (threadIdx.x == 0) s_sum1 = sum1 / (float)D;
    __syncthreads();
    sum2 = block_reduce_sum(sum2, smem);
    __shared__ float s_sum2;
    if (threadIdx.x == 0) s_sum2 = sum2 / (float)D;
    __syncthreads();

    float m1 = s_sum1;
    float m2 = s_sum2;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float dyv = dyr[i];
        float xhat = (xr[i] - mean) * rstd;
        dxr[i] = rstd * (dyv * w[i] - m1 - xhat * m2);
        if (dw) atomicAdd(&dw[i], dyv * xhat);
        if (db) atomicAdd(&db[i], dyv);
    }
}

// ============================================================================
// 10. Tensor-Core Recomputing FlashAttention Softmax Kernels (T <= 512)
// ============================================================================
extern "C" __global__ void causal_softmax_inplace_f32(
    float* __restrict__ S,
    float* __restrict__ L_out,
    int BH, int T, int causal
) {
    int q = blockIdx.x;
    int bh = blockIdx.y;
    if (q >= T || bh >= BH) return;
    __shared__ float smem[32];
    __shared__ float s_max;
    __shared__ float s_inv_sum;

    float* row = S + ((long long)bh * T + q) * T;
    int k_end = causal ? (q + 1) : T;

    float max_v = -1e38f;
    for (int k = threadIdx.x; k < k_end; k += blockDim.x) {
        max_v = fmaxf(max_v, row[k]);
    }
    max_v = block_reduce_max(max_v, smem);
    if (threadIdx.x == 0) s_max = max_v;
    __syncthreads();
    max_v = s_max;

    float sum_exp = 0.0f;
    for (int k = threadIdx.x; k < k_end; k += blockDim.x) {
        float p = __expf(row[k] - max_v);
        row[k] = p;
        sum_exp += p;
    }
    for (int k = k_end + threadIdx.x; k < T; k += blockDim.x) {
        row[k] = 0.0f;
    }
    sum_exp = block_reduce_sum(sum_exp, smem);
    if (threadIdx.x == 0) {
        s_inv_sum = 1.0f / (sum_exp + 1e-12f);
        if (L_out != nullptr) {
            L_out[(long long)bh * T + q] = max_v + logf(sum_exp + 1e-12f);
        }
    }
    __syncthreads();
    float inv_sum = s_inv_sum;

    for (int k = threadIdx.x; k < k_end; k += blockDim.x) {
        row[k] *= inv_sum;
    }
}

extern "C" __global__ void causal_softmax_bwd_f32(
    float* __restrict__ S_to_P,
    float* __restrict__ dP_to_dS,
    const float* __restrict__ L_in,
    int BH, int T, float scale, int causal
) {
    int q = blockIdx.x;
    int bh = blockIdx.y;
    if (q >= T || bh >= BH) return;
    __shared__ float smem[32];
    __shared__ float s_Di;

    long long row_off = ((long long)bh * T + q) * T;
    float* s_row = S_to_P + row_off;
    float* dp_row = dP_to_dS + row_off;
    float lse = L_in[(long long)bh * T + q];
    int k_end = causal ? (q + 1) : T;

    float di = 0.0f;
    for (int k = threadIdx.x; k < k_end; k += blockDim.x) {
        float p = __expf(s_row[k] - lse);
        s_row[k] = p;
        di += p * dp_row[k];
    }
    for (int k = k_end + threadIdx.x; k < T; k += blockDim.x) {
        s_row[k] = 0.0f;
    }
    di = block_reduce_sum(di, smem);
    if (threadIdx.x == 0) s_Di = di;
    __syncthreads();
    float Di = s_Di;

    for (int k = threadIdx.x; k < k_end; k += blockDim.x) {
        dp_row[k] = s_row[k] * (dp_row[k] - Di) * scale;
    }
    for (int k = k_end + threadIdx.x; k < T; k += blockDim.x) {
        dp_row[k] = 0.0f;
    }
}

// ============================================================================
// 11. Fused QKV & Gate/Up Split / Concat Kernels (for Fused Projections)
// ============================================================================
extern "C" __global__ void split_3_f32(
    const float* __restrict__ src,
    float* __restrict__ o0,
    float* __restrict__ o1,
    float* __restrict__ o2,
    int N, int D
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * D;
    if (idx >= total) return;
    int row = idx / D;
    int col = idx % D;
    long long base = (long long)row * 3 * D + col;
    o0[idx] = src[base];
    o1[idx] = src[base + D];
    o2[idx] = src[base + 2 * D];
}

extern "C" __global__ void concat_3_f32(
    const float* __restrict__ i0,
    const float* __restrict__ i1,
    const float* __restrict__ i2,
    float* __restrict__ dst,
    int N, int D
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * D;
    if (idx >= total) return;
    int row = idx / D;
    int col = idx % D;
    long long base = (long long)row * 3 * D + col;
    dst[base]         = i0[idx];
    dst[base + D]     = i1[idx];
    dst[base + 2 * D] = i2[idx];
}

extern "C" __global__ void split_2_f32(
    const float* __restrict__ src,
    float* __restrict__ o0,
    float* __restrict__ o1,
    int N, int D
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * D;
    if (idx >= total) return;
    int row = idx / D;
    int col = idx % D;
    long long base = (long long)row * 2 * D + col;
    o0[idx] = src[base];
    o1[idx] = src[base + D];
}

extern "C" __global__ void concat_2_f32(
    const float* __restrict__ i0,
    const float* __restrict__ i1,
    float* __restrict__ dst,
    int N, int D
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * D;
    if (idx >= total) return;
    int row = idx / D;
    int col = idx % D;
    long long base = (long long)row * 2 * D + col;
    dst[base]     = i0[idx];
    dst[base + D] = i1[idx];
}

// ============================================================================
// 12. Super-Fused Packed SwiGLU & Split-QKV + RoPE Kernels
// ============================================================================
extern "C" __global__ void swiglu_packed_fwd_f32(
    const float* __restrict__ gu,
    float* __restrict__ out,
    int N, int H
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * H;
    if (idx >= total) return;
    int row = idx / H;
    int col = idx % H;
    long long base = (long long)row * 2 * H + col;
    float g = gu[base];
    float u = gu[base + H];
    float sig = 1.0f / (1.0f + __expf(-g));
    out[idx] = (g * sig) * u;
}

extern "C" __global__ void swiglu_packed_bwd_f32(
    const float* __restrict__ dout,
    const float* __restrict__ gu,
    float* __restrict__ dgu,
    int N, int H
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * H;
    if (idx >= total) return;
    int row = idx / H;
    int col = idx % H;
    long long base = (long long)row * 2 * H + col;
    float dy = dout[idx];
    float g = gu[base];
    float u = gu[base + H];
    float sig = 1.0f / (1.0f + __expf(-g));
    float silu_g = g * sig;
    float dsilu_dg = sig * (1.0f + g * (1.0f - sig));
    dgu[base]     = dy * u * dsilu_dg;
    dgu[base + H] = dy * silu_g;
}

extern "C" __global__ void split_qkv_rope_f32(
    const float* __restrict__ qkv,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    int B, int T, int H, int hd,
    int pos_offset,
    float theta_base
) {
    int half_d = hd >> 1;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * T * H * half_d;
    if (idx >= total) return;

    int d = idx % half_d;
    long long tmp = idx / half_d;
    int h = tmp % H;
    tmp /= H;
    int t = tmp % T;
    int b = tmp / T;

    long long bt = (long long)b * T + t;
    int D = H * hd;
    long long row_base = bt * (3LL * D) + (long long)h * hd;
    long long out_base = (bt * H + h) * hd;

    float pos = (float)(t + pos_offset);
    float freq = powf(theta_base, -2.0f * (float)d / (float)hd);
    float angle = pos * freq;
    float s, c;
    __sincosf(angle, &s, &c);

    float q0 = qkv[row_base + d];
    float q1 = qkv[row_base + d + half_d];
    q_out[out_base + d]          = q0 * c - q1 * s;
    q_out[out_base + d + half_d] = q0 * s + q1 * c;

    float k0 = qkv[row_base + D + d];
    float k1 = qkv[row_base + D + d + half_d];
    k_out[out_base + d]          = k0 * c - k1 * s;
    k_out[out_base + d + half_d] = k0 * s + k1 * c;

    v_out[out_base + d]          = qkv[row_base + 2LL * D + d];
    v_out[out_base + d + half_d] = qkv[row_base + 2LL * D + d + half_d];
}

extern "C" __global__ void concat_qkv_rope_bwd_f32(
    const float* __restrict__ dq,
    const float* __restrict__ dk,
    const float* __restrict__ dv,
    float* __restrict__ dqkv,
    int B, int T, int H, int hd,
    int pos_offset,
    float theta_base
) {
    int half_d = hd >> 1;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * T * H * half_d;
    if (idx >= total) return;

    int d = idx % half_d;
    long long tmp = idx / half_d;
    int h = tmp % H;
    tmp /= H;
    int t = tmp % T;
    int b = tmp / T;

    long long bt = (long long)b * T + t;
    int D = H * hd;
    long long row_base = bt * (3LL * D) + (long long)h * hd;
    long long out_base = (bt * H + h) * hd;

    float pos = (float)(t + pos_offset);
    float freq = powf(theta_base, -2.0f * (float)d / (float)hd);
    float angle = pos * freq;
    float s, c;
    __sincosf(angle, &s, &c);
    s = -s;

    float dq0 = dq[out_base + d];
    float dq1 = dq[out_base + d + half_d];
    dqkv[row_base + d]          = dq0 * c - dq1 * s;
    dqkv[row_base + d + half_d] = dq0 * s + dq1 * c;

    float dk0 = dk[out_base + d];
    float dk1 = dk[out_base + d + half_d];
    dqkv[row_base + D + d]          = dk0 * c - dk1 * s;
    dqkv[row_base + D + d + half_d] = dk0 * s + dk1 * c;

    dqkv[row_base + 2LL * D + d]          = dv[out_base + d];
    dqkv[row_base + 2LL * D + d + half_d] = dv[out_base + d + half_d];
}

// ============================================================================
// 13. Block-Tiled FP16 Tensor-Core FlashAttention-2 Helpers (Any T, O(T) VRAM)
// ============================================================================
extern "C" __global__ void flash_attn_tile_softmax_f32_to_f16(
    const float* __restrict__ S_tile,
    unsigned short* __restrict__ P_tile_f16,
    float* __restrict__ M_buf,
    float* __restrict__ L_buf,
    float* __restrict__ O_h,
    int BH, int T, int D,
    int q_start, int q_len,
    int k_start, int k_len,
    int causal
) {
    int q_local = blockIdx.x;
    int bh = blockIdx.y;
    if (q_local >= q_len || bh >= BH) return;
    int q_global = q_start + q_local;
    int k_end = causal ? min(k_len, q_global - k_start + 1) : k_len;

    const float* s_row = S_tile + ((long long)bh * q_len + q_local) * k_len;
    unsigned short* p_row = P_tile_f16 + ((long long)bh * q_len + q_local) * k_len;

    if (k_end <= 0) {
        for (int k = threadIdx.x; k < k_len; k += blockDim.x) {
            p_row[k] = 0;
        }
        return;
    }

    __shared__ float smem[32];
    __shared__ float s_m_new;
    __shared__ float s_alpha;
    __shared__ int s_rescale;

    float m_tile = -1e38f;
    for (int k = threadIdx.x; k < k_end; k += blockDim.x) {
        m_tile = fmaxf(m_tile, s_row[k]);
    }
    m_tile = block_reduce_max(m_tile, smem);

    if (threadIdx.x == 0) {
        float m_old = M_buf[(long long)bh * T + q_global];
        float m_new = fmaxf(m_old, m_tile);
        float alpha = (m_old > -1e20f) ? __expf(m_old - m_new) : 0.0f;
        s_m_new = m_new;
        s_alpha = alpha;
        s_rescale = (m_old > -1e20f && alpha != 1.0f) ? 1 : 0;
    }
    __syncthreads();

    float m_new = s_m_new;
    float alpha = s_alpha;
    float l_tile = 0.0f;

    for (int k = threadIdx.x; k < k_end; k += blockDim.x) {
        float p = __expf(s_row[k] - m_new);
        unsigned short h;
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(p));
        p_row[k] = h;
        l_tile += p;
    }
    for (int k = k_end + threadIdx.x; k < k_len; k += blockDim.x) {
        p_row[k] = 0;
    }
    l_tile = block_reduce_sum(l_tile, smem);

    if (threadIdx.x == 0) {
        long long idx = (long long)bh * T + q_global;
        M_buf[idx] = m_new;
        L_buf[idx] = L_buf[idx] * alpha + l_tile;
    }

    if (s_rescale) {
        float* o_row = O_h + ((long long)bh * T + q_global) * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            o_row[d] *= alpha;
        }
    }
}

extern "C" __global__ void flash_attn_finalize_bhtd_to_bthd_f32(
    const float* __restrict__ O_h,
    const float* __restrict__ M_buf,
    const float* __restrict__ L_buf,
    float* __restrict__ O_out,
    float* __restrict__ L_out,
    int B, int T, int H, int D
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * T * H * D;
    if (idx >= total) return;

    int d = idx % D;
    long long tmp = idx / D;
    int t = tmp % T;
    tmp /= T;
    int h = tmp % H;
    int b = tmp / H;
    int bh = b * H + h;

    long long ml_idx = (long long)bh * T + t;
    float l_val = L_buf[ml_idx] + 1e-12f;
    float inv_l = 1.0f / l_val;
    O_out[(((long long)b * T + t) * H + h) * D + d] = O_h[idx] * inv_l;
    if (d == 0 && L_out != nullptr) {
        L_out[ml_idx] = M_buf[ml_idx] + logf(l_val);
    }
}
"#;

pub const TRANSFORMER_KERNEL_NAMES: &[&str] = &[
    "rmsnorm_fwd_f32",
    "rmsnorm_residual_fwd_f32",
    "rmsnorm_bwd_f32",
    "rope_f32",
    "swiglu_fwd_f32",
    "swiglu_bwd_f32",
    "flash_attn_fwd_f32",
    "flash_attn_bwd_dq_f32",
    "flash_attn_bwd_dkv_f32",
    "fused_cross_entropy_f32",
    "embedding_fwd_f32",
    "embedding_bwd_f32",
    "add_bias_f32",
    "sum_rows_f32",
    "flash_attn_decode_f32",
    "kv_cache_update_f32",
    "layernorm_fwd_f32",
    "layernorm_bwd_f32",
    "causal_softmax_inplace_f32",
    "causal_softmax_bwd_f32",
    "split_3_f32",
    "concat_3_f32",
    "split_2_f32",
    "concat_2_f32",
    "swiglu_packed_fwd_f32",
    "swiglu_packed_bwd_f32",
    "split_qkv_rope_f32",
    "concat_qkv_rope_bwd_f32",
    "flash_attn_tile_softmax_f32_to_f16",
    "flash_attn_finalize_bhtd_to_bthd_f32",
];
