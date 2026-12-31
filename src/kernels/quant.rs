pub const QUANT_KERNELS_SRC: &str = r#"
// ============================================================================
// 1. INT8 Per-Channel Symmetric Quantization + Fused Dequant GEMM / GEMV
// W: [N, K] -> W_q: int8 [N, K], scales: f32 [N]
// ============================================================================
extern "C" __global__ void quantize_int8_rowwise_f32(
    const float* __restrict__ w,
    signed char* __restrict__ w_q,
    float* __restrict__ scales,
    int N, int K
) {
    int row = blockIdx.x;
    if (row >= N) return;
    __shared__ float smem[32];

    const float* w_row = w + (long long)row * K;
    signed char* q_row = w_q + (long long)row * K;

    float max_abs = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        max_abs = fmaxf(max_abs, fabsf(w_row[i]));
    }
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        max_abs = fmaxf(max_abs, __shfl_down_sync(0xffffffff, max_abs, offset));
    }
    if (lane == 0) smem[wid] = max_abs;
    __syncthreads();
    int num_warps = (blockDim.x + 31) >> 5;
    max_abs = (threadIdx.x < num_warps) ? smem[lane] : 0.0f;
    if (wid == 0) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            max_abs = fmaxf(max_abs, __shfl_down_sync(0xffffffff, max_abs, offset));
        }
    }
    __shared__ float s_inv_scale;
    if (threadIdx.x == 0) {
        float sc = fmaxf(max_abs / 127.0f, 1e-8f);
        scales[row] = sc;
        s_inv_scale = 1.0f / sc;
    }
    __syncthreads();
    float inv_sc = s_inv_scale;

    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float v = rintf(w_row[i] * inv_sc);
        v = fminf(fmaxf(v, -127.0f), 127.0f);
        q_row[i] = (signed char)((int)v);
    }
}

// Fused INT8 Dequant-GEMV / Small-Batch GEMM: Y[M, N] = X[M, K] @ dequant(W_q[N, K])^T
// 1 warp per output element (m, n) — vectorized char4 loads, zero FP32 weight materialization!
extern "C" __global__ void fused_int8_gemm_f32(
    const float* __restrict__ X,
    const signed char* __restrict__ W_q,
    const float* __restrict__ scales,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int M, int N, int K
) {
    int warp_id = threadIdx.y;
    int lane = threadIdx.x;
    int n = blockIdx.x * blockDim.y + warp_id;
    int m = blockIdx.y;
    if (n >= N || m >= M) return;

    const float* x_row = X + (long long)m * K;
    const signed char* w_row = W_q + (long long)n * K;
    float sc = scales[n];

    float acc = 0.0f;
    if ((K & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        const char4* w4 = reinterpret_cast<const char4*>(w_row);
        int K4 = K >> 2;
        for (int i = lane; i < K4; i += 32) {
            float4 xv = x4[i];
            char4 wv = w4[i];
            acc += xv.x * (float)wv.x + xv.y * (float)wv.y + xv.z * (float)wv.z + xv.w * (float)wv.w;
        }
    } else {
        for (int i = lane; i < K; i += 32) {
            acc += x_row[i] * (float)w_row[i];
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, offset);
    }

    if (lane == 0) {
        float out = acc * sc;
        if (bias != nullptr) out += bias[n];
        Y[(long long)m * N + n] = out;
    }
}

// ============================================================================
// 2. INT4 Group-Wise Packed Quantization (8x INT4 per uint32 -> ~7x VRAM cut!)
// W: [N, K] (K % 8 == 0, K % G == 0)
// W_q: uint32 [N, K/8], scales: f32 [N, K/G], zeros: f32 [N, K/G]
// Asymmetric unsigned 4-bit [0..15]: w ~= (q - zero) * scale
// ============================================================================
extern "C" __global__ void quantize_int4_groupwise_f32(
    const float* __restrict__ w,
    unsigned int* __restrict__ w_q,
    float* __restrict__ scales,
    float* __restrict__ zeros,
    int N, int K, int G
) {
    int num_groups = K / G;
    int group_idx = blockIdx.x;
    int row = blockIdx.y;
    if (row >= N || group_idx >= num_groups) return;

    const float* w_grp = w + (long long)row * K + (long long)group_idx * G;
    unsigned int* q_grp = w_q + (long long)row * (K / 8) + (long long)group_idx * (G / 8);

    // 1 warp per group
    int lane = threadIdx.x;
    float gmin = 1e38f;
    float gmax = -1e38f;
    for (int i = lane; i < G; i += 32) {
        float v = w_grp[i];
        gmin = fminf(gmin, v);
        gmax = fmaxf(gmax, v);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        gmin = fminf(gmin, __shfl_xor_sync(0xffffffff, gmin, offset));
        gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffff, gmax, offset));
    }

    float sc = fmaxf((gmax - gmin) / 15.0f, 1e-8f);
    float inv_sc = 1.0f / sc;
    float zp = -gmin * inv_sc;

    if (lane == 0) {
        scales[(long long)row * num_groups + group_idx] = sc;
        zeros[(long long)row * num_groups + group_idx] = zp;
    }

    int packs = G / 8;
    for (int p = lane; p < packs; p += 32) {
        unsigned int packed = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = w_grp[p * 8 + j];
            int q = (int)rintf(v * inv_sc + zp);
            q = max(0, min(15, q));
            packed |= ((unsigned int)q << (j * 4));
        }
        q_grp[p] = packed;
    }
}

// Fused INT4 Dequant-GEMM/GEMV: 128-bit `uint4` vectorized loads (32 INT4 weights per transaction!)
// Zero FP32 weight materialization, saturates physical HBM bandwidth!
extern "C" __global__ void fused_int4_gemm_f32(
    const float* __restrict__ X,
    const unsigned int* __restrict__ W_q,
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int M, int N, int K, int G
) {
    int warp_id = threadIdx.y;
    int lane = threadIdx.x;
    int n = blockIdx.x * blockDim.y + warp_id;
    int m = blockIdx.y;
    if (n >= N || m >= M) return;

    int K8 = K >> 3;
    int num_groups = K / G;
    int packs_per_group = G >> 3;

    const float* x_row = X + (long long)m * K;
    const unsigned int* w_row = W_q + (long long)n * K8;
    const float* sc_row = scales + (long long)n * num_groups;
    const float* zp_row = zeros + (long long)n * num_groups;

    float acc = 0.0f;

    if ((K & 31) == 0 && (G & 31) == 0) {
        // 128-bit uint4 fast path: 32 INT4 weights per load (4x fewer memory instructions!)
        const uint4* w128 = reinterpret_cast<const uint4*>(w_row);
        const float4* x4  = reinterpret_cast<const float4*>(x_row);
        int K32 = K >> 5;
        int groups_per_u4 = G >> 5;
        for (int q4 = lane; q4 < K32; q4 += 32) {
            uint4 pk = w128[q4];
            int g = q4 / groups_per_u4;
            float sc = sc_row[g];
            float zp = zp_row[g];
            float neg_zp_sc = -zp * sc;

            unsigned int words[4] = {pk.x, pk.y, pk.z, pk.w};
            int base_f4 = q4 << 3;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                unsigned int packed = words[w];
                float4 a0 = x4[base_f4 + (w << 1)];
                float4 a1 = x4[base_f4 + (w << 1) + 1];
                acc = __fmaf_rn(a0.x, __fmaf_rn((float)((packed >>  0) & 0xFu), sc, neg_zp_sc), acc);
                acc = __fmaf_rn(a0.y, __fmaf_rn((float)((packed >>  4) & 0xFu), sc, neg_zp_sc), acc);
                acc = __fmaf_rn(a0.z, __fmaf_rn((float)((packed >>  8) & 0xFu), sc, neg_zp_sc), acc);
                acc = __fmaf_rn(a0.w, __fmaf_rn((float)((packed >> 12) & 0xFu), sc, neg_zp_sc), acc);
                acc = __fmaf_rn(a1.x, __fmaf_rn((float)((packed >> 16) & 0xFu), sc, neg_zp_sc), acc);
                acc = __fmaf_rn(a1.y, __fmaf_rn((float)((packed >> 20) & 0xFu), sc, neg_zp_sc), acc);
                acc = __fmaf_rn(a1.z, __fmaf_rn((float)((packed >> 24) & 0xFu), sc, neg_zp_sc), acc);
                acc = __fmaf_rn(a1.w, __fmaf_rn((float)((packed >> 28) & 0xFu), sc, neg_zp_sc), acc);
            }
        }
    } else {
        for (int p = lane; p < K8; p += 32) {
            unsigned int packed = w_row[p];
            int g = p / packs_per_group;
            float sc = sc_row[g];
            float zp = zp_row[g];
            int base_k = p << 3;

            float4 x0 = reinterpret_cast<const float4*>(x_row + base_k)[0];
            float4 x1 = reinterpret_cast<const float4*>(x_row + base_k + 4)[0];

            acc += x0.x * (((float)((packed >>  0) & 0xFu) - zp) * sc)
                 + x0.y * (((float)((packed >>  4) & 0xFu) - zp) * sc)
                 + x0.z * (((float)((packed >>  8) & 0xFu) - zp) * sc)
                 + x0.w * (((float)((packed >> 12) & 0xFu) - zp) * sc)
                 + x1.x * (((float)((packed >> 16) & 0xFu) - zp) * sc)
                 + x1.y * (((float)((packed >> 20) & 0xFu) - zp) * sc)
                 + x1.z * (((float)((packed >> 24) & 0xFu) - zp) * sc)
                 + x1.w * (((float)((packed >> 28) & 0xFu) - zp) * sc);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, offset);
    }

    if (lane == 0) {
        if (bias != nullptr) acc += bias[n];
        Y[(long long)m * N + n] = acc;
    }
}

// ============================================================================
// 3. QAT (Quantization-Aware Training) Fake-Quantization + STE Backward
// ============================================================================
extern "C" __global__ void qat_fake_quant_fwd_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    float scale,
    float qmin,
    float qmax,
    long long n
) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float inv_s = 1.0f / fmaxf(scale, 1e-8f);
        float q = rintf(x[i] * inv_s);
        q = fminf(fmaxf(q, qmin), qmax);
        out[i] = q * scale;
    }
}

extern "C" __global__ void qat_fake_quant_bwd_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    float* __restrict__ dx,
    float scale,
    float qmin,
    float qmax,
    long long n
) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float inv_s = 1.0f / fmaxf(scale, 1e-8f);
        float q = x[i] * inv_s;
        dx[i] = (q >= qmin && q <= qmax) ? dy[i] : 0.0f;
    }
}
"#;

pub const QUANT_KERNEL_NAMES: &[&str] = &[
    "quantize_int8_rowwise_f32",
    "fused_int8_gemm_f32",
    "quantize_int4_groupwise_f32",
    "fused_int4_gemm_f32",
    "qat_fake_quant_fwd_f32",
    "qat_fake_quant_bwd_f32",
];
