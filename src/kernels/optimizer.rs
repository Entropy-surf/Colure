pub const OPTIMIZER_KERNELS_SRC: &str = r#"
// Fused AdamW (128-bit float4 vectorized): updates param, m, v, decoupled weight decay, grad scale, and optional zero_grad in ONE kernel!
extern "C" __global__ void fused_adamw_f32(
    float* __restrict__ param,
    float* __restrict__ grad,
    float* __restrict__ m,
    float* __restrict__ v,
    long long n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float inv_bc1,
    float inv_bc2,
    float grad_scale,
    int zero_grad
) {
    float one_m_b1 = 1.0f - beta1;
    float one_m_b2 = 1.0f - beta2;
    float wd_factor = 1.0f - lr * weight_decay;

    if ((n & 3) == 0) {
        long long n4 = n >> 2;
        long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n4) return;

        float4* p4 = reinterpret_cast<float4*>(param);
        float4* g4 = reinterpret_cast<float4*>(grad);
        float4* m4 = reinterpret_cast<float4*>(m);
        float4* v4 = reinterpret_cast<float4*>(v);

        float4 pv = p4[i];
        float4 gv = g4[i];
        float4 mv = m4[i];
        float4 vv = v4[i];

        float gx = gv.x * grad_scale;
        float gy = gv.y * grad_scale;
        float gz = gv.z * grad_scale;
        float gw = gv.w * grad_scale;

        mv.x = beta1 * mv.x + one_m_b1 * gx;
        mv.y = beta1 * mv.y + one_m_b1 * gy;
        mv.z = beta1 * mv.z + one_m_b1 * gz;
        mv.w = beta1 * mv.w + one_m_b1 * gw;

        vv.x = beta2 * vv.x + one_m_b2 * gx * gx;
        vv.y = beta2 * vv.y + one_m_b2 * gy * gy;
        vv.z = beta2 * vv.z + one_m_b2 * gz * gz;
        vv.w = beta2 * vv.w + one_m_b2 * gw * gw;

        m4[i] = mv;
        v4[i] = vv;

        pv.x = pv.x * wd_factor - lr * (mv.x * inv_bc1) / (sqrtf(vv.x * inv_bc2) + eps);
        pv.y = pv.y * wd_factor - lr * (mv.y * inv_bc1) / (sqrtf(vv.y * inv_bc2) + eps);
        pv.z = pv.z * wd_factor - lr * (mv.z * inv_bc1) / (sqrtf(vv.z * inv_bc2) + eps);
        pv.w = pv.w * wd_factor - lr * (mv.w * inv_bc1) / (sqrtf(vv.w * inv_bc2) + eps);
        p4[i] = pv;

        if (zero_grad) {
            float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            g4[i] = z;
        }
        return;
    }

    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float g = grad[i] * grad_scale;
    float p = param[i];
    float mi = beta1 * m[i] + one_m_b1 * g;
    float vi = beta2 * v[i] + one_m_b2 * g * g;
    m[i] = mi;
    v[i] = vi;

    float m_hat = mi * inv_bc1;
    float v_hat = vi * inv_bc2;
    p = p * wd_factor - lr * m_hat / (sqrtf(v_hat) + eps);
    param[i] = p;

    if (zero_grad) {
        grad[i] = 0.0f;
    }
}

extern "C" __global__ void sum_sq_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    long long n
) {
    __shared__ float smem[32];
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    float val = (i < n) ? (x[i] * x[i]) : 0.0f;

    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    int num_warps = (blockDim.x + 31) >> 5;
    val = (threadIdx.x < num_warps) ? smem[lane] : 0.0f;
    if (wid == 0) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        if (threadIdx.x == 0) {
            atomicAdd(out, val);
        }
    }
}
"#;

pub const OPTIMIZER_KERNEL_NAMES: &[&str] = &["fused_adamw_f32", "sum_sq_f32"];
