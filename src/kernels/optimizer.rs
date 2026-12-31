pub const OPTIMIZER_KERNELS_SRC: &str = r#"
// Fused AdamW: updates param, m, v, applies decoupled weight decay, optional grad scale, and optionally zeroes grad in ONE kernel!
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
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float g = grad[i] * grad_scale;
    float p = param[i];
    float mi = beta1 * m[i] + (1.0f - beta1) * g;
    float vi = beta2 * v[i] + (1.0f - beta2) * g * g;
    m[i] = mi;
    v[i] = vi;

    float m_hat = mi * inv_bc1;
    float v_hat = vi * inv_bc2;
    p = p * (1.0f - lr * weight_decay) - lr * m_hat / (sqrtf(v_hat) + eps);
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
