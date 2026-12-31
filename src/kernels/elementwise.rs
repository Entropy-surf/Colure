pub const ELEMENTWISE_KERNELS_SRC: &str = r#"
extern "C" __global__ void add_f32(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

extern "C" __global__ void sub_f32(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] - b[i];
}

extern "C" __global__ void mul_f32(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] * b[i];
}

extern "C" __global__ void scale_f32(const float* __restrict__ a, float s, float* __restrict__ out, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] * s;
}

extern "C" __global__ void axpy_f32(float* __restrict__ y, const float* __restrict__ x, float alpha, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += alpha * x[i];
}

extern "C" __global__ void fill_f32(float* __restrict__ out, float val, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = val;
}

extern "C" __global__ void silu_fwd_f32(const float* __restrict__ x, float* __restrict__ out, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        out[i] = v / (1.0f + __expf(-v));
    }
}

extern "C" __global__ void silu_bwd_f32(const float* __restrict__ dy, const float* __restrict__ x, float* __restrict__ dx, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        float s = 1.0f / (1.0f + __expf(-v));
        dx[i] = dy[i] * s * (1.0f + v * (1.0f - s));
    }
}

extern "C" __global__ void gelu_fwd_f32(const float* __restrict__ x, float* __restrict__ out, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        float c = 0.7978845608f * (v + 0.044715f * v * v * v);
        out[i] = 0.5f * v * (1.0f + tanhf(c));
    }
}

extern "C" __global__ void gelu_bwd_f32(const float* __restrict__ dy, const float* __restrict__ x, float* __restrict__ dx, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        float k = 0.7978845608f;
        float u = k * (v + 0.044715f * v * v * v);
        float t = tanhf(u);
        float du = k * (1.0f + 3.0f * 0.044715f * v * v);
        dx[i] = dy[i] * (0.5f * (1.0f + t) + 0.5f * v * (1.0f - t * t) * du);
    }
}

extern "C" __global__ void relu_fwd_f32(const float* __restrict__ x, float* __restrict__ out, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fmaxf(x[i], 0.0f);
}

extern "C" __global__ void relu_bwd_f32(const float* __restrict__ dy, const float* __restrict__ x, float* __restrict__ dx, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dx[i] = (x[i] > 0.0f) ? dy[i] : 0.0f;
}

extern "C" __global__ void sigmoid_fwd_f32(const float* __restrict__ x, float* __restrict__ out, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 1.0f / (1.0f + __expf(-x[i]));
}

extern "C" __global__ void sigmoid_bwd_f32(const float* __restrict__ dy, const float* __restrict__ x, float* __restrict__ dx, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float s = 1.0f / (1.0f + __expf(-x[i]));
        dx[i] = dy[i] * s * (1.0f - s);
    }
}

extern "C" __global__ void sigmoid2_fwd_f32(const float* __restrict__ x, float* __restrict__ out, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 2.0f / (1.0f + __expf(-x[i]));
}

extern "C" __global__ void sigmoid2_bwd_f32(const float* __restrict__ dy, const float* __restrict__ x, float* __restrict__ dx, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float s = 1.0f / (1.0f + __expf(-x[i]));
        dx[i] = dy[i] * 2.0f * s * (1.0f - s);
    }
}

// Permute [B, T, H, D] <-> [B, H, T, D]
extern "C" __global__ void permute_bthd_bhtd_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int B, int T, int H, int D,
    int inverse
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * T * H * D;
    if (idx >= total) return;
    int d = idx % D;
    long long tmp = idx / D;
    if (!inverse) {
        int h = tmp % H;
        tmp /= H;
        int t = tmp % T;
        int b = tmp / T;
        dst[(((long long)b * H + h) * T + t) * D + d] = src[idx];
    } else {
        int t = tmp % T;
        tmp /= T;
        int h = tmp % H;
        int b = tmp / H;
        dst[(((long long)b * T + t) * H + h) * D + d] = src[idx];
    }
}
"#;

pub const ELEMENTWISE_KERNEL_NAMES: &[&str] = &[
    "add_f32",
    "sub_f32",
    "mul_f32",
    "scale_f32",
    "axpy_f32",
    "fill_f32",
    "silu_fwd_f32",
    "silu_bwd_f32",
    "gelu_fwd_f32",
    "gelu_bwd_f32",
    "relu_fwd_f32",
    "relu_bwd_f32",
    "sigmoid_fwd_f32",
    "sigmoid_bwd_f32",
    "sigmoid2_fwd_f32",
    "sigmoid2_bwd_f32",
    "permute_bthd_bhtd_f32",
];
