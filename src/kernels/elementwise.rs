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

extern "C" __global__ void fill_from_scalar_f32(const float* __restrict__ s, float mul, float* __restrict__ out, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = s[0] * mul;
}

extern "C" __global__ void add_scalar_f32(const float* __restrict__ x, float val, float* __restrict__ out, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] + val;
}

extern "C" __global__ void div_f32(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] / b[i];
}

extern "C" __global__ void exp_f32(const float* __restrict__ x, float* __restrict__ out, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __expf(x[i]);
}

extern "C" __global__ void log_f32(const float* __restrict__ x, float* __restrict__ out, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __logf(x[i]);
}

extern "C" __global__ void sqrt_f32(const float* __restrict__ x, float* __restrict__ out, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = sqrtf(x[i]);
}

extern "C" __global__ void transpose_2d_f32(const float* __restrict__ src, float* __restrict__ dst, int M, int N) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)M * N;
    if (idx >= total) return;
    int row = idx / N;
    int col = idx % N;
    dst[(long long)col * M + row] = src[idx];
}

extern "C" __global__ void reduce_sum_f32(const float* __restrict__ x, float* __restrict__ out, long long n) {
    __shared__ float smem[8];
    long long tid = threadIdx.x;
    long long idx = (long long)blockIdx.x * blockDim.x + tid;
    float sum = 0.0f;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = idx; i < n; i += stride) {
        sum += x[i];
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < 8) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        if (lane == 0) atomicAdd(out, val);
    }
}

// ============================================================================
// Native GPU Conv2d Kernels (im2col / zero-atomic col2im / NHWC <-> NCHW)
// ============================================================================
extern "C" __global__ void im2col_f32(
    const float* __restrict__ x,
    float* __restrict__ cols,
    int B, int C, int H, int W,
    int kH, int kW, int stride, int pad,
    int Ho, int Wo
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long K = (long long)C * kH * kW;
    long long HW_o = (long long)Ho * Wo;
    long long total = (long long)B * HW_o * K;
    if (idx >= total) return;

    int col = idx % K;
    long long row = idx / K;
    int ow = row % Wo;
    long long tmp = row / Wo;
    int oh = tmp % Ho;
    int b = tmp / Ho;

    int kw = col % kW;
    int ckh = col / kW;
    int kh = ckh % kH;
    int c = ckh / kH;

    int ih = oh * stride - pad + kh;
    int iw = ow * stride - pad + kw;
    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
        cols[idx] = x[(((long long)b * C + c) * H + ih) * W + iw];
    } else {
        cols[idx] = 0.0f;
    }
}

extern "C" __global__ void im2col_f16(
    const float* __restrict__ x,
    unsigned short* __restrict__ cols_f16,
    int B, int C, int H, int W,
    int kH, int kW, int stride, int pad,
    int Ho, int Wo
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long K = (long long)C * kH * kW;
    long long HW_o = (long long)Ho * Wo;
    long long total = (long long)B * HW_o * K;
    if (idx >= total) return;

    int col = idx % K;
    long long row = idx / K;
    int ow = row % Wo;
    long long tmp = row / Wo;
    int oh = tmp % Ho;
    int b = tmp / Ho;

    int kw = col % kW;
    int ckh = col / kW;
    int kh = ckh % kH;
    int c = ckh / kH;

    int ih = oh * stride - pad + kh;
    int iw = ow * stride - pad + kw;
    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
        float val = x[(((long long)b * C + c) * H + ih) * W + iw];
        unsigned short h;
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(val));
        cols_f16[idx] = h;
    } else {
        cols_f16[idx] = 0;
    }
}

// Zero-atomic gather col2im: 1 thread per input pixel (b, c, ih, iw)
extern "C" __global__ void col2im_f32(
    const float* __restrict__ dcols,
    float* __restrict__ dx,
    int B, int C, int H, int W,
    int kH, int kW, int stride, int pad,
    int Ho, int Wo
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * C * H * W;
    if (idx >= total) return;

    int iw = idx % W;
    long long tmp = idx / W;
    int ih = tmp % H;
    tmp /= H;
    int c = tmp % C;
    int b = tmp / C;

    long long K = (long long)C * kH * kW;
    long long row_base = (long long)b * Ho * Wo;
    float acc = 0.0f;

    for (int kh = 0; kh < kH; ++kh) {
        int oh_num = ih + pad - kh;
        if (oh_num < 0 || (oh_num % stride) != 0) continue;
        int oh = oh_num / stride;
        if (oh >= Ho) continue;
        for (int kw = 0; kw < kW; ++kw) {
            int ow_num = iw + pad - kw;
            if (ow_num < 0 || (ow_num % stride) != 0) continue;
            int ow = ow_num / stride;
            if (ow >= Wo) continue;
            long long col = ((long long)c * kH + kh) * kW + kw;
            long long row = row_base + (long long)oh * Wo + ow;
            acc += dcols[row * K + col];
        }
    }
    dx[idx] = acc;
}

extern "C" __global__ void nhwc_to_nchw_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int B, int HW, int C
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * HW * C;
    if (idx >= total) return;
    int c = idx % C;
    long long tmp = idx / C;
    int hw = tmp % HW;
    int b = tmp / HW;
    dst[((long long)b * C + c) * HW + hw] = src[idx];
}

extern "C" __global__ void nchw_to_nhwc_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int B, int HW, int C
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)B * HW * C;
    if (idx >= total) return;
    int hw = idx % HW;
    long long tmp = idx / HW;
    int c = tmp % C;
    int b = tmp / C;
    dst[((long long)b * HW + hw) * C + c] = src[idx];
}
"#;

pub const ELEMENTWISE_KERNEL_NAMES: &[&str] = &[
    "add_f32",
    "sub_f32",
    "mul_f32",
    "scale_f32",
    "axpy_f32",
    "fill_f32",
    "fill_from_scalar_f32",
    "add_scalar_f32",
    "div_f32",
    "exp_f32",
    "log_f32",
    "sqrt_f32",
    "transpose_2d_f32",
    "reduce_sum_f32",
    "im2col_f32",
    "im2col_f16",
    "col2im_f32",
    "nhwc_to_nchw_f32",
    "nchw_to_nhwc_f32",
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
