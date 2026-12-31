pub const AMP_KERNELS_SRC: &str = r#"
// ============================================================================
// Pure-PTX IEEE-754 FP32 <-> FP16 Conversion Kernels (Zero Header Dependency!)
// Executes native 1-cycle hardware cvt instructions on Ampere/Ada/Blackwell.
// ============================================================================
extern "C" __global__ void cast_f32_to_f16(
    const float* __restrict__ src,
    unsigned short* __restrict__ dst,
    long long n
) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        unsigned short h;
        float v = src[i];
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
        dst[i] = h;
    }
}

extern "C" __global__ void cast_f16_to_f32(
    const unsigned short* __restrict__ src,
    float* __restrict__ dst,
    long long n
) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        unsigned short h = src[i];
        float v;
        asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(h));
        dst[i] = v;
    }
}

extern "C" __global__ void cast_f32_to_bf16(
    const float* __restrict__ src,
    unsigned short* __restrict__ dst,
    long long n
) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        unsigned int bits = __float_as_uint(src[i]);
        unsigned int lsb = (bits >> 16) & 1u;
        bits += 0x7fffu + lsb;
        dst[i] = (unsigned short)(bits >> 16);
    }
}

extern "C" __global__ void cast_bf16_to_f32(
    const unsigned short* __restrict__ src,
    float* __restrict__ dst,
    long long n
) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __uint_as_float(((unsigned int)src[i]) << 16);
    }
}
"#;

pub const AMP_KERNEL_NAMES: &[&str] = &[
    "cast_f32_to_f16",
    "cast_f16_to_f32",
    "cast_f32_to_bf16",
    "cast_bf16_to_f32",
];
