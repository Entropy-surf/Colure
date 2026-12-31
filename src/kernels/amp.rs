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
"#;

pub const AMP_KERNEL_NAMES: &[&str] = &["cast_f32_to_f16", "cast_f16_to_f32"];
