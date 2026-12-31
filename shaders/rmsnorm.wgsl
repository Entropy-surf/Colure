// Portable WebGPU (Vulkan / DX12 / Metal) Fused RMSNorm Compute Shader
struct Params {
    N: u32,
    D: u32,
    eps: f32,
};

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256)
fn rmsnorm_fwd(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x;
    if (row >= params.N) { return; }
    let base = row * params.D;

    var sum_sq: f32 = 0.0;
    var i: u32 = lid.x;
    while (i < params.D) {
        let v = x[base + i];
        sum_sq = fma(v, v, sum_sq);
        i += 256u;
    }
    smem[lid.x] = sum_sq;
    workgroupBarrier();

    var stride: u32 = 128u;
    while (stride > 0u) {
        if (lid.x < stride) {
            smem[lid.x] += smem[lid.x + stride];
        }
        workgroupBarrier();
        stride >>= 1u;
    }

    let rstd = inverseSqrt(smem[0] / f32(params.D) + params.eps);
    i = lid.x;
    while (i < params.D) {
        y[base + i] = x[base + i] * rstd * w[i];
        i += 256u;
    }
}
