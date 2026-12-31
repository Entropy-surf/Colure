// Portable WebGPU (Vulkan / DX12 / Metal) Fused Packed-INT4 Dequant-GEMV Shader
// Unpacks 8x INT4 per u32 directly in registers (zero FP32 weight materialization!)
struct Params {
    M: u32,
    N: u32,
    K: u32,
    G: u32,
};

@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> W_q: array<u32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read> zeros: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;

@compute @workgroup_size(64)
fn fused_int4_gemv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = gid.x;
    let m = gid.y;
    if (n >= params.N || m >= params.M) { return; }

    let K8 = params.K >> 3u;
    let num_groups = params.K / params.G;
    let packs_per_group = params.G >> 3u;

    let x_base = m * params.K;
    let w_base = n * K8;
    let g_base = n * num_groups;

    var acc: f32 = 0.0;
    for (var p: u32 = 0u; p < K8; p += 1u) {
        let packed = W_q[w_base + p];
        let g = p / packs_per_group;
        let sc = scales[g_base + g];
        let zp = zeros[g_base + g];
        let k0 = x_base + (p << 3u);

        for (var j: u32 = 0u; j < 8u; j += 1u) {
            let q = f32((packed >> (j * 4u)) & 0xFu);
            acc = fma(X[k0 + j], (q - zp) * sc, acc);
        }
    }
    Y[m * params.N + n] = acc;
}
