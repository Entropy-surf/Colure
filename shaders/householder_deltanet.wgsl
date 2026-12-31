// Portable WebGPU (Vulkan / DX12 / Metal) Signed Householder-Gated DeltaNet Shader
// O(1) workgroup memory per head, supports negative eigenvalues beta in (0, 2)
struct Params {
    BH: u32,
    T: u32,
    D: u32,
    eps: f32,
};

@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read> V: array<f32>;
@group(0) @binding(3) var<storage, read> Alphas: array<f32>;
@group(0) @binding(4) var<storage, read> Betas: array<f32>;
@group(0) @binding(5) var<storage, read_write> Out: array<f32>;
@group(0) @binding(6) var<uniform> params: Params;

var<workgroup> M: array<f32, 4096>; // D <= 64
var<workgroup> q_hat: array<f32, 64>;
var<workgroup> k_hat: array<f32, 64>;
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64)
fn householder_deltanet_fwd(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let bh = wid.x;
    let tid = lid.x;
    let D = params.D;
    if (bh >= params.BH || tid >= D) { return; }

    for (var i: u32 = 0u; i < D; i += 1u) {
        M[i * D + tid] = 0.0;
    }
    workgroupBarrier();

    let base_t = bh * params.T;
    let base_d = base_t * D;

    for (var t: u32 = 0u; t < params.T; t += 1u) {
        let qv = Q[base_d + t * D + tid];
        let kv = K[base_d + t * D + tid];

        red[tid] = qv * qv;
        workgroupBarrier();
        var q_sq: f32 = 0.0;
        for (var i: u32 = 0u; i < D; i += 1u) { q_sq += red[i]; }
        q_hat[tid] = qv * inverseSqrt(q_sq + params.eps);
        workgroupBarrier();

        red[tid] = kv * kv;
        workgroupBarrier();
        var k_sq: f32 = 0.0;
        for (var i: u32 = 0u; i < D; i += 1u) { k_sq += red[i]; }
        k_hat[tid] = kv * inverseSqrt(k_sq + params.eps);
        workgroupBarrier();

        let alpha = Alphas[base_t + t];
        let beta = Betas[base_t + t];

        var o_acc: f32 = 0.0;
        var vh_acc: f32 = 0.0;
        for (var i: u32 = 0u; i < D; i += 1u) {
            let mij = M[i * D + tid];
            o_acc = fma(q_hat[i], mij, o_acc);
            vh_acc = fma(k_hat[i], mij, vh_acc);
        }
        Out[base_d + t * D + tid] = o_acc;
        let be = beta * (V[base_d + t * D + tid] - alpha * vh_acc);

        for (var i: u32 = 0u; i < D; i += 1u) {
            M[i * D + tid] = fma(k_hat[i], be, alpha * M[i * D + tid]);
        }
        workgroupBarrier();
    }
}
