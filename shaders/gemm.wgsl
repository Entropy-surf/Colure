// Portable WebGPU (Vulkan / DX12 / Metal) Tiled 16x16 Shared-Memory GEMM
// Computes C[M, N] = A[M, K] @ B[N, K]^T (trans_b=1) or A[M, K] @ B[K, N] (trans_b=0)
struct Params {
    M: u32,
    N: u32,
    K: u32,
    trans_b: u32,
};

@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> tileA: array<f32, 256>;
var<workgroup> tileB: array<f32, 256>;

@compute @workgroup_size(16, 16)
fn gemm_f32(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tx = lid.x;
    let ty = lid.y;
    let row = wid.y * 16u + ty;
    let col = wid.x * 16u + tx;

    var acc: f32 = 0.0;
    let num_tiles = (params.K + 15u) / 16u;

    for (var t: u32 = 0u; t < num_tiles; t += 1u) {
        let a_col = t * 16u + tx;
        if (row < params.M && a_col < params.K) {
            tileA[ty * 16u + tx] = A[row * params.K + a_col];
        } else {
            tileA[ty * 16u + tx] = 0.0;
        }

        let b_k = t * 16u + ty;
        if (col < params.N && b_k < params.K) {
            if (params.trans_b == 1u) {
                tileB[ty * 16u + tx] = B[col * params.K + b_k];
            } else {
                tileB[ty * 16u + tx] = B[b_k * params.N + col];
            }
        } else {
            tileB[ty * 16u + tx] = 0.0;
        }

        workgroupBarrier();

        for (var i: u32 = 0u; i < 16u; i += 1u) {
            acc = fma(tileA[ty * 16u + i], tileB[i * 16u + tx], acc);
        }

        workgroupBarrier();
    }

    if (row < params.M && col < params.N) {
        C[row * params.N + col] = acc;
    }
}
