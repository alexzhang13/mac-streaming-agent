import Foundation

/// All Metal compute shaders for zero-allocation Qwen3.5-4B-MLX-4bit inference on Apple Silicon.
/// Compiled once at startup via `MTLDevice.makeLibrary(source:options:)`.
enum MetalShaders {
    static let source: String = #"""
#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Parameter structs (must match Swift layout byte-for-byte)
// ============================================================================

struct EmbedParams {
    uint token_id;
    uint hidden_size;
    uint packed_k;   // hidden_size / 8
    uint num_groups; // hidden_size / 64
};

struct RmsNormParams {
    uint dim;
    float eps;
};

struct QmvParams {
    uint N;          // output rows
    uint K;          // input dim (multiple of 64)
    uint packed_k;   // K / 8
    uint num_groups; // K / 64
    float eps;       // for fused RMSNorm variants
    uint add_res;    // 1 = y[n] = out + res[n], 0 = y[n] = out
};

struct GdnPrepParams {
    uint conv_pos;   // current ring slot in [0, 2]
};

struct AttnPrepParams {
    uint pos_q;      // logical RoPE position for Q
    uint phys_slot;  // physical ring slot to write K, V
    uint budget;     // ring buffer capacity
    float eps;
};

struct SdpaParams {
    uint length;     // active KV length (1..budget)
    uint ring_start; // oldest window physical slot
    uint keep;       // StreamingLLM sink count
    uint budget;     // ring buffer capacity
    uint num_splits; // FlashDecoding splits
    float scale;     // 1 / sqrt(256) = 0.0625
};

struct ArgmaxParams {
    uint vocab_size;
    uint num_blocks;
};

// ============================================================================
// 1. 4-bit Affine Embedding Lookup (reads 1 row of tied embed_tokens)
// ============================================================================
kernel void embed_q4_lookup(
    device const uint32_t* W   [[buffer(0)]],
    device const bfloat*   S   [[buffer(1)]],
    device const bfloat*   B   [[buffer(2)]],
    device bfloat*         out [[buffer(3)]],
    constant EmbedParams&  p   [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.packed_k) return;
    uint word = W[uint64_t(p.token_id) * p.packed_k + tid];
    uint g = tid >> 3; // 8 uint32 words per group of 64
    float s = float(S[uint64_t(p.token_id) * p.num_groups + g]);
    float b = float(B[uint64_t(p.token_id) * p.num_groups + g]);
    uint base = tid * 8;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        float q = float((word >> (j * 4)) & 0xFu);
        out[base + j] = bfloat(fma(s, q, b));
    }
}

// ============================================================================
// 2. Standalone Cooperative RMSNorm (used once before lm_head)
// ============================================================================
kernel void rmsnorm_bf16(
    device const bfloat*  x   [[buffer(0)]],
    device const bfloat*  w   [[buffer(1)]],
    device bfloat*        out [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float partials[8];
    uint sg = tid >> 5;
    uint lane = tid & 31;
    uint num_sg = tg_size >> 5;

    float sq = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) {
        float v = float(x[i]);
        sq += v * v;
    }
    sq = simd_sum(sq);
    if (lane == 0) partials[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = 0.0f;
    if (sg == 0) {
        tot = (lane < num_sg) ? partials[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0) partials[0] = rsqrt(tot / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = partials[0];

    for (uint i = tid; i < p.dim; i += tg_size) {
        out[i] = bfloat(float(x[i]) * inv * float(w[i]));
    }
}

// ============================================================================
// Helper: 1-word (8-nibble) dot product for Q4 affine (group_size=64)
// Returns (sum(q_j * x_j), sum(x_j))
// ============================================================================
inline float2 q4_word_dot(uint32_t word, float x0, float x1, float x2, float x3,
                          float x4, float x5, float x6, float x7) {
    float dq = float(word & 0xFu) * x0;
    dq = fma(float((word >>  4) & 0xFu), x1, dq);
    dq = fma(float((word >>  8) & 0xFu), x2, dq);
    dq = fma(float((word >> 12) & 0xFu), x3, dq);
    dq = fma(float((word >> 16) & 0xFu), x4, dq);
    dq = fma(float((word >> 20) & 0xFu), x5, dq);
    dq = fma(float((word >> 24) & 0xFu), x6, dq);
    dq = fma(float((word >> 28) & 0xFu), x7, dq);
    float dx = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
    return float2(dq, dx);
}

// ============================================================================
// 3. Fused RMSNorm + 4-bit Affine QMV (K <= 2560 in threadgroup SRAM)
// Vectorized bfloat4/float4 loads; 128 threads = 4 simdgroups, 4 rows/sg = 16 rows/TG.
// Handles: GDN in_proj_all (12352), FullAttn qkv_proj (10240).
// ============================================================================
kernel void fused_rmsnorm_qmv4(
    device const bfloat*   x      [[buffer(0)]],
    device const bfloat*   norm_w [[buffer(1)]],
    device const uint32_t* W      [[buffer(2)]],
    device const bfloat*   S      [[buffer(3)]],
    device const bfloat*   B      [[buffer(4)]],
    device bfloat*         out    [[buffer(5)]],
    constant QmvParams&    p      [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float x_sh[2560];
    threadgroup float partials[4];

    uint sg = tid >> 5;
    uint lane = tid & 31;

    // Cooperative vectorized RMSNorm into 10 KB threadgroup SRAM
    float sq = 0.0f;
    for (uint i = tid * 4; i < p.K; i += 128 * 4) {
        float4 xv = float4(*(device const bfloat4*)(x + i));
        sq += dot(xv, xv);
        *(threadgroup float4*)(x_sh + i) = xv;
    }
    sq = simd_sum(sq);
    if (lane == 0) partials[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = rsqrt((partials[0] + partials[1] + partials[2] + partials[3]) / float(p.K) + p.eps);

    for (uint i = tid * 4; i < p.K; i += 128 * 4) {
        float4 xv = *(threadgroup float4*)(x_sh + i);
        float4 wv = float4(*(device const bfloat4*)(norm_w + i));
        *(threadgroup float4*)(x_sh + i) = xv * (inv * wv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 output rows per simdgroup -> 16 rows per TG (4x x_sh reuse, 2x fewer TGs!)
    uint r0 = tg_id * 16 + sg * 4;
    if (r0 >= p.N) return;
    uint r1 = r0 + 1, r2 = r0 + 2, r3 = r0 + 3;
    bool v1 = r1 < p.N, v2 = r2 < p.N, v3 = r3 < p.N;

    uint sub_g = lane >> 3;
    uint w_in_g = lane & 7;

    device const uint32_t* W0 = W + uint64_t(r0) * p.packed_k;
    device const bfloat*   S0 = S + uint64_t(r0) * p.num_groups;
    device const bfloat*   B0 = B + uint64_t(r0) * p.num_groups;

    device const uint32_t* W1 = W + uint64_t(r1) * p.packed_k;
    device const bfloat*   S1 = S + uint64_t(r1) * p.num_groups;
    device const bfloat*   B1 = B + uint64_t(r1) * p.num_groups;

    device const uint32_t* W2 = W + uint64_t(r2) * p.packed_k;
    device const bfloat*   S2 = S + uint64_t(r2) * p.num_groups;
    device const bfloat*   B2 = B + uint64_t(r2) * p.num_groups;

    device const uint32_t* W3 = W + uint64_t(r3) * p.packed_k;
    device const bfloat*   S3 = S + uint64_t(r3) * p.num_groups;
    device const bfloat*   B3 = B + uint64_t(r3) * p.num_groups;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint gb = 0; gb < p.num_groups; gb += 4) {
        uint g = gb + sub_g;
        if (g < p.num_groups) {
            uint k_base = g * 64 + w_in_g * 8;
            float4 xv0 = *(threadgroup float4*)(x_sh + k_base);
            float4 xv1 = *(threadgroup float4*)(x_sh + k_base + 4);
            float x_sum = (xv0.x + xv0.y) + (xv0.z + xv0.w) + (xv1.x + xv1.y) + (xv1.z + xv1.w);

            uint w_idx = g * 8 + w_in_g;
            {
                uint32_t w = W0[w_idx];
                float4 q0 = float4(float(w & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
                float4 q1 = float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float((w >> 28) & 0xFu));
                a0 = fma(float(S0[g]), dot(q0, xv0) + dot(q1, xv1), fma(float(B0[g]), x_sum, a0));
            }
            if (v1) {
                uint32_t w = W1[w_idx];
                float4 q0 = float4(float(w & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
                float4 q1 = float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float((w >> 28) & 0xFu));
                a1 = fma(float(S1[g]), dot(q0, xv0) + dot(q1, xv1), fma(float(B1[g]), x_sum, a1));
            }
            if (v2) {
                uint32_t w = W2[w_idx];
                float4 q0 = float4(float(w & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
                float4 q1 = float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float((w >> 28) & 0xFu));
                a2 = fma(float(S2[g]), dot(q0, xv0) + dot(q1, xv1), fma(float(B2[g]), x_sum, a2));
            }
            if (v3) {
                uint32_t w = W3[w_idx];
                float4 q0 = float4(float(w & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
                float4 q1 = float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float((w >> 28) & 0xFu));
                a3 = fma(float(S3[g]), dot(q0, xv0) + dot(q1, xv1), fma(float(B3[g]), x_sum, a3));
            }
        }
    }

    a0 = simd_sum(a0); if (lane == 0) out[r0] = bfloat(a0);
    if (v1) { a1 = simd_sum(a1); if (lane == 0) out[r1] = bfloat(a1); }
    if (v2) { a2 = simd_sum(a2); if (lane == 0) out[r2] = bfloat(a2); }
    if (v3) { a3 = simd_sum(a3); if (lane == 0) out[r3] = bfloat(a3); }
}

// ============================================================================
// 4. Fused RMSNorm + Gate/Up Q4 QMV + SwiGLU (1 dispatch for entire MLP front!)
// Vectorized bfloat4/float4 loads; 128 threads = 4 simdgroups, 2 pairs/sg = 8 pairs/TG!
// ============================================================================
kernel void fused_rmsnorm_qmv4_swiglu(
    device const bfloat*   x      [[buffer(0)]],
    device const bfloat*   norm_w [[buffer(1)]],
    device const uint32_t* Wg     [[buffer(2)]],
    device const bfloat*   Sg     [[buffer(3)]],
    device const bfloat*   Bg     [[buffer(4)]],
    device const uint32_t* Wu     [[buffer(5)]],
    device const bfloat*   Su     [[buffer(6)]],
    device const bfloat*   Bu     [[buffer(7)]],
    device bfloat*         out    [[buffer(8)]],
    constant QmvParams&    p      [[buffer(9)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float x_sh[2560];
    threadgroup float partials[4];

    uint sg = tid >> 5;
    uint lane = tid & 31;

    float sq = 0.0f;
    for (uint i = tid * 4; i < p.K; i += 128 * 4) {
        float4 xv = float4(*(device const bfloat4*)(x + i));
        sq += dot(xv, xv);
        *(threadgroup float4*)(x_sh + i) = xv;
    }
    sq = simd_sum(sq);
    if (lane == 0) partials[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = rsqrt((partials[0] + partials[1] + partials[2] + partials[3]) / float(p.K) + p.eps);

    for (uint i = tid * 4; i < p.K; i += 128 * 4) {
        float4 xv = *(threadgroup float4*)(x_sh + i);
        float4 wv = float4(*(device const bfloat4*)(norm_w + i));
        *(threadgroup float4*)(x_sh + i) = xv * (inv * wv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r0 = tg_id * 8 + sg * 2;
    if (r0 >= p.N) return;
    uint r1 = r0 + 1;
    bool v1 = r1 < p.N;

    uint sub_g = lane >> 3;
    uint w_in_g = lane & 7;

    device const uint32_t* Wg0 = Wg + uint64_t(r0) * p.packed_k;
    device const bfloat*   Sg0 = Sg + uint64_t(r0) * p.num_groups;
    device const bfloat*   Bg0 = Bg + uint64_t(r0) * p.num_groups;
    device const uint32_t* Wu0 = Wu + uint64_t(r0) * p.packed_k;
    device const bfloat*   Su0 = Su + uint64_t(r0) * p.num_groups;
    device const bfloat*   Bu0 = Bu + uint64_t(r0) * p.num_groups;

    device const uint32_t* Wg1 = Wg + uint64_t(r1) * p.packed_k;
    device const bfloat*   Sg1 = Sg + uint64_t(r1) * p.num_groups;
    device const bfloat*   Bg1 = Bg + uint64_t(r1) * p.num_groups;
    device const uint32_t* Wu1 = Wu + uint64_t(r1) * p.packed_k;
    device const bfloat*   Su1 = Su + uint64_t(r1) * p.num_groups;
    device const bfloat*   Bu1 = Bu + uint64_t(r1) * p.num_groups;

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;

    for (uint gb = 0; gb < p.num_groups; gb += 4) {
        uint g = gb + sub_g;
        if (g < p.num_groups) {
            uint k_base = g * 64 + w_in_g * 8;
            float4 xv0 = *(threadgroup float4*)(x_sh + k_base);
            float4 xv1 = *(threadgroup float4*)(x_sh + k_base + 4);
            float x_sum = (xv0.x + xv0.y) + (xv0.z + xv0.w) + (xv1.x + xv1.y) + (xv1.z + xv1.w);

            uint w_idx = g * 8 + w_in_g;
            {
                uint32_t wg = Wg0[w_idx];
                float4 q0 = float4(float(wg & 0xFu), float((wg >> 4) & 0xFu), float((wg >> 8) & 0xFu), float((wg >> 12) & 0xFu));
                float4 q1 = float4(float((wg >> 16) & 0xFu), float((wg >> 20) & 0xFu), float((wg >> 24) & 0xFu), float((wg >> 28) & 0xFu));
                ag0 = fma(float(Sg0[g]), dot(q0, xv0) + dot(q1, xv1), fma(float(Bg0[g]), x_sum, ag0));

                uint32_t wu = Wu0[w_idx];
                float4 u0 = float4(float(wu & 0xFu), float((wu >> 4) & 0xFu), float((wu >> 8) & 0xFu), float((wu >> 12) & 0xFu));
                float4 u1 = float4(float((wu >> 16) & 0xFu), float((wu >> 20) & 0xFu), float((wu >> 24) & 0xFu), float((wu >> 28) & 0xFu));
                au0 = fma(float(Su0[g]), dot(u0, xv0) + dot(u1, xv1), fma(float(Bu0[g]), x_sum, au0));
            }
            if (v1) {
                uint32_t wg = Wg1[w_idx];
                float4 q0 = float4(float(wg & 0xFu), float((wg >> 4) & 0xFu), float((wg >> 8) & 0xFu), float((wg >> 12) & 0xFu));
                float4 q1 = float4(float((wg >> 16) & 0xFu), float((wg >> 20) & 0xFu), float((wg >> 24) & 0xFu), float((wg >> 28) & 0xFu));
                ag1 = fma(float(Sg1[g]), dot(q0, xv0) + dot(q1, xv1), fma(float(Bg1[g]), x_sum, ag1));

                uint32_t wu = Wu1[w_idx];
                float4 u0 = float4(float(wu & 0xFu), float((wu >> 4) & 0xFu), float((wu >> 8) & 0xFu), float((wu >> 12) & 0xFu));
                float4 u1 = float4(float((wu >> 16) & 0xFu), float((wu >> 20) & 0xFu), float((wu >> 24) & 0xFu), float((wu >> 28) & 0xFu));
                au1 = fma(float(Su1[g]), dot(u0, xv0) + dot(u1, xv1), fma(float(Bu1[g]), x_sum, au1));
            }
        }
    }

    ag0 = simd_sum(ag0); au0 = simd_sum(au0);
    if (lane == 0) out[r0] = bfloat((ag0 / (1.0f + exp(-ag0))) * au0);
    if (v1) {
        ag1 = simd_sum(ag1); au1 = simd_sum(au1);
        if (lane == 0) out[r1] = bfloat((ag1 / (1.0f + exp(-ag1))) * au1);
    }
}

// ============================================================================
// 5. General 4-bit Affine QMV + Optional Residual Add (bf16 out)
// Vectorized bfloat4 loads; 128 threads = 4 simdgroups, 1 row/sg = 4 rows/TG
// (640 TGs for N=2560 -> 32 TGs/core on 20-core M4 Pro for full memory saturation!)
// Handles: out_proj + res (K=4096), o_proj + res (K=4096), down_proj + res (K=9216)
// ============================================================================
kernel void qmv4_residual(
    device const bfloat*   x   [[buffer(0)]],
    device const uint32_t* W   [[buffer(1)]],
    device const bfloat*   S   [[buffer(2)]],
    device const bfloat*   B   [[buffer(3)]],
    device bfloat*         res [[buffer(4)]],
    constant QmvParams&    p   [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31;

    uint r0 = tg_id * 4 + sg;
    if (r0 >= p.N) return;

    uint sub_g = lane >> 3;
    uint w_in_g = lane & 7;

    device const uint32_t* W0 = W + uint64_t(r0) * p.packed_k;
    device const bfloat*   S0 = S + uint64_t(r0) * p.num_groups;
    device const bfloat*   B0 = B + uint64_t(r0) * p.num_groups;

    float a0 = 0.0f;

    for (uint gb = 0; gb < p.num_groups; gb += 4) {
        uint g = gb + sub_g;
        if (g < p.num_groups) {
            uint k_base = g * 64 + w_in_g * 8;
            float4 xv0 = float4(*(device const bfloat4*)(x + k_base));
            float4 xv1 = float4(*(device const bfloat4*)(x + k_base + 4));
            float x_sum = (xv0.x + xv0.y) + (xv0.z + xv0.w) + (xv1.x + xv1.y) + (xv1.z + xv1.w);

            uint w_idx = g * 8 + w_in_g;
            uint32_t w = W0[w_idx];
            float4 q0 = float4(float(w & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
            float4 q1 = float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float((w >> 28) & 0xFu));
            a0 = fma(float(S0[g]), dot(q0, xv0) + dot(q1, xv1), fma(float(B0[g]), x_sum, a0));
        }
    }

    a0 = simd_sum(a0);
    if (lane == 0) {
        res[r0] = bfloat(((p.add_res != 0) ? float(res[r0]) : 0.0f) + a0);
    }
}

// ============================================================================
// 6. LM Head Q4 QMV (bf16 x_norm -> float logits[vocab_size])
// Vectorized bfloat4 loads; 128 threads = 4 simdgroups, 4 rows/sg = 16 rows/TG!
// ============================================================================
kernel void qmv4_lm_head(
    device const bfloat*   x      [[buffer(0)]],
    device const uint32_t* W      [[buffer(1)]],
    device const bfloat*   S      [[buffer(2)]],
    device const bfloat*   B      [[buffer(3)]],
    device float*          logits [[buffer(4)]],
    constant QmvParams&    p      [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31;

    uint r0 = tg_id * 16 + sg * 4;
    if (r0 >= p.N) return;
    uint r1 = r0 + 1, r2 = r0 + 2, r3 = r0 + 3;
    bool v1 = r1 < p.N, v2 = r2 < p.N, v3 = r3 < p.N;

    uint sub_g = lane >> 3;
    uint w_in_g = lane & 7;

    device const uint32_t* W0 = W + uint64_t(r0) * p.packed_k;
    device const bfloat*   S0 = S + uint64_t(r0) * p.num_groups;
    device const bfloat*   B0 = B + uint64_t(r0) * p.num_groups;

    device const uint32_t* W1 = W + uint64_t(r1) * p.packed_k;
    device const bfloat*   S1 = S + uint64_t(r1) * p.num_groups;
    device const bfloat*   B1 = B + uint64_t(r1) * p.num_groups;

    device const uint32_t* W2 = W + uint64_t(r2) * p.packed_k;
    device const bfloat*   S2 = S + uint64_t(r2) * p.num_groups;
    device const bfloat*   B2 = B + uint64_t(r2) * p.num_groups;

    device const uint32_t* W3 = W + uint64_t(r3) * p.packed_k;
    device const bfloat*   S3 = S + uint64_t(r3) * p.num_groups;
    device const bfloat*   B3 = B + uint64_t(r3) * p.num_groups;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint gb = 0; gb < p.num_groups; gb += 4) {
        uint g = gb + sub_g;
        if (g < p.num_groups) {
            uint k_base = g * 64 + w_in_g * 8;
            float4 xv0 = float4(*(device const bfloat4*)(x + k_base));
            float4 xv1 = float4(*(device const bfloat4*)(x + k_base + 4));
            float x_sum = (xv0.x + xv0.y) + (xv0.z + xv0.w) + (xv1.x + xv1.y) + (xv1.z + xv1.w);

            uint w_idx = g * 8 + w_in_g;
            {
                uint32_t w = W0[w_idx];
                float4 q0 = float4(float(w & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
                float4 q1 = float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float((w >> 28) & 0xFu));
                a0 = fma(float(S0[g]), dot(q0, xv0) + dot(q1, xv1), fma(float(B0[g]), x_sum, a0));
            }
            if (v1) {
                uint32_t w = W1[w_idx];
                float4 q0 = float4(float(w & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
                float4 q1 = float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float((w >> 28) & 0xFu));
                a1 = fma(float(S1[g]), dot(q0, xv0) + dot(q1, xv1), fma(float(B1[g]), x_sum, a1));
            }
            if (v2) {
                uint32_t w = W2[w_idx];
                float4 q0 = float4(float(w & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
                float4 q1 = float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float((w >> 28) & 0xFu));
                a2 = fma(float(S2[g]), dot(q0, xv0) + dot(q1, xv1), fma(float(B2[g]), x_sum, a2));
            }
            if (v3) {
                uint32_t w = W3[w_idx];
                float4 q0 = float4(float(w & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
                float4 q1 = float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float((w >> 28) & 0xFu));
                a3 = fma(float(S3[g]), dot(q0, xv0) + dot(q1, xv1), fma(float(B3[g]), x_sum, a3));
            }
        }
    }

    a0 = simd_sum(a0); if (lane == 0) logits[r0] = a0;
    if (v1) { a1 = simd_sum(a1); if (lane == 0) logits[r1] = a1; }
    if (v2) { a2 = simd_sum(a2); if (lane == 0) logits[r2] = a2; }
    if (v3) { a3 = simd_sum(a3); if (lane == 0) logits[r3] = a3; }
}

// ============================================================================
// 7. Fused GDN Prep (IN-PLACE ring conv_state + Conv1d(k=4) + SiLU + L2-norm + beta/g)
// Grid: 64 threadgroups x 32 threads (2048 total; 64 heads of 128 dims each:
//   head 0..15  = Q (L2-norm * 1/sqrt(128))
//   head 16..31 = K (L2-norm)
//   head 32..63 = V (pass-through)
// Plus threadgroup 0 lanes 0..31 compute beta[32] & g[32].
// ============================================================================
kernel void fused_gdn_prep_inplace(
    device const bfloat*    proj       [[buffer(0)]], // [12352]: qkv(8192), z(4096), b(32), a(32)
    device bfloat*          conv_state [[buffer(1)]], // [3, 8192] ring buffer, mutated in-place!
    device const bfloat*    conv_w     [[buffer(2)]], // [8192, 4]
    device const float*     A_log      [[buffer(3)]], // [32]
    device const bfloat*    dt_bias    [[buffer(4)]], // [32]
    device bfloat*          q_out      [[buffer(5)]], // [2048]
    device bfloat*          k_out      [[buffer(6)]], // [2048]
    device bfloat*          v_out      [[buffer(7)]], // [4096]
    device float*           g_out      [[buffer(8)]], // [32]
    device float*           beta_out   [[buffer(9)]], // [32]
    constant GdnPrepParams& p          [[buffer(10)]],
    uint head_id [[threadgroup_position_in_grid]],
    uint lane    [[thread_index_in_threadgroup]]
) {
    // 1. Compute beta & g in head_id == 0 (32 threads = 32 V-heads)
    if (head_id == 0) {
        float b_val = float(proj[12288 + lane]);
        float a_val = float(proj[12320 + lane]);
        beta_out[lane] = 1.0f / (1.0f + exp(-b_val));
        float sp_in = a_val + float(dt_bias[lane]);
        float sp = (sp_in > 20.0f) ? sp_in : log(1.0f + exp(sp_in));
        g_out[lane] = exp(-exp(A_log[lane]) * sp);
    }

    // 2. Ring indices for conv_state [3, 8192]
    uint s0 = p.conv_pos;
    uint s1 = (s0 + 1 == 3) ? 0 : (s0 + 1);
    uint s2 = (s1 + 1 == 3) ? 0 : (s1 + 1);

    uint c_base = head_id * 128 + lane * 4;
    float y[4];
    float sq = 0.0f;

    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        uint c = c_base + j;
        float t0 = float(conv_state[s0 * 8192 + c]);
        float t1 = float(conv_state[s1 * 8192 + c]);
        float t2 = float(conv_state[s2 * 8192 + c]);
        float t3 = float(proj[c]);

        // Overwrite oldest slot in-place!
        conv_state[s0 * 8192 + c] = bfloat(t3);

        uint w_off = c * 4;
        float acc = t0 * float(conv_w[w_off + 0])
                  + t1 * float(conv_w[w_off + 1])
                  + t2 * float(conv_w[w_off + 2])
                  + t3 * float(conv_w[w_off + 3]);
        float v = acc / (1.0f + exp(-acc));
        y[j] = v;
        sq += v * v;
    }

    if (head_id < 16) {
        // Q head: L2 normalize * inv_scale (1 / sqrt(128))
        float inv = rsqrt(simd_sum(sq) + 1e-6f) * 0.08838834764831845f;
        uint out_base = head_id * 128 + lane * 4;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) q_out[out_base + j] = bfloat(y[j] * inv);
    } else if (head_id < 32) {
        // K head: L2 normalize
        float inv = rsqrt(simd_sum(sq) + 1e-6f);
        uint out_base = (head_id - 16) * 128 + lane * 4;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) k_out[out_base + j] = bfloat(y[j] * inv);
    } else {
        // V head: pass-through
        uint out_base = (head_id - 32) * 128 + lane * 4;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) v_out[out_base + j] = bfloat(y[j]);
    }
}

// ============================================================================
// 8. Fused GDN Recurrence (IN-PLACE state!) + RMSNormGated(out, z)
// Grid: 32 threadgroups (1 per V-head), 128 threads/TG (1 thread per Dv=0..127).
// Dual precision: fp32 state (`fused_gdn_step_norm_fp32`) & fp16 state (`fused_gdn_step_norm_fp16`).
// ============================================================================
template <typename StateT>
inline void gdn_step_norm_impl(
    device const bfloat* q,
    device const bfloat* k,
    device const bfloat* v,
    device const float*  g_buf,
    device const float*  beta_buf,
    device const bfloat* proj,       // z starts at offset 8192
    device const bfloat* norm_w,     // [128]
    device StateT*       state,      // [32, 128, 128] mutated IN-PLACE!
    device bfloat*       out,        // [4096]
    threadgroup float*   sh_q,
    threadgroup float*   sh_k,
    threadgroup float*   sh_partials,
    uint hv,
    uint dv
) {
    uint hk = hv >> 1; // GQA 2:1 (32 V-heads, 16 Q/K heads)
    sh_q[dv] = float(q[hk * 128 + dv]);
    sh_k[dv] = float(k[hk * 128 + dv]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g_val = g_buf[hv];
    float b_val = beta_buf[hv];
    float v_val = float(v[hv * 128 + dv]);

    device StateT* S_head = state + uint64_t(hv) * (128 * 128);

    // Pass 1: kv_mem = sum_{dk} (S[dk, dv] * g) * k[dk]
    float kv_mem = 0.0f;
    for (uint dk = 0; dk < 128; ++dk) {
        float s_val = float(S_head[dk * 128 + dv]) * g_val;
        kv_mem = fma(s_val, sh_k[dk], kv_mem);
    }

    float delta = (v_val - kv_mem) * b_val;

    // Pass 2: S[dk, dv] = S[dk, dv] * g + k[dk] * delta; y = sum_{dk} S_new * q[dk]
    float y_val = 0.0f;
    for (uint dk = 0; dk < 128; ++dk) {
        float s_new = fma(sh_k[dk], delta, float(S_head[dk * 128 + dv]) * g_val);
        S_head[dk * 128 + dv] = StateT(s_new);
        y_val = fma(s_new, sh_q[dk], y_val);
    }

    // Cooperative RMSNormGated over Dv=128 in SRAM!
    uint sg = dv >> 5;
    uint lane = dv & 31;
    float sq = simd_sum(y_val * y_val);
    if (lane == 0) sh_partials[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float tot = (lane < 4) ? sh_partials[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0) sh_partials[0] = rsqrt(tot / 128.0f + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y_norm = y_val * sh_partials[0] * float(norm_w[dv]);
    float z_val = float(proj[8192 + hv * 128 + dv]);
    float silu_z = z_val / (1.0f + exp(-z_val));
    out[hv * 128 + dv] = bfloat(y_norm * silu_z);
}

kernel void fused_gdn_step_norm_fp32(
    device const bfloat* q        [[buffer(0)]],
    device const bfloat* k        [[buffer(1)]],
    device const bfloat* v        [[buffer(2)]],
    device const float*  g_buf    [[buffer(3)]],
    device const float*  beta_buf [[buffer(4)]],
    device const bfloat* proj     [[buffer(5)]],
    device const bfloat* norm_w   [[buffer(6)]],
    device float*        state    [[buffer(7)]],
    device bfloat*       out      [[buffer(8)]],
    uint hv [[threadgroup_position_in_grid]],
    uint dv [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_q[128];
    threadgroup float sh_k[128];
    threadgroup float sh_partials[4];
    gdn_step_norm_impl<float>(q, k, v, g_buf, beta_buf, proj, norm_w, state, out, sh_q, sh_k, sh_partials, hv, dv);
}

kernel void fused_gdn_step_norm_fp16(
    device const bfloat* q        [[buffer(0)]],
    device const bfloat* k        [[buffer(1)]],
    device const bfloat* v        [[buffer(2)]],
    device const float*  g_buf    [[buffer(3)]],
    device const float*  beta_buf [[buffer(4)]],
    device const bfloat* proj     [[buffer(5)]],
    device const bfloat* norm_w   [[buffer(6)]],
    device half*         state    [[buffer(7)]],
    device bfloat*       out      [[buffer(8)]],
    uint hv [[threadgroup_position_in_grid]],
    uint dv [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_q[128];
    threadgroup float sh_k[128];
    threadgroup float sh_partials[4];
    gdn_step_norm_impl<half>(q, k, v, g_buf, beta_buf, proj, norm_w, state, out, sh_q, sh_k, sh_partials, hv, dv);
}

// ============================================================================
// 9. Fused Full-Attention Prep + In-Place Ring-Buffer KV Write (BF16 or Q8)
// Grid: 24 threadgroups x 32 threads (1 simdgroup per head):
//   tg 0..15  -> Q heads: q_norm + NeoX partial RoPE(pos_q) -> q_out[16, 256]
//   tg 16..19 -> K heads: k_norm (UNROTATED!) -> K_ring[kv_h, phys_slot, 256]
//   tg 20..23 -> V heads: direct copy/quantize -> V_ring[kv_h, phys_slot, 256]
// ============================================================================
kernel void fused_attn_prep_ring_bf16(
    device const bfloat*    proj    [[buffer(0)]], // [10240]: q_gate(8192), k(1024), v(1024)
    device const bfloat*    q_nw    [[buffer(1)]], // [256]
    device const bfloat*    k_nw    [[buffer(2)]], // [256]
    device const half*      cos_lut [[buffer(3)]], // [budget, 32]
    device const half*      sin_lut [[buffer(4)]], // [budget, 32]
    device bfloat*          q_out   [[buffer(5)]], // [16, 256]
    device bfloat*          K_ring  [[buffer(6)]], // [4, budget, 256]
    device bfloat*          V_ring  [[buffer(7)]], // [4, budget, 256]
    constant AttnPrepParams& p      [[buffer(8)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    uint d_base = lane * 8;

    if (tg < 16) {
        // Q head: interleaved [q(256), gate(256)] per head
        uint src = tg * 512 + d_base;
        float qv[8];
        float sq = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            float v = float(proj[src + j]);
            qv[j] = v;
            sq += v * v;
        }
        float inv = rsqrt(simd_sum(sq) / 256.0f + p.eps);
        #pragma unroll
        for (uint j = 0; j < 8; ++j) qv[j] = qv[j] * inv * float(q_nw[d_base + j]);

        // NeoX partial RoPE on dims [0..63] via 1-cycle simd_shuffle_xor(val, 4)
        uint lut_off = p.pos_q * 32 + (lane & 3) * 8;
        bool is_lo = (lane < 4);
        bool is_hi = (lane >= 4 && lane < 8);
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            float partner = simd_shuffle_xor(qv[j], 4);
            if (is_lo) {
                float c = float(cos_lut[lut_off + j]);
                float s = float(sin_lut[lut_off + j]);
                qv[j] = qv[j] * c - partner * s;
            } else if (is_hi) {
                float c = float(cos_lut[lut_off + j]);
                float s = float(sin_lut[lut_off + j]);
                qv[j] = qv[j] * c + partner * s;
            }
            q_out[tg * 256 + d_base + j] = bfloat(qv[j]);
        }
    } else if (tg < 20) {
        // K head: k_norm ONLY (unrotated!) -> K_ring[kv_h, phys_slot, 0..255]
        uint kv_h = tg - 16;
        uint src = 8192 + kv_h * 256 + d_base;
        float kv[8];
        float sq = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            float v = float(proj[src + j]);
            kv[j] = v;
            sq += v * v;
        }
        float inv = rsqrt(simd_sum(sq) / 256.0f + p.eps);
        uint dst = (kv_h * p.budget + p.phys_slot) * 256 + d_base;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            K_ring[dst + j] = bfloat(kv[j] * inv * float(k_nw[d_base + j]));
        }
    } else {
        // V head -> V_ring[kv_h, phys_slot, 0..255]
        uint kv_h = tg - 20;
        uint src = 9216 + kv_h * 256 + d_base;
        uint dst = (kv_h * p.budget + p.phys_slot) * 256 + d_base;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            V_ring[dst + j] = proj[src + j];
        }
    }
}

kernel void fused_attn_prep_ring_q8(
    device const bfloat*    proj    [[buffer(0)]],
    device const bfloat*    q_nw    [[buffer(1)]],
    device const bfloat*    k_nw    [[buffer(2)]],
    device const half*      cos_lut [[buffer(3)]],
    device const half*      sin_lut [[buffer(4)]],
    device bfloat*          q_out   [[buffer(5)]],
    device char*            K_q     [[buffer(6)]], // [4, budget, 256] int8
    device half*            K_s     [[buffer(7)]], // [4, budget, 8]   fp16 scale (group=32)
    device char*            V_q     [[buffer(8)]], // [4, budget, 256] int8
    device half*            V_s     [[buffer(9)]], // [4, budget, 8]   fp16 scale (group=32)
    constant AttnPrepParams& p      [[buffer(10)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    uint d_base = lane * 8;
    uint grp = lane >> 2; // 8 groups of 32 dims (4 lanes per group)

    if (tg < 16) {
        uint src = tg * 512 + d_base;
        float qv[8];
        float sq = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            float v = float(proj[src + j]);
            qv[j] = v;
            sq += v * v;
        }
        float inv = rsqrt(simd_sum(sq) / 256.0f + p.eps);
        #pragma unroll
        for (uint j = 0; j < 8; ++j) qv[j] = qv[j] * inv * float(q_nw[d_base + j]);

        uint lut_off = p.pos_q * 32 + (lane & 3) * 8;
        bool is_lo = (lane < 4);
        bool is_hi = (lane >= 4 && lane < 8);
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            float partner = simd_shuffle_xor(qv[j], 4);
            if (is_lo) {
                float c = float(cos_lut[lut_off + j]);
                float s = float(sin_lut[lut_off + j]);
                qv[j] = qv[j] * c - partner * s;
            } else if (is_hi) {
                float c = float(cos_lut[lut_off + j]);
                float s = float(sin_lut[lut_off + j]);
                qv[j] = qv[j] * c + partner * s;
            }
            q_out[tg * 256 + d_base + j] = bfloat(qv[j]);
        }
    } else if (tg < 20) {
        uint kv_h = tg - 16;
        uint src = 8192 + kv_h * 256 + d_base;
        float kv[8];
        float sq = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            float v = float(proj[src + j]);
            kv[j] = v;
            sq += v * v;
        }
        float inv = rsqrt(simd_sum(sq) / 256.0f + p.eps);
        float amax = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            kv[j] = kv[j] * inv * float(k_nw[d_base + j]);
            amax = max(amax, fabs(kv[j]));
        }
        // Max across 4 lanes in the 32-dim group
        amax = max(amax, simd_shuffle_xor(amax, 1));
        amax = max(amax, simd_shuffle_xor(amax, 2));
        float sc = max(amax / 127.0f, 1e-7f);
        float inv_sc = 1.0f / sc;

        uint slot_base = kv_h * p.budget + p.phys_slot;
        if ((lane & 3) == 0) K_s[slot_base * 8 + grp] = half(sc);
        uint dst = slot_base * 256 + d_base;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            K_q[dst + j] = char(clamp(rint(kv[j] * inv_sc), -127.0f, 127.0f));
        }
    } else {
        uint kv_h = tg - 20;
        uint src = 9216 + kv_h * 256 + d_base;
        float vv[8];
        float amax = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            float v = float(proj[src + j]);
            vv[j] = v;
            amax = max(amax, fabs(v));
        }
        amax = max(amax, simd_shuffle_xor(amax, 1));
        amax = max(amax, simd_shuffle_xor(amax, 2));
        float sc = max(amax / 127.0f, 1e-7f);
        float inv_sc = 1.0f / sc;

        uint slot_base = kv_h * p.budget + p.phys_slot;
        if ((lane & 3) == 0) V_s[slot_base * 8 + grp] = half(sc);
        uint dst = slot_base * 256 + d_base;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            V_q[dst + j] = char(clamp(rint(vv[j] * inv_sc), -127.0f, 127.0f));
        }
    }
}

// ============================================================================
// 10. Ring-Buffer GQA-4 SDPA Pass 1 (BF16 & Q8) + Pass 2 Fused Sigmoid Gate!
// Occupancy-tuned v3: 2 Q heads/simdgroup, 8 elems/lane, 1-cycle simd_shuffle_xor RoPE.
// Grid Pass 1: (num_splits, 4 kv_heads) x (32 lanes, 2 simdgroups)
// ============================================================================
kernel void ring_sdpa_bf16_p1(
    device const bfloat*  Q        [[buffer(0)]], // [16, 256]
    device const bfloat*  K_ring   [[buffer(1)]], // [4, budget, 256]
    device const bfloat*  V_ring   [[buffer(2)]], // [4, budget, 256]
    device const half*    cos_lut  [[buffer(3)]], // [budget, 32]
    device const half*    sin_lut  [[buffer(4)]], // [budget, 32]
    device float*         part_o   [[buffer(5)]], // [16, num_splits, 256]
    device float*         part_m   [[buffer(6)]], // [16, num_splits]
    device float*         part_l   [[buffer(7)]], // [16, num_splits]
    constant SdpaParams&  p        [[buffer(8)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]]
) {
    const uint split_id = tgp.x;
    const uint kv_h     = tgp.y;
    const uint lane     = tid2.x;
    const uint sg       = tid2.y; // 0 -> q_h = kv_h*4 + {0,1}, 1 -> {2,3}

    const uint q_h0 = kv_h * 4 + sg * 2;
    const uint q_h1 = q_h0 + 1;
    const uint d_base = lane * 8;
    const float sc_log2 = p.scale * 1.4426950408889634f; // scale / ln(2)

    float q0[8], q1[8];
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        q0[j] = float(Q[q_h0 * 256 + d_base + j]) * sc_log2;
        q1[j] = float(Q[q_h1 * 256 + d_base + j]) * sc_log2;
    }

    const uint chunk = (p.length + p.num_splits - 1) / p.num_splits;
    const uint t_start = split_id * chunk;
    const uint t_end   = min(t_start + chunk, p.length);

    float o0[8] = {0,0,0,0,0,0,0,0};
    float o1[8] = {0,0,0,0,0,0,0,0};
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    const uint kv_base = kv_h * p.budget;
    const uint win_len = p.budget - p.keep;
    const bool is_lo = (lane < 4);
    const bool is_hi = (lane >= 4 && lane < 8);
    const uint lut_lane_off = (lane & 3) * 8;

    for (uint t = t_start; t < t_end; ++t) {
        uint phys;
        if (t < p.keep) {
            phys = t;
        } else {
            uint off = t - p.keep;
            uint p_raw = p.ring_start + off;
            phys = (p_raw >= p.budget) ? (p_raw - win_len) : p_raw;
        }

        device const bfloat* kp = K_ring + (kv_base + phys) * 256 + d_base;
        float4 kv0 = float4(*(device const bfloat4*)(kp));
        float4 kv1 = float4(*(device const bfloat4*)(kp + 4));
        float k[8] = { kv0.x, kv0.y, kv0.z, kv0.w, kv1.x, kv1.y, kv1.z, kv1.w };

        // On-the-fly NeoX partial RoPE on dims [0..63]
        uint lut_off = t * 32 + lut_lane_off;
        if (lane < 8) {
            half4 hc0 = *(device const half4*)(cos_lut + lut_off);
            half4 hc1 = *(device const half4*)(cos_lut + lut_off + 4);
            half4 hs0 = *(device const half4*)(sin_lut + lut_off);
            half4 hs1 = *(device const half4*)(sin_lut + lut_off + 4);
            float c[8] = { float(hc0.x), float(hc0.y), float(hc0.z), float(hc0.w),
                           float(hc1.x), float(hc1.y), float(hc1.z), float(hc1.w) };
            float s[8] = { float(hs0.x), float(hs0.y), float(hs0.z), float(hs0.w),
                           float(hs1.x), float(hs1.y), float(hs1.z), float(hs1.w) };
            #pragma unroll
            for (uint j = 0; j < 8; ++j) {
                float partner = simd_shuffle_xor(k[j], 4);
                k[j] = is_lo ? (k[j] * c[j] - partner * s[j]) : (k[j] * c[j] + partner * s[j]);
            }
        }

        float dot0 = 0.0f, dot1 = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            dot0 = fma(q0[j], k[j], dot0);
            dot1 = fma(q1[j], k[j], dot1);
        }
        float s0 = simd_sum(dot0);
        float s1 = simd_sum(dot1);

        float nm0 = max(m0, s0);
        float alpha0 = exp2(m0 - nm0);
        float p0 = exp2(s0 - nm0);
        l0 = l0 * alpha0 + p0;
        m0 = nm0;

        float nm1 = max(m1, s1);
        float alpha1 = exp2(m1 - nm1);
        float p1 = exp2(s1 - nm1);
        l1 = l1 * alpha1 + p1;
        m1 = nm1;

        device const bfloat* vp = V_ring + (kv_base + phys) * 256 + d_base;
        float4 vv0 = float4(*(device const bfloat4*)(vp));
        float4 vv1 = float4(*(device const bfloat4*)(vp + 4));
        o0[0] = fma(p0, vv0.x, o0[0] * alpha0); o1[0] = fma(p1, vv0.x, o1[0] * alpha1);
        o0[1] = fma(p0, vv0.y, o0[1] * alpha0); o1[1] = fma(p1, vv0.y, o1[1] * alpha1);
        o0[2] = fma(p0, vv0.z, o0[2] * alpha0); o1[2] = fma(p1, vv0.z, o1[2] * alpha1);
        o0[3] = fma(p0, vv0.w, o0[3] * alpha0); o1[3] = fma(p1, vv0.w, o1[3] * alpha1);
        o0[4] = fma(p0, vv1.x, o0[4] * alpha0); o1[4] = fma(p1, vv1.x, o1[4] * alpha1);
        o0[5] = fma(p0, vv1.y, o0[5] * alpha0); o1[5] = fma(p1, vv1.y, o1[5] * alpha1);
        o0[6] = fma(p0, vv1.z, o0[6] * alpha0); o1[6] = fma(p1, vv1.z, o1[6] * alpha1);
        o0[7] = fma(p0, vv1.w, o0[7] * alpha0); o1[7] = fma(p1, vv1.w, o1[7] * alpha1);
    }

    uint out0 = (q_h0 * p.num_splits + split_id) * 256 + d_base;
    uint out1 = (q_h1 * p.num_splits + split_id) * 256 + d_base;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        part_o[out0 + j] = o0[j];
        part_o[out1 + j] = o1[j];
    }
    if (lane == 0) {
        part_m[q_h0 * p.num_splits + split_id] = m0;
        part_l[q_h0 * p.num_splits + split_id] = l0;
        part_m[q_h1 * p.num_splits + split_id] = m1;
        part_l[q_h1 * p.num_splits + split_id] = l1;
    }
}

kernel void ring_sdpa_q8_p1(
    device const bfloat*  Q        [[buffer(0)]],
    device const char*    K_q      [[buffer(1)]],
    device const half*    K_s      [[buffer(2)]],
    device const char*    V_q      [[buffer(3)]],
    device const half*    V_s      [[buffer(4)]],
    device const half*    cos_lut  [[buffer(5)]],
    device const half*    sin_lut  [[buffer(6)]],
    device float*         part_o   [[buffer(7)]],
    device float*         part_m   [[buffer(8)]],
    device float*         part_l   [[buffer(9)]],
    constant SdpaParams&  p        [[buffer(10)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]]
) {
    const uint split_id = tgp.x;
    const uint kv_h     = tgp.y;
    const uint lane     = tid2.x;
    const uint sg       = tid2.y;

    const uint q_h0 = kv_h * 4 + sg * 2;
    const uint q_h1 = q_h0 + 1;
    const uint d_base = lane * 8;
    const uint grp = lane >> 2;
    const float sc_log2 = p.scale * 1.4426950408889634f;

    float q0[8], q1[8];
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        q0[j] = float(Q[q_h0 * 256 + d_base + j]) * sc_log2;
        q1[j] = float(Q[q_h1 * 256 + d_base + j]) * sc_log2;
    }

    const uint chunk = (p.length + p.num_splits - 1) / p.num_splits;
    const uint t_start = split_id * chunk;
    const uint t_end   = min(t_start + chunk, p.length);

    float o0[8] = {0,0,0,0,0,0,0,0};
    float o1[8] = {0,0,0,0,0,0,0,0};
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    const uint kv_base = kv_h * p.budget;
    const uint win_len = p.budget - p.keep;
    const bool is_lo = (lane < 4);
    const bool is_hi = (lane >= 4 && lane < 8);
    const uint lut_lane_off = (lane & 3) * 8;

    for (uint t = t_start; t < t_end; ++t) {
        uint phys;
        if (t < p.keep) {
            phys = t;
        } else {
            uint off = t - p.keep;
            uint p_raw = p.ring_start + off;
            phys = (p_raw >= p.budget) ? (p_raw - win_len) : p_raw;
        }

        uint slot_base = kv_base + phys;
        float ks = float(K_s[slot_base * 8 + grp]);
        device const char* kp = K_q + slot_base * 256 + d_base;
        float4 kv0 = float4(*(device const char4*)(kp)) * ks;
        float4 kv1 = float4(*(device const char4*)(kp + 4)) * ks;
        float k[8] = { kv0.x, kv0.y, kv0.z, kv0.w, kv1.x, kv1.y, kv1.z, kv1.w };

        uint lut_off = t * 32 + lut_lane_off;
        if (lane < 8) {
            half4 hc0 = *(device const half4*)(cos_lut + lut_off);
            half4 hc1 = *(device const half4*)(cos_lut + lut_off + 4);
            half4 hs0 = *(device const half4*)(sin_lut + lut_off);
            half4 hs1 = *(device const half4*)(sin_lut + lut_off + 4);
            float c[8] = { float(hc0.x), float(hc0.y), float(hc0.z), float(hc0.w),
                           float(hc1.x), float(hc1.y), float(hc1.z), float(hc1.w) };
            float s[8] = { float(hs0.x), float(hs0.y), float(hs0.z), float(hs0.w),
                           float(hs1.x), float(hs1.y), float(hs1.z), float(hs1.w) };
            #pragma unroll
            for (uint j = 0; j < 8; ++j) {
                float partner = simd_shuffle_xor(k[j], 4);
                k[j] = is_lo ? (k[j] * c[j] - partner * s[j]) : (k[j] * c[j] + partner * s[j]);
            }
        }

        float dot0 = 0.0f, dot1 = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            dot0 = fma(q0[j], k[j], dot0);
            dot1 = fma(q1[j], k[j], dot1);
        }
        float s0 = simd_sum(dot0);
        float s1 = simd_sum(dot1);

        float nm0 = max(m0, s0);
        float alpha0 = exp2(m0 - nm0);
        float p0 = exp2(s0 - nm0);
        l0 = l0 * alpha0 + p0;
        m0 = nm0;

        float nm1 = max(m1, s1);
        float alpha1 = exp2(m1 - nm1);
        float p1 = exp2(s1 - nm1);
        l1 = l1 * alpha1 + p1;
        m1 = nm1;

        float vs = float(V_s[slot_base * 8 + grp]);
        float p0s = p0 * vs, p1s = p1 * vs;
        device const char* vp = V_q + slot_base * 256 + d_base;
        float4 vv0 = float4(*(device const char4*)(vp));
        float4 vv1 = float4(*(device const char4*)(vp + 4));
        o0[0] = fma(p0s, vv0.x, o0[0] * alpha0); o1[0] = fma(p1s, vv0.x, o1[0] * alpha1);
        o0[1] = fma(p0s, vv0.y, o0[1] * alpha0); o1[1] = fma(p1s, vv0.y, o1[1] * alpha1);
        o0[2] = fma(p0s, vv0.z, o0[2] * alpha0); o1[2] = fma(p1s, vv0.z, o1[2] * alpha1);
        o0[3] = fma(p0s, vv0.w, o0[3] * alpha0); o1[3] = fma(p1s, vv0.w, o1[3] * alpha1);
        o0[4] = fma(p0s, vv1.x, o0[4] * alpha0); o1[4] = fma(p1s, vv1.x, o1[4] * alpha1);
        o0[5] = fma(p0s, vv1.y, o0[5] * alpha0); o1[5] = fma(p1s, vv1.y, o1[5] * alpha1);
        o0[6] = fma(p0s, vv1.z, o0[6] * alpha0); o1[6] = fma(p1s, vv1.z, o1[6] * alpha1);
        o0[7] = fma(p0s, vv1.w, o0[7] * alpha0); o1[7] = fma(p1s, vv1.w, o1[7] * alpha1);
    }

    uint out0 = (q_h0 * p.num_splits + split_id) * 256 + d_base;
    uint out1 = (q_h1 * p.num_splits + split_id) * 256 + d_base;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        part_o[out0 + j] = o0[j];
        part_o[out1 + j] = o1[j];
    }
    if (lane == 0) {
        part_m[q_h0 * p.num_splits + split_id] = m0;
        part_l[q_h0 * p.num_splits + split_id] = l0;
        part_m[q_h1 * p.num_splits + split_id] = m1;
        part_l[q_h1 * p.num_splits + split_id] = l1;
    }
}

// Pass 2: Reduce FlashDecoding splits + FUSED `* sigmoid(gate)` epilogue!
// Grid: 16 threadgroups (1 per Q head) x 256 threads (1 per head_dim).
kernel void ring_sdpa_p2_sigmoid_gate(
    device const float*  part_o [[buffer(0)]], // [16, num_splits, 256]
    device const float*  part_m [[buffer(1)]], // [16, num_splits]
    device const float*  part_l [[buffer(2)]], // [16, num_splits]
    device const bfloat* proj   [[buffer(3)]], // gate for head h is at proj[h * 512 + 256 + d]
    device bfloat*       out    [[buffer(4)]], // [16 * 256]
    constant SdpaParams& p      [[buffer(5)]],
    uint h [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    float g_max = -INFINITY;
    for (uint s = 0; s < p.num_splits; ++s) {
        g_max = max(g_max, part_m[h * p.num_splits + s]);
    }
    float denom = 0.0f;
    float acc = 0.0f;
    for (uint s = 0; s < p.num_splits; ++s) {
        float l = part_l[h * p.num_splits + s];
        if (l > 0.0f) {
            float w = exp2(part_m[h * p.num_splits + s] - g_max);
            denom += l * w;
            acc += part_o[(h * p.num_splits + s) * 256 + d] * w;
        }
    }
    float attn = (denom > 0.0f) ? (acc / denom) : 0.0f;
    float gate = float(proj[h * 512 + 256 + d]);
    float sig = 1.0f / (1.0f + exp(-gate));
    out[h * 256 + d] = bfloat(attn * sig);
}

// ============================================================================
// 11. 2-Stage GPU Argmax (avoids copying 1 MB logits back to CPU)
// ============================================================================
kernel void argmax_stage1(
    device const float*   logits   [[buffer(0)]],
    device float*         blk_vals [[buffer(1)]],
    device uint32_t*      blk_idxs [[buffer(2)]],
    constant ArgmaxParams& p       [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float    sh_v[256];
    threadgroup uint32_t sh_i[256];

    float best_v = -INFINITY;
    uint32_t best_i = 0;
    uint stride = p.num_blocks * 256;
    for (uint idx = tg_id * 256 + tid; idx < p.vocab_size; idx += stride) {
        float v = logits[idx];
        if (v > best_v) {
            best_v = v;
            best_i = idx;
        }
    }
    sh_v[tid] = best_v;
    sh_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sh_v[tid + s] > sh_v[tid]) {
                sh_v[tid] = sh_v[tid + s];
                sh_i[tid] = sh_i[tid + s];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        blk_vals[tg_id] = sh_v[0];
        blk_idxs[tg_id] = sh_i[0];
    }
}

kernel void argmax_stage2(
    device const float*    blk_vals [[buffer(0)]],
    device const uint32_t* blk_idxs [[buffer(1)]],
    device uint32_t*       out_tok  [[buffer(2)]],
    constant ArgmaxParams& p        [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float    sh_v[256];
    threadgroup uint32_t sh_i[256];

    if (tid < p.num_blocks) {
        sh_v[tid] = blk_vals[tid];
        sh_i[tid] = blk_idxs[tid];
    } else {
        sh_v[tid] = -INFINITY;
        sh_i[tid] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sh_v[tid + s] > sh_v[tid]) {
                sh_v[tid] = sh_v[tid + s];
                sh_i[tid] = sh_i[tid + s];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        out_tok[0] = sh_i[0];
    }
}
"""#
}
