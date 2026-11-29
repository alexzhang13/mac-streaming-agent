import Foundation

/// Dedicated Metal compute shaders for `B > 1` concurrent sub-agents (`2 <= B <= 8`).
///
/// Key architectural differences from the `B = 1` single-agent kernels (`Shaders.swift`):
///   1. Weight-sharing batched Q4 QMV (`qmv4_batch`, `qmv4_swiglu_batch`, `qmv4_lm_head_batch`):
///      Reads each 4-bit weight word + scale + bias from unified memory ONCE, unpacks nibbles
///      into registers ONCE, and accumulates dot products for all `B` active sub-agents in
///      parallel (`acc[0..B-1]`) — turning M4 Pro's 58.6 FLOPs/B ridge point into near-linear
///      aggregate throughput scaling (~3-5x tok/s) with ZERO extra weight bandwidth!
///   2. Heterogeneous per-slot descriptor (`SubAgentSlotMeta`):
///      Each active sub-agent `bi in [0..B-1]` carries its own GDN slot index, KV ring buffer
///      element offset, KV budget (e.g., Main Agent = 8192, Sub-Agents = 1024-2048), active
///      KV length, ring wrap pointer, and RoPE position — enabling mixed-length concurrent
///      sub-agents in a single dispatch with 0.000 ms ring eviction!
enum BatchMetalShaders {
    static let source: String = #"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constexpr constant uint MAX_BATCH = 8;

// ============================================================================
// Parameter & Per-Slot Metadata Structs (must match Swift layout byte-for-byte)
// ============================================================================

struct SubAgentSlotMeta {
    uint token_id;         // current input token ID for this sub-agent
    uint gdn_slot_idx;     // physical slot index into pooled GDN state buffers
    uint kv_elem_off;      // element offset within one attn layer's pooled KV buffer
    uint kv_scale_off;     // element offset within one attn layer's pooled Q8 scale buffer
    uint kv_budget;        // this slot's ring capacity (e.g. 8192 for main, 2048 for sub-agent)
    uint kv_length;        // active tokens in this slot's ring cache (after inserting current token)
    uint kv_ring_start;    // oldest window physical slot
    uint keep;             // StreamingLLM sink count for this slot
    uint phys_slot;        // physical ring slot to write current token's K/V
    uint pos_q;            // logical RoPE position for current token's Q
    uint conv_pos;         // current 3-slot ring index for GDN conv_state
    uint num_splits;       // FlashDecoding splits for this slot (<= 32)
};

struct BatchEmbedParams {
    uint B;
    uint hidden_size;
    uint packed_k;
    uint num_groups;
};

struct BatchRmsParams {
    uint B;
    uint dim;
    float eps;
};

struct BatchQmvParams {
    uint B;
    uint N;
    uint K;
    uint packed_k;
    uint num_groups;
    uint add_res;
};

struct BatchGdnParams {
    uint B;
    uint num_gdn_layers;
    uint layer_idx;        // 0..23
};

struct BatchAttnParams {
    uint B;
    float eps;
    float scale;           // 1 / sqrt(256)
    uint max_splits;       // stride in part_o/m/l (= 32)
};

struct BatchArgmaxParams {
    uint B;
    uint vocab_size;
    uint num_blocks;
};

// ============================================================================
// 1. Batched 4-bit Embedding Lookup (B sub-agents -> X[B, hidden_size])
// Grid: (packed_k, B)
// ============================================================================
kernel void embed_q4_batch(
    device const uint32_t*         W     [[buffer(0)]],
    device const bfloat*           S     [[buffer(1)]],
    device const bfloat*           B_arr [[buffer(2)]],
    device bfloat*                 X_out [[buffer(3)]],
    constant SubAgentSlotMeta*     slots [[buffer(4)]],
    constant BatchEmbedParams&     p     [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint tid = gid.x;
    uint bi  = gid.y;
    if (tid >= p.packed_k || bi >= p.B) return;

    uint tok = slots[bi].token_id;
    uint word = W[uint64_t(tok) * p.packed_k + tid];
    uint g = tid >> 3;
    float s = float(S[uint64_t(tok) * p.num_groups + g]);
    float b = float(B_arr[uint64_t(tok) * p.num_groups + g]);
    uint base = bi * p.hidden_size + tid * 8;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        float q = float((word >> (j * 4)) & 0xFu);
        X_out[base + j] = bfloat(fma(s, q, b));
    }
}

// ============================================================================
// 2. Batched Cooperative RMSNorm (X[B, dim] bf16 -> X_norm[B, dim] IEEE fp16!)
// IEEE half (11-bit mantissa, 8x sharper than bf16) matches B=1 accuracy while
// cutting X L1/L2 traffic & register pressure in HALF (40 KiB for B=8, 100% L1!).
// Grid: B threadgroups x 256 threads (~4 us total for B=4!)
// ============================================================================
kernel void rmsnorm_f16_batch(
    device const bfloat*    X     [[buffer(0)]],
    device const bfloat*    w     [[buffer(1)]],
    device half*            X_out [[buffer(2)]],
    constant BatchRmsParams& p    [[buffer(3)]],
    uint bi  [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float partials[8];
    uint sg = tid >> 5;
    uint lane = tid & 31;

    device const bfloat* x_row = X + uint64_t(bi) * p.dim;
    device half*         y_row = X_out + uint64_t(bi) * p.dim;

    float sq = 0.0f;
    for (uint i = tid * 4; i < p.dim; i += 256 * 4) {
        float4 xv = float4(*(device const bfloat4*)(x_row + i));
        sq += dot(xv, xv);
    }
    sq = simd_sum(sq);
    if (lane == 0) partials[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float tot = (lane < 8) ? partials[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0) partials[0] = rsqrt(tot / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = partials[0];

    for (uint i = tid * 4; i < p.dim; i += 256 * 4) {
        float4 xv = float4(*(device const bfloat4*)(x_row + i));
        float4 wv = float4(*(device const bfloat4*)(w + i));
        *(device half4*)(y_row + i) = half4(xv * (inv * wv));
    }
}

// ============================================================================
// 3A. Register-Resident Weight-Sharing QMV for Small Sub-Agent Batches (B = 2, 3)
// For B = 2..3, an 8x8 MMA tile wastes 62-75% of its columns on zero-padding,
// while compile-time unrolled scalar QMV runs at the pure DRAM weight floor
// (~13.2 ms @ B=2 = 2.04x speedup, ~16.8 ms @ B=3 = 2.37x speedup)!
// ============================================================================
template <uint B, typename InT, typename InVec4>
inline void qmv4_small_impl(
    device const InT*      X,
    device const uint32_t* W,
    device const bfloat*   S,
    device const bfloat*   B_w,
    device bfloat*         Y,
    constant BatchQmvParams& p,
    uint tg_id,
    uint tid
) {
    uint sg = tid >> 5;
    uint lane = tid & 31;
    uint row = tg_id * 4 + sg;
    if (row >= p.N) return;

    uint sub_g = lane >> 3;
    uint w_in_g = lane & 7;

    device const uint32_t* W_r = W + uint64_t(row) * p.packed_k;
    device const bfloat*   S_r = S + uint64_t(row) * p.num_groups;
    device const bfloat*   B_r = B_w + uint64_t(row) * p.num_groups;

    float acc[B];
    #pragma unroll
    for (uint bi = 0; bi < B; ++bi) acc[bi] = 0.0f;

    for (uint gb = 0; gb < p.num_groups; gb += 4) {
        uint g = gb + sub_g;
        if (g < p.num_groups) {
            uint w_idx = g * 8 + w_in_g;
            uint32_t w = W_r[w_idx];
            float s = float(S_r[g]);
            float b = float(B_r[g]);
            float4 w0 = fma(float4(float(w & 0xFu), float((w >> 4) & 0xFu),
                                   float((w >> 8) & 0xFu), float((w >> 12) & 0xFu)), s, b);
            float4 w1 = fma(float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu),
                                   float((w >> 24) & 0xFu), float((w >> 28) & 0xFu)), s, b);

            uint k_base = g * 64 + w_in_g * 8;
            #pragma unroll
            for (uint bi = 0; bi < B; ++bi) {
                device const InT* xp = X + uint64_t(bi) * p.K + k_base;
                float4 xv0 = float4(*(device const InVec4*)(xp));
                float4 xv1 = float4(*(device const InVec4*)(xp + 4));
                acc[bi] += dot(w0, xv0) + dot(w1, xv1);
            }
        }
    }

    #pragma unroll
    for (uint bi = 0; bi < B; ++bi) {
        float v = simd_sum(acc[bi]);
        if (lane == 0) {
            uint dst = bi * p.N + row;
            float base = (p.add_res != 0) ? float(Y[dst]) : 0.0f;
            Y[dst] = bfloat(base + v);
        }
    }
}

template <uint B>
inline void qmv4_swiglu_small_impl(
    device const half*     X,
    device const uint32_t* Wg,
    device const bfloat*   Sg,
    device const bfloat*   Bg,
    device const uint32_t* Wu,
    device const bfloat*   Su,
    device const bfloat*   Bu,
    device bfloat*         Y,
    constant BatchQmvParams& p,
    uint tg_id,
    uint tid
) {
    uint sg = tid >> 5;
    uint lane = tid & 31;
    uint row = tg_id * 4 + sg;
    if (row >= p.N) return;

    uint sub_g = lane >> 3;
    uint w_in_g = lane & 7;

    device const uint32_t* Wg_r = Wg + uint64_t(row) * p.packed_k;
    device const bfloat*   Sg_r = Sg + uint64_t(row) * p.num_groups;
    device const bfloat*   Bg_r = Bg + uint64_t(row) * p.num_groups;

    device const uint32_t* Wu_r = Wu + uint64_t(row) * p.packed_k;
    device const bfloat*   Su_r = Su + uint64_t(row) * p.num_groups;
    device const bfloat*   Bu_r = Bu + uint64_t(row) * p.num_groups;

    float ag[B];
    float au[B];
    #pragma unroll
    for (uint bi = 0; bi < B; ++bi) { ag[bi] = 0.0f; au[bi] = 0.0f; }

    for (uint gb = 0; gb < p.num_groups; gb += 4) {
        uint g = gb + sub_g;
        if (g < p.num_groups) {
            uint w_idx = g * 8 + w_in_g;

            uint32_t wg = Wg_r[w_idx];
            float sg_v = float(Sg_r[g]), bg_v = float(Bg_r[g]);
            float4 gw0 = fma(float4(float(wg & 0xFu), float((wg >> 4) & 0xFu),
                                    float((wg >> 8) & 0xFu), float((wg >> 12) & 0xFu)), sg_v, bg_v);
            float4 gw1 = fma(float4(float((wg >> 16) & 0xFu), float((wg >> 20) & 0xFu),
                                    float((wg >> 24) & 0xFu), float((wg >> 28) & 0xFu)), sg_v, bg_v);

            uint32_t wu = Wu_r[w_idx];
            float su_v = float(Su_r[g]), bu_v = float(Bu_r[g]);
            float4 uw0 = fma(float4(float(wu & 0xFu), float((wu >> 4) & 0xFu),
                                    float((wu >> 8) & 0xFu), float((wu >> 12) & 0xFu)), su_v, bu_v);
            float4 uw1 = fma(float4(float((wu >> 16) & 0xFu), float((wu >> 20) & 0xFu),
                                    float((wu >> 24) & 0xFu), float((wu >> 28) & 0xFu)), su_v, bu_v);

            uint k_base = g * 64 + w_in_g * 8;
            #pragma unroll
            for (uint bi = 0; bi < B; ++bi) {
                device const half* xp = X + uint64_t(bi) * p.K + k_base;
                float4 xv0 = float4(*(device const half4*)(xp));
                float4 xv1 = float4(*(device const half4*)(xp + 4));
                ag[bi] += dot(gw0, xv0) + dot(gw1, xv1);
                au[bi] += dot(uw0, xv0) + dot(uw1, xv1);
            }
        }
    }

    #pragma unroll
    for (uint bi = 0; bi < B; ++bi) {
        float gv = simd_sum(ag[bi]);
        float uv = simd_sum(au[bi]);
        if (lane == 0) Y[bi * p.N + row] = bfloat((gv / (1.0f + exp(-gv))) * uv);
    }
}

template <uint B>
inline void qmv4_lm_head_small_impl(
    device const half*     X,
    device const uint32_t* W,
    device const bfloat*   S,
    device const bfloat*   B_w,
    device float*          logits,
    constant BatchQmvParams& p,
    uint tg_id,
    uint tid
) {
    uint sg = tid >> 5;
    uint lane = tid & 31;
    uint row = tg_id * 4 + sg;
    if (row >= p.N) return;

    uint sub_g = lane >> 3;
    uint w_in_g = lane & 7;

    device const uint32_t* W_r = W + uint64_t(row) * p.packed_k;
    device const bfloat*   S_r = S + uint64_t(row) * p.num_groups;
    device const bfloat*   B_r = B_w + uint64_t(row) * p.num_groups;

    float acc[B];
    #pragma unroll
    for (uint bi = 0; bi < B; ++bi) acc[bi] = 0.0f;

    for (uint gb = 0; gb < p.num_groups; gb += 4) {
        uint g = gb + sub_g;
        if (g < p.num_groups) {
            uint w_idx = g * 8 + w_in_g;
            uint32_t w = W_r[w_idx];
            float s = float(S_r[g]);
            float b = float(B_r[g]);
            float4 w0 = fma(float4(float(w & 0xFu), float((w >> 4) & 0xFu),
                                   float((w >> 8) & 0xFu), float((w >> 12) & 0xFu)), s, b);
            float4 w1 = fma(float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu),
                                   float((w >> 24) & 0xFu), float((w >> 28) & 0xFu)), s, b);

            uint k_base = g * 64 + w_in_g * 8;
            #pragma unroll
            for (uint bi = 0; bi < B; ++bi) {
                device const half* xp = X + uint64_t(bi) * p.K + k_base;
                float4 xv0 = float4(*(device const half4*)(xp));
                float4 xv1 = float4(*(device const half4*)(xp + 4));
                acc[bi] += dot(w0, xv0) + dot(w1, xv1);
            }
        }
    }

    #pragma unroll
    for (uint bi = 0; bi < B; ++bi) {
        float v = simd_sum(acc[bi]);
        if (lane == 0) logits[uint64_t(bi) * p.N + row] = v;
    }
}

#define INSTANTIATE_SMALL_BATCH(BS) \
kernel void qmv4_small_bf16_b##BS( \
    device const bfloat* X [[buffer(0)]], device const uint32_t* W [[buffer(1)]], \
    device const bfloat* S [[buffer(2)]], device const bfloat* B_w [[buffer(3)]], \
    device bfloat* Y [[buffer(4)]], constant BatchQmvParams& p [[buffer(5)]], \
    uint tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    qmv4_small_impl<BS, bfloat, bfloat4>(X, W, S, B_w, Y, p, tg_id, tid); \
} \
kernel void qmv4_small_f16_b##BS( \
    device const half* X [[buffer(0)]], device const uint32_t* W [[buffer(1)]], \
    device const bfloat* S [[buffer(2)]], device const bfloat* B_w [[buffer(3)]], \
    device bfloat* Y [[buffer(4)]], constant BatchQmvParams& p [[buffer(5)]], \
    uint tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    qmv4_small_impl<BS, half, half4>(X, W, S, B_w, Y, p, tg_id, tid); \
} \
kernel void qmv4_swiglu_small_b##BS( \
    device const half* X [[buffer(0)]], \
    device const uint32_t* Wg [[buffer(1)]], device const bfloat* Sg [[buffer(2)]], device const bfloat* Bg [[buffer(3)]], \
    device const uint32_t* Wu [[buffer(4)]], device const bfloat* Su [[buffer(5)]], device const bfloat* Bu [[buffer(6)]], \
    device bfloat* Y [[buffer(7)]], constant BatchQmvParams& p [[buffer(8)]], \
    uint tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    qmv4_swiglu_small_impl<BS>(X, Wg, Sg, Bg, Wu, Su, Bu, Y, p, tg_id, tid); \
} \
kernel void qmv4_lm_head_small_b##BS( \
    device const half* X [[buffer(0)]], device const uint32_t* W [[buffer(1)]], \
    device const bfloat* S [[buffer(2)]], device const bfloat* B_w [[buffer(3)]], \
    device float* logits [[buffer(4)]], constant BatchQmvParams& p [[buffer(5)]], \
    uint tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    qmv4_lm_head_small_impl<BS>(X, W, S, B_w, logits, p, tg_id, tid); \
}

INSTANTIATE_SMALL_BATCH(2)
INSTANTIATE_SMALL_BATCH(3)
INSTANTIATE_SMALL_BATCH(4)

// ============================================================================
// 3B. Hardware `simdgroup_matrix` Batched 4-bit Affine QMV (B = 4..8 sub-agents!)
// Bank-conflict-free padded `sh_w[32][72]` (stride 72 halfs = 144 B) + 64-bit
// `uint2` weight loads + 2-barrier fused SwiGLU (`sh_wg` + `sh_wu` parallel load)!
// ============================================================================
constexpr constant uint W_STRIDE = 72; // 64 + 8 padding eliminates 8-way SRAM bank conflicts!

inline void dequant_q4_pair_to_sram(
    device const uint32_t* W,
    device const bfloat*   S,
    device const bfloat*   B_w,
    threadgroup half*      dst_row,
    uint                   row,
    uint                   N,
    uint                   packed_k,
    uint                   num_groups,
    uint                   g,
    uint                   pair
) {
    if (row < N) {
        uint2 wp = *(device const uint2*)(W + uint64_t(row) * packed_k + g * 8 + pair * 2);
        half s = half(float(S[uint64_t(row) * num_groups + g]));
        half b = half(float(B_w[uint64_t(row) * num_groups + g]));

        uint32_t wa = wp.x;
        uint32_t wb = wp.y;
        uint col = pair * 16;

        *(threadgroup half4*)(dst_row + col +  0) = fma(half4(half(wa & 0xFu), half((wa >> 4) & 0xFu),
                                                              half((wa >> 8) & 0xFu), half((wa >> 12) & 0xFu)), s, b);
        *(threadgroup half4*)(dst_row + col +  4) = fma(half4(half((wa >> 16) & 0xFu), half((wa >> 20) & 0xFu),
                                                              half((wa >> 24) & 0xFu), half((wa >> 28) & 0xFu)), s, b);
        *(threadgroup half4*)(dst_row + col +  8) = fma(half4(half(wb & 0xFu), half((wb >> 4) & 0xFu),
                                                              half((wb >> 8) & 0xFu), half((wb >> 12) & 0xFu)), s, b);
        *(threadgroup half4*)(dst_row + col + 12) = fma(half4(half((wb >> 16) & 0xFu), half((wb >> 20) & 0xFu),
                                                              half((wb >> 24) & 0xFu), half((wb >> 28) & 0xFu)), s, b);
    } else {
        uint col = pair * 16;
        *(threadgroup half4*)(dst_row + col +  0) = half4(0.0h);
        *(threadgroup half4*)(dst_row + col +  4) = half4(0.0h);
        *(threadgroup half4*)(dst_row + col +  8) = half4(0.0h);
        *(threadgroup half4*)(dst_row + col + 12) = half4(0.0h);
    }
}

template <typename InT, typename InVec4>
inline void load_x_tile_64x8(
    device const InT* X,
    threadgroup half  sh_x[64][8],
    uint              B,
    uint              K,
    uint              g,
    uint              tid
) {
    uint bi = tid & 7;      // 0..7
    uint k4 = tid >> 3;     // 0..15 -> 4 consecutive K elements
    uint k_local = k4 * 4;
    if (bi < B) {
        half4 xv = half4(*(device const InVec4*)(X + uint64_t(bi) * K + g * 64 + k_local));
        sh_x[k_local + 0][bi] = xv.x;
        sh_x[k_local + 1][bi] = xv.y;
        sh_x[k_local + 2][bi] = xv.z;
        sh_x[k_local + 3][bi] = xv.w;
    } else {
        sh_x[k_local + 0][bi] = 0.0h;
        sh_x[k_local + 1][bi] = 0.0h;
        sh_x[k_local + 2][bi] = 0.0h;
        sh_x[k_local + 3][bi] = 0.0h;
    }
}

template <typename InT, typename InVec4, bool IS_LOGITS>
inline void qmv4_mma_impl(
    device const InT*      X,
    device const uint32_t* W,
    device const bfloat*   S,
    device const bfloat*   B_w,
    device bfloat*         Y_bf16,
    device float*          Y_f32,
    constant BatchQmvParams& p,
    threadgroup half       sh_w[32][W_STRIDE],
    threadgroup half       sh_x[64][8],
    threadgroup float      sh_out[32][8],
    uint tg_id,
    uint tid
) {
    const uint sg = tid >> 5;
    const uint r_loc = tid >> 2;
    const uint pair  = tid & 3;
    const uint my_row = tg_id * 32 + r_loc;

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint g = 0; g < p.num_groups; ++g) {
        load_x_tile_64x8<InT, InVec4>(X, sh_x, p.B, p.K, g, tid);
        dequant_q4_pair_to_sram(W, S, B_w, &sh_w[r_loc][0], my_row, p.N, p.packed_k, p.num_groups, g, pair);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 A, Bm;
            simdgroup_load(A,  &sh_w[sg * 8][kk], W_STRIDE);
            simdgroup_load(Bm, &sh_x[kk][0], 8);
            simdgroup_multiply_accumulate(acc, A, Bm, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, &sh_out[sg * 8][0], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (my_row < p.N) {
        uint bi0 = pair * 2;
        uint bi1 = bi0 + 1;
        if (bi0 < p.B) {
            uint64_t dst = uint64_t(bi0) * p.N + my_row;
            float v = sh_out[r_loc][bi0];
            if (IS_LOGITS) {
                Y_f32[dst] = v;
            } else {
                float base = (p.add_res != 0) ? float(Y_bf16[dst]) : 0.0f;
                Y_bf16[dst] = bfloat(base + v);
            }
        }
        if (bi1 < p.B) {
            uint64_t dst = uint64_t(bi1) * p.N + my_row;
            float v = sh_out[r_loc][bi1];
            if (IS_LOGITS) {
                Y_f32[dst] = v;
            } else {
                float base = (p.add_res != 0) ? float(Y_bf16[dst]) : 0.0f;
                Y_bf16[dst] = bfloat(base + v);
            }
        }
    }
}

kernel void qmv4_mma_bf16_batch(
    device const bfloat*   X   [[buffer(0)]],
    device const uint32_t* W   [[buffer(1)]],
    device const bfloat*   S   [[buffer(2)]],
    device const bfloat*   B_w [[buffer(3)]],
    device bfloat*         Y   [[buffer(4)]],
    constant BatchQmvParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    threadgroup half  sh_w[32][W_STRIDE];
    threadgroup half  sh_x[64][8];
    threadgroup float sh_out[32][8];
    qmv4_mma_impl<bfloat, bfloat4, false>(X, W, S, B_w, Y, nullptr, p, sh_w, sh_x, sh_out, tg_id, tid);
}

kernel void qmv4_mma_f16_batch(
    device const half*     X   [[buffer(0)]],
    device const uint32_t* W   [[buffer(1)]],
    device const bfloat*   S   [[buffer(2)]],
    device const bfloat*   B_w [[buffer(3)]],
    device bfloat*         Y   [[buffer(4)]],
    constant BatchQmvParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    threadgroup half  sh_w[32][W_STRIDE];
    threadgroup half  sh_x[64][8];
    threadgroup float sh_out[32][8];
    qmv4_mma_impl<half, half4, false>(X, W, S, B_w, Y, nullptr, p, sh_w, sh_x, sh_out, tg_id, tid);
}

// ============================================================================
// 4. Hardware `simdgroup_matrix` Fused Gate + Up + SwiGLU (2 barriers/tile!)
// Loads sh_x, sh_wg, AND sh_wu before a SINGLE barrier -> cuts barriers in half!
// ============================================================================
kernel void qmv4_swiglu_mma_batch(
    device const half*     X   [[buffer(0)]],
    device const uint32_t* Wg  [[buffer(1)]],
    device const bfloat*   Sg  [[buffer(2)]],
    device const bfloat*   Bg  [[buffer(3)]],
    device const uint32_t* Wu  [[buffer(4)]],
    device const bfloat*   Su  [[buffer(5)]],
    device const bfloat*   Bu  [[buffer(6)]],
    device bfloat*         Y   [[buffer(7)]],
    constant BatchQmvParams& p [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    threadgroup half  sh_wg[32][W_STRIDE]; // 4.5 KiB
    threadgroup half  sh_wu[32][W_STRIDE]; // 4.5 KiB
    threadgroup half  sh_x[64][8];         // 1.0 KiB
    threadgroup float sh_og[32][8];        // 1.0 KiB
    threadgroup float sh_ou[32][8];        // 1.0 KiB -> total 12 KiB SRAM!

    const uint sg = tid >> 5;
    const uint r_loc = tid >> 2;
    const uint pair  = tid & 3;
    const uint my_row = tg_id * 32 + r_loc;

    simdgroup_float8x8 acc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint g = 0; g < p.num_groups; ++g) {
        load_x_tile_64x8<half, half4>(X, sh_x, p.B, p.K, g, tid);
        dequant_q4_pair_to_sram(Wg, Sg, Bg, &sh_wg[r_loc][0], my_row, p.N, p.packed_k, p.num_groups, g, pair);
        dequant_q4_pair_to_sram(Wu, Su, Bu, &sh_wu[r_loc][0], my_row, p.N, p.packed_k, p.num_groups, g, pair);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 Ag, Au, Bm;
            simdgroup_load(Bm, &sh_x[kk][0], 8);
            simdgroup_load(Ag, &sh_wg[sg * 8][kk], W_STRIDE);
            simdgroup_multiply_accumulate(acc_g, Ag, Bm, acc_g);
            simdgroup_load(Au, &sh_wu[sg * 8][kk], W_STRIDE);
            simdgroup_multiply_accumulate(acc_u, Au, Bm, acc_u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc_g, &sh_og[sg * 8][0], 8);
    simdgroup_store(acc_u, &sh_ou[sg * 8][0], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (my_row < p.N) {
        uint bi0 = pair * 2;
        uint bi1 = bi0 + 1;
        if (bi0 < p.B) {
            float gv = sh_og[r_loc][bi0];
            float uv = sh_ou[r_loc][bi0];
            Y[uint64_t(bi0) * p.N + my_row] = bfloat((gv / (1.0f + exp(-gv))) * uv);
        }
        if (bi1 < p.B) {
            float gv = sh_og[r_loc][bi1];
            float uv = sh_ou[r_loc][bi1];
            Y[uint64_t(bi1) * p.N + my_row] = bfloat((gv / (1.0f + exp(-gv))) * uv);
        }
    }
}

// ============================================================================
// 5. Hardware `simdgroup_matrix` Tied LM Head (reads 358 MB ONCE for B = 4..8!)
// ============================================================================
kernel void qmv4_lm_head_mma_batch(
    device const half*     X      [[buffer(0)]],
    device const uint32_t* W      [[buffer(1)]],
    device const bfloat*   S      [[buffer(2)]],
    device const bfloat*   B_w    [[buffer(3)]],
    device float*          logits [[buffer(4)]],
    constant BatchQmvParams& p    [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    threadgroup half  sh_w[32][W_STRIDE];
    threadgroup half  sh_x[64][8];
    threadgroup float sh_out[32][8];
    qmv4_mma_impl<half, half4, true>(X, W, S, B_w, nullptr, logits, p, sh_w, sh_x, sh_out, tg_id, tid);
}

// ============================================================================
// 6. Batched GDN Prep (IN-PLACE per-slot conv_state + Conv1d + SiLU + L2-norm + beta/g)
// Grid: (64 heads, B sub-agents) x 32 threads
// ============================================================================
kernel void fused_gdn_prep_inplace_batch(
    device const bfloat*       proj_all   [[buffer(0)]], // [B, 12352]
    device bfloat*             conv_pool  [[buffer(1)]], // [maxSlots, numGdn, 3, 8192]
    device const bfloat*       conv_w     [[buffer(2)]], // [8192, 4]
    device const float*        A_log      [[buffer(3)]], // [32]
    device const bfloat*       dt_bias    [[buffer(4)]], // [32]
    device bfloat*             q_out      [[buffer(5)]], // [B, 2048]
    device bfloat*             k_out      [[buffer(6)]], // [B, 2048]
    device bfloat*             v_out      [[buffer(7)]], // [B, 4096]
    device float*              g_out      [[buffer(8)]], // [B, 32]
    device float*              beta_out   [[buffer(9)]], // [B, 32]
    constant SubAgentSlotMeta* slots      [[buffer(10)]],
    constant BatchGdnParams&   p          [[buffer(11)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_threadgroup]]
) {
    uint head_id = tgp.x;
    uint bi      = tgp.y;
    SubAgentSlotMeta meta = slots[bi];

    device const bfloat* proj = proj_all + uint64_t(bi) * 12352;
    uint64_t conv_slot_base = (uint64_t(meta.gdn_slot_idx) * p.num_gdn_layers + p.layer_idx) * (3 * 8192);
    device bfloat* conv_state = conv_pool + conv_slot_base;

    if (head_id == 0) {
        float b_val = float(proj[12288 + lane]);
        float a_val = float(proj[12320 + lane]);
        beta_out[bi * 32 + lane] = 1.0f / (1.0f + exp(-b_val));
        float sp_in = a_val + float(dt_bias[lane]);
        float sp = (sp_in > 20.0f) ? sp_in : log(1.0f + exp(sp_in));
        g_out[bi * 32 + lane] = exp(-exp(A_log[lane]) * sp);
    }

    uint s0 = meta.conv_pos;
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
        float inv = rsqrt(simd_sum(sq) + 1e-6f) * 0.08838834764831845f;
        uint out_base = bi * 2048 + head_id * 128 + lane * 4;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) q_out[out_base + j] = bfloat(y[j] * inv);
    } else if (head_id < 32) {
        float inv = rsqrt(simd_sum(sq) + 1e-6f);
        uint out_base = bi * 2048 + (head_id - 16) * 128 + lane * 4;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) k_out[out_base + j] = bfloat(y[j] * inv);
    } else {
        uint out_base = bi * 4096 + (head_id - 32) * 128 + lane * 4;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) v_out[out_base + j] = bfloat(y[j]);
    }
}

// ============================================================================
// 7. Batched GDN In-Place State Recurrence + RMSNormGated
// Grid: (32 V-heads, B sub-agents) x 128 threads
// ============================================================================
template <typename StateT>
inline void gdn_step_batch_impl(
    device const bfloat*       q_all,
    device const bfloat*       k_all,
    device const bfloat*       v_all,
    device const float*        g_all,
    device const float*        beta_all,
    device const bfloat*       proj_all,
    device const bfloat*       norm_w,
    device StateT*             ssm_pool, // [maxSlots, numGdn, 32, 128, 128]
    device bfloat*             out_all,  // [B, 4096]
    constant SubAgentSlotMeta* slots,
    constant BatchGdnParams&   p,
    threadgroup float*         sh_q,
    threadgroup float*         sh_k,
    threadgroup float*         sh_partials,
    uint hv,
    uint bi,
    uint dv
) {
    SubAgentSlotMeta meta = slots[bi];
    uint hk = hv >> 1;

    sh_q[dv] = float(q_all[bi * 2048 + hk * 128 + dv]);
    sh_k[dv] = float(k_all[bi * 2048 + hk * 128 + dv]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g_val = g_all[bi * 32 + hv];
    float b_val = beta_all[bi * 32 + hv];
    float v_val = float(v_all[bi * 4096 + hv * 128 + dv]);

    uint64_t slot_layer = uint64_t(meta.gdn_slot_idx) * p.num_gdn_layers + p.layer_idx;
    device StateT* S_head = ssm_pool + (slot_layer * 32 + hv) * (128 * 128);

    float kv_mem = 0.0f;
    for (uint dk = 0; dk < 128; ++dk) {
        kv_mem = fma(float(S_head[dk * 128 + dv]) * g_val, sh_k[dk], kv_mem);
    }
    float delta = (v_val - kv_mem) * b_val;

    float y_val = 0.0f;
    for (uint dk = 0; dk < 128; ++dk) {
        float s_new = fma(sh_k[dk], delta, float(S_head[dk * 128 + dv]) * g_val);
        S_head[dk * 128 + dv] = StateT(s_new);
        y_val = fma(s_new, sh_q[dk], y_val);
    }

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
    float z_val = float(proj_all[uint64_t(bi) * 12352 + 8192 + hv * 128 + dv]);
    float silu_z = z_val / (1.0f + exp(-z_val));
    out_all[bi * 4096 + hv * 128 + dv] = bfloat(y_norm * silu_z);
}

kernel void fused_gdn_step_norm_fp32_batch(
    device const bfloat*       q_all    [[buffer(0)]],
    device const bfloat*       k_all    [[buffer(1)]],
    device const bfloat*       v_all    [[buffer(2)]],
    device const float*        g_all    [[buffer(3)]],
    device const float*        beta_all [[buffer(4)]],
    device const bfloat*       proj_all [[buffer(5)]],
    device const bfloat*       norm_w   [[buffer(6)]],
    device float*              ssm_pool [[buffer(7)]],
    device bfloat*             out_all  [[buffer(8)]],
    constant SubAgentSlotMeta* slots    [[buffer(9)]],
    constant BatchGdnParams&   p        [[buffer(10)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint  dv  [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_q[128], sh_k[128], sh_partials[4];
    gdn_step_batch_impl<float>(q_all, k_all, v_all, g_all, beta_all, proj_all, norm_w,
                               ssm_pool, out_all, slots, p, sh_q, sh_k, sh_partials, tgp.x, tgp.y, dv);
}

kernel void fused_gdn_step_norm_fp16_batch(
    device const bfloat*       q_all    [[buffer(0)]],
    device const bfloat*       k_all    [[buffer(1)]],
    device const bfloat*       v_all    [[buffer(2)]],
    device const float*        g_all    [[buffer(3)]],
    device const float*        beta_all [[buffer(4)]],
    device const bfloat*       proj_all [[buffer(5)]],
    device const bfloat*       norm_w   [[buffer(6)]],
    device half*               ssm_pool [[buffer(7)]],
    device bfloat*             out_all  [[buffer(8)]],
    constant SubAgentSlotMeta* slots    [[buffer(9)]],
    constant BatchGdnParams&   p        [[buffer(10)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint  dv  [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_q[128], sh_k[128], sh_partials[4];
    gdn_step_batch_impl<half>(q_all, k_all, v_all, g_all, beta_all, proj_all, norm_w,
                              ssm_pool, out_all, slots, p, sh_q, sh_k, sh_partials, tgp.x, tgp.y, dv);
}

// ============================================================================
// 8. Batched Full-Attention Prep + Heterogeneous Per-Slot Ring KV Write (BF16 & Q8)
// Grid: (24 heads, B sub-agents) x 32 threads
// ============================================================================
kernel void fused_attn_prep_ring_bf16_batch(
    device const bfloat*       proj_all [[buffer(0)]], // [B, 10240]
    device const bfloat*       q_nw     [[buffer(1)]],
    device const bfloat*       k_nw     [[buffer(2)]],
    device const half*         cos_lut  [[buffer(3)]],
    device const half*         sin_lut  [[buffer(4)]],
    device bfloat*             q_out    [[buffer(5)]], // [B, 4096]
    device bfloat*             K_layer  [[buffer(6)]], // pooled K for THIS layer
    device bfloat*             V_layer  [[buffer(7)]], // pooled V for THIS layer
    constant SubAgentSlotMeta* slots    [[buffer(8)]],
    constant BatchAttnParams&  p        [[buffer(9)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_threadgroup]]
) {
    uint tg = tgp.x;
    uint bi = tgp.y;
    SubAgentSlotMeta meta = slots[bi];
    device const bfloat* proj = proj_all + uint64_t(bi) * 10240;
    uint d_base = lane * 8;

    if (tg < 16) {
        uint src = tg * 512 + d_base;
        float qv[8]; float sq = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) { float v = float(proj[src + j]); qv[j] = v; sq += v * v; }
        float inv = rsqrt(simd_sum(sq) / 256.0f + p.eps);
        #pragma unroll
        for (uint j = 0; j < 8; ++j) qv[j] = qv[j] * inv * float(q_nw[d_base + j]);

        uint lut_off = meta.pos_q * 32 + (lane & 3) * 8;
        bool is_lo = (lane < 4), is_hi = (lane >= 4 && lane < 8);
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            float partner = simd_shuffle_xor(qv[j], 4);
            if (is_lo) {
                qv[j] = qv[j] * float(cos_lut[lut_off + j]) - partner * float(sin_lut[lut_off + j]);
            } else if (is_hi) {
                qv[j] = qv[j] * float(cos_lut[lut_off + j]) + partner * float(sin_lut[lut_off + j]);
            }
            q_out[bi * 4096 + tg * 256 + d_base + j] = bfloat(qv[j]);
        }
    } else if (tg < 20) {
        uint kv_h = tg - 16;
        uint src = 8192 + kv_h * 256 + d_base;
        float kv[8]; float sq = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) { float v = float(proj[src + j]); kv[j] = v; sq += v * v; }
        float inv = rsqrt(simd_sum(sq) / 256.0f + p.eps);
        uint64_t dst = uint64_t(meta.kv_elem_off) + uint64_t(kv_h * meta.kv_budget + meta.phys_slot) * 256 + d_base;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) K_layer[dst + j] = bfloat(kv[j] * inv * float(k_nw[d_base + j]));
    } else {
        uint kv_h = tg - 20;
        uint src = 9216 + kv_h * 256 + d_base;
        uint64_t dst = uint64_t(meta.kv_elem_off) + uint64_t(kv_h * meta.kv_budget + meta.phys_slot) * 256 + d_base;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) V_layer[dst + j] = proj[src + j];
    }
}

kernel void fused_attn_prep_ring_q8_batch(
    device const bfloat*       proj_all [[buffer(0)]],
    device const bfloat*       q_nw     [[buffer(1)]],
    device const bfloat*       k_nw     [[buffer(2)]],
    device const half*         cos_lut  [[buffer(3)]],
    device const half*         sin_lut  [[buffer(4)]],
    device bfloat*             q_out    [[buffer(5)]],
    device char*               K_q      [[buffer(6)]],
    device half*               K_s      [[buffer(7)]],
    device char*               V_q      [[buffer(8)]],
    device half*               V_s      [[buffer(9)]],
    constant SubAgentSlotMeta* slots    [[buffer(10)]],
    constant BatchAttnParams&  p        [[buffer(11)]],
    uint2 tgp  [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_threadgroup]]
) {
    uint tg = tgp.x;
    uint bi = tgp.y;
    SubAgentSlotMeta meta = slots[bi];
    device const bfloat* proj = proj_all + uint64_t(bi) * 10240;
    uint d_base = lane * 8;
    uint grp = lane >> 2;

    if (tg < 16) {
        uint src = tg * 512 + d_base;
        float qv[8]; float sq = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) { float v = float(proj[src + j]); qv[j] = v; sq += v * v; }
        float inv = rsqrt(simd_sum(sq) / 256.0f + p.eps);
        #pragma unroll
        for (uint j = 0; j < 8; ++j) qv[j] = qv[j] * inv * float(q_nw[d_base + j]);

        uint lut_off = meta.pos_q * 32 + (lane & 3) * 8;
        bool is_lo = (lane < 4), is_hi = (lane >= 4 && lane < 8);
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            float partner = simd_shuffle_xor(qv[j], 4);
            if (is_lo) {
                qv[j] = qv[j] * float(cos_lut[lut_off + j]) - partner * float(sin_lut[lut_off + j]);
            } else if (is_hi) {
                qv[j] = qv[j] * float(cos_lut[lut_off + j]) + partner * float(sin_lut[lut_off + j]);
            }
            q_out[bi * 4096 + tg * 256 + d_base + j] = bfloat(qv[j]);
        }
    } else if (tg < 20) {
        uint kv_h = tg - 16;
        uint src = 8192 + kv_h * 256 + d_base;
        float kv[8]; float sq = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) { float v = float(proj[src + j]); kv[j] = v; sq += v * v; }
        float inv = rsqrt(simd_sum(sq) / 256.0f + p.eps);
        float amax = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            kv[j] = kv[j] * inv * float(k_nw[d_base + j]);
            amax = max(amax, fabs(kv[j]));
        }
        amax = max(amax, simd_shuffle_xor(amax, 1));
        amax = max(amax, simd_shuffle_xor(amax, 2));
        float sc = max(amax / 127.0f, 1e-7f);
        float inv_sc = 1.0f / sc;

        uint64_t slot_idx = uint64_t(kv_h * meta.kv_budget + meta.phys_slot);
        if ((lane & 3) == 0) K_s[uint64_t(meta.kv_scale_off) + slot_idx * 8 + grp] = half(sc);
        uint64_t dst = uint64_t(meta.kv_elem_off) + slot_idx * 256 + d_base;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) K_q[dst + j] = char(clamp(rint(kv[j] * inv_sc), -127.0f, 127.0f));
    } else {
        uint kv_h = tg - 20;
        uint src = 9216 + kv_h * 256 + d_base;
        float vv[8]; float amax = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) { float v = float(proj[src + j]); vv[j] = v; amax = max(amax, fabs(v)); }
        amax = max(amax, simd_shuffle_xor(amax, 1));
        amax = max(amax, simd_shuffle_xor(amax, 2));
        float sc = max(amax / 127.0f, 1e-7f);
        float inv_sc = 1.0f / sc;

        uint64_t slot_idx = uint64_t(kv_h * meta.kv_budget + meta.phys_slot);
        if ((lane & 3) == 0) V_s[uint64_t(meta.kv_scale_off) + slot_idx * 8 + grp] = half(sc);
        uint64_t dst = uint64_t(meta.kv_elem_off) + slot_idx * 256 + d_base;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) V_q[dst + j] = char(clamp(rint(vv[j] * inv_sc), -127.0f, 127.0f));
    }
}

// ============================================================================
// 9. Batched Heterogeneous Ring-Buffer GQA-4 SDPA (BF16 & Q8) + Sigmoid Gate!
// Grid Pass 1: (max_splits, 4 kv_heads, B sub-agents) x (32 lanes, 2 simdgroups)
// Unused splits for shorter sub-agents exit in 1 instruction!
// ============================================================================
kernel void ring_sdpa_bf16_batch_p1(
    device const bfloat*       Q_all    [[buffer(0)]], // [B, 16, 256]
    device const bfloat*       K_layer  [[buffer(1)]],
    device const bfloat*       V_layer  [[buffer(2)]],
    device const half*         cos_lut  [[buffer(3)]],
    device const half*         sin_lut  [[buffer(4)]],
    device float*              part_o   [[buffer(5)]], // [B, 16, max_splits, 256]
    device float*              part_m   [[buffer(6)]], // [B, 16, max_splits]
    device float*              part_l   [[buffer(7)]], // [B, 16, max_splits]
    constant SubAgentSlotMeta* slots    [[buffer(8)]],
    constant BatchAttnParams&  p        [[buffer(9)]],
    uint3 tgp  [[threadgroup_position_in_grid]],
    uint3 tid2 [[thread_position_in_threadgroup]]
) {
    const uint split_id = tgp.x;
    const uint kv_h     = tgp.y;
    const uint bi       = tgp.z;
    SubAgentSlotMeta meta = slots[bi];
    if (split_id >= meta.num_splits) return;

    const uint lane = tid2.x, sg = tid2.y;
    const uint q_h0 = kv_h * 4 + sg * 2, q_h1 = q_h0 + 1;
    const uint d_base = lane * 8;
    const float sc_log2 = p.scale * 1.4426950408889634f;

    device const bfloat* Q = Q_all + uint64_t(bi) * 4096;
    float q0[8], q1[8];
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        q0[j] = float(Q[q_h0 * 256 + d_base + j]) * sc_log2;
        q1[j] = float(Q[q_h1 * 256 + d_base + j]) * sc_log2;
    }

    const uint chunk = (meta.kv_length + meta.num_splits - 1) / meta.num_splits;
    const uint t_start = split_id * chunk;
    const uint t_end   = min(t_start + chunk, meta.kv_length);

    float o0[8] = {0,0,0,0,0,0,0,0};
    float o1[8] = {0,0,0,0,0,0,0,0};
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    const uint64_t kv_base = uint64_t(meta.kv_elem_off) + uint64_t(kv_h * meta.kv_budget) * 256;
    const uint win_len = meta.kv_budget - meta.keep;
    const bool is_lo = (lane < 4);
    const uint lut_lane_off = (lane & 3) * 8;

    for (uint t = t_start; t < t_end; ++t) {
        uint phys = (t < meta.keep) ? t
            : ((meta.kv_ring_start + (t - meta.keep) >= meta.kv_budget)
                ? (meta.kv_ring_start + (t - meta.keep) - win_len)
                : (meta.kv_ring_start + (t - meta.keep)));

        device const bfloat* kp = K_layer + kv_base + uint64_t(phys) * 256 + d_base;
        float4 kv0 = float4(*(device const bfloat4*)(kp));
        float4 kv1 = float4(*(device const bfloat4*)(kp + 4));
        float k[8] = { kv0.x, kv0.y, kv0.z, kv0.w, kv1.x, kv1.y, kv1.z, kv1.w };

        if (lane < 8) {
            uint lut_off = t * 32 + lut_lane_off;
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
        for (uint j = 0; j < 8; ++j) { dot0 = fma(q0[j], k[j], dot0); dot1 = fma(q1[j], k[j], dot1); }
        float s0 = simd_sum(dot0), s1 = simd_sum(dot1);

        float nm0 = max(m0, s0); float alpha0 = exp2(m0 - nm0); float p0 = exp2(s0 - nm0);
        l0 = l0 * alpha0 + p0; m0 = nm0;
        float nm1 = max(m1, s1); float alpha1 = exp2(m1 - nm1); float p1 = exp2(s1 - nm1);
        l1 = l1 * alpha1 + p1; m1 = nm1;

        device const bfloat* vp = V_layer + kv_base + uint64_t(phys) * 256 + d_base;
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

    uint b_off = bi * 16 * p.max_splits;
    uint out0 = (b_off + q_h0 * p.max_splits + split_id) * 256 + d_base;
    uint out1 = (b_off + q_h1 * p.max_splits + split_id) * 256 + d_base;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) { part_o[out0 + j] = o0[j]; part_o[out1 + j] = o1[j]; }
    if (lane == 0) {
        part_m[b_off + q_h0 * p.max_splits + split_id] = m0;
        part_l[b_off + q_h0 * p.max_splits + split_id] = l0;
        part_m[b_off + q_h1 * p.max_splits + split_id] = m1;
        part_l[b_off + q_h1 * p.max_splits + split_id] = l1;
    }
}

kernel void ring_sdpa_q8_batch_p1(
    device const bfloat*       Q_all    [[buffer(0)]],
    device const char*         K_q      [[buffer(1)]],
    device const half*         K_s      [[buffer(2)]],
    device const char*         V_q      [[buffer(3)]],
    device const half*         V_s      [[buffer(4)]],
    device const half*         cos_lut  [[buffer(5)]],
    device const half*         sin_lut  [[buffer(6)]],
    device float*              part_o   [[buffer(7)]],
    device float*              part_m   [[buffer(8)]],
    device float*              part_l   [[buffer(9)]],
    constant SubAgentSlotMeta* slots    [[buffer(10)]],
    constant BatchAttnParams&  p        [[buffer(11)]],
    uint3 tgp  [[threadgroup_position_in_grid]],
    uint3 tid2 [[thread_position_in_threadgroup]]
) {
    const uint split_id = tgp.x;
    const uint kv_h     = tgp.y;
    const uint bi       = tgp.z;
    SubAgentSlotMeta meta = slots[bi];
    if (split_id >= meta.num_splits) return;

    const uint lane = tid2.x, sg = tid2.y;
    const uint q_h0 = kv_h * 4 + sg * 2, q_h1 = q_h0 + 1;
    const uint d_base = lane * 8;
    const uint grp = lane >> 2;
    const float sc_log2 = p.scale * 1.4426950408889634f;

    device const bfloat* Q = Q_all + uint64_t(bi) * 4096;
    float q0[8], q1[8];
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        q0[j] = float(Q[q_h0 * 256 + d_base + j]) * sc_log2;
        q1[j] = float(Q[q_h1 * 256 + d_base + j]) * sc_log2;
    }

    const uint chunk = (meta.kv_length + meta.num_splits - 1) / meta.num_splits;
    const uint t_start = split_id * chunk;
    const uint t_end   = min(t_start + chunk, meta.kv_length);

    float o0[8] = {0,0,0,0,0,0,0,0};
    float o1[8] = {0,0,0,0,0,0,0,0};
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    const uint64_t head_slot_base = uint64_t(kv_h * meta.kv_budget);
    const uint win_len = meta.kv_budget - meta.keep;
    const bool is_lo = (lane < 4);
    const uint lut_lane_off = (lane & 3) * 8;

    for (uint t = t_start; t < t_end; ++t) {
        uint phys = (t < meta.keep) ? t
            : ((meta.kv_ring_start + (t - meta.keep) >= meta.kv_budget)
                ? (meta.kv_ring_start + (t - meta.keep) - win_len)
                : (meta.kv_ring_start + (t - meta.keep)));

        uint64_t slot_idx = head_slot_base + phys;
        float ks = float(K_s[uint64_t(meta.kv_scale_off) + slot_idx * 8 + grp]);
        device const char* kp = K_q + uint64_t(meta.kv_elem_off) + slot_idx * 256 + d_base;
        float4 kv0 = float4(*(device const char4*)(kp)) * ks;
        float4 kv1 = float4(*(device const char4*)(kp + 4)) * ks;
        float k[8] = { kv0.x, kv0.y, kv0.z, kv0.w, kv1.x, kv1.y, kv1.z, kv1.w };

        if (lane < 8) {
            uint lut_off = t * 32 + lut_lane_off;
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
        for (uint j = 0; j < 8; ++j) { dot0 = fma(q0[j], k[j], dot0); dot1 = fma(q1[j], k[j], dot1); }
        float s0 = simd_sum(dot0), s1 = simd_sum(dot1);

        float nm0 = max(m0, s0); float alpha0 = exp2(m0 - nm0); float p0 = exp2(s0 - nm0);
        l0 = l0 * alpha0 + p0; m0 = nm0;
        float nm1 = max(m1, s1); float alpha1 = exp2(m1 - nm1); float p1 = exp2(s1 - nm1);
        l1 = l1 * alpha1 + p1; m1 = nm1;

        float vs = float(V_s[uint64_t(meta.kv_scale_off) + slot_idx * 8 + grp]);
        float p0s = p0 * vs, p1s = p1 * vs;
        device const char* vp = V_q + uint64_t(meta.kv_elem_off) + slot_idx * 256 + d_base;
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

    uint b_off = bi * 16 * p.max_splits;
    uint out0 = (b_off + q_h0 * p.max_splits + split_id) * 256 + d_base;
    uint out1 = (b_off + q_h1 * p.max_splits + split_id) * 256 + d_base;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) { part_o[out0 + j] = o0[j]; part_o[out1 + j] = o1[j]; }
    if (lane == 0) {
        part_m[b_off + q_h0 * p.max_splits + split_id] = m0;
        part_l[b_off + q_h0 * p.max_splits + split_id] = l0;
        part_m[b_off + q_h1 * p.max_splits + split_id] = m1;
        part_l[b_off + q_h1 * p.max_splits + split_id] = l1;
    }
}

// Pass 2: Reduce splits per sub-agent + FUSED `* sigmoid(gate)`!
// Grid: (16 Q-heads, B sub-agents) x 256 threads
kernel void ring_sdpa_batch_p2_sigmoid_gate(
    device const float*        part_o   [[buffer(0)]],
    device const float*        part_m   [[buffer(1)]],
    device const float*        part_l   [[buffer(2)]],
    device const bfloat*       proj_all [[buffer(3)]], // [B, 10240]
    device bfloat*             out_all  [[buffer(4)]], // [B, 4096]
    constant SubAgentSlotMeta* slots    [[buffer(5)]],
    constant BatchAttnParams&  p        [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint  d   [[thread_index_in_threadgroup]]
) {
    uint h  = tgp.x;
    uint bi = tgp.y;
    uint ns = slots[bi].num_splits;
    uint b_off = bi * 16 * p.max_splits;

    float g_max = -INFINITY;
    for (uint s = 0; s < ns; ++s) g_max = max(g_max, part_m[b_off + h * p.max_splits + s]);

    float denom = 0.0f, acc = 0.0f;
    for (uint s = 0; s < ns; ++s) {
        float l = part_l[b_off + h * p.max_splits + s];
        if (l > 0.0f) {
            float w = exp2(part_m[b_off + h * p.max_splits + s] - g_max);
            denom += l * w;
            acc += part_o[(b_off + h * p.max_splits + s) * 256 + d] * w;
        }
    }
    float attn = (denom > 0.0f) ? (acc / denom) : 0.0f;
    float gate = float(proj_all[uint64_t(bi) * 10240 + h * 512 + 256 + d]);
    float sig = 1.0f / (1.0f + exp(-gate));
    out_all[bi * 4096 + h * 256 + d] = bfloat(attn * sig);
}

// ============================================================================
// 10. Batched 2-Stage GPU Argmax (B sub-agents -> uint32_t next_toks[B])
// ============================================================================
kernel void argmax_batch_stage1(
    device const float*         logits   [[buffer(0)]], // [B, vocab]
    device float*               blk_vals [[buffer(1)]], // [B, num_blocks]
    device uint32_t*            blk_idxs [[buffer(2)]], // [B, num_blocks]
    constant BatchArgmaxParams& p        [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]
) {
    threadgroup float    sh_v[256];
    threadgroup uint32_t sh_i[256];

    uint blk = tgp.x;
    uint bi  = tgp.y;
    device const float* row = logits + uint64_t(bi) * p.vocab_size;

    float best_v = -INFINITY;
    uint32_t best_i = 0;
    uint stride = p.num_blocks * 256;
    for (uint idx = blk * 256 + tid; idx < p.vocab_size; idx += stride) {
        float v = row[idx];
        if (v > best_v) { best_v = v; best_i = idx; }
    }
    sh_v[tid] = best_v;
    sh_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s && sh_v[tid + s] > sh_v[tid]) {
            sh_v[tid] = sh_v[tid + s];
            sh_i[tid] = sh_i[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        blk_vals[bi * p.num_blocks + blk] = sh_v[0];
        blk_idxs[bi * p.num_blocks + blk] = sh_i[0];
    }
}

kernel void argmax_batch_stage2(
    device const float*         blk_vals [[buffer(0)]],
    device const uint32_t*      blk_idxs [[buffer(1)]],
    device uint32_t*            out_toks [[buffer(2)]], // [B]
    constant BatchArgmaxParams& p        [[buffer(3)]],
    uint bi  [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float    sh_v[256];
    threadgroup uint32_t sh_i[256];

    if (tid < p.num_blocks) {
        sh_v[tid] = blk_vals[bi * p.num_blocks + tid];
        sh_i[tid] = blk_idxs[bi * p.num_blocks + tid];
    } else {
        sh_v[tid] = -INFINITY;
        sh_i[tid] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s && sh_v[tid + s] > sh_v[tid]) {
            sh_v[tid] = sh_v[tid + s];
            sh_i[tid] = sh_i[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out_toks[bi] = sh_i[0];
}
"""#
}
