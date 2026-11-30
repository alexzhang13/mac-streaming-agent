"""Compile-time fixed-budget (8K, 16K, 32K) Metal Ring FlashAttention kernels for MLX.

Specializes FlashDecoding + zero-copy ring-buffer KV writes for Qwen3.5 full-attention
layers (H_q=16, H_kv=4, head_dim=256, NeoX partial RoPE on dims [0..63], base=1e7) when
the pre-allocated KV ring capacity `BUDGET` is fixed in {8192, 16384, 32768}:

  1. Fixed pre-allocated buffer of exact size `BUDGET` (sink + sliding window inside
     `BUDGET`): compile-time `HEAD_STRIDE = BUDGET * D`, zero dynamic growth, zero copy.
  2. Branchless 3-segment contiguous ring iteration (Sink -> Wrapped Tail -> Wrapped
     Head): eliminates per-token wrap branches and 64-bit index multiplies in the inner loop.
  3. Zero-LUT on-the-fly NeoX partial RoPE via complex angle recurrence in 64-token anchor
     tiles (384 B shared constant table; eliminates 4 MiB LUT RAM & L1/L2 thrashing at 32K).
  4. True FlashDecoding B_c=4 blocked online softmax + GQA_PER_SG=4 (all 4 Q heads share
     one K/V DRAM load via half4 Q registers) + budget-tuned N_SPLITS:
       - 8K  (8192)  -> N_SPLITS = 32  (256 tok/split)
       - 16K (16384) -> N_SPLITS = 64  (256 tok/split)
       - 32K (32768) -> N_SPLITS = 256 (128 tok/split)
  5. Inline KV precision: `bf16` (lossless), `q8` (1.94x smaller KV), `q4` (3.56x smaller).
  6. Zero-copy in-place `ring_write_{bf16,q8,q4}` kernels that quantize and append `n`
     incoming unrotated (K, V) tokens directly into the ring buffer with zero extra RAM.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

import mlx.core as mx

KVMode = Literal["bf16", "q8", "q4"]

# Fixed budgets that have compile-time specialized Metal FlashAttention kernels.
# Each entry maps BUDGET -> optimal N_SPLITS on Apple Silicon (empirically tuned on M4 Pro).
SPECIALIZED_BUDGET_SPLITS: dict[int, int] = {
    8192: 64,
    16384: 64,
    32768: 256,
}

# Qwen3.5 full-attention geometry handled by the specialized Metal kernels.
QWEN35_HQ = 16
QWEN35_HKV = 4
QWEN35_HEAD_DIM = 256
QWEN35_ROTARY_DIM = 64


@lru_cache(maxsize=8)
def rope_freq_table(rotary_dim: int = QWEN35_ROTARY_DIM, base: float = 1e7) -> mx.array:
    """Return packed 384-byte float32 constant table [inv_freq, cos_step, sin_step]."""
    half = rotary_dim // 2
    inv_freq = (1.0 / (base ** (mx.arange(0, half, dtype=mx.float32) * (2.0 / rotary_dim)))).astype(mx.float32)
    table = mx.concatenate([inv_freq, mx.cos(inv_freq), mx.sin(inv_freq)], axis=0)
    mx.eval(table)
    return table


@lru_cache(maxsize=16)
def _scale_eps_array(scale: float, eps: float) -> mx.array:
    arr = mx.array([scale, eps], dtype=mx.float32)
    mx.eval(arr)
    return arr


def _make_seg_helper(kv_mode: KVMode, budget: int, n_splits: int) -> str:
    if kv_mode == "bf16":
        kv_params = "const device bfloat16_t* K_head, const device bfloat16_t* V_head"
        load_k = """
            const device bfloat16_t* kp = K_head + size_t(phys) * 256;
            float4 k0 = float4(*(const device bfloat4*)(kp));
            float4 k1 = float4(*(const device bfloat4*)(kp + 4));"""
        load_v = """
            const device bfloat16_t* vp = V_head + size_t(phys) * 256;
            float4 v0 = float4(*(const device bfloat4*)(vp));
            float4 v1 = float4(*(const device bfloat4*)(vp + 4));"""
    elif kv_mode == "q8":
        kv_params = (
            "const device int8_t* K_head, const device bfloat16_t* Ks_head, "
            "const device int8_t* V_head, const device bfloat16_t* Vs_head"
        )
        load_k = """
            const device int8_t* kp = K_head + size_t(phys) * 256;
            float ks = static_cast<float>(Ks_head[size_t(phys) * 4]);
            float4 k0 = float4(*(const device char4*)(kp)) * ks;
            float4 k1 = float4(*(const device char4*)(kp + 4)) * ks;"""
        load_v = """
            const device int8_t* vp = V_head + size_t(phys) * 256;
            float vs = static_cast<float>(Vs_head[size_t(phys) * 4]);
            float4 v0 = float4(*(const device char4*)(vp)) * vs;
            float4 v1 = float4(*(const device char4*)(vp + 4)) * vs;"""
    elif kv_mode == "q4":
        kv_params = (
            "const device uint32_t* K_head, const device bfloat16_t* Ks_head, const device bfloat16_t* Kb_head, "
            "const device uint32_t* V_head, const device bfloat16_t* Vs_head, const device bfloat16_t* Vb_head"
        )
        load_k = """
            uint32_t kw = K_head[size_t(phys) * 32];
            float ks = static_cast<float>(Ks_head[size_t(phys) * 4]);
            float kb = static_cast<float>(Kb_head[size_t(phys) * 4]);
            float4 k0 = fma(float4(float(kw & 0xFu), float((kw >> 4) & 0xFu), float((kw >> 8) & 0xFu), float((kw >> 12) & 0xFu)), ks, kb);
            float4 k1 = fma(float4(float((kw >> 16) & 0xFu), float((kw >> 20) & 0xFu), float((kw >> 24) & 0xFu), float((kw >> 28) & 0xFu)), ks, kb);"""
        load_v = """
            uint32_t vw = V_head[size_t(phys) * 32];
            float vs = static_cast<float>(Vs_head[size_t(phys) * 4]);
            float vb = static_cast<float>(Vb_head[size_t(phys) * 4]);
            float4 v0 = fma(float4(float(vw & 0xFu), float((vw >> 4) & 0xFu), float((vw >> 8) & 0xFu), float((vw >> 12) & 0xFu)), vs, vb);
            float4 v1 = fma(float4(float((vw >> 16) & 0xFu), float((vw >> 20) & 0xFu), float((vw >> 24) & 0xFu), float((vw >> 28) & 0xFu)), vs, vb);"""
    else:
        raise ValueError(f"Unsupported kv_mode={kv_mode!r}")

    return f"""
static inline void run_ring_seg_{kv_mode}_b{budget}_s{n_splits}(
    int p_start, int count, int phys_start,
    bool is_rot, bool is_hi_rot,
    float4 f0, float4 f1, float4 cs0, float4 cs1, float4 ss0, float4 ss1,
    {kv_params},
    half4 q0a, half4 q0b, half4 q1a, half4 q1b,
    half4 q2a, half4 q2b, half4 q3a, half4 q3b,
    thread float& m0, thread float& l0, thread float4& o0a, thread float4& o0b,
    thread float& m1, thread float& l1, thread float4& o1a, thread float4& o1b,
    thread float& m2, thread float& l2, thread float4& o2a, thread float4& o2b,
    thread float& m3, thread float& l3, thread float4& o3a, thread float4& o3b
) {{
    if (count <= 0) return;

    // 64-token RoPE anchor blocks eliminate all per-token anchor branches in the inner loop
    for (int blk = 0; blk < count; blk += 64) {{
        int blk_n = min(64, count - blk);
        float4 c0 = float4(1.0f), s0_r = float4(0.0f);
        float4 c1 = float4(1.0f), s1_r = float4(0.0f);
        if (is_rot) {{
            float fp = float(p_start + blk);
            c0 = metal::cos(fp * f0); s0_r = metal::sin(fp * f0);
            c1 = metal::cos(fp * f1); s1_r = metal::sin(fp * f1);
        }}

        int blk_n4 = blk_n & ~3;
        for (int i = 0; i < blk_n4; i += 4) {{
            float s0[4], s1[4], s2[4], s3[4];
            int base_phys = phys_start + blk + i;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {{
                int phys = base_phys + u;
                {load_k}
                float4 kp0 = simd_shuffle_xor(k0, 4);
                float4 kp1 = simd_shuffle_xor(k1, 4);
                if (is_rot) {{
                    if (!is_hi_rot) {{
                        k0 = fma(k0, c0, -kp0 * s0_r);
                        k1 = fma(k1, c1, -kp1 * s1_r);
                    }} else {{
                        k0 = fma(k0, c0,  kp0 * s0_r);
                        k1 = fma(k1, c1,  kp1 * s1_r);
                    }}
                    float4 nc0 = fma(c0, cs0, -s0_r * ss0); s0_r = fma(s0_r, cs0, c0 * ss0); c0 = nc0;
                    float4 nc1 = fma(c1, cs1, -s1_r * ss1); s1_r = fma(s1_r, cs1, c1 * ss1); c1 = nc1;
                }}
                half4 hk0 = half4(k0), hk1 = half4(k1);
                half4 p0 = fma(q0a, hk0, q0b * hk1);
                half4 p1 = fma(q1a, hk0, q1b * hk1);
                half4 p2 = fma(q2a, hk0, q2b * hk1);
                half4 p3 = fma(q3a, hk0, q3b * hk1);
                s0[u] = simd_sum(float((p0.x + p0.y) + (p0.z + p0.w)));
                s1[u] = simd_sum(float((p1.x + p1.y) + (p1.z + p1.w)));
                s2[u] = simd_sum(float((p2.x + p2.y) + (p2.z + p2.w)));
                s3[u] = simd_sum(float((p3.x + p3.y) + (p3.z + p3.w)));
            }}
            float bm0 = max(max(s0[0], s0[1]), max(s0[2], s0[3]));
            float bm1 = max(max(s1[0], s1[1]), max(s1[2], s1[3]));
            float bm2 = max(max(s2[0], s2[1]), max(s2[2], s2[3]));
            float bm3 = max(max(s3[0], s3[1]), max(s3[2], s3[3]));
            if (bm0 > m0) {{ float a = (m0 == -INFINITY) ? 0.0f : metal::exp2(m0 - bm0); l0 *= a; o0a *= a; o0b *= a; m0 = bm0; }}
            if (bm1 > m1) {{ float a = (m1 == -INFINITY) ? 0.0f : metal::exp2(m1 - bm1); l1 *= a; o1a *= a; o1b *= a; m1 = bm1; }}
            if (bm2 > m2) {{ float a = (m2 == -INFINITY) ? 0.0f : metal::exp2(m2 - bm2); l2 *= a; o2a *= a; o2b *= a; m2 = bm2; }}
            if (bm3 > m3) {{ float a = (m3 == -INFINITY) ? 0.0f : metal::exp2(m3 - bm3); l3 *= a; o3a *= a; o3b *= a; m3 = bm3; }}
            #pragma unroll
            for (int u = 0; u < 4; ++u) {{
                int phys = base_phys + u;
                {load_v}
                float w0 = metal::exp2(s0[u] - m0); l0 += w0; o0a = fma(v0, w0, o0a); o0b = fma(v1, w0, o0b);
                float w1 = metal::exp2(s1[u] - m1); l1 += w1; o1a = fma(v0, w1, o1a); o1b = fma(v1, w1, o1b);
                float w2 = metal::exp2(s2[u] - m2); l2 += w2; o2a = fma(v0, w2, o2a); o2b = fma(v1, w2, o2b);
                float w3 = metal::exp2(s3[u] - m3); l3 += w3; o3a = fma(v0, w3, o3a); o3b = fma(v1, w3, o3b);
            }}
        }}
        for (int i = blk_n4; i < blk_n; ++i) {{
            int phys = phys_start + blk + i;
            {load_k}
            float4 kp0 = simd_shuffle_xor(k0, 4);
            float4 kp1 = simd_shuffle_xor(k1, 4);
            if (is_rot) {{
                if (!is_hi_rot) {{
                    k0 = fma(k0, c0, -kp0 * s0_r);
                    k1 = fma(k1, c1, -kp1 * s1_r);
                }} else {{
                    k0 = fma(k0, c0,  kp0 * s0_r);
                    k1 = fma(k1, c1,  kp1 * s1_r);
                }}
                float4 nc0 = fma(c0, cs0, -s0_r * ss0); s0_r = fma(s0_r, cs0, c0 * ss0); c0 = nc0;
                float4 nc1 = fma(c1, cs1, -s1_r * ss1); s1_r = fma(s1_r, cs1, c1 * ss1); c1 = nc1;
            }}
            half4 hk0 = half4(k0), hk1 = half4(k1);
            half4 p0 = fma(q0a, hk0, q0b * hk1);
            half4 p1 = fma(q1a, hk0, q1b * hk1);
            half4 p2 = fma(q2a, hk0, q2b * hk1);
            half4 p3 = fma(q3a, hk0, q3b * hk1);
            float sc0 = simd_sum(float((p0.x + p0.y) + (p0.z + p0.w)));
            float sc1 = simd_sum(float((p1.x + p1.y) + (p1.z + p1.w)));
            float sc2 = simd_sum(float((p2.x + p2.y) + (p2.z + p2.w)));
            float sc3 = simd_sum(float((p3.x + p3.y) + (p3.z + p3.w)));
            {load_v}
            if (sc0 > m0) {{ float a = (m0 == -INFINITY) ? 0.0f : metal::exp2(m0 - sc0); l0 = fma(l0, a, 1.0f); o0a = fma(o0a, a, v0); o0b = fma(o0b, a, v1); m0 = sc0; }}
            else          {{ float w = metal::exp2(sc0 - m0); l0 += w; o0a = fma(v0, w, o0a); o0b = fma(v1, w, o0b); }}
            if (sc1 > m1) {{ float a = (m1 == -INFINITY) ? 0.0f : metal::exp2(m1 - sc1); l1 = fma(l1, a, 1.0f); o1a = fma(o1a, a, v0); o1b = fma(o1b, a, v1); m1 = sc1; }}
            else          {{ float w = metal::exp2(sc1 - m1); l1 += w; o1a = fma(v0, w, o1a); o1b = fma(v1, w, o1b); }}
            if (sc2 > m2) {{ float a = (m2 == -INFINITY) ? 0.0f : metal::exp2(m2 - sc2); l2 = fma(l2, a, 1.0f); o2a = fma(o2a, a, v0); o2b = fma(o2b, a, v1); m2 = sc2; }}
            else          {{ float w = metal::exp2(sc2 - m2); l2 += w; o2a = fma(v0, w, o2a); o2b = fma(v1, w, o2b); }}
            if (sc3 > m3) {{ float a = (m3 == -INFINITY) ? 0.0f : metal::exp2(m3 - sc3); l3 = fma(l3, a, 1.0f); o3a = fma(o3a, a, v0); o3b = fma(o3b, a, v1); m3 = sc3; }}
            else          {{ float w = metal::exp2(sc3 - m3); l3 += w; o3a = fma(v0, w, o3a); o3b = fma(v1, w, o3b); }}
        }}
    }}
}}
"""


@lru_cache(maxsize=16)
def get_ring_flash_kernels(kv_mode: KVMode, budget: int):
    """Compile and cache specialized (pass1, pass2, n_splits) kernels for `(kv_mode, budget)`."""
    if budget not in SPECIALIZED_BUDGET_SPLITS:
        raise ValueError(f"Budget {budget} not in specialized budgets {tuple(SPECIALIZED_BUDGET_SPLITS)}")
    n_splits = SPECIALIZED_BUDGET_SPLITS[budget]
    header = _make_seg_helper(kv_mode, budget, n_splits)

    if kv_mode == "bf16":
        inputs = ["Q", "K_ring", "V_ring", "rope_const", "params", "scale_val", "write_dep"]
        kv_setup = f"""
    constexpr size_t HEAD_STRIDE = size_t({budget}) * 256;
    const device bfloat16_t* K_head = K_ring + size_t(kv_h) * HEAD_STRIDE + base_d;
    const device bfloat16_t* V_head = V_ring + size_t(kv_h) * HEAD_STRIDE + base_d;"""
        kv_call = "K_head, V_head"
    elif kv_mode == "q8":
        inputs = ["Q", "K_q", "K_s", "V_q", "V_s", "rope_const", "params", "scale_val", "write_dep"]
        kv_setup = f"""
    uint grp = lane >> 3;
    constexpr size_t Q_STRIDE = size_t({budget}) * 256;
    constexpr size_t S_STRIDE = size_t({budget}) * 4;
    const device int8_t* K_head = K_q + size_t(kv_h) * Q_STRIDE + base_d;
    const device bfloat16_t* Ks_head = K_s + size_t(kv_h) * S_STRIDE + grp;
    const device int8_t* V_head = V_q + size_t(kv_h) * Q_STRIDE + base_d;
    const device bfloat16_t* Vs_head = V_s + size_t(kv_h) * S_STRIDE + grp;"""
        kv_call = "K_head, Ks_head, V_head, Vs_head"
    else:
        inputs = ["Q", "K_q", "K_s", "K_b", "V_q", "V_s", "V_b", "rope_const", "params", "scale_val", "write_dep"]
        kv_setup = f"""
    uint grp = lane >> 3;
    constexpr size_t Q_STRIDE = size_t({budget}) * 32;
    constexpr size_t S_STRIDE = size_t({budget}) * 4;
    const device uint32_t* K_head = K_q + size_t(kv_h) * Q_STRIDE + lane;
    const device bfloat16_t* Ks_head = K_s + size_t(kv_h) * S_STRIDE + grp;
    const device bfloat16_t* Kb_head = K_b + size_t(kv_h) * S_STRIDE + grp;
    const device uint32_t* V_head = V_q + size_t(kv_h) * Q_STRIDE + lane;
    const device bfloat16_t* Vs_head = V_s + size_t(kv_h) * S_STRIDE + grp;
    const device bfloat16_t* Vb_head = V_b + size_t(kv_h) * S_STRIDE + grp;"""
        kv_call = "K_head, Ks_head, Kb_head, V_head, Vs_head, Vb_head"

    fn_name = f"run_ring_seg_{kv_mode}_b{budget}_s{n_splits}"
    p1_src = f"""
    constexpr int D = 256;
    constexpr int BUDGET = {budget};
    constexpr int N_SPLITS = {n_splits};
    constexpr float LOG2E = 1.4426950408889634f;

    uint lane = thread_position_in_threadgroup.x;
    uint split_id = thread_position_in_grid.y;
    uint kv_h = thread_position_in_grid.z;
    uint q_h0 = kv_h * 4;
    uint base_d = lane * 8;

    // write_dep guarantees the preceding in-place ring_write finished before reading K/V
    int dep_guard = write_dep[0];
    int keep = params[0] + (dep_guard & 0);
    int ring_start = params[1];
    int length = params[2];
    float q_scale = scale_val[0] * LOG2E;

    const device bfloat16_t* qp0 = Q + size_t(q_h0 + 0) * D + base_d;
    const device bfloat16_t* qp1 = Q + size_t(q_h0 + 1) * D + base_d;
    const device bfloat16_t* qp2 = Q + size_t(q_h0 + 2) * D + base_d;
    const device bfloat16_t* qp3 = Q + size_t(q_h0 + 3) * D + base_d;
    half4 q0a = half4(float4(*(const device bfloat4*)(qp0)) * q_scale);
    half4 q0b = half4(float4(*(const device bfloat4*)(qp0 + 4)) * q_scale);
    half4 q1a = half4(float4(*(const device bfloat4*)(qp1)) * q_scale);
    half4 q1b = half4(float4(*(const device bfloat4*)(qp1 + 4)) * q_scale);
    half4 q2a = half4(float4(*(const device bfloat4*)(qp2)) * q_scale);
    half4 q2b = half4(float4(*(const device bfloat4*)(qp2 + 4)) * q_scale);
    half4 q3a = half4(float4(*(const device bfloat4*)(qp3)) * q_scale);
    half4 q3b = half4(float4(*(const device bfloat4*)(qp3 + 4)) * q_scale);

    float m0 = -INFINITY, l0 = 0.0f, m1 = -INFINITY, l1 = 0.0f;
    float m2 = -INFINITY, l2 = 0.0f, m3 = -INFINITY, l3 = 0.0f;
    float4 o0a = float4(0.0f), o0b = float4(0.0f), o1a = float4(0.0f), o1b = float4(0.0f);
    float4 o2a = float4(0.0f), o2b = float4(0.0f), o3a = float4(0.0f), o3b = float4(0.0f);

    {kv_setup}

    int chunk = (length + N_SPLITS - 1) / N_SPLITS;
    int t_start = int(split_id) * chunk;
    int t_end = min(t_start + chunk, length);

    bool is_rot = (lane < 8);
    bool is_hi_rot = (lane >= 4);
    uint rot_off = (lane & 3) * 8;
    float4 f0 = float4(0.0f), f1 = float4(0.0f);
    float4 cs0 = float4(1.0f), cs1 = float4(1.0f);
    float4 ss0 = float4(0.0f), ss1 = float4(0.0f);
    if (is_rot) {{
        f0  = *(const device float4*)(rope_const + rot_off);
        f1  = *(const device float4*)(rope_const + rot_off + 4);
        cs0 = *(const device float4*)(rope_const + 32 + rot_off);
        cs1 = *(const device float4*)(rope_const + 32 + rot_off + 4);
        ss0 = *(const device float4*)(rope_const + 64 + rot_off);
        ss1 = *(const device float4*)(rope_const + 64 + rot_off + 4);
    }}

    if (t_start < t_end) {{
        int seg0_end = min(length, keep);
        int win_len = max(0, length - keep);
        int seg1_len = min(win_len, BUDGET - ring_start);
        int seg1_end = keep + seg1_len;

        int a0 = max(t_start, 0), b0 = min(t_end, seg0_end);
        if (a0 < b0) {fn_name}(a0, b0 - a0, a0, is_rot, is_hi_rot, f0, f1, cs0, cs1, ss0, ss1, {kv_call}, q0a, q0b, q1a, q1b, q2a, q2b, q3a, q3b, m0, l0, o0a, o0b, m1, l1, o1a, o1b, m2, l2, o2a, o2b, m3, l3, o3a, o3b);

        int a1 = max(t_start, keep), b1 = min(t_end, seg1_end);
        if (a1 < b1) {fn_name}(a1, b1 - a1, ring_start + (a1 - keep), is_rot, is_hi_rot, f0, f1, cs0, cs1, ss0, ss1, {kv_call}, q0a, q0b, q1a, q1b, q2a, q2b, q3a, q3b, m0, l0, o0a, o0b, m1, l1, o1a, o1b, m2, l2, o2a, o2b, m3, l3, o3a, o3b);

        int a2 = max(t_start, seg1_end), b2 = min(t_end, length);
        if (a2 < b2) {fn_name}(a2, b2 - a2, keep + (a2 - seg1_end), is_rot, is_hi_rot, f0, f1, cs0, cs1, ss0, ss1, {kv_call}, q0a, q0b, q1a, q1b, q2a, q2b, q3a, q3b, m0, l0, o0a, o0b, m1, l1, o1a, o1b, m2, l2, o2a, o2b, m3, l3, o3a, o3b);
    }}

    for (int h_i = 0; h_i < 4; ++h_i) {{
        size_t o_off = (size_t(q_h0 + h_i) * N_SPLITS + size_t(split_id)) * D + base_d;
        float4 oa = (h_i == 0) ? o0a : ((h_i == 1) ? o1a : ((h_i == 2) ? o2a : o3a));
        float4 ob = (h_i == 0) ? o0b : ((h_i == 1) ? o1b : ((h_i == 2) ? o2b : o3b));
        *(device float4*)(partial_o + o_off)     = oa;
        *(device float4*)(partial_o + o_off + 4) = ob;
    }}
    if (lane == 0) {{
        partial_m[size_t(q_h0 + 0) * N_SPLITS + split_id] = m0; partial_l[size_t(q_h0 + 0) * N_SPLITS + split_id] = l0;
        partial_m[size_t(q_h0 + 1) * N_SPLITS + split_id] = m1; partial_l[size_t(q_h0 + 1) * N_SPLITS + split_id] = l1;
        partial_m[size_t(q_h0 + 2) * N_SPLITS + split_id] = m2; partial_l[size_t(q_h0 + 2) * N_SPLITS + split_id] = l2;
        partial_m[size_t(q_h0 + 3) * N_SPLITS + split_id] = m3; partial_l[size_t(q_h0 + 3) * N_SPLITS + split_id] = l3;
    }}
"""

    p2_src = f"""
    constexpr int D = 256;
    constexpr int N_SPLITS = {n_splits};
    uint lane = thread_position_in_threadgroup.x;
    uint q_h = thread_position_in_grid.z;
    uint base_d = lane * 8;

    const device float* mp = partial_m + size_t(q_h) * N_SPLITS;
    const device float* lp = partial_l + size_t(q_h) * N_SPLITS;
    const device float* op = partial_o + size_t(q_h) * N_SPLITS * D + base_d;

    float m_max = -INFINITY;
    for (int s = 0; s < N_SPLITS; ++s) m_max = max(m_max, mp[s]);
    float l_sum = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    for (int s = 0; s < N_SPLITS; ++s) {{
        float ms = mp[s];
        if (ms == -INFINITY) continue;
        float w = metal::exp2(ms - m_max);
        l_sum = fma(lp[s], w, l_sum);
        const device float* os = op + size_t(s) * D;
        o0 = fma(*(const device float4*)(os), w, o0);
        o1 = fma(*(const device float4*)(os + 4), w, o1);
    }}
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device bfloat16_t* dst = out + size_t(q_h) * D + base_d;
    *(device bfloat4*)(dst)     = bfloat4(o0 * inv_l);
    *(device bfloat4*)(dst + 4) = bfloat4(o1 * inv_l);
"""

    k_p1 = mx.fast.metal_kernel(
        name=f"macjarvis_ring_fa_{kv_mode}_b{budget}_s{n_splits}_p1",
        input_names=inputs,
        output_names=["partial_o", "partial_m", "partial_l"],
        header=header,
        source=p1_src,
    )
    k_p2 = mx.fast.metal_kernel(
        name=f"macjarvis_ring_fa_s{n_splits}_p2",
        input_names=["partial_o", "partial_m", "partial_l"],
        output_names=["out"],
        source=p2_src,
    )
    return k_p1, k_p2, n_splits


@lru_cache(maxsize=6)
def get_ring_write_kernel(kv_mode: KVMode):
    """Zero-copy in-place Metal kernel writing `n` incoming (K, V) tokens into a pre-allocated ring.

    Each thread handles 8 contiguous elements of head_dim=256 (`grid = (32, n, H_kv)`).
    Handles both sink writes (`slot < keep`) and wrapping window writes (`[keep, capacity)`)
    in a single dispatch, quantizing on the fly for `q8` / `q4`.
    """
    slot_calc = """
    // wparams = [keep, capacity, write_pos, n_tokens]
    int keep = wparams[0];
    int cap = wparams[1];
    int wpos = wparams[2];
    int n_tok = wparams[3];
    int phys;
    if (wpos + int(tok) < keep) {
        phys = wpos + int(tok);
    } else if (wpos < keep) {
        // Straddles end of sink into start of window
        int win_off = (wpos + int(tok)) - keep;
        int win_cap = cap - keep;
        phys = keep + (win_off % win_cap);
    } else {
        int win_cap = cap - keep;
        int rel = (wpos - keep) + int(tok);
        phys = keep + (rel >= win_cap ? rel - win_cap : rel);
    }
"""
    if kv_mode == "bf16":
        src = f"""
    uint lane = thread_position_in_grid.x; // 0..31 -> 8 dims each = 256
    uint tok = thread_position_in_grid.y;  // 0..n-1
    uint h = thread_position_in_grid.z;    // 0..3
    {slot_calc}
    uint base_d = lane * 8;
    size_t src_off = (size_t(h) * size_t(n_tok) + size_t(tok)) * 256 + base_d;
    size_t dst_off = (size_t(h) * size_t(cap) + size_t(phys)) * 256 + base_d;
    device bfloat16_t* kd = const_cast<device bfloat16_t*>(K_ring) + dst_off;
    device bfloat16_t* vd = const_cast<device bfloat16_t*>(V_ring) + dst_off;
    *(device bfloat4*)(kd)     = *(const device bfloat4*)(k_new + src_off);
    *(device bfloat4*)(kd + 4) = *(const device bfloat4*)(k_new + src_off + 4);
    *(device bfloat4*)(vd)     = *(const device bfloat4*)(v_new + src_off);
    *(device bfloat4*)(vd + 4) = *(const device bfloat4*)(v_new + src_off + 4);
    if (lane == 0 && tok == 0 && h == 0) done[0] = phys;
"""
        return mx.fast.metal_kernel(
            name="macjarvis_ring_write_bf16",
            input_names=["K_ring", "V_ring", "k_new", "v_new", "wparams"],
            output_names=["done"],
            source=src,
        )

    if kv_mode == "q8":
        # 8 lanes per 64-elem quantization group (group_id = lane >> 3, local = lane & 7)
        src = f"""
    uint lane = thread_position_in_grid.x;
    uint tok = thread_position_in_grid.y;
    uint h = thread_position_in_grid.z;
    {slot_calc}
    uint base_d = lane * 8;
    uint grp = lane >> 3;
    size_t src_off = (size_t(h) * size_t(n_tok) + size_t(tok)) * 256 + base_d;
    size_t dst_off = (size_t(h) * size_t(cap) + size_t(phys)) * 256 + base_d;
    size_t sc_off  = (size_t(h) * size_t(cap) + size_t(phys)) * 4 + grp;

    float4 k0 = float4(*(const device bfloat4*)(k_new + src_off));
    float4 k1 = float4(*(const device bfloat4*)(k_new + src_off + 4));
    float kmax = max(max(max(abs(k0.x), abs(k0.y)), max(abs(k0.z), abs(k0.w))),
                     max(max(abs(k1.x), abs(k1.y)), max(abs(k1.z), abs(k1.w))));
    // Reduce across 8 lanes of this 64-element group via xor-shuffle (1, 2, 4)
    kmax = max(kmax, simd_shuffle_xor(kmax, 1));
    kmax = max(kmax, simd_shuffle_xor(kmax, 2));
    kmax = max(kmax, simd_shuffle_xor(kmax, 4));
    float ksc = max(kmax / 127.0f, 1e-8f);
    float kinv = 1.0f / ksc;
    char4 kq0 = char4(clamp(rint(k0 * kinv), -127.0f, 127.0f));
    char4 kq1 = char4(clamp(rint(k1 * kinv), -127.0f, 127.0f));
    device int8_t* kd = const_cast<device int8_t*>(K_q) + dst_off;
    *(device char4*)(kd)     = kq0;
    *(device char4*)(kd + 4) = kq1;
    if ((lane & 7) == 0) const_cast<device bfloat16_t*>(K_s)[sc_off] = bfloat16_t(ksc);

    float4 v0 = float4(*(const device bfloat4*)(v_new + src_off));
    float4 v1 = float4(*(const device bfloat4*)(v_new + src_off + 4));
    float vmax = max(max(max(abs(v0.x), abs(v0.y)), max(abs(v0.z), abs(v0.w))),
                     max(max(abs(v1.x), abs(v1.y)), max(abs(v1.z), abs(v1.w))));
    vmax = max(vmax, simd_shuffle_xor(vmax, 1));
    vmax = max(vmax, simd_shuffle_xor(vmax, 2));
    vmax = max(vmax, simd_shuffle_xor(vmax, 4));
    float vsc = max(vmax / 127.0f, 1e-8f);
    float vinv = 1.0f / vsc;
    char4 vq0 = char4(clamp(rint(v0 * vinv), -127.0f, 127.0f));
    char4 vq1 = char4(clamp(rint(v1 * vinv), -127.0f, 127.0f));
    device int8_t* vd = const_cast<device int8_t*>(V_q) + dst_off;
    *(device char4*)(vd)     = vq0;
    *(device char4*)(vd + 4) = vq1;
    if ((lane & 7) == 0) const_cast<device bfloat16_t*>(V_s)[sc_off] = bfloat16_t(vsc);

    if (lane == 0 && tok == 0 && h == 0) done[0] = phys;
"""
        return mx.fast.metal_kernel(
            name="macjarvis_ring_write_q8",
            input_names=["K_q", "K_s", "V_q", "V_s", "k_new", "v_new", "wparams"],
            output_names=["done"],
            source=src,
        )

    # q4 affine (group_size=64, 8 unsigned 4-bit nibbles packed in one uint32 per lane)
    src = f"""
    uint lane = thread_position_in_grid.x;
    uint tok = thread_position_in_grid.y;
    uint h = thread_position_in_grid.z;
    {slot_calc}
    uint base_d = lane * 8;
    uint grp = lane >> 3;
    size_t src_off = (size_t(h) * size_t(n_tok) + size_t(tok)) * 256 + base_d;
    size_t dst_off = (size_t(h) * size_t(cap) + size_t(phys)) * 32 + lane;
    size_t sc_off  = (size_t(h) * size_t(cap) + size_t(phys)) * 4 + grp;

    float4 k0 = float4(*(const device bfloat4*)(k_new + src_off));
    float4 k1 = float4(*(const device bfloat4*)(k_new + src_off + 4));
    float kmin = min(min(min(k0.x, k0.y), min(k0.z, k0.w)), min(min(k1.x, k1.y), min(k1.z, k1.w)));
    float kmax = max(max(max(k0.x, k0.y), max(k0.z, k0.w)), max(max(k1.x, k1.y), max(k1.z, k1.w)));
    kmin = min(kmin, simd_shuffle_xor(kmin, 1)); kmin = min(kmin, simd_shuffle_xor(kmin, 2)); kmin = min(kmin, simd_shuffle_xor(kmin, 4));
    kmax = max(kmax, simd_shuffle_xor(kmax, 1)); kmax = max(kmax, simd_shuffle_xor(kmax, 2)); kmax = max(kmax, simd_shuffle_xor(kmax, 4));
    float ksc = max((kmax - kmin) / 15.0f, 1e-8f);
    float kinv = 1.0f / ksc;
    uint4 kq0 = uint4(clamp(rint((k0 - kmin) * kinv), 0.0f, 15.0f));
    uint4 kq1 = uint4(clamp(rint((k1 - kmin) * kinv), 0.0f, 15.0f));
    uint32_t kw = (kq0.x) | (kq0.y << 4) | (kq0.z << 8) | (kq0.w << 12)
                | (kq1.x << 16) | (kq1.y << 20) | (kq1.z << 24) | (kq1.w << 28);
    const_cast<device uint32_t*>(K_q)[dst_off] = kw;
    if ((lane & 7) == 0) {{
        const_cast<device bfloat16_t*>(K_s)[sc_off] = bfloat16_t(ksc);
        const_cast<device bfloat16_t*>(K_b)[sc_off] = bfloat16_t(kmin);
    }}

    float4 v0 = float4(*(const device bfloat4*)(v_new + src_off));
    float4 v1 = float4(*(const device bfloat4*)(v_new + src_off + 4));
    float vmin = min(min(min(v0.x, v0.y), min(v0.z, v0.w)), min(min(v1.x, v1.y), min(v1.z, v1.w)));
    float vmax = max(max(max(v0.x, v0.y), max(v0.z, v0.w)), max(max(v1.x, v1.y), max(v1.z, v1.w)));
    vmin = min(vmin, simd_shuffle_xor(vmin, 1)); vmin = min(vmin, simd_shuffle_xor(vmin, 2)); vmin = min(vmin, simd_shuffle_xor(vmin, 4));
    vmax = max(vmax, simd_shuffle_xor(vmax, 1)); vmax = max(vmax, simd_shuffle_xor(vmax, 2)); vmax = max(vmax, simd_shuffle_xor(vmax, 4));
    float vsc = max((vmax - vmin) / 15.0f, 1e-8f);
    float vinv = 1.0f / vsc;
    uint4 vq0 = uint4(clamp(rint((v0 - vmin) * vinv), 0.0f, 15.0f));
    uint4 vq1 = uint4(clamp(rint((v1 - vmin) * vinv), 0.0f, 15.0f));
    uint32_t vw = (vq0.x) | (vq0.y << 4) | (vq0.z << 8) | (vq0.w << 12)
                | (vq1.x << 16) | (vq1.y << 20) | (vq1.z << 24) | (vq1.w << 28);
    const_cast<device uint32_t*>(V_q)[dst_off] = vw;
    if ((lane & 7) == 0) {{
        const_cast<device bfloat16_t*>(V_s)[sc_off] = bfloat16_t(vsc);
        const_cast<device bfloat16_t*>(V_b)[sc_off] = bfloat16_t(vmin);
    }}

    if (lane == 0 && tok == 0 && h == 0) done[0] = phys;
"""
    return mx.fast.metal_kernel(
        name="macjarvis_ring_write_q4",
        input_names=["K_q", "K_s", "K_b", "V_q", "V_s", "V_b", "k_new", "v_new", "wparams"],
        output_names=["done"],
        source=src,
    )


def ring_flash_decode(
    q_rot: mx.array,
    kv_buffers: tuple[mx.array, ...],
    *,
    kv_mode: KVMode,
    budget: int,
    keep: int,
    ring_start: int,
    length: int,
    scale: float,
    rope_base: float = 1e7,
    write_dep: mx.array | None = None,
) -> mx.array:
    """Run compile-time specialized `8K/16K/32K` Metal Ring FlashAttention for `L == 1` decode."""
    k_p1, k_p2, n_splits = get_ring_flash_kernels(kv_mode, budget)
    dep = write_dep if write_dep is not None else mx.zeros((1,), dtype=mx.int32)
    params = mx.array([keep, ring_start, length], dtype=mx.int32)
    scale_val = mx.array([scale], dtype=mx.float32)
    rope_const = rope_freq_table(QWEN35_ROTARY_DIM, rope_base)
    tg_y = min(4, n_splits)

    po, pm, pl = k_p1(
        inputs=[q_rot, *kv_buffers, rope_const, params, scale_val, dep],
        grid=(32, n_splits, QWEN35_HKV),
        threadgroup=(32, tg_y, 1),
        output_shapes=[(QWEN35_HQ, n_splits, QWEN35_HEAD_DIM), (QWEN35_HQ, n_splits), (QWEN35_HQ, n_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    return k_p2(
        inputs=[po, pm, pl],
        grid=(32, 1, QWEN35_HQ),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, QWEN35_HQ, 1, QWEN35_HEAD_DIM)],
        output_dtypes=[mx.bfloat16],
    )[0]


# ==============================================================================
# Fused Ring-FA v3 (Slim-Register M4 Decode Pipeline):
#   Stage 0 (ring_prep_write): 1 tiny 16-SG dispatch fusing q_norm + RoPE(q) +
#           k_norm + in-place ring_write_{bf16,q8,q4} directly from raw Q_proj/K_raw/V_raw.
#   Stage 1 (ultra-slim Pass 1): minimal register footprint for maximum M4 GPU occupancy,
#           coalesced 64-bit uint2 Q8 loads + deferred scalar ks/vs multiplies.
#   Stage 2 (fused Pass 2 gated): split reduction + * sigmoid(gate) -> flat (1, 1, 4096).
# Collapses 12 per-layer ops (96/tok) into 3 slim Metal dispatches, 0 copies, 0 register spill.
# ==============================================================================

FUSED_V3_BUDGET_SPLITS: dict[int, int] = {
    8192: 64,
    16384: 64,
    32768: 256,
}


def _make_seg_helper_v3(kv_mode: KVMode, budget: int, n_splits: int) -> str:
    if kv_mode == "bf16":
        kv_params = "const device bfloat16_t* K_head, const device bfloat16_t* V_head"
        k_body = """
                const device bfloat16_t* kp = K_head + size_t(phys) * 256;
                float4 k0 = float4(*(const device bfloat4*)(kp));
                float4 k1 = float4(*(const device bfloat4*)(kp + 4));
                float4 kp0 = simd_shuffle_xor(k0, 4);
                float4 kp1 = simd_shuffle_xor(k1, 4);
                if (is_rot) {
                    if (!is_hi_rot) {
                        k0 = fma(k0, c0, -kp0 * s0_r);
                        k1 = fma(k1, c1, -kp1 * s1_r);
                    } else {
                        k0 = fma(k0, c0,  kp0 * s0_r);
                        k1 = fma(k1, c1,  kp1 * s1_r);
                    }
                    float4 nc0 = fma(c0, cs0, -s0_r * ss0); s0_r = fma(s0_r, cs0, c0 * ss0); c0 = nc0;
                    float4 nc1 = fma(c1, cs1, -s1_r * ss1); s1_r = fma(s1_r, cs1, c1 * ss1); c1 = nc1;
                }
                half4 hk0 = half4(k0), hk1 = half4(k1);
                half4 p0 = fma(q0a, hk0, q0b * hk1);
                half4 p1 = fma(q1a, hk0, q1b * hk1);
                half4 p2 = fma(q2a, hk0, q2b * hk1);
                half4 p3 = fma(q3a, hk0, q3b * hk1);
                float sc0 = simd_sum(float((p0.x + p0.y) + (p0.z + p0.w)));
                float sc1 = simd_sum(float((p1.x + p1.y) + (p1.z + p1.w)));
                float sc2 = simd_sum(float((p2.x + p2.y) + (p2.z + p2.w)));
                float sc3 = simd_sum(float((p3.x + p3.y) + (p3.z + p3.w)));"""
        v_accum_blk = """
                const device bfloat16_t* vp = V_head + size_t(phys) * 256;
                float4 v0 = float4(*(const device bfloat4*)(vp));
                float4 v1 = float4(*(const device bfloat4*)(vp + 4));
                float w0 = metal::exp2(s0[u] - m0); l0 += w0; o0a = fma(v0, w0, o0a); o0b = fma(v1, w0, o0b);
                float w1 = metal::exp2(s1[u] - m1); l1 += w1; o1a = fma(v0, w1, o1a); o1b = fma(v1, w1, o1b);
                float w2 = metal::exp2(s2[u] - m2); l2 += w2; o2a = fma(v0, w2, o2a); o2b = fma(v1, w2, o2b);
                float w3 = metal::exp2(s3[u] - m3); l3 += w3; o3a = fma(v0, w3, o3a); o3b = fma(v1, w3, o3b);"""
        v_load_tail = """
            const device bfloat16_t* vp = V_head + size_t(phys) * 256;
            float4 v0 = float4(*(const device bfloat4*)(vp));
            float4 v1 = float4(*(const device bfloat4*)(vp + 4));"""
    elif kv_mode == "q8":
        kv_params = (
            "const device int8_t* K_head, const device bfloat16_t* Ks_head, "
            "const device int8_t* V_head, const device bfloat16_t* Vs_head"
        )
        # 64-bit coalesced uint2 loads + eager scale (verified fastest in 20-trial interleaved M4 Pro ablation)
        k_body = """
                uint2 rk = *(const device uint2*)(K_head + size_t(phys) * 256);
                float ks = static_cast<float>(Ks_head[size_t(phys) * 4]);
                float4 k0 = float4(as_type<char4>(rk.x)) * ks;
                float4 k1 = float4(as_type<char4>(rk.y)) * ks;
                float4 kp0 = simd_shuffle_xor(k0, 4);
                float4 kp1 = simd_shuffle_xor(k1, 4);
                if (is_rot) {
                    if (!is_hi_rot) {
                        k0 = fma(k0, c0, -kp0 * s0_r);
                        k1 = fma(k1, c1, -kp1 * s1_r);
                    } else {
                        k0 = fma(k0, c0,  kp0 * s0_r);
                        k1 = fma(k1, c1,  kp1 * s1_r);
                    }
                    float4 nc0 = fma(c0, cs0, -s0_r * ss0); s0_r = fma(s0_r, cs0, c0 * ss0); c0 = nc0;
                    float4 nc1 = fma(c1, cs1, -s1_r * ss1); s1_r = fma(s1_r, cs1, c1 * ss1); c1 = nc1;
                }
                half4 hk0 = half4(k0), hk1 = half4(k1);
                half4 p0 = fma(q0a, hk0, q0b * hk1);
                half4 p1 = fma(q1a, hk0, q1b * hk1);
                half4 p2 = fma(q2a, hk0, q2b * hk1);
                half4 p3 = fma(q3a, hk0, q3b * hk1);
                float sc0 = simd_sum(float((p0.x + p0.y) + (p0.z + p0.w)));
                float sc1 = simd_sum(float((p1.x + p1.y) + (p1.z + p1.w)));
                float sc2 = simd_sum(float((p2.x + p2.y) + (p2.z + p2.w)));
                float sc3 = simd_sum(float((p3.x + p3.y) + (p3.z + p3.w)));"""
        v_accum_blk = """
                uint2 rv = *(const device uint2*)(V_head + size_t(phys) * 256);
                float vs = static_cast<float>(Vs_head[size_t(phys) * 4]);
                float4 v0 = float4(as_type<char4>(rv.x)) * vs;
                float4 v1 = float4(as_type<char4>(rv.y)) * vs;
                float w0 = metal::exp2(s0[u] - m0); l0 += w0; o0a = fma(v0, w0, o0a); o0b = fma(v1, w0, o0b);
                float w1 = metal::exp2(s1[u] - m1); l1 += w1; o1a = fma(v0, w1, o1a); o1b = fma(v1, w1, o1b);
                float w2 = metal::exp2(s2[u] - m2); l2 += w2; o2a = fma(v0, w2, o2a); o2b = fma(v1, w2, o2b);
                float w3 = metal::exp2(s3[u] - m3); l3 += w3; o3a = fma(v0, w3, o3a); o3b = fma(v1, w3, o3b);"""
        v_load_tail = """
            uint2 rv = *(const device uint2*)(V_head + size_t(phys) * 256);
            float vs = static_cast<float>(Vs_head[size_t(phys) * 4]);
            float4 v0 = float4(as_type<char4>(rv.x)) * vs;
            float4 v1 = float4(as_type<char4>(rv.y)) * vs;"""
    elif kv_mode == "q4":
        kv_params = (
            "const device uint32_t* K_head, const device bfloat16_t* Ks_head, const device bfloat16_t* Kb_head, "
            "const device uint32_t* V_head, const device bfloat16_t* Vs_head, const device bfloat16_t* Vb_head"
        )
        k_body = """
                uint32_t kw = K_head[size_t(phys) * 32];
                float ks = static_cast<float>(Ks_head[size_t(phys) * 4]);
                float kb = static_cast<float>(Kb_head[size_t(phys) * 4]);
                float4 k0 = fma(float4(float(kw & 0xFu), float((kw >> 4) & 0xFu), float((kw >> 8) & 0xFu), float((kw >> 12) & 0xFu)), ks, kb);
                float4 k1 = fma(float4(float((kw >> 16) & 0xFu), float((kw >> 20) & 0xFu), float((kw >> 24) & 0xFu), float((kw >> 28) & 0xFu)), ks, kb);
                float4 kp0 = simd_shuffle_xor(k0, 4);
                float4 kp1 = simd_shuffle_xor(k1, 4);
                if (is_rot) {
                    if (!is_hi_rot) {
                        k0 = fma(k0, c0, -kp0 * s0_r);
                        k1 = fma(k1, c1, -kp1 * s1_r);
                    } else {
                        k0 = fma(k0, c0,  kp0 * s0_r);
                        k1 = fma(k1, c1,  kp1 * s1_r);
                    }
                    float4 nc0 = fma(c0, cs0, -s0_r * ss0); s0_r = fma(s0_r, cs0, c0 * ss0); c0 = nc0;
                    float4 nc1 = fma(c1, cs1, -s1_r * ss1); s1_r = fma(s1_r, cs1, c1 * ss1); c1 = nc1;
                }
                half4 hk0 = half4(k0), hk1 = half4(k1);
                half4 p0 = fma(q0a, hk0, q0b * hk1);
                half4 p1 = fma(q1a, hk0, q1b * hk1);
                half4 p2 = fma(q2a, hk0, q2b * hk1);
                half4 p3 = fma(q3a, hk0, q3b * hk1);
                float sc0 = simd_sum(float((p0.x + p0.y) + (p0.z + p0.w)));
                float sc1 = simd_sum(float((p1.x + p1.y) + (p1.z + p1.w)));
                float sc2 = simd_sum(float((p2.x + p2.y) + (p2.z + p2.w)));
                float sc3 = simd_sum(float((p3.x + p3.y) + (p3.z + p3.w)));"""
        v_accum_blk = """
                uint32_t vw = V_head[size_t(phys) * 32];
                float vs = static_cast<float>(Vs_head[size_t(phys) * 4]);
                float vb = static_cast<float>(Vb_head[size_t(phys) * 4]);
                float4 v0 = fma(float4(float(vw & 0xFu), float((vw >> 4) & 0xFu), float((vw >> 8) & 0xFu), float((vw >> 12) & 0xFu)), vs, vb);
                float4 v1 = fma(float4(float((vw >> 16) & 0xFu), float((vw >> 20) & 0xFu), float((vw >> 24) & 0xFu), float((vw >> 28) & 0xFu)), vs, vb);
                float w0 = metal::exp2(s0[u] - m0); l0 += w0; o0a = fma(v0, w0, o0a); o0b = fma(v1, w0, o0b);
                float w1 = metal::exp2(s1[u] - m1); l1 += w1; o1a = fma(v0, w1, o1a); o1b = fma(v1, w1, o1b);
                float w2 = metal::exp2(s2[u] - m2); l2 += w2; o2a = fma(v0, w2, o2a); o2b = fma(v1, w2, o2b);
                float w3 = metal::exp2(s3[u] - m3); l3 += w3; o3a = fma(v0, w3, o3a); o3b = fma(v1, w3, o3b);"""
        v_load_tail = """
            uint32_t vw = V_head[size_t(phys) * 32];
            float vs = static_cast<float>(Vs_head[size_t(phys) * 4]);
            float vb = static_cast<float>(Vb_head[size_t(phys) * 4]);
            float4 v0 = fma(float4(float(vw & 0xFu), float((vw >> 4) & 0xFu), float((vw >> 8) & 0xFu), float((vw >> 12) & 0xFu)), vs, vb);
            float4 v1 = fma(float4(float((vw >> 16) & 0xFu), float((vw >> 20) & 0xFu), float((vw >> 24) & 0xFu), float((vw >> 28) & 0xFu)), vs, vb);"""
    else:
        raise ValueError(f"Unsupported kv_mode={kv_mode!r}")

    return f"""
static inline void run_ring_seg_v3_{kv_mode}_b{budget}_s{n_splits}(
    int p_start, int count, int phys_start,
    bool is_rot, bool is_hi_rot,
    float4 f0, float4 f1, float4 cs0, float4 cs1, float4 ss0, float4 ss1,
    {kv_params},
    half4 q0a, half4 q0b, half4 q1a, half4 q1b,
    half4 q2a, half4 q2b, half4 q3a, half4 q3b,
    thread float& m0, thread float& l0, thread float4& o0a, thread float4& o0b,
    thread float& m1, thread float& l1, thread float4& o1a, thread float4& o1b,
    thread float& m2, thread float& l2, thread float4& o2a, thread float4& o2b,
    thread float& m3, thread float& l3, thread float4& o3a, thread float4& o3b
) {{
    if (count <= 0) return;

    for (int blk = 0; blk < count; blk += 64) {{
        int blk_n = min(64, count - blk);
        float4 c0 = float4(1.0f), s0_r = float4(0.0f);
        float4 c1 = float4(1.0f), s1_r = float4(0.0f);
        if (is_rot) {{
            float fp = float(p_start + blk);
            c0 = metal::cos(fp * f0); s0_r = metal::sin(fp * f0);
            c1 = metal::cos(fp * f1); s1_r = metal::sin(fp * f1);
        }}

        int blk_n4 = blk_n & ~3;
        for (int i = 0; i < blk_n4; i += 4) {{
            float s0[4], s1[4], s2[4], s3[4];
            int base_phys = phys_start + blk + i;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {{
                int phys = base_phys + u;
                {k_body}
                s0[u] = sc0; s1[u] = sc1; s2[u] = sc2; s3[u] = sc3;
            }}
            float bm0 = max(max(s0[0], s0[1]), max(s0[2], s0[3]));
            float bm1 = max(max(s1[0], s1[1]), max(s1[2], s1[3]));
            float bm2 = max(max(s2[0], s2[1]), max(s2[2], s2[3]));
            float bm3 = max(max(s3[0], s3[1]), max(s3[2], s3[3]));
            if (bm0 > m0) {{ float a = (m0 == -INFINITY) ? 0.0f : metal::exp2(m0 - bm0); l0 *= a; o0a *= a; o0b *= a; m0 = bm0; }}
            if (bm1 > m1) {{ float a = (m1 == -INFINITY) ? 0.0f : metal::exp2(m1 - bm1); l1 *= a; o1a *= a; o1b *= a; m1 = bm1; }}
            if (bm2 > m2) {{ float a = (m2 == -INFINITY) ? 0.0f : metal::exp2(m2 - bm2); l2 *= a; o2a *= a; o2b *= a; m2 = bm2; }}
            if (bm3 > m3) {{ float a = (m3 == -INFINITY) ? 0.0f : metal::exp2(m3 - bm3); l3 *= a; o3a *= a; o3b *= a; m3 = bm3; }}
            #pragma unroll
            for (int u = 0; u < 4; ++u) {{
                int phys = base_phys + u;
                {v_accum_blk}
            }}
        }}
        for (int i = blk_n4; i < blk_n; ++i) {{
            int phys = phys_start + blk + i;
            {k_body}
            {v_load_tail}
            if (sc0 > m0) {{ float a = (m0 == -INFINITY) ? 0.0f : metal::exp2(m0 - sc0); l0 = fma(l0, a, 1.0f); o0a = fma(o0a, a, v0); o0b = fma(o0b, a, v1); m0 = sc0; }}
            else          {{ float w = metal::exp2(sc0 - m0); l0 += w; o0a = fma(v0, w, o0a); o0b = fma(v1, w, o0b); }}
            if (sc1 > m1) {{ float a = (m1 == -INFINITY) ? 0.0f : metal::exp2(m1 - sc1); l1 = fma(l1, a, 1.0f); o1a = fma(o1a, a, v0); o1b = fma(o1b, a, v1); m1 = sc1; }}
            else          {{ float w = metal::exp2(sc1 - m1); l1 += w; o1a = fma(v0, w, o1a); o1b = fma(v1, w, o1b); }}
            if (sc2 > m2) {{ float a = (m2 == -INFINITY) ? 0.0f : metal::exp2(m2 - sc2); l2 = fma(l2, a, 1.0f); o2a = fma(o2a, a, v0); o2b = fma(o2b, a, v1); m2 = sc2; }}
            else          {{ float w = metal::exp2(sc2 - m2); l2 += w; o2a = fma(v0, w, o2a); o2b = fma(v1, w, o2b); }}
            if (sc3 > m3) {{ float a = (m3 == -INFINITY) ? 0.0f : metal::exp2(m3 - sc3); l3 = fma(l3, a, 1.0f); o3a = fma(o3a, a, v0); o3b = fma(o3b, a, v1); m3 = sc3; }}
            else          {{ float w = metal::exp2(sc3 - m3); l3 += w; o3a = fma(v0, w, o3a); o3b = fma(v1, w, o3b); }}
        }}
    }}
}}
"""


@lru_cache(maxsize=32)
def get_ring_fused_decode_kernels(kv_mode: KVMode, budget: int, n_splits: int | None = None):
    """Compile and cache Slim-Register Fused Ring-FA v3 (prep_write, p1_slim, p2_gated, n_splits)."""
    if budget not in FUSED_V3_BUDGET_SPLITS:
        raise ValueError(f"Budget {budget} not in specialized budgets {tuple(FUSED_V3_BUDGET_SPLITS)}")
    ns = FUSED_V3_BUDGET_SPLITS[budget] if n_splits is None else int(n_splits)
    header = _make_seg_helper_v3(kv_mode, budget, ns)

    if kv_mode == "bf16":
        prep_inputs = ["Q_proj", "K_raw", "V_raw", "QW", "KW", "K_ring", "V_ring", "rope_const", "params", "scale_eps"]
        prep_write = f"""
        constexpr size_t HEAD_STRIDE = size_t({budget}) * 256;
        device bfloat16_t* kd = const_cast<device bfloat16_t*>(K_ring) + size_t(kv_h) * HEAD_STRIDE + size_t(wpos) * 256 + base_d;
        device bfloat16_t* vd = const_cast<device bfloat16_t*>(V_ring) + size_t(kv_h) * HEAD_STRIDE + size_t(wpos) * 256 + base_d;
        *(device bfloat4*)(kd)     = k_bf0;
        *(device bfloat4*)(kd + 4) = k_bf1;
        *(device bfloat4*)(vd)     = v_bf0;
        *(device bfloat4*)(vd + 4) = v_bf1;"""
        p1_inputs = ["Q_scaled", "K_ring", "V_ring", "rope_const", "params"]
        kv_setup = f"""
    constexpr size_t HEAD_STRIDE = size_t({budget}) * 256;
    const device bfloat16_t* K_head = K_ring + size_t(kv_h) * HEAD_STRIDE + base_d;
    const device bfloat16_t* V_head = V_ring + size_t(kv_h) * HEAD_STRIDE + base_d;"""
        kv_call = "K_head, V_head"
    elif kv_mode == "q8":
        prep_inputs = ["Q_proj", "K_raw", "V_raw", "QW", "KW", "K_q", "K_s", "V_q", "V_s", "rope_const", "params", "scale_eps"]
        prep_write = f"""
        uint grp = lane >> 3;
        constexpr size_t Q_STRIDE = size_t({budget}) * 256;
        constexpr size_t S_STRIDE = size_t({budget}) * 4;
        float4 kf0 = float4(k_bf0), kf1 = float4(k_bf1);
        float kmax = max(max(max(abs(kf0.x), abs(kf0.y)), max(abs(kf0.z), abs(kf0.w))),
                         max(max(abs(kf1.x), abs(kf1.y)), max(abs(kf1.z), abs(kf1.w))));
        kmax = max(kmax, simd_shuffle_xor(kmax, 1));
        kmax = max(kmax, simd_shuffle_xor(kmax, 2));
        kmax = max(kmax, simd_shuffle_xor(kmax, 4));
        float ksc = max(kmax / 127.0f, 1e-8f);
        float kinv = 1.0f / ksc;
        char4 kq0 = char4(clamp(rint(kf0 * kinv), -127.0f, 127.0f));
        char4 kq1 = char4(clamp(rint(kf1 * kinv), -127.0f, 127.0f));
        device int8_t* kd = const_cast<device int8_t*>(K_q) + size_t(kv_h) * Q_STRIDE + size_t(wpos) * 256 + base_d;
        *(device char4*)(kd)     = kq0;
        *(device char4*)(kd + 4) = kq1;
        if ((lane & 7) == 0) const_cast<device bfloat16_t*>(K_s)[size_t(kv_h) * S_STRIDE + size_t(wpos) * 4 + grp] = bfloat16_t(ksc);

        float4 vf0 = float4(v_bf0), vf1 = float4(v_bf1);
        float vmax = max(max(max(abs(vf0.x), abs(vf0.y)), max(abs(vf0.z), abs(vf0.w))),
                         max(max(abs(vf1.x), abs(vf1.y)), max(abs(vf1.z), abs(vf1.w))));
        vmax = max(vmax, simd_shuffle_xor(vmax, 1));
        vmax = max(vmax, simd_shuffle_xor(vmax, 2));
        vmax = max(vmax, simd_shuffle_xor(vmax, 4));
        float vsc = max(vmax / 127.0f, 1e-8f);
        float vinv = 1.0f / vsc;
        char4 vq0 = char4(clamp(rint(vf0 * vinv), -127.0f, 127.0f));
        char4 vq1 = char4(clamp(rint(vf1 * vinv), -127.0f, 127.0f));
        device int8_t* vd = const_cast<device int8_t*>(V_q) + size_t(kv_h) * Q_STRIDE + size_t(wpos) * 256 + base_d;
        *(device char4*)(vd)     = vq0;
        *(device char4*)(vd + 4) = vq1;
        if ((lane & 7) == 0) const_cast<device bfloat16_t*>(V_s)[size_t(kv_h) * S_STRIDE + size_t(wpos) * 4 + grp] = bfloat16_t(vsc);"""
        p1_inputs = ["Q_scaled", "K_q", "K_s", "V_q", "V_s", "rope_const", "params"]
        kv_setup = f"""
    uint grp = lane >> 3;
    constexpr size_t Q_STRIDE = size_t({budget}) * 256;
    constexpr size_t S_STRIDE = size_t({budget}) * 4;
    const device int8_t* K_head = K_q + size_t(kv_h) * Q_STRIDE + base_d;
    const device bfloat16_t* Ks_head = K_s + size_t(kv_h) * S_STRIDE + grp;
    const device int8_t* V_head = V_q + size_t(kv_h) * Q_STRIDE + base_d;
    const device bfloat16_t* Vs_head = V_s + size_t(kv_h) * S_STRIDE + grp;"""
        kv_call = "K_head, Ks_head, V_head, Vs_head"
    else:
        prep_inputs = [
            "Q_proj", "K_raw", "V_raw", "QW", "KW",
            "K_q", "K_s", "K_b", "V_q", "V_s", "V_b",
            "rope_const", "params", "scale_eps",
        ]
        prep_write = f"""
        uint grp = lane >> 3;
        constexpr size_t Q_STRIDE = size_t({budget}) * 32;
        constexpr size_t S_STRIDE = size_t({budget}) * 4;
        float4 kf0 = float4(k_bf0), kf1 = float4(k_bf1);
        float kmin = min(min(min(kf0.x, kf0.y), min(kf0.z, kf0.w)), min(min(kf1.x, kf1.y), min(kf1.z, kf1.w)));
        float kmax = max(max(max(kf0.x, kf0.y), max(kf0.z, kf0.w)), max(max(kf1.x, kf1.y), max(kf1.z, kf1.w)));
        kmin = min(kmin, simd_shuffle_xor(kmin, 1)); kmin = min(kmin, simd_shuffle_xor(kmin, 2)); kmin = min(kmin, simd_shuffle_xor(kmin, 4));
        kmax = max(kmax, simd_shuffle_xor(kmax, 1)); kmax = max(kmax, simd_shuffle_xor(kmax, 2)); kmax = max(kmax, simd_shuffle_xor(kmax, 4));
        float ksc = max((kmax - kmin) / 15.0f, 1e-8f);
        float kinv = 1.0f / ksc;
        uint4 kq0 = uint4(clamp(rint((kf0 - kmin) * kinv), 0.0f, 15.0f));
        uint4 kq1 = uint4(clamp(rint((kf1 - kmin) * kinv), 0.0f, 15.0f));
        uint32_t kw = (kq0.x) | (kq0.y << 4) | (kq0.z << 8) | (kq0.w << 12)
                    | (kq1.x << 16) | (kq1.y << 20) | (kq1.z << 24) | (kq1.w << 28);
        const_cast<device uint32_t*>(K_q)[size_t(kv_h) * Q_STRIDE + size_t(wpos) * 32 + lane] = kw;
        if ((lane & 7) == 0) {{
            size_t sc_off = size_t(kv_h) * S_STRIDE + size_t(wpos) * 4 + grp;
            const_cast<device bfloat16_t*>(K_s)[sc_off] = bfloat16_t(ksc);
            const_cast<device bfloat16_t*>(K_b)[sc_off] = bfloat16_t(kmin);
        }}

        float4 vf0 = float4(v_bf0), vf1 = float4(v_bf1);
        float vmin = min(min(min(vf0.x, vf0.y), min(vf0.z, vf0.w)), min(min(vf1.x, vf1.y), min(vf1.z, vf1.w)));
        float vmax = max(max(max(vf0.x, vf0.y), max(vf0.z, vf0.w)), max(max(vf1.x, vf1.y), max(vf1.z, vf1.w)));
        vmin = min(vmin, simd_shuffle_xor(vmin, 1)); vmin = min(vmin, simd_shuffle_xor(vmin, 2)); vmin = min(vmin, simd_shuffle_xor(vmin, 4));
        vmax = max(vmax, simd_shuffle_xor(vmax, 1)); vmax = max(vmax, simd_shuffle_xor(vmax, 2)); vmax = max(vmax, simd_shuffle_xor(vmax, 4));
        float vsc = max((vmax - vmin) / 15.0f, 1e-8f);
        float vinv = 1.0f / vsc;
        uint4 vq0 = uint4(clamp(rint((vf0 - vmin) * vinv), 0.0f, 15.0f));
        uint4 vq1 = uint4(clamp(rint((vf1 - vmin) * vinv), 0.0f, 15.0f));
        uint32_t vw = (vq0.x) | (vq0.y << 4) | (vq0.z << 8) | (vq0.w << 12)
                    | (vq1.x << 16) | (vq1.y << 20) | (vq1.z << 24) | (vq1.w << 28);
        const_cast<device uint32_t*>(V_q)[size_t(kv_h) * Q_STRIDE + size_t(wpos) * 32 + lane] = vw;
        if ((lane & 7) == 0) {{
            size_t sc_off = size_t(kv_h) * S_STRIDE + size_t(wpos) * 4 + grp;
            const_cast<device bfloat16_t*>(V_s)[sc_off] = bfloat16_t(vsc);
            const_cast<device bfloat16_t*>(V_b)[sc_off] = bfloat16_t(vmin);
        }}"""
        p1_inputs = ["Q_scaled", "K_q", "K_s", "K_b", "V_q", "V_s", "V_b", "rope_const", "params"]
        kv_setup = f"""
    uint grp = lane >> 3;
    constexpr size_t Q_STRIDE = size_t({budget}) * 32;
    constexpr size_t S_STRIDE = size_t({budget}) * 4;
    const device uint32_t* K_head = K_q + size_t(kv_h) * Q_STRIDE + lane;
    const device bfloat16_t* Ks_head = K_s + size_t(kv_h) * S_STRIDE + grp;
    const device bfloat16_t* Kb_head = K_b + size_t(kv_h) * S_STRIDE + grp;
    const device uint32_t* V_head = V_q + size_t(kv_h) * Q_STRIDE + lane;
    const device bfloat16_t* Vs_head = V_s + size_t(kv_h) * S_STRIDE + grp;
    const device bfloat16_t* Vb_head = V_b + size_t(kv_h) * S_STRIDE + grp;"""
        kv_call = "K_head, Ks_head, Kb_head, V_head, Vs_head, Vb_head"

    # Stage 0: 16 simdgroups (1 per Q head). All 16 do q_norm + RoPE(q) * q_scale -> Q_scaled (fp16);
    # the first 4 (q_h < 4) also do k_norm + in-place ring_write(wpos).
    prep_src = f"""
    constexpr float LOG2E = 1.4426950408889634f;
    uint lane = thread_position_in_threadgroup.x;
    uint q_h = thread_position_in_grid.z;
    uint base_d = lane * 8;

    int length = params[2];
    int wpos = params[3];
    float q_scale = scale_eps[0] * LOG2E;
    float eps = scale_eps[1];

    const device bfloat16_t* qp = Q_proj + size_t(q_h) * 512 + base_d;
    bfloat4 qwa = *(const device bfloat4*)(QW + base_d);
    bfloat4 qwb = *(const device bfloat4*)(QW + base_d + 4);
    float4 qa = float4(*(const device bfloat4*)(qp));
    float4 qb = float4(*(const device bfloat4*)(qp + 4));
    float q_ss = simd_sum(dot(qa, qa) + dot(qb, qb));
    float q_inv = metal::rsqrt(q_ss * (1.0f / 256.0f) + eps);
    qa = float4(bfloat4(qa * q_inv) * qwa);
    qb = float4(bfloat4(qb * q_inv) * qwb);

    float4 qpa = simd_shuffle_xor(qa, 4);
    float4 qpb = simd_shuffle_xor(qb, 4);
    if (lane < 8) {{
        uint rot_off = (lane & 3) * 8;
        float pos = float(length - 1);
        float4 f0 = *(const device float4*)(rope_const + rot_off);
        float4 f1 = *(const device float4*)(rope_const + rot_off + 4);
        float4 c0 = metal::cos(pos * f0), s0 = metal::sin(pos * f0);
        float4 c1 = metal::cos(pos * f1), s1 = metal::sin(pos * f1);
        if (lane < 4) {{ qa = fma(qa, c0, -qpa * s0); qb = fma(qb, c1, -qpb * s1); }}
        else          {{ qa = fma(qa, c0,  qpa * s0); qb = fma(qb, c1,  qpb * s1); }}
    }}
    device half* qdst = Q_scaled + size_t(q_h) * 256 + base_d;
    *(device half4*)(qdst)     = half4(float4(bfloat4(qa)) * q_scale);
    *(device half4*)(qdst + 4) = half4(float4(bfloat4(qb)) * q_scale);

    if (q_h < 4) {{
        uint kv_h = q_h;
        const device bfloat16_t* krp = K_raw + size_t(kv_h) * 256 + base_d;
        const device bfloat16_t* vrp = V_raw + size_t(kv_h) * 256 + base_d;
        bfloat4 kwa = *(const device bfloat4*)(KW + base_d);
        bfloat4 kwb = *(const device bfloat4*)(KW + base_d + 4);
        float4 ka = float4(*(const device bfloat4*)(krp));
        float4 kb = float4(*(const device bfloat4*)(krp + 4));
        float k_ss = simd_sum(dot(ka, ka) + dot(kb, kb));
        float k_inv = metal::rsqrt(k_ss * (1.0f / 256.0f) + eps);
        bfloat4 k_bf0 = bfloat4(ka * k_inv) * kwa;
        bfloat4 k_bf1 = bfloat4(kb * k_inv) * kwb;
        bfloat4 v_bf0 = *(const device bfloat4*)(vrp);
        bfloat4 v_bf1 = *(const device bfloat4*)(vrp + 4);
        {prep_write}
    }}
"""

    # Stage 1: Ultra-slim Pass 1 (minimal register pressure -> full M4 GPU occupancy!)
    fn_name = f"run_ring_seg_v3_{kv_mode}_b{budget}_s{ns}"
    p1_src = f"""
    constexpr int D = 256;
    constexpr int BUDGET = {budget};
    constexpr int N_SPLITS = {ns};

    uint lane = thread_position_in_threadgroup.x;
    uint split_id = thread_position_in_grid.y;
    uint kv_h = thread_position_in_grid.z;
    uint q_h0 = kv_h * 4;
    uint base_d = lane * 8;

    int keep = params[0];
    int ring_start = params[1];
    int length = params[2];

    const device half* qp0 = Q_scaled + size_t(q_h0 + 0) * D + base_d;
    const device half* qp1 = Q_scaled + size_t(q_h0 + 1) * D + base_d;
    const device half* qp2 = Q_scaled + size_t(q_h0 + 2) * D + base_d;
    const device half* qp3 = Q_scaled + size_t(q_h0 + 3) * D + base_d;
    half4 q0a = *(const device half4*)(qp0), q0b = *(const device half4*)(qp0 + 4);
    half4 q1a = *(const device half4*)(qp1), q1b = *(const device half4*)(qp1 + 4);
    half4 q2a = *(const device half4*)(qp2), q2b = *(const device half4*)(qp2 + 4);
    half4 q3a = *(const device half4*)(qp3), q3b = *(const device half4*)(qp3 + 4);

    float m0 = -INFINITY, l0 = 0.0f, m1 = -INFINITY, l1 = 0.0f;
    float m2 = -INFINITY, l2 = 0.0f, m3 = -INFINITY, l3 = 0.0f;
    float4 o0a = float4(0.0f), o0b = float4(0.0f), o1a = float4(0.0f), o1b = float4(0.0f);
    float4 o2a = float4(0.0f), o2b = float4(0.0f), o3a = float4(0.0f), o3b = float4(0.0f);

    {kv_setup}

    int chunk = (length + N_SPLITS - 1) / N_SPLITS;
    int t_start = int(split_id) * chunk;
    int t_end = min(t_start + chunk, length);

    bool is_rot = (lane < 8);
    bool is_hi_rot = (lane >= 4);
    uint rot_off = (lane & 3) * 8;
    float4 f0 = float4(0.0f), f1 = float4(0.0f);
    float4 cs0 = float4(1.0f), cs1 = float4(1.0f);
    float4 ss0 = float4(0.0f), ss1 = float4(0.0f);
    if (is_rot) {{
        f0  = *(const device float4*)(rope_const + rot_off);
        f1  = *(const device float4*)(rope_const + rot_off + 4);
        cs0 = *(const device float4*)(rope_const + 32 + rot_off);
        cs1 = *(const device float4*)(rope_const + 32 + rot_off + 4);
        ss0 = *(const device float4*)(rope_const + 64 + rot_off);
        ss1 = *(const device float4*)(rope_const + 64 + rot_off + 4);
    }}

    if (t_start < t_end) {{
        int seg0_end = min(length, keep);
        int win_len = max(0, length - keep);
        int seg1_len = min(win_len, BUDGET - ring_start);
        int seg1_end = keep + seg1_len;

        int a0 = max(t_start, 0), b0 = min(t_end, seg0_end);
        if (a0 < b0) {fn_name}(a0, b0 - a0, a0, is_rot, is_hi_rot, f0, f1, cs0, cs1, ss0, ss1, {kv_call}, q0a, q0b, q1a, q1b, q2a, q2b, q3a, q3b, m0, l0, o0a, o0b, m1, l1, o1a, o1b, m2, l2, o2a, o2b, m3, l3, o3a, o3b);

        int a1 = max(t_start, keep), b1 = min(t_end, seg1_end);
        if (a1 < b1) {fn_name}(a1, b1 - a1, ring_start + (a1 - keep), is_rot, is_hi_rot, f0, f1, cs0, cs1, ss0, ss1, {kv_call}, q0a, q0b, q1a, q1b, q2a, q2b, q3a, q3b, m0, l0, o0a, o0b, m1, l1, o1a, o1b, m2, l2, o2a, o2b, m3, l3, o3a, o3b);

        int a2 = max(t_start, seg1_end), b2 = min(t_end, length);
        if (a2 < b2) {fn_name}(a2, b2 - a2, keep + (a2 - seg1_end), is_rot, is_hi_rot, f0, f1, cs0, cs1, ss0, ss1, {kv_call}, q0a, q0b, q1a, q1b, q2a, q2b, q3a, q3b, m0, l0, o0a, o0b, m1, l1, o1a, o1b, m2, l2, o2a, o2b, m3, l3, o3a, o3b);
    }}

    for (int h_i = 0; h_i < 4; ++h_i) {{
        size_t o_off = (size_t(q_h0 + h_i) * N_SPLITS + size_t(split_id)) * D + base_d;
        float4 oa = (h_i == 0) ? o0a : ((h_i == 1) ? o1a : ((h_i == 2) ? o2a : o3a));
        float4 ob = (h_i == 0) ? o0b : ((h_i == 1) ? o1b : ((h_i == 2) ? o2b : o3b));
        *(device float4*)(partial_o + o_off)     = oa;
        *(device float4*)(partial_o + o_off + 4) = ob;
    }}
    if (lane == 0) {{
        partial_m[size_t(q_h0 + 0) * N_SPLITS + split_id] = m0; partial_l[size_t(q_h0 + 0) * N_SPLITS + split_id] = l0;
        partial_m[size_t(q_h0 + 1) * N_SPLITS + split_id] = m1; partial_l[size_t(q_h0 + 1) * N_SPLITS + split_id] = l1;
        partial_m[size_t(q_h0 + 2) * N_SPLITS + split_id] = m2; partial_l[size_t(q_h0 + 2) * N_SPLITS + split_id] = l2;
        partial_m[size_t(q_h0 + 3) * N_SPLITS + split_id] = m3; partial_l[size_t(q_h0 + 3) * N_SPLITS + split_id] = l3;
    }}
"""

    p2_src = f"""
    constexpr int D = 256;
    constexpr int N_SPLITS = {ns};
    uint lane = thread_position_in_threadgroup.x;
    uint q_h = thread_position_in_grid.z;
    uint base_d = lane * 8;

    const device float* mp = partial_m + size_t(q_h) * N_SPLITS;
    const device float* lp = partial_l + size_t(q_h) * N_SPLITS;
    const device float* op = partial_o + size_t(q_h) * N_SPLITS * D + base_d;

    float m_max = -INFINITY;
    for (int s = 0; s < N_SPLITS; ++s) m_max = max(m_max, mp[s]);
    float l_sum = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    for (int s = 0; s < N_SPLITS; ++s) {{
        float ms = mp[s];
        if (ms == -INFINITY) continue;
        float w = metal::exp2(ms - m_max);
        l_sum = fma(lp[s], w, l_sum);
        const device float* os = op + size_t(s) * D;
        o0 = fma(*(const device float4*)(os), w, o0);
        o1 = fma(*(const device float4*)(os + 4), w, o1);
    }}
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const device bfloat16_t* gp = Q_proj + size_t(q_h) * 512 + 256 + base_d;
    float4 g0 = float4(*(const device bfloat4*)(gp));
    float4 g1 = float4(*(const device bfloat4*)(gp + 4));
    float4 sig0 = 1.0f / (1.0f + metal::exp(-g0));
    float4 sig1 = 1.0f / (1.0f + metal::exp(-g1));
    device bfloat16_t* dst = out + size_t(q_h) * D + base_d;
    *(device bfloat4*)(dst)     = bfloat4((o0 * inv_l) * sig0);
    *(device bfloat4*)(dst + 4) = bfloat4((o1 * inv_l) * sig1);
"""

    k_prep = mx.fast.metal_kernel(
        name=f"macjarvis_ring_prep_{kv_mode}_b{budget}",
        input_names=prep_inputs,
        output_names=["Q_scaled"],
        source=prep_src,
    )
    k_p1 = mx.fast.metal_kernel(
        name=f"macjarvis_ring_fa_v3s_{kv_mode}_b{budget}_s{ns}_p1",
        input_names=p1_inputs,
        output_names=["partial_o", "partial_m", "partial_l"],
        header=header,
        source=p1_src,
    )
    k_p2 = mx.fast.metal_kernel(
        name=f"macjarvis_ring_fa_v3s_s{ns}_p2_gated",
        input_names=["partial_o", "partial_m", "partial_l", "Q_proj"],
        output_names=["out"],
        source=p2_src,
    )
    return k_prep, k_p1, k_p2, ns


def ring_fused_decode(
    q_proj_out: mx.array,
    k_raw: mx.array,
    v_raw: mx.array,
    q_norm_w: mx.array,
    k_norm_w: mx.array,
    kv_buffers: tuple[mx.array, ...],
    *,
    kv_mode: KVMode,
    budget: int,
    keep: int,
    ring_start: int,
    length: int,
    wpos: int,
    scale: float,
    eps: float = 1e-6,
    rope_base: float = 1e7,
    n_splits: int | None = None,
    params_arr: mx.array | None = None,
) -> mx.array:
    """Run Slim-Register Fused Ring-FA v3 (3 slim Metal dispatches: prep+write -> FA -> reduce+gate).

    Returns flat contiguous `(1, 1, 4096)` bfloat16 ready for `o_proj(out)`.
    """
    k_prep, k_p1, k_p2, ns = get_ring_fused_decode_kernels(kv_mode, budget, n_splits=n_splits)
    params = params_arr if params_arr is not None else mx.array([keep, ring_start, length, wpos], dtype=mx.int32)
    scale_eps = _scale_eps_array(scale, eps)
    rope_const = rope_freq_table(QWEN35_ROTARY_DIM, rope_base)
    tg_y = min(4, ns)

    q_scaled = k_prep(
        inputs=[q_proj_out, k_raw, v_raw, q_norm_w, k_norm_w, *kv_buffers, rope_const, params, scale_eps],
        grid=(32, 1, QWEN35_HQ),
        threadgroup=(32, 1, 1),
        output_shapes=[(QWEN35_HQ, QWEN35_HEAD_DIM)],
        output_dtypes=[mx.float16],
    )[0]
    po, pm, pl = k_p1(
        inputs=[q_scaled, *kv_buffers, rope_const, params],
        grid=(32, ns, QWEN35_HKV),
        threadgroup=(32, tg_y, 1),
        output_shapes=[(QWEN35_HQ, ns, QWEN35_HEAD_DIM), (QWEN35_HQ, ns), (QWEN35_HQ, ns)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    return k_p2(
        inputs=[po, pm, pl, q_proj_out],
        grid=(32, 1, QWEN35_HQ),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, 1, QWEN35_HQ * QWEN35_HEAD_DIM)],
        output_dtypes=[mx.bfloat16],
    )[0]
