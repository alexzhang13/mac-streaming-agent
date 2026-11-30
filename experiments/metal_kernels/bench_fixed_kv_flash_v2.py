"""v2 Tiled Fixed-KV (8K, 16K, 32K) Ring FlashAttention benchmark.

Tests true FlashDecoding B_c=4 blocked online softmax + FP16 QK pipe + 64-token outer
RoPE tile (zero inner-loop branches!) + compile-time BUDGET/N_SPLITS specialization on M4 Pro.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import quantized_scaled_dot_product_attention


def build_rope_freq_tables(rotary_dim: int = 64, base: float = 1e7):
    half = rotary_dim // 2
    inv_freq = (1.0 / (base ** (mx.arange(0, half, dtype=mx.float32) * (2.0 / rotary_dim)))).astype(mx.float32)
    cos_step = mx.cos(inv_freq).astype(mx.float32)
    sin_step = mx.sin(inv_freq).astype(mx.float32)
    rope_const = mx.concatenate([inv_freq, cos_step, sin_step], axis=0)
    mx.eval(rope_const)
    return rope_const


def quantize_kv_q8_sym(x: mx.array):
    b, h, t, d = x.shape
    xg = x.reshape(b, h, t, 4, 64).astype(mx.float32)
    scales = mx.maximum(mx.max(mx.abs(xg), axis=-1) / 127.0, 1e-8)
    q = mx.round(mx.clip(xg / scales[..., None], -127.0, 127.0)).astype(mx.int8).reshape(b, h, t, d)
    return q, scales.astype(mx.bfloat16)


def _make_v2_header(kv_fmt: str, gqa_per_sg: int, budget: int, n_splits: int) -> str:
    if kv_fmt == "bf16":
        kv_params = "const device bfloat16_t* K_head, const device bfloat16_t* V_head"
        load_k = """
            const device bfloat16_t* kp = K_head + size_t(phys) * 256;
            float4 k0 = float4(*(const device bfloat4*)(kp));
            float4 k1 = float4(*(const device bfloat4*)(kp + 4));"""
        load_v = """
            const device bfloat16_t* vp = V_head + size_t(phys) * 256;
            float4 v0 = float4(*(const device bfloat4*)(vp));
            float4 v1 = float4(*(const device bfloat4*)(vp + 4));"""
    elif kv_fmt == "q8":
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
    else:  # q4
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

    # Note: FP16 QK dot uses half4 arithmetic for 2x ALU rate on Apple Silicon, reducing to float via simd_sum!
    if gqa_per_sg == 4:
        q_args = (
            "half4 q0a, half4 q0b, half4 q1a, half4 q1b, "
            "half4 q2a, half4 q2b, half4 q3a, half4 q3b"
        )
        o_args = (
            "thread float& m0, thread float& l0, thread float4& o0a, thread float4& o0b, "
            "thread float& m1, thread float& l1, thread float4& o1a, thread float4& o1b, "
            "thread float& m2, thread float& l2, thread float4& o2a, thread float4& o2b, "
            "thread float& m3, thread float& l3, thread float4& o3a, thread float4& o3b"
        )
        score_decl = "float s0[4], s1[4], s2[4], s3[4];"
        score_compute = """
            half4 hk0 = half4(k0), hk1 = half4(k1);
            half4 p0 = fma(q0a, hk0, q0b * hk1);
            half4 p1 = fma(q1a, hk0, q1b * hk1);
            half4 p2 = fma(q2a, hk0, q2b * hk1);
            half4 p3 = fma(q3a, hk0, q3b * hk1);
            s0[u] = simd_sum(float((p0.x + p0.y) + (p0.z + p0.w)));
            s1[u] = simd_sum(float((p1.x + p1.y) + (p1.z + p1.w)));
            s2[u] = simd_sum(float((p2.x + p2.y) + (p2.z + p2.w)));
            s3[u] = simd_sum(float((p3.x + p3.y) + (p3.z + p3.w)));"""
        block_rescale = """
            float bm0 = max(max(s0[0], s0[1]), max(s0[2], s0[3]));
            float bm1 = max(max(s1[0], s1[1]), max(s1[2], s1[3]));
            float bm2 = max(max(s2[0], s2[1]), max(s2[2], s2[3]));
            float bm3 = max(max(s3[0], s3[1]), max(s3[2], s3[3]));
            if (bm0 > m0) { float a = (m0 == -INFINITY) ? 0.0f : metal::exp2(m0 - bm0); l0 *= a; o0a *= a; o0b *= a; m0 = bm0; }
            if (bm1 > m1) { float a = (m1 == -INFINITY) ? 0.0f : metal::exp2(m1 - bm1); l1 *= a; o1a *= a; o1b *= a; m1 = bm1; }
            if (bm2 > m2) { float a = (m2 == -INFINITY) ? 0.0f : metal::exp2(m2 - bm2); l2 *= a; o2a *= a; o2b *= a; m2 = bm2; }
            if (bm3 > m3) { float a = (m3 == -INFINITY) ? 0.0f : metal::exp2(m3 - bm3); l3 *= a; o3a *= a; o3b *= a; m3 = bm3; }"""
        block_v_accum = """
            float w0 = metal::exp2(s0[u] - m0); l0 += w0; o0a = fma(v0, w0, o0a); o0b = fma(v1, w0, o0b);
            float w1 = metal::exp2(s1[u] - m1); l1 += w1; o1a = fma(v0, w1, o1a); o1b = fma(v1, w1, o1b);
            float w2 = metal::exp2(s2[u] - m2); l2 += w2; o2a = fma(v0, w2, o2a); o2b = fma(v1, w2, o2b);
            float w3 = metal::exp2(s3[u] - m3); l3 += w3; o3a = fma(v0, w3, o3a); o3b = fma(v1, w3, o3b);"""
        tail_update = """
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
            if (sc0 > m0) { float a = (m0 == -INFINITY) ? 0.0f : metal::exp2(m0 - sc0); l0 = fma(l0, a, 1.0f); o0a = fma(o0a, a, v0); o0b = fma(o0b, a, v1); m0 = sc0; }
            else          { float w = metal::exp2(sc0 - m0); l0 += w; o0a = fma(v0, w, o0a); o0b = fma(v1, w, o0b); }
            if (sc1 > m1) { float a = (m1 == -INFINITY) ? 0.0f : metal::exp2(m1 - sc1); l1 = fma(l1, a, 1.0f); o1a = fma(o1a, a, v0); o1b = fma(o1b, a, v1); m1 = sc1; }
            else          { float w = metal::exp2(sc1 - m1); l1 += w; o1a = fma(v0, w, o1a); o1b = fma(v1, w, o1b); }
            if (sc2 > m2) { float a = (m2 == -INFINITY) ? 0.0f : metal::exp2(m2 - sc2); l2 = fma(l2, a, 1.0f); o2a = fma(o2a, a, v0); o2b = fma(o2b, a, v1); m2 = sc2; }
            else          { float w = metal::exp2(sc2 - m2); l2 += w; o2a = fma(v0, w, o2a); o2b = fma(v1, w, o2b); }
            if (sc3 > m3) { float a = (m3 == -INFINITY) ? 0.0f : metal::exp2(m3 - sc3); l3 = fma(l3, a, 1.0f); o3a = fma(o3a, a, v0); o3b = fma(o3b, a, v1); m3 = sc3; }
            else          { float w = metal::exp2(sc3 - m3); l3 += w; o3a = fma(v0, w, o3a); o3b = fma(v1, w, o3b); }"""
    else:
        q_args = "half4 q0a, half4 q0b, half4 q1a, half4 q1b"
        o_args = (
            "thread float& m0, thread float& l0, thread float4& o0a, thread float4& o0b, "
            "thread float& m1, thread float& l1, thread float4& o1a, thread float4& o1b"
        )
        score_decl = "float s0[4], s1[4];"
        score_compute = """
            half4 hk0 = half4(k0), hk1 = half4(k1);
            half4 p0 = fma(q0a, hk0, q0b * hk1);
            half4 p1 = fma(q1a, hk0, q1b * hk1);
            s0[u] = simd_sum(float((p0.x + p0.y) + (p0.z + p0.w)));
            s1[u] = simd_sum(float((p1.x + p1.y) + (p1.z + p1.w)));"""
        block_rescale = """
            float bm0 = max(max(s0[0], s0[1]), max(s0[2], s0[3]));
            float bm1 = max(max(s1[0], s1[1]), max(s1[2], s1[3]));
            if (bm0 > m0) { float a = (m0 == -INFINITY) ? 0.0f : metal::exp2(m0 - bm0); l0 *= a; o0a *= a; o0b *= a; m0 = bm0; }
            if (bm1 > m1) { float a = (m1 == -INFINITY) ? 0.0f : metal::exp2(m1 - bm1); l1 *= a; o1a *= a; o1b *= a; m1 = bm1; }"""
        block_v_accum = """
            float w0 = metal::exp2(s0[u] - m0); l0 += w0; o0a = fma(v0, w0, o0a); o0b = fma(v1, w0, o0b);
            float w1 = metal::exp2(s1[u] - m1); l1 += w1; o1a = fma(v0, w1, o1a); o1b = fma(v1, w1, o1b);"""
        tail_update = """
            half4 hk0 = half4(k0), hk1 = half4(k1);
            half4 p0 = fma(q0a, hk0, q0b * hk1);
            half4 p1 = fma(q1a, hk0, q1b * hk1);
            float sc0 = simd_sum(float((p0.x + p0.y) + (p0.z + p0.w)));
            float sc1 = simd_sum(float((p1.x + p1.y) + (p1.z + p1.w)));
            {load_v}
            if (sc0 > m0) { float a = (m0 == -INFINITY) ? 0.0f : metal::exp2(m0 - sc0); l0 = fma(l0, a, 1.0f); o0a = fma(o0a, a, v0); o0b = fma(o0b, a, v1); m0 = sc0; }
            else          { float w = metal::exp2(sc0 - m0); l0 += w; o0a = fma(v0, w, o0a); o0b = fma(v1, w, o0b); }
            if (sc1 > m1) { float a = (m1 == -INFINITY) ? 0.0f : metal::exp2(m1 - sc1); l1 = fma(l1, a, 1.0f); o1a = fma(o1a, a, v0); o1b = fma(o1b, a, v1); m1 = sc1; }
            else          { float w = metal::exp2(sc1 - m1); l1 += w; o1a = fma(v0, w, o1a); o1b = fma(v1, w, o1b); }"""

    tail_update = tail_update.replace("{load_v}", load_v)

    return f"""
static inline void run_seg_v2_{kv_fmt}_g{gqa_per_sg}_b{budget}_s{n_splits}(
    int p_start, int count, int phys_start,
    bool is_rot, bool is_hi_rot,
    float4 f0, float4 f1, float4 cs0, float4 cs1, float4 ss0, float4 ss1,
    {kv_params},
    {q_args},
    {o_args}
) {{
    if (count <= 0) return;

    // Outer loop in 64-token RoPE anchor blocks -> ZERO RoPE-anchor branches in inner loop!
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
            {score_decl}
            int base_phys = phys_start + blk + i;
            // Phase A: 4 contiguous K loads + RoPE + FP16 QK dots (zero V registers live!)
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
                {score_compute}
            }}
            // Phase B: ONE block-level online softmax rescale per 4 tokens (4x fewer rescalings!)
            {block_rescale}
            // Phase C: 4 contiguous V loads + FMA accumulate (zero K registers live!)
            #pragma unroll
            for (int u = 0; u < 4; ++u) {{
                int phys = base_phys + u;
                {load_v}
                {block_v_accum}
            }}
        }}
        // Remainder (0..3 tokens)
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
            {tail_update}
        }}
    }}
}}
"""


def build_v2_kernel(kv_fmt: str, gqa_per_sg: int, budget: int, n_splits: int):
    header = _make_v2_header(kv_fmt, gqa_per_sg, budget, n_splits)
    if kv_fmt == "bf16":
        inputs = ["Q", "K_ring", "V_ring", "rope_const", "params", "scale_val"]
        kv_setup = f"""
    constexpr size_t HEAD_STRIDE = size_t({budget}) * 256;
    const device bfloat16_t* K_head = K_ring + size_t(kv_h) * HEAD_STRIDE + base_d;
    const device bfloat16_t* V_head = V_ring + size_t(kv_h) * HEAD_STRIDE + base_d;"""
        kv_call = "K_head, V_head"
    elif kv_fmt == "q8":
        inputs = ["Q", "K_q", "K_s", "V_q", "V_s", "rope_const", "params", "scale_val"]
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
        inputs = ["Q", "K_q", "K_s", "K_b", "V_q", "V_s", "V_b", "rope_const", "params", "scale_val"]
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

    if gqa_per_sg == 4:
        head_setup = """
    uint kv_h = thread_position_in_grid.z;
    uint q_h0 = kv_h * 4;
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
    float4 o2a = float4(0.0f), o2b = float4(0.0f), o3a = float4(0.0f), o3b = float4(0.0f);"""
        q_call = "q0a, q0b, q1a, q1b, q2a, q2b, q3a, q3b"
        o_call = "m0, l0, o0a, o0b, m1, l1, o1a, o1b, m2, l2, o2a, o2b, m3, l3, o3a, o3b"
        epilogue = f"""
    constexpr int NS = {n_splits};
    for (int h_i = 0; h_i < 4; ++h_i) {{
        size_t o_off = (size_t(q_h0 + h_i) * NS + size_t(split_id)) * D + base_d;
        float4 oa = (h_i == 0) ? o0a : ((h_i == 1) ? o1a : ((h_i == 2) ? o2a : o3a));
        float4 ob = (h_i == 0) ? o0b : ((h_i == 1) ? o1b : ((h_i == 2) ? o2b : o3b));
        *(device float4*)(partial_o + o_off)     = oa;
        *(device float4*)(partial_o + o_off + 4) = ob;
    }}
    if (lane == 0) {{
        partial_m[size_t(q_h0 + 0) * NS + split_id] = m0; partial_l[size_t(q_h0 + 0) * NS + split_id] = l0;
        partial_m[size_t(q_h0 + 1) * NS + split_id] = m1; partial_l[size_t(q_h0 + 1) * NS + split_id] = l1;
        partial_m[size_t(q_h0 + 2) * NS + split_id] = m2; partial_l[size_t(q_h0 + 2) * NS + split_id] = l2;
        partial_m[size_t(q_h0 + 3) * NS + split_id] = m3; partial_l[size_t(q_h0 + 3) * NS + split_id] = l3;
    }}"""
    else:
        head_setup = """
    uint qpair_id = thread_position_in_grid.z;
    uint kv_h = qpair_id >> 1;
    uint q_h0 = qpair_id * 2;
    uint q_h1 = q_h0 + 1;
    const device bfloat16_t* qp0 = Q + size_t(q_h0) * D + base_d;
    const device bfloat16_t* qp1 = Q + size_t(q_h1) * D + base_d;
    half4 q0a = half4(float4(*(const device bfloat4*)(qp0)) * q_scale);
    half4 q0b = half4(float4(*(const device bfloat4*)(qp0 + 4)) * q_scale);
    half4 q1a = half4(float4(*(const device bfloat4*)(qp1)) * q_scale);
    half4 q1b = half4(float4(*(const device bfloat4*)(qp1 + 4)) * q_scale);
    float m0 = -INFINITY, l0 = 0.0f, m1 = -INFINITY, l1 = 0.0f;
    float4 o0a = float4(0.0f), o0b = float4(0.0f), o1a = float4(0.0f), o1b = float4(0.0f);"""
        q_call = "q0a, q0b, q1a, q1b"
        o_call = "m0, l0, o0a, o0b, m1, l1, o1a, o1b"
        epilogue = f"""
    constexpr int NS = {n_splits};
    size_t o_off0 = (size_t(q_h0) * NS + size_t(split_id)) * D + base_d;
    size_t o_off1 = (size_t(q_h1) * NS + size_t(split_id)) * D + base_d;
    *(device float4*)(partial_o + o_off0)     = o0a;
    *(device float4*)(partial_o + o_off0 + 4) = o0b;
    *(device float4*)(partial_o + o_off1)     = o1a;
    *(device float4*)(partial_o + o_off1 + 4) = o1b;
    if (lane == 0) {{
        partial_m[size_t(q_h0) * NS + split_id] = m0; partial_l[size_t(q_h0) * NS + split_id] = l0;
        partial_m[size_t(q_h1) * NS + split_id] = m1; partial_l[size_t(q_h1) * NS + split_id] = l1;
    }}"""

    fn_name = f"run_seg_v2_{kv_fmt}_g{gqa_per_sg}_b{budget}_s{n_splits}"
    body = f"""
    constexpr int D = 256;
    constexpr int BUDGET = {budget};
    constexpr int N_SPLITS = {n_splits};
    constexpr float LOG2E = 1.4426950408889634f;

    uint lane = thread_position_in_threadgroup.x;
    uint split_id = thread_position_in_grid.y;
    uint base_d = lane * 8;

    int keep = params[0];
    int ring_start = params[1];
    int length = params[2];
    float q_scale = scale_val[0] * LOG2E;

    {head_setup}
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
        if (a0 < b0) {fn_name}(a0, b0 - a0, a0, is_rot, is_hi_rot, f0, f1, cs0, cs1, ss0, ss1, {kv_call}, {q_call}, {o_call});

        int a1 = max(t_start, keep), b1 = min(t_end, seg1_end);
        if (a1 < b1) {fn_name}(a1, b1 - a1, ring_start + (a1 - keep), is_rot, is_hi_rot, f0, f1, cs0, cs1, ss0, ss1, {kv_call}, {q_call}, {o_call});

        int a2 = max(t_start, seg1_end), b2 = min(t_end, length);
        if (a2 < b2) {fn_name}(a2, b2 - a2, keep + (a2 - seg1_end), is_rot, is_hi_rot, f0, f1, cs0, cs1, ss0, ss1, {kv_call}, {q_call}, {o_call});
    }}
    {epilogue}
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
        name=f"ring_fa_v2_{kv_fmt}_g{gqa_per_sg}_b{budget}_s{n_splits}_p1",
        input_names=inputs,
        output_names=["partial_o", "partial_m", "partial_l"],
        header=header,
        source=body,
    )
    k_p2 = mx.fast.metal_kernel(
        name=f"ring_fa_v2_s{n_splits}_p2",
        input_names=["partial_o", "partial_m", "partial_l"],
        output_names=["out"],
        source=p2_src,
    )
    return k_p1, k_p2


def main():
    mx.set_cache_limit(64 << 20)
    rope_const = build_rope_freq_tables(64, 1e7)
    rope = nn.RoPE(dims=64, traditional=False, base=1e7)
    scale_val = mx.array([256.0**-0.5], dtype=mx.float32)

    def bench(fn, reps=8, iters=20):
        for _ in range(4):
            mx.eval([fn() for _ in range(reps)])
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            mx.eval([fn() for _ in range(reps)])
            ts.append((time.perf_counter() - t0) * 1e6 / reps)
        return statistics.median(ts)

    configs = {
        8192:  [(4, 32), (4, 64), (2, 32), (2, 64)],
        16384: [(4, 32), (4, 64), (4, 128), (2, 64)],
        32768: [(4, 64), (4, 128), (4, 256), (2, 128)],
    }

    results = {"budgets": {}}
    for budget in [8192, 16384, 32768]:
        keep = 512
        length = budget
        ring_start = keep + int((budget - keep) * 0.63)
        win_cap = budget - keep

        print(f"\n================ v2 TILED FLASH-RING | BUDGET = {budget} ================")
        q_unrot = mx.random.normal((1, 16, 1, 256)).astype(mx.bfloat16)
        k_ring = mx.random.normal((1, 4, budget, 256)).astype(mx.bfloat16)
        v_ring = mx.random.normal((1, 4, budget, 256)).astype(mx.bfloat16)
        k_q8, k_s8 = quantize_kv_q8_sym(k_ring)
        v_q8, v_s8 = quantize_kv_q8_sym(v_ring)
        k_q4, k_s4, k_b4 = mx.quantize(k_ring, group_size=64, bits=4, mode="affine")
        v_q4, v_s4, v_b4 = mx.quantize(v_ring, group_size=64, bits=4, mode="affine")
        q_rot = rope(q_unrot, offset=length - 1)
        params = mx.array([keep, ring_start, length], dtype=mx.int32)
        mx.eval(q_rot, k_ring, v_ring, k_q8, k_s8, v_q8, v_s8, k_q4, k_s4, k_b4, v_q4, v_s4, v_b4, params)

        idx = mx.array(list(range(keep)) + [keep + ((ring_start - keep + i) % win_cap) for i in range(length - keep)], dtype=mx.int32)
        k_rot_ref = rope(k_ring[:, :, idx, :], offset=0)
        v_ref = v_ring[:, :, idx, :]
        ref = mx.fast.scaled_dot_product_attention(q_rot, k_rot_ref, v_ref, scale=256.0**-0.5)
        qk8_mlx, qv8_mlx = mx.quantize(k_rot_ref, 64, 8), mx.quantize(v_ref, 64, 8)
        qk4_mlx, qv4_mlx = mx.quantize(k_rot_ref, 64, 4), mx.quantize(v_ref, 64, 4)
        mx.eval(ref, k_rot_ref, v_ref, qk8_mlx, qv8_mlx, qk4_mlx, qv4_mlx)

        t_mlx_bf16 = bench(lambda: mx.fast.scaled_dot_product_attention(q_rot, k_rot_ref, v_ref, scale=256.0**-0.5))
        t_mlx_q8 = bench(lambda: quantized_scaled_dot_product_attention(mx.array(q_rot), qk8_mlx, qv8_mlx, scale=256.0**-0.5, mask=None, group_size=64, bits=8))
        t_mlx_q4 = bench(lambda: quantized_scaled_dot_product_attention(mx.array(q_rot), qk4_mlx, qv4_mlx, scale=256.0**-0.5, mask=None, group_size=64, bits=4))
        print(f"  [Baseline] MLX fast.sdpa (bf16): {t_mlx_bf16:7.1f} us  (8 lyrs = {t_mlx_bf16*8/1000:.2f} ms)")
        print(f"  [Baseline] mlx_lm Q8 SDPA      : {t_mlx_q8:7.1f} us  (8 lyrs = {t_mlx_q8*8/1000:.2f} ms)")
        print(f"  [Baseline] mlx_lm Q4 SDPA      : {t_mlx_q4:7.1f} us  (8 lyrs = {t_mlx_q4*8/1000:.2f} ms)")

        del k_rot_ref, v_ref, qk8_mlx, qv8_mlx, qk4_mlx, qv4_mlx, idx
        mx.clear_cache()

        b_res = {
            "baseline_mlx_bf16_us": round(t_mlx_bf16, 1),
            "baseline_mlx_q8_us": round(t_mlx_q8, 1),
            "baseline_mlx_q4_us": round(t_mlx_q4, 1),
            "variants": {},
        }
        for kv_fmt in ["bf16", "q8", "q4"]:
            for gqa, ns in configs[budget]:
                k_p1, k_p2 = build_v2_kernel(kv_fmt, gqa, budget, ns)
                z_grid = 4 if gqa == 4 else 8
                tg_y = min(4, ns)
                if kv_fmt == "bf16":
                    in_arr = [q_rot, k_ring, v_ring, rope_const, params, scale_val]
                elif kv_fmt == "q8":
                    in_arr = [q_rot, k_q8, k_s8, v_q8, v_s8, rope_const, params, scale_val]
                else:
                    in_arr = [q_rot, k_q4, k_s4, k_b4, v_q4, v_s4, v_b4, rope_const, params, scale_val]

                def call_once(k_p1=k_p1, k_p2=k_p2, in_arr=in_arr, ns=ns, z_grid=z_grid, tg_y=tg_y):
                    po, pm, pl = k_p1(
                        inputs=in_arr,
                        grid=(32, ns, z_grid),
                        threadgroup=(32, tg_y, 1),
                        output_shapes=[(16, ns, 256), (16, ns), (16, ns)],
                        output_dtypes=[mx.float32, mx.float32, mx.float32],
                    )
                    return k_p2(
                        inputs=[po, pm, pl],
                        grid=(32, 1, 16),
                        threadgroup=(32, 1, 1),
                        output_shapes=[(1, 16, 1, 256)],
                        output_dtypes=[mx.bfloat16],
                    )[0]

                out = call_once()
                mx.eval(out)
                d = mx.abs(ref.astype(mx.float32) - out.astype(mx.float32))
                max_err, mean_err = float(mx.max(d)), float(mx.mean(d))
                t_us = bench(call_once)
                key = f"{kv_fmt}_gqa{gqa}_s{ns}"
                b_res["variants"][key] = {
                    "us": round(t_us, 1),
                    "ms_8layers": round(t_us * 8 / 1000.0, 3),
                    "speedup_vs_mlx_bf16": round(t_mlx_bf16 / t_us, 2),
                    "max_err": round(max_err, 5),
                    "mean_err": round(mean_err, 6),
                }
                print(
                    f"  [v2 {key:15s}] {t_us:7.1f} us ({t_mlx_bf16/t_us:4.2f}x vs MLX bf16 | 8 lyrs = {t_us*8/1000:.2f} ms) "
                    f"| err max={max_err:.5f} mean={mean_err:.6f}"
                )

        results["budgets"][str(budget)] = b_res
        del k_ring, v_ring, k_q8, k_s8, v_q8, v_s8, k_q4, k_s4, k_b4, v_q4, v_s4, v_b4, ref
        mx.clear_cache()

    out_path = Path("experiments/metal_kernels/results/fixed_kv_flash_v2_8k_16k_32k.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved v2 results to {out_path}")


if __name__ == "__main__":
    main()
