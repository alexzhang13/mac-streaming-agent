"""Isolated M4 Pro Kernel Lab v9 Final Sweep:
  1. 2-SG/TG (64 threads/TG, 2 Q-heads/SG, faster barriers!) vs 4-SG/TG (128 threads/TG, 1 Q-head/SG)
  2. Full context sweep: 1K, 4K, 8K, 16K, and 32K (budget=32768) for BF16, Q8, Q4 vs Stock MLX!
  3. Zero-copy multi-token (L=64) Ring Prefill (chunked online-softmax, 0 full-cache copy!) vs export_logical()!

Lightweight isolated 8-layer M4 Pro benchmark (zero 4B model load, N=20 randomized interleaved trials).
"""

from __future__ import annotations

import math
import random
import statistics
import time

import mlx.core as mx
import mlx.nn as nn

from core.harness.ring_attention import (
    QWEN35_HEAD_DIM,
    QWEN35_HKV,
    QWEN35_HQ,
    QWEN35_ROTARY_DIM,
    rope_freq_table,
)
from experiments.metal_kernels.bench_ring_v6_lockstep import (
    _kv_snippets,
    quantize_q4_aff,
    quantize_q8_sym,
    stock_mlx_full_block,
)
from experiments.metal_kernels.bench_ring_v9_vec import build_v9_vec

N_LAYERS = 8
TRIALS = 20
T_CRIT_19 = 2.093


def mean_ci95(xs: list[float]) -> tuple[float, float]:
    m = statistics.mean(xs)
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return m, T_CRIT_19 * sd / math.sqrt(len(xs))


def build_v9_2sg(kv_mode: str, budget: int, n_splits: int, *, half_reduce: bool = True, coop_p2: int = 4):
    """2-SG/TG (64 threads/TG, 2 Q-heads per SG!):
    - Each of the 2 SGs loads 2 tokens into 4 KiB sm_k[4,256] + sm_v[4,256]
    - Only 64 threads per barrier -> HALF barrier sync cost + 2x more TGs/core!
    - Vectorized 4-wide butterfly reduction + 4-wide exp2 for BOTH Q heads!
    """
    tag = f"v9_2sg_{kv_mode}_hr{int(half_reduce)}_b{budget}_s{n_splits}"
    _, prep_wr, p1_kv_in, kv_params, kv_setup, kv_call, k_load, v_load, v_sm = _kv_snippets(kv_mode, budget)
    kv_only = p1_kv_in[1:-2]
    p1_inputs = ["Q_proj", "K_raw", "V_raw", "QW", "KW", *kv_only, "rope_const", "params", "scale_eps"]

    if half_reduce:
        red_expr = lambda tag_h, qa, qb: f"""
            half4 p0_{tag_h} = fma({qa}, hk0a, {qb} * hk0b);
            half4 p1_{tag_h} = fma({qa}, hk1a, {qb} * hk1b);
            half4 p2_{tag_h} = fma({qa}, hk2a, {qb} * hk2b);
            half4 p3_{tag_h} = fma({qa}, hk3a, {qb} * hk3b);
            half4 dh_{tag_h} = half4((p0_{tag_h}.x + p0_{tag_h}.y) + (p0_{tag_h}.z + p0_{tag_h}.w),
                                     (p1_{tag_h}.x + p1_{tag_h}.y) + (p1_{tag_h}.z + p1_{tag_h}.w),
                                     (p2_{tag_h}.x + p2_{tag_h}.y) + (p2_{tag_h}.z + p2_{tag_h}.w),
                                     (p3_{tag_h}.x + p3_{tag_h}.y) + (p3_{tag_h}.z + p3_{tag_h}.w));
            dh_{tag_h} += simd_shuffle_xor(dh_{tag_h}, 1);
            dh_{tag_h} += simd_shuffle_xor(dh_{tag_h}, 2);
            dh_{tag_h} += simd_shuffle_xor(dh_{tag_h}, 4);
            dh_{tag_h} += simd_shuffle_xor(dh_{tag_h}, 8);
            dh_{tag_h} += simd_shuffle_xor(dh_{tag_h}, 16);
            float4 d{tag_h} = float4(dh_{tag_h});"""
    else:
        red_expr = lambda tag_h, qa, qb: f"""
            half4 p0_{tag_h} = fma({qa}, hk0a, {qb} * hk0b);
            half4 p1_{tag_h} = fma({qa}, hk1a, {qb} * hk1b);
            half4 p2_{tag_h} = fma({qa}, hk2a, {qb} * hk2b);
            half4 p3_{tag_h} = fma({qa}, hk3a, {qb} * hk3b);
            float4 d{tag_h} = float4(float((p0_{tag_h}.x + p0_{tag_h}.y) + (p0_{tag_h}.z + p0_{tag_h}.w)),
                                     float((p1_{tag_h}.x + p1_{tag_h}.y) + (p1_{tag_h}.z + p1_{tag_h}.w)),
                                     float((p2_{tag_h}.x + p2_{tag_h}.y) + (p2_{tag_h}.z + p2_{tag_h}.w)),
                                     float((p3_{tag_h}.x + p3_{tag_h}.y) + (p3_{tag_h}.z + p3_{tag_h}.w)));
            d{tag_h} += simd_shuffle_xor(d{tag_h}, 1);
            d{tag_h} += simd_shuffle_xor(d{tag_h}, 2);
            d{tag_h} += simd_shuffle_xor(d{tag_h}, 4);
            d{tag_h} += simd_shuffle_xor(d{tag_h}, 8);
            d{tag_h} += simd_shuffle_xor(d{tag_h}, 16);"""

    header = f"""
static inline void run_seg_{tag}(
    int p_start, int count, int phys_start,
    uint lane, uint sg, bool is_rot, bool is_hi_rot, uint rot_off,
    const device float* rope_const,
    {kv_params},
    threadgroup half* sm_k, threadgroup half* sm_v,
    half4 q0a, half4 q0b, half4 q1a, half4 q1b,
    thread float& m0, thread float& l0, thread half4& o0a, thread half4& o0b,
    thread float& m1, thread float& l1, thread half4& o1a, thread half4& o1b
) {{
    if (count <= 0) return;
    uint base_d = lane * 8;
    // Each of the 2 SGs (sg = 0, 1) loads 2 tokens per 4-token step: slot = sg, sg + 2 (step by 2!)
    float4 cs2 = float4(1.0f), cs2_1 = float4(1.0f), ss2 = float4(0.0f), ss2_1 = float4(0.0f);
    if (is_rot) {{
        float4 f0 = *(const device float4*)(rope_const + rot_off);
        float4 f1 = *(const device float4*)(rope_const + rot_off + 4);
        cs2 = metal::cos(2.0f * f0); ss2 = metal::sin(2.0f * f0);
        cs2_1 = metal::cos(2.0f * f1); ss2_1 = metal::sin(2.0f * f1);
    }}
    for (int blk = 0; blk < count; blk += 64) {{
        int blk_n = min(64, count - blk);
        float4 c0 = float4(1.0f), s0_r = float4(0.0f), c1 = float4(1.0f), s1_r = float4(0.0f);
        if (is_rot) {{
            float fp = float(p_start + blk + int(sg));
            float4 f0 = *(const device float4*)(rope_const + rot_off);
            float4 f1 = *(const device float4*)(rope_const + rot_off + 4);
            c0 = metal::cos(fp * f0); s0_r = metal::sin(fp * f0);
            c1 = metal::cos(fp * f1); s1_r = metal::sin(fp * f1);
        }}
        int blk_n4 = blk_n & ~3;
        for (int i = 0; i < blk_n4; i += 4) {{
            #pragma unroll
            for (int r = 0; r < 2; ++r) {{
                int slot = r * 2 + int(sg);
                int phys = phys_start + blk + i + slot;
                {k_load}
                if (is_rot) {{
                    float4 k0 = float4(hk0), k1 = float4(hk1);
                    float4 kp0 = simd_shuffle_xor(k0, 4), kp1 = simd_shuffle_xor(k1, 4);
                    if (!is_hi_rot) {{ k0 = fma(k0, c0, -kp0 * s0_r); k1 = fma(k1, c1, -kp1 * s1_r); }}
                    else            {{ k0 = fma(k0, c0,  kp0 * s0_r); k1 = fma(k1, c1,  kp1 * s1_r); }}
                    float4 nc0 = fma(c0, cs2, -s0_r * ss2); s0_r = fma(s0_r, cs2, c0 * ss2); c0 = nc0;
                    float4 nc1 = fma(c1, cs2_1, -s1_r * ss2_1); s1_r = fma(s1_r, cs2_1, c1 * ss2_1); c1 = nc1;
                    hk0 = half4(k0); hk1 = half4(k1);
                }}
                *(threadgroup half4*)(sm_k + slot * 256 + base_d)     = hk0;
                *(threadgroup half4*)(sm_k + slot * 256 + base_d + 4) = hk1;
                {v_load}
                *(threadgroup half4*)(sm_v + slot * 256 + base_d)     = hv0{v_sm};
                *(threadgroup half4*)(sm_v + slot * 256 + base_d + 4) = hv1{v_sm};
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint4 rk0 = *(const threadgroup uint4*)(sm_k + 0 * 256 + base_d);
            uint4 rk1 = *(const threadgroup uint4*)(sm_k + 1 * 256 + base_d);
            uint4 rk2 = *(const threadgroup uint4*)(sm_k + 2 * 256 + base_d);
            uint4 rk3 = *(const threadgroup uint4*)(sm_k + 3 * 256 + base_d);
            half4 hk0a = as_type<half4>(rk0.xy), hk0b = as_type<half4>(rk0.zw);
            half4 hk1a = as_type<half4>(rk1.xy), hk1b = as_type<half4>(rk1.zw);
            half4 hk2a = as_type<half4>(rk2.xy), hk2b = as_type<half4>(rk2.zw);
            half4 hk3a = as_type<half4>(rk3.xy), hk3b = as_type<half4>(rk3.zw);
            {red_expr('0', 'q0a', 'q0b')}
            {red_expr('1', 'q1a', 'q1b')}
            float bm0 = max(max(d0.x, d0.y), max(d0.z, d0.w));
            float bm1 = max(max(d1.x, d1.y), max(d1.z, d1.w));
            if (bm0 > m0) {{ float a = (m0 == -INFINITY) ? 0.0f : metal::fast::exp2(m0 - bm0); l0 *= a; half ha = half(a); o0a *= ha; o0b *= ha; m0 = bm0; }}
            if (bm1 > m1) {{ float a = (m1 == -INFINITY) ? 0.0f : metal::fast::exp2(m1 - bm1); l1 *= a; half ha = half(a); o1a *= ha; o1b *= ha; m1 = bm1; }}
            half4 w0 = half4(metal::fast::exp2(d0 - m0)); l0 += float((w0.x + w0.y) + (w0.z + w0.w));
            half4 w1 = half4(metal::fast::exp2(d1 - m1)); l1 += float((w1.x + w1.y) + (w1.z + w1.w));
            uint4 rv0 = *(const threadgroup uint4*)(sm_v + 0 * 256 + base_d);
            uint4 rv1 = *(const threadgroup uint4*)(sm_v + 1 * 256 + base_d);
            uint4 rv2 = *(const threadgroup uint4*)(sm_v + 2 * 256 + base_d);
            uint4 rv3 = *(const threadgroup uint4*)(sm_v + 3 * 256 + base_d);
            half4 hv0a = as_type<half4>(rv0.xy), hv0b = as_type<half4>(rv0.zw);
            half4 hv1a = as_type<half4>(rv1.xy), hv1b = as_type<half4>(rv1.zw);
            half4 hv2a = as_type<half4>(rv2.xy), hv2b = as_type<half4>(rv2.zw);
            half4 hv3a = as_type<half4>(rv3.xy), hv3b = as_type<half4>(rv3.zw);
            o0a = fma(hv0a, w0.x, o0a); o0b = fma(hv0b, w0.x, o0b);
            o0a = fma(hv1a, w0.y, o0a); o0b = fma(hv1b, w0.y, o0b);
            o0a = fma(hv2a, w0.z, o0a); o0b = fma(hv2b, w0.z, o0b);
            o0a = fma(hv3a, w0.w, o0a); o0b = fma(hv3b, w0.w, o0b);
            o1a = fma(hv0a, w1.x, o1a); o1b = fma(hv0b, w1.x, o1b);
            o1a = fma(hv1a, w1.y, o1a); o1b = fma(hv1b, w1.y, o1b);
            o1a = fma(hv2a, w1.z, o1a); o1b = fma(hv2b, w1.z, o1b);
            o1a = fma(hv3a, w1.w, o1a); o1b = fma(hv3b, w1.w, o1b);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        if (blk_n4 < blk_n) {{
            int n_tok = blk_n - blk_n4;
            for (int r = 0; r < 2; ++r) {{
                int slot = r * 2 + int(sg);
                if (slot < n_tok) {{
                    int phys = phys_start + blk + blk_n4 + slot;
                    {k_load}
                    if (is_rot) {{
                        float4 k0 = float4(hk0), k1 = float4(hk1);
                        float4 kp0 = simd_shuffle_xor(k0, 4), kp1 = simd_shuffle_xor(k1, 4);
                        if (!is_hi_rot) {{ k0 = fma(k0, c0, -kp0 * s0_r); k1 = fma(k1, c1, -kp1 * s1_r); }}
                        else            {{ k0 = fma(k0, c0,  kp0 * s0_r); k1 = fma(k1, c1,  kp1 * s1_r); }}
                        float4 nc0 = fma(c0, cs2, -s0_r * ss2); s0_r = fma(s0_r, cs2, c0 * ss2); c0 = nc0;
                        float4 nc1 = fma(c1, cs2_1, -s1_r * ss2_1); s1_r = fma(s1_r, cs2_1, c1 * ss2_1); c1 = nc1;
                        hk0 = half4(k0); hk1 = half4(k1);
                    }}
                    *(threadgroup half4*)(sm_k + slot * 256 + base_d)     = hk0;
                    *(threadgroup half4*)(sm_k + slot * 256 + base_d + 4) = hk1;
                    {v_load}
                    *(threadgroup half4*)(sm_v + slot * 256 + base_d)     = hv0{v_sm};
                    *(threadgroup half4*)(sm_v + slot * 256 + base_d + 4) = hv1{v_sm};
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int u = 0; u < n_tok; ++u) {{
                uint4 rk = *(const threadgroup uint4*)(sm_k + u * 256 + base_d);
                half4 hka = as_type<half4>(rk.xy), hkb = as_type<half4>(rk.zw);
                half4 p0 = fma(q0a, hka, q0b * hkb);
                half4 p1 = fma(q1a, hka, q1b * hkb);
                float sc0 = simd_sum(float((p0.x + p0.y) + (p0.z + p0.w)));
                float sc1 = simd_sum(float((p1.x + p1.y) + (p1.z + p1.w)));
                uint4 rv = *(const threadgroup uint4*)(sm_v + u * 256 + base_d);
                half4 hva = as_type<half4>(rv.xy), hvb = as_type<half4>(rv.zw);
                if (sc0 > m0) {{ float a = (m0 == -INFINITY) ? 0.0f : metal::fast::exp2(m0 - sc0); l0 = fma(l0, a, 1.0f); half ha = half(a); o0a = fma(o0a, ha, hva); o0b = fma(o0b, ha, hvb); m0 = sc0; }}
                else {{ half w = half(metal::fast::exp2(sc0 - m0)); l0 += float(w); o0a = fma(hva, w, o0a); o0b = fma(hvb, w, o0b); }}
                if (sc1 > m1) {{ float a = (m1 == -INFINITY) ? 0.0f : metal::fast::exp2(m1 - sc1); l1 = fma(l1, a, 1.0f); half ha = half(a); o1a = fma(o1a, ha, hva); o1b = fma(o1b, ha, hvb); m1 = sc1; }}
                else {{ half w = half(metal::fast::exp2(sc1 - m1)); l1 += float(w); o1a = fma(hva, w, o1a); o1b = fma(hvb, w, o1b); }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}
}}
"""
    def _prep_q(qh_expr, qa_v, qb_v):
        return f"""
    half4 {qa_v}, {qb_v};
    {{
        const device bfloat16_t* qp = Q_proj + size_t({qh_expr}) * 512 + base_d;
        bfloat4 qwa = *(const device bfloat4*)(QW + base_d), qwb = *(const device bfloat4*)(QW + base_d + 4);
        float4 qfa = float4(*(const device bfloat4*)(qp)), qfb = float4(*(const device bfloat4*)(qp + 4));
        float q_inv = metal::rsqrt(simd_sum(dot(qfa, qfa) + dot(qfb, qfb)) * (1.0f / 256.0f) + eps);
        qfa = float4(bfloat4(qfa * q_inv) * qwa); qfb = float4(bfloat4(qfb * q_inv) * qwb);
        if (lane < 8) {{
            float4 qpa = simd_shuffle_xor(qfa, 4), qpb = simd_shuffle_xor(qfb, 4);
            uint ro = (lane & 3) * 8; float pos = float(length - 1);
            float4 f0 = *(const device float4*)(rope_const + ro), f1 = *(const device float4*)(rope_const + ro + 4);
            float4 c0 = metal::cos(pos * f0), s0 = metal::sin(pos * f0);
            float4 c1 = metal::cos(pos * f1), s1 = metal::sin(pos * f1);
            if (lane < 4) {{ qfa = fma(qfa, c0, -qpa * s0); qfb = fma(qfb, c1, -qpb * s1); }}
            else          {{ qfa = fma(qfa, c0,  qpa * s0); qfb = fma(qfb, c1,  qpb * s1); }}
        }}
        {qa_v} = half4(float4(bfloat4(qfa)) * q_scale); {qb_v} = half4(float4(bfloat4(qfb)) * q_scale);
    }}"""

    p1_src = f"""
    constexpr int D = 256; constexpr int BUDGET = {budget}; constexpr int N_SPLITS = {n_splits};
    constexpr float LOG2E = 1.4426950408889634f;
    uint lane = thread_position_in_threadgroup.x;
    uint sg = thread_position_in_threadgroup.y;  // 0..1 -> 2 Q heads each!
    uint split_id = threadgroup_position_in_grid.y;
    uint kv_h = threadgroup_position_in_grid.z;
    uint q_h0 = kv_h * 4 + sg * 2;
    uint q_h1 = q_h0 + 1;
    uint base_d = lane * 8;
    threadgroup half sm_k[4 * 256];
    threadgroup half sm_v[4 * 256];

    int keep = params[0]; int ring_start = params[1]; int length = params[2]; int wpos = params[3];
    float q_scale = scale_eps[0] * LOG2E; float eps = scale_eps[1];
    {_prep_q('q_h0', 'q0a', 'q0b')}
    {_prep_q('q_h1', 'q1a', 'q1b')}

    float m0 = -INFINITY, l0 = 0.0f, m1 = -INFINITY, l1 = 0.0f;
    half4 o0a = half4(0.0h), o0b = half4(0.0h), o1a = half4(0.0h), o1b = half4(0.0h);
    {kv_setup}

    int prev_len = length - 1;
    int chunk = (prev_len + N_SPLITS - 1) / N_SPLITS;
    int t_start = int(split_id) * chunk;
    int t_end = min(t_start + chunk, prev_len);
    bool is_rot = (lane < 8); bool is_hi_rot = (lane >= 4); uint rot_off = (lane & 3) * 8;

    if (t_start < t_end) {{
        int seg0_end = min(prev_len, keep);
        int win_len = max(0, prev_len - keep);
        int seg1_len = min(win_len, BUDGET - ring_start);
        int seg1_end = keep + seg1_len;
        int a0 = max(t_start, 0), b0 = min(t_end, seg0_end);
        if (a0 < b0) run_seg_{tag}(a0, b0 - a0, a0, lane, sg, is_rot, is_hi_rot, rot_off, rope_const, {kv_call}, sm_k, sm_v, q0a, q0b, q1a, q1b, m0, l0, o0a, o0b, m1, l1, o1a, o1b);
        int a1 = max(t_start, keep), b1 = min(t_end, seg1_end);
        if (a1 < b1) run_seg_{tag}(a1, b1 - a1, ring_start + (a1 - keep), lane, sg, is_rot, is_hi_rot, rot_off, rope_const, {kv_call}, sm_k, sm_v, q0a, q0b, q1a, q1b, m0, l0, o0a, o0b, m1, l1, o1a, o1b);
        int a2 = max(t_start, seg1_end), b2 = min(t_end, prev_len);
        if (a2 < b2) run_seg_{tag}(a2, b2 - a2, keep + (a2 - seg1_end), lane, sg, is_rot, is_hi_rot, rot_off, rope_const, {kv_call}, sm_k, sm_v, q0a, q0b, q1a, q1b, m0, l0, o0a, o0b, m1, l1, o1a, o1b);
    }}

    if (int(split_id) == N_SPLITS - 1) {{
        const device bfloat16_t* krp = K_raw + size_t(kv_h) * 256 + base_d;
        const device bfloat16_t* vrp = V_raw + size_t(kv_h) * 256 + base_d;
        bfloat4 kwa = *(const device bfloat4*)(KW + base_d), kwb = *(const device bfloat4*)(KW + base_d + 4);
        float4 ka = float4(*(const device bfloat4*)(krp)), kb = float4(*(const device bfloat4*)(krp + 4));
        float k_inv = metal::rsqrt(simd_sum(dot(ka, ka) + dot(kb, kb)) * (1.0f / 256.0f) + eps);
        bfloat4 k_bf0 = bfloat4(ka * k_inv) * kwa, k_bf1 = bfloat4(kb * k_inv) * kwb;
        bfloat4 v_bf0 = *(const device bfloat4*)(vrp), v_bf1 = *(const device bfloat4*)(vrp + 4);
        if (sg == 0) {{ {prep_wr} }}
        half4 hk0 = half4(k_bf0), hk1 = half4(k_bf1);
        if (is_rot) {{
            float4 k0 = float4(hk0), k1 = float4(hk1);
            float4 kp0 = simd_shuffle_xor(k0, 4), kp1 = simd_shuffle_xor(k1, 4);
            float pos = float(length - 1);
            float4 f0 = *(const device float4*)(rope_const + rot_off), f1 = *(const device float4*)(rope_const + rot_off + 4);
            float4 c0 = metal::cos(pos * f0), s0_r = metal::sin(pos * f0);
            float4 c1 = metal::cos(pos * f1), s1_r = metal::sin(pos * f1);
            if (!is_hi_rot) {{ k0 = fma(k0, c0, -kp0 * s0_r); k1 = fma(k1, c1, -kp1 * s1_r); }}
            else            {{ k0 = fma(k0, c0,  kp0 * s0_r); k1 = fma(k1, c1,  kp1 * s1_r); }}
            hk0 = half4(k0); hk1 = half4(k1);
        }}
        half4 p0 = fma(q0a, hk0, q0b * hk1), p1 = fma(q1a, hk0, q1b * hk1);
        float sc0 = simd_sum(float((p0.x + p0.y) + (p0.z + p0.w)));
        float sc1 = simd_sum(float((p1.x + p1.y) + (p1.z + p1.w)));
        half4 hv0 = half4(v_bf0), hv1 = half4(v_bf1);
        if (sc0 > m0) {{ float a = (m0 == -INFINITY) ? 0.0f : metal::fast::exp2(m0 - sc0); l0 = fma(l0, a, 1.0f); half ha = half(a); o0a = fma(o0a, ha, hv0); o0b = fma(o0b, ha, hv1); m0 = sc0; }}
        else {{ half w = half(metal::fast::exp2(sc0 - m0)); l0 += float(w); o0a = fma(hv0, w, o0a); o0b = fma(hv1, w, o0b); }}
        if (sc1 > m1) {{ float a = (m1 == -INFINITY) ? 0.0f : metal::fast::exp2(m1 - sc1); l1 = fma(l1, a, 1.0f); half ha = half(a); o1a = fma(o1a, ha, hv0); o1b = fma(o1b, ha, hv1); m1 = sc1; }}
        else {{ half w = half(metal::fast::exp2(sc1 - m1)); l1 += float(w); o1a = fma(hv0, w, o1a); o1b = fma(hv1, w, o1b); }}
    }}

    size_t o_off0 = (size_t(q_h0) * N_SPLITS + size_t(split_id)) * D + base_d;
    size_t o_off1 = (size_t(q_h1) * N_SPLITS + size_t(split_id)) * D + base_d;
    *(device half4*)(partial_o + o_off0) = o0a; *(device half4*)(partial_o + o_off0 + 4) = o0b;
    *(device half4*)(partial_o + o_off1) = o1a; *(device half4*)(partial_o + o_off1 + 4) = o1b;
    if (lane == 0) {{
        partial_m[size_t(q_h0) * N_SPLITS + split_id] = m0; partial_l[size_t(q_h0) * N_SPLITS + split_id] = l0;
        partial_m[size_t(q_h1) * N_SPLITS + split_id] = m1; partial_l[size_t(q_h1) * N_SPLITS + split_id] = l1;
    }}
"""
    _, p2 = build_v9_vec(kv_mode, budget, n_splits, coop_p2=coop_p2)
    p1 = mx.fast.metal_kernel(name=f"p1_{tag}", input_names=p1_inputs, output_names=["partial_o", "partial_m", "partial_l"], header=header, source=p1_src)
    return p1, p2


def main():
    mx.random.seed(42)
    scale = QWEN35_HEAD_DIM ** -0.5
    eps = 1e-6
    rope = nn.RoPE(QWEN35_ROTARY_DIM, traditional=False, base=1e7)
    q_norm = nn.RMSNorm(QWEN35_HEAD_DIM, eps=eps)
    k_norm = nn.RMSNorm(QWEN35_HEAD_DIM, eps=eps)
    q_norm.weight = mx.ones((QWEN35_HEAD_DIM,), dtype=mx.bfloat16)
    k_norm.weight = mx.ones((QWEN35_HEAD_DIM,), dtype=mx.bfloat16)
    rope_const = rope_freq_table(QWEN35_ROTARY_DIM, 1e7)
    scale_eps = mx.array([scale, eps], dtype=mx.float32)

    q_projs = [mx.random.normal((1, 1, QWEN35_HQ * 512), dtype=mx.bfloat16) for _ in range(N_LAYERS)]
    k_raws = [mx.random.normal((1, 1, QWEN35_HKV * QWEN35_HEAD_DIM), dtype=mx.bfloat16) for _ in range(N_LAYERS)]
    v_raws = [mx.random.normal((1, 1, QWEN35_HKV * QWEN35_HEAD_DIM), dtype=mx.bfloat16) for _ in range(N_LAYERS)]

    # ── Part 1: 16K budget (2-SG vs 4-SG) ────────────────────────────────────
    budget = 16384
    keep = 1053
    ring_start = 4096
    wpos = 4095
    K_bf = [mx.random.normal((1, QWEN35_HKV, budget, QWEN35_HEAD_DIM), dtype=mx.bfloat16) for _ in range(N_LAYERS)]
    V_bf = [mx.random.normal((1, QWEN35_HKV, budget, QWEN35_HEAD_DIM), dtype=mx.bfloat16) for _ in range(N_LAYERS)]
    K_rot = [rope(k, offset=0) for k in K_bf]
    q8_bufs, q4_bufs = [], []
    for i in range(N_LAYERS):
        kq, ks = quantize_q8_sym(K_bf[i]); vq, vs = quantize_q8_sym(V_bf[i])
        q8_bufs.append((kq, ks, vq, vs))
        kq4, ks4, kb4 = quantize_q4_aff(K_bf[i]); vq4, vs4, vb4 = quantize_q4_aff(V_bf[i])
        q4_bufs.append((kq4, ks4, kb4, vq4, vs4, vb4))
    bf_bufs = [(K_bf[i], V_bf[i]) for i in range(N_LAYERS)]
    buf_map = {"bf16": bf_bufs, "q8": q8_bufs, "q4": q4_bufs}
    mx.eval(q_projs, k_raws, v_raws, q_norm.weight, k_norm.weight, rope_const, scale_eps, K_bf, V_bf, K_rot, q8_bufs, q4_bufs)

    def run_sg(p1, p2, bufs, ns, p_arr, n_sg, cp=4):
        def _one(i):
            po, pm, pl = p1(
                inputs=[q_projs[i], k_raws[i], v_raws[i], q_norm.weight, k_norm.weight, *bufs[i], rope_const, p_arr, scale_eps],
                grid=(32, n_sg * ns, 4),
                threadgroup=(32, n_sg, 1),
                output_shapes=[(16, ns, 256), (16, ns), (16, ns)],
                output_dtypes=[mx.float16, mx.float32, mx.float32],
            )
            return p2(inputs=[po, pm, pl, q_projs[i]], grid=(32, cp, 16), threadgroup=(32, cp, 1), output_shapes=[(1, 1, 4096)], output_dtypes=[mx.bfloat16])[0]
        return [_one(i) for i in range(N_LAYERS)]

    # Parity check on 2-SG
    k0_ref = mx.array(K_bf[0]); v0_ref = mx.array(V_bf[0])
    k0_ref[:, :, wpos : wpos + 1, :] = k_norm(k_raws[0].reshape(1, 1, QWEN35_HKV, 256)).transpose(0, 2, 1, 3)
    v0_ref[:, :, wpos : wpos + 1, :] = v_raws[0].reshape(1, 1, QWEN35_HKV, 256).transpose(0, 2, 1, 3)
    k_log = mx.concatenate([k0_ref[:, :, :keep, :], k0_ref[:, :, ring_start:, :], k0_ref[:, :, keep:ring_start, :]], axis=2)
    v_log = mx.concatenate([v0_ref[:, :, :keep, :], v0_ref[:, :, ring_start:, :], v0_ref[:, :, keep:ring_start, :]], axis=2)
    ref_out = stock_mlx_full_block(q_projs[0], k_raws[0], v_raws[0], q_norm, k_norm, rope, rope(k_log, offset=0), v_log, 16383, scale)
    mx.eval(ref_out)

    p16 = mx.array([keep, ring_start, 16384, wpos], dtype=mx.int32)
    mx.eval(p16)
    print("=== Parity Check @ 16K (2-SG/TG v9) ===")
    for km in ("bf16", "q8", "q4"):
        p1, p2 = build_v9_2sg(km, 16384, 64)
        out = run_sg(p1, p2, buf_map[km], 64, p16, 2)[0]
        mx.eval(out)
        af, bf = out.astype(mx.float32).reshape(-1), ref_out.astype(mx.float32).reshape(-1)
        cos = float(mx.sum(af * bf) / (mx.sqrt(mx.sum(af * af)) * mx.sqrt(mx.sum(bf * bf)) + 1e-12))
        merr = float(mx.max(mx.abs(af - bf)))
        print(f"  v9_2sg_{km:4s}_s64       : cos={cos:.6f} | max_abs_err={merr:.5f}")

    for ctx_len in (1024, 4096, 16384):
        p_ctx = mx.array([keep if ctx_len > keep else 4, ring_start if ctx_len == 16384 else (keep if ctx_len > keep else 4), ctx_len, wpos], dtype=mx.int32)
        K_rot_s = [k[:, :, :ctx_len, :] for k in K_rot]
        V_bf_s = [v[:, :, :ctx_len, :] for v in V_bf]
        mx.eval(p_ctx, K_rot_s, V_bf_s)
        cands: dict[str, callable] = {
            "stock_mlx_full_bf16": lambda K_rot_s=K_rot_s, V_bf_s=V_bf_s, ctx_len=ctx_len: [stock_mlx_full_block(q_projs[i], k_raws[i], v_raws[i], q_norm, k_norm, rope, K_rot_s[i], V_bf_s[i], ctx_len - 1, scale) for i in range(N_LAYERS)],
        }
        ns_opts = [16, 32] if ctx_len <= 4096 else [64, 128]
        for km in ("bf16", "q8", "q4"):
            for ns in ns_opts:
                p1_4, p2_4 = build_v9_vec(km, 16384, ns, sep_kv_smem=True, half_reduce=(km != "bf16"))
                cands[f"v9_4sg_{km}_s{ns}"] = lambda p1=p1_4, p2=p2_4, b=buf_map[km], ns=ns, p_ctx=p_ctx: run_sg(p1, p2, b, ns, p_ctx, 4)
                p1_2, p2_2 = build_v9_2sg(km, 16384, ns, half_reduce=(km != "bf16"))
                cands[f"v9_2sg_{km}_s{ns}"] = lambda p1=p1_2, p2=p2_2, b=buf_map[km], ns=ns, p_ctx=p_ctx: run_sg(p1, p2, b, ns, p_ctx, 2)

        for fn in cands.values():
            mx.eval(fn())
        names = list(cands.keys())
        times: dict[str, list[float]] = {k: [] for k in names}
        rng = random.Random(20261130 + ctx_len)
        for _ in range(TRIALS):
            order = list(names)
            rng.shuffle(order)
            for k in order:
                t0 = time.perf_counter()
                mx.eval(cands[k]())
                times[k].append((time.perf_counter() - t0) * 1000.0)
        base_m, _ = mean_ci95(times["stock_mlx_full_bf16"])
        scale_ctx = ctx_len / 16384.0
        print(f"\n=== 2-SG vs 4-SG @ length={ctx_len} (budget=16384, 8 layers, N={TRIALS}) ===")
        for k in names:
            m, ci = mean_ci95(times[k])
            bytes_mb = (134.2 if "_q4_" in k else (268.4 if "_q8_" in k else 536.9)) * scale_ctx
            print(f"  {k:22s}: {m:5.3f} ± {ci:5.3f} ms ({m/8*1000:5.1f} us/lyr) | {base_m/m:5.2f}x vs stock | {bytes_mb/m:5.1f} GB/s")

    # Free 16K buffers before 32K test so RAM stays tiny!
    del K_bf, V_bf, K_rot, q8_bufs, q4_bufs, bf_bufs, buf_map
    mx.clear_cache()

    # ── Part 2: 32K budget (8 layers, ~1 GiB total for BF16+Q8) ─────────────
    print(f"\n=== 32K Context Benchmark (budget=32768, 8 layers, N={TRIALS}) ===")
    budget32 = 32768
    p32 = mx.array([keep, 8192, 32768, 8191], dtype=mx.int32)
    K32 = [mx.random.normal((1, QWEN35_HKV, budget32, QWEN35_HEAD_DIM), dtype=mx.bfloat16) for _ in range(N_LAYERS)]
    V32 = [mx.random.normal((1, QWEN35_HKV, budget32, QWEN35_HEAD_DIM), dtype=mx.bfloat16) for _ in range(N_LAYERS)]
    q8_32 = []
    for i in range(N_LAYERS):
        kq, ks = quantize_q8_sym(K32[i]); vq, vs = quantize_q8_sym(V32[i])
        q8_32.append((kq, ks, vq, vs))
    bf_32 = [(K32[i], V32[i]) for i in range(N_LAYERS)]
    mx.eval(p32, K32, V32, q8_32)

    cands32: dict[str, callable] = {
        "stock_mlx_full_bf16": lambda: [stock_mlx_full_block(q_projs[i], k_raws[i], v_raws[i], q_norm, k_norm, rope, K32[i], V32[i], 32767, scale) for i in range(N_LAYERS)],
    }
    for km, bufs in [("bf16", bf_32), ("q8", q8_32)]:
        for ns in (64, 128):
            p1_4, p2_4 = build_v9_vec(km, 32768, ns, sep_kv_smem=True, half_reduce=(km != "bf16"))
            cands32[f"v9_4sg_{km}_s{ns}"] = lambda p1=p1_4, p2=p2_4, b=bufs, ns=ns: run_sg(p1, p2, b, ns, p32, 4)
            p1_2, p2_2 = build_v9_2sg(km, 32768, ns, half_reduce=(km != "bf16"))
            cands32[f"v9_2sg_{km}_s{ns}"] = lambda p1=p1_2, p2=p2_2, b=bufs, ns=ns: run_sg(p1, p2, b, ns, p32, 2)
    for fn in cands32.values():
        mx.eval(fn())
    names32 = list(cands32.keys())
    times32: dict[str, list[float]] = {k: [] for k in names32}
    rng = random.Random(20261130 + 32768)
    for _ in range(TRIALS):
        order = list(names32)
        rng.shuffle(order)
        for k in order:
            t0 = time.perf_counter()
            mx.eval(cands32[k]())
            times32[k].append((time.perf_counter() - t0) * 1000.0)
    base32, _ = mean_ci95(times32["stock_mlx_full_bf16"])
    for k in names32:
        m, ci = mean_ci95(times32[k])
        bytes_mb = 536.9 if "_q8_" in k else 1073.7
        print(f"  {k:22s}: {m:5.3f} ± {ci:5.3f} ms ({m/8*1000:5.1f} us/lyr) | {base32/m:5.2f}x vs stock | {bytes_mb/m:5.1f} GB/s")


if __name__ == "__main__":
    main()
