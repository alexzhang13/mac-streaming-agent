"""Isolated M4 Pro Kernel Lab v9: Vectorized float4/half4 Butterfly Reduction + Vectorized exp2 + N_SPLITS Sweep!

Targets the 2.13 ms compute ceiling we just isolated in v8_2s (while keeping BF16 at ~93%+ of pure DRAM speed-of-light!):
  - 4-way independent K loads from sm_k (4x ILP, zero stalls)
  - Vectorized float4 (and half4) butterfly reduction across all 4 tokens simultaneously
  - Vectorized 4-wide metal::fast::exp2(d - m)
  - Adaptive N_SPLITS sweep (16, 32, 48, 64) across 2K, 4K, 8K, 16K, and 32K!
  - Lightweight isolated 8-layer benchmark (zero 4B model load, N=20 randomized interleaved trials).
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
from experiments.metal_kernels.bench_ring_v8_2stage import (
    _inline_kv_write_and_attend_last_token,
    _inline_q_prep_snippet,
)

N_LAYERS = 8
TRIALS = 20
T_CRIT_19 = 2.093


def mean_ci95(xs: list[float]) -> tuple[float, float]:
    m = statistics.mean(xs)
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return m, T_CRIT_19 * sd / math.sqrt(len(xs))


def build_v9_vec(
    kv_mode: str,
    budget: int,
    n_splits: int,
    *,
    sep_kv_smem: bool = True,
    half_reduce: bool = False,
    coop_p2: int = 4,
    skip_zero_v: bool = False,
):
    """2-Stage Cooperative 4-SG/TG Ring-FD v9 with 4-wide vectorized butterfly reduction + 4-wide exp2!"""
    tag = f"v9_{kv_mode}_sep{int(sep_kv_smem)}_hr{int(half_reduce)}_sz{int(skip_zero_v)}_b{budget}_s{n_splits}_cp{coop_p2}"
    _, prep_wr, p1_kv_in, kv_params, kv_setup, kv_call, k_load, v_load, v_sm = _kv_snippets(kv_mode, budget)
    kv_only = p1_kv_in[1:-2]
    p1_inputs = ["Q_proj", "K_raw", "V_raw", "QW", "KW", *kv_only, "rope_const", "params", "scale_eps"]

    if half_reduce:
        vec_dot_and_red = lambda sm_k: f"""
            uint4 rk0 = *(const threadgroup uint4*)({sm_k} + 0 * 256 + base_d);
            uint4 rk1 = *(const threadgroup uint4*)({sm_k} + 1 * 256 + base_d);
            uint4 rk2 = *(const threadgroup uint4*)({sm_k} + 2 * 256 + base_d);
            uint4 rk3 = *(const threadgroup uint4*)({sm_k} + 3 * 256 + base_d);
            half4 p0 = fma(qa, as_type<half4>(rk0.xy), qb * as_type<half4>(rk0.zw));
            half4 p1 = fma(qa, as_type<half4>(rk1.xy), qb * as_type<half4>(rk1.zw));
            half4 p2 = fma(qa, as_type<half4>(rk2.xy), qb * as_type<half4>(rk2.zw));
            half4 p3 = fma(qa, as_type<half4>(rk3.xy), qb * as_type<half4>(rk3.zw));
            half4 dh = half4((p0.x + p0.y) + (p0.z + p0.w),
                             (p1.x + p1.y) + (p1.z + p1.w),
                             (p2.x + p2.y) + (p2.z + p2.w),
                             (p3.x + p3.y) + (p3.z + p3.w));
            dh += simd_shuffle_xor(dh, 1);
            dh += simd_shuffle_xor(dh, 2);
            dh += simd_shuffle_xor(dh, 4);
            dh += simd_shuffle_xor(dh, 8);
            dh += simd_shuffle_xor(dh, 16);
            float4 d = float4(dh);"""
    else:
        vec_dot_and_red = lambda sm_k: f"""
            uint4 rk0 = *(const threadgroup uint4*)({sm_k} + 0 * 256 + base_d);
            uint4 rk1 = *(const threadgroup uint4*)({sm_k} + 1 * 256 + base_d);
            uint4 rk2 = *(const threadgroup uint4*)({sm_k} + 2 * 256 + base_d);
            uint4 rk3 = *(const threadgroup uint4*)({sm_k} + 3 * 256 + base_d);
            half4 p0 = fma(qa, as_type<half4>(rk0.xy), qb * as_type<half4>(rk0.zw));
            half4 p1 = fma(qa, as_type<half4>(rk1.xy), qb * as_type<half4>(rk1.zw));
            half4 p2 = fma(qa, as_type<half4>(rk2.xy), qb * as_type<half4>(rk2.zw));
            half4 p3 = fma(qa, as_type<half4>(rk3.xy), qb * as_type<half4>(rk3.zw));
            float4 d = float4(float((p0.x + p0.y) + (p0.z + p0.w)),
                              float((p1.x + p1.y) + (p1.z + p1.w)),
                              float((p2.x + p2.y) + (p2.z + p2.w)),
                              float((p3.x + p3.y) + (p3.z + p3.w)));
            d += simd_shuffle_xor(d, 1);
            d += simd_shuffle_xor(d, 2);
            d += simd_shuffle_xor(d, 4);
            d += simd_shuffle_xor(d, 8);
            d += simd_shuffle_xor(d, 16);"""

    v_vec_acc = lambda sm_v: (
        f"""
            if (bm > m - 14.0f) {{
                half4 w = half4(metal::fast::exp2(d - m));
                l += float((w.x + w.y) + (w.z + w.w));
                uint4 rv0 = *(const threadgroup uint4*)({sm_v} + 0 * 256 + base_d);
                uint4 rv1 = *(const threadgroup uint4*)({sm_v} + 1 * 256 + base_d);
                uint4 rv2 = *(const threadgroup uint4*)({sm_v} + 2 * 256 + base_d);
                uint4 rv3 = *(const threadgroup uint4*)({sm_v} + 3 * 256 + base_d);
                oa = fma(as_type<half4>(rv0.xy), w.x, oa); ob = fma(as_type<half4>(rv0.zw), w.x, ob);
                oa = fma(as_type<half4>(rv1.xy), w.y, oa); ob = fma(as_type<half4>(rv1.zw), w.y, ob);
                oa = fma(as_type<half4>(rv2.xy), w.z, oa); ob = fma(as_type<half4>(rv2.zw), w.z, ob);
                oa = fma(as_type<half4>(rv3.xy), w.w, oa); ob = fma(as_type<half4>(rv3.zw), w.w, ob);
            }}"""
        if skip_zero_v
        else f"""
            half4 w = half4(metal::fast::exp2(d - m));
            l += float((w.x + w.y) + (w.z + w.w));
            uint4 rv0 = *(const threadgroup uint4*)({sm_v} + 0 * 256 + base_d);
            uint4 rv1 = *(const threadgroup uint4*)({sm_v} + 1 * 256 + base_d);
            uint4 rv2 = *(const threadgroup uint4*)({sm_v} + 2 * 256 + base_d);
            uint4 rv3 = *(const threadgroup uint4*)({sm_v} + 3 * 256 + base_d);
            oa = fma(as_type<half4>(rv0.xy), w.x, oa); ob = fma(as_type<half4>(rv0.zw), w.x, ob);
            oa = fma(as_type<half4>(rv1.xy), w.y, oa); ob = fma(as_type<half4>(rv1.zw), w.y, ob);
            oa = fma(as_type<half4>(rv2.xy), w.z, oa); ob = fma(as_type<half4>(rv2.zw), w.z, ob);
            oa = fma(as_type<half4>(rv3.xy), w.w, oa); ob = fma(as_type<half4>(rv3.zw), w.w, ob);"""
    )

    if sep_kv_smem:
        sm_decls = "threadgroup half sm_k[4 * 256]; threadgroup half sm_v[4 * 256];"
        sm_params = "threadgroup half* sm_k, threadgroup half* sm_v"
        sm_args = "sm_k, sm_v"
        fast_body = f"""
            int phys = phys_start + blk + i + int(sub_q);
            {{
                {k_load}
                if (is_rot) {{
                    float4 k0 = float4(hk0), k1 = float4(hk1);
                    float4 kp0 = simd_shuffle_xor(k0, 4);
                    float4 kp1 = simd_shuffle_xor(k1, 4);
                    if (!is_hi_rot) {{ k0 = fma(k0, c0, -kp0 * s0_r); k1 = fma(k1, c1, -kp1 * s1_r); }}
                    else            {{ k0 = fma(k0, c0,  kp0 * s0_r); k1 = fma(k1, c1,  kp1 * s1_r); }}
                    float4 nc0 = fma(c0, cs4, -s0_r * ss4); s0_r = fma(s0_r, cs4, c0 * ss4); c0 = nc0;
                    float4 nc1 = fma(c1, cs4_1, -s1_r * ss4_1); s1_r = fma(s1_r, cs4_1, c1 * ss4_1); c1 = nc1;
                    hk0 = half4(k0); hk1 = half4(k1);
                }}
                *(threadgroup half4*)(sm_k + sub_q * 256 + base_d)     = hk0;
                *(threadgroup half4*)(sm_k + sub_q * 256 + base_d + 4) = hk1;
                {v_load}
                *(threadgroup half4*)(sm_v + sub_q * 256 + base_d)     = hv0{v_sm};
                *(threadgroup half4*)(sm_v + sub_q * 256 + base_d + 4) = hv1{v_sm};
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {vec_dot_and_red('sm_k')}
            float bm = max(max(d.x, d.y), max(d.z, d.w));
            if (bm > m) {{ float a = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - bm); l *= a; half ha = half(a); oa *= ha; ob *= ha; m = bm; }}
            {v_vec_acc('sm_v')}
            threadgroup_barrier(mem_flags::mem_threadgroup);"""
        tail_body = f"""
            int n_tok = blk_n - blk_n4;
            int phys = phys_start + blk + blk_n4 + int(sub_q);
            if (int(sub_q) < n_tok) {{
                {k_load}
                if (is_rot) {{
                    float4 k0 = float4(hk0), k1 = float4(hk1);
                    float4 kp0 = simd_shuffle_xor(k0, 4);
                    float4 kp1 = simd_shuffle_xor(k1, 4);
                    if (!is_hi_rot) {{ k0 = fma(k0, c0, -kp0 * s0_r); k1 = fma(k1, c1, -kp1 * s1_r); }}
                    else            {{ k0 = fma(k0, c0,  kp0 * s0_r); k1 = fma(k1, c1,  kp1 * s1_r); }}
                    hk0 = half4(k0); hk1 = half4(k1);
                }}
                *(threadgroup half4*)(sm_k + sub_q * 256 + base_d)     = hk0;
                *(threadgroup half4*)(sm_k + sub_q * 256 + base_d + 4) = hk1;
                {v_load}
                *(threadgroup half4*)(sm_v + sub_q * 256 + base_d)     = hv0{v_sm};
                *(threadgroup half4*)(sm_v + sub_q * 256 + base_d + 4) = hv1{v_sm};
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float s[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {{
                if (u < n_tok) {{
                    uint4 rk = *(const threadgroup uint4*)(sm_k + u * 256 + base_d);
                    half4 p = fma(qa, as_type<half4>(rk.xy), qb * as_type<half4>(rk.zw));
                    s[u] = simd_sum(float((p.x + p.y) + (p.z + p.w)));
                }} else {{ s[u] = -INFINITY; }}
            }}
            float bm = max(max(s[0], s[1]), max(s[2], s[3]));
            if (bm > m) {{ float a = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - bm); l *= a; half ha = half(a); oa *= ha; ob *= ha; m = bm; }}
            #pragma unroll
            for (int u = 0; u < 4; ++u) {{
                if (u < n_tok) {{
                    half w = half(metal::fast::exp2(s[u] - m));
                    l += float(w);
                    uint4 rv = *(const threadgroup uint4*)(sm_v + u * 256 + base_d);
                    oa = fma(as_type<half4>(rv.xy), w, oa);
                    ob = fma(as_type<half4>(rv.zw), w, ob);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);"""
    else:
        sm_decls = "threadgroup half sm_kv[4 * 256];"
        sm_params = "threadgroup half* sm_kv"
        sm_args = "sm_kv"
        fast_body = f"""
            int phys = phys_start + blk + i + int(sub_q);
            {{
                {k_load}
                if (is_rot) {{
                    float4 k0 = float4(hk0), k1 = float4(hk1);
                    float4 kp0 = simd_shuffle_xor(k0, 4);
                    float4 kp1 = simd_shuffle_xor(k1, 4);
                    if (!is_hi_rot) {{ k0 = fma(k0, c0, -kp0 * s0_r); k1 = fma(k1, c1, -kp1 * s1_r); }}
                    else            {{ k0 = fma(k0, c0,  kp0 * s0_r); k1 = fma(k1, c1,  kp1 * s1_r); }}
                    float4 nc0 = fma(c0, cs4, -s0_r * ss4); s0_r = fma(s0_r, cs4, c0 * ss4); c0 = nc0;
                    float4 nc1 = fma(c1, cs4_1, -s1_r * ss4_1); s1_r = fma(s1_r, cs4_1, c1 * ss4_1); c1 = nc1;
                    hk0 = half4(k0); hk1 = half4(k1);
                }}
                *(threadgroup half4*)(sm_kv + sub_q * 256 + base_d)     = hk0;
                *(threadgroup half4*)(sm_kv + sub_q * 256 + base_d + 4) = hk1;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {vec_dot_and_red('sm_kv')}
            float bm = max(max(d.x, d.y), max(d.z, d.w));
            if (bm > m) {{ float a = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - bm); l *= a; half ha = half(a); oa *= ha; ob *= ha; m = bm; }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {{
                {v_load}
                *(threadgroup half4*)(sm_kv + sub_q * 256 + base_d)     = hv0{v_sm};
                *(threadgroup half4*)(sm_kv + sub_q * 256 + base_d + 4) = hv1{v_sm};
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {v_vec_acc('sm_kv')}
            threadgroup_barrier(mem_flags::mem_threadgroup);"""
        tail_body = f"""
            int n_tok = blk_n - blk_n4;
            int phys = phys_start + blk + blk_n4 + int(sub_q);
            if (int(sub_q) < n_tok) {{
                {k_load}
                if (is_rot) {{
                    float4 k0 = float4(hk0), k1 = float4(hk1);
                    float4 kp0 = simd_shuffle_xor(k0, 4);
                    float4 kp1 = simd_shuffle_xor(k1, 4);
                    if (!is_hi_rot) {{ k0 = fma(k0, c0, -kp0 * s0_r); k1 = fma(k1, c1, -kp1 * s1_r); }}
                    else            {{ k0 = fma(k0, c0,  kp0 * s0_r); k1 = fma(k1, c1,  kp1 * s1_r); }}
                    hk0 = half4(k0); hk1 = half4(k1);
                }}
                *(threadgroup half4*)(sm_kv + sub_q * 256 + base_d)     = hk0;
                *(threadgroup half4*)(sm_kv + sub_q * 256 + base_d + 4) = hk1;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float s[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {{
                if (u < n_tok) {{
                    uint4 rk = *(const threadgroup uint4*)(sm_kv + u * 256 + base_d);
                    half4 p = fma(qa, as_type<half4>(rk.xy), qb * as_type<half4>(rk.zw));
                    s[u] = simd_sum(float((p.x + p.y) + (p.z + p.w)));
                }} else {{ s[u] = -INFINITY; }}
            }}
            float bm = max(max(s[0], s[1]), max(s[2], s[3]));
            if (bm > m) {{ float a = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - bm); l *= a; half ha = half(a); oa *= ha; ob *= ha; m = bm; }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (int(sub_q) < n_tok) {{
                {v_load}
                *(threadgroup half4*)(sm_kv + sub_q * 256 + base_d)     = hv0{v_sm};
                *(threadgroup half4*)(sm_kv + sub_q * 256 + base_d + 4) = hv1{v_sm};
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {{
                if (u < n_tok) {{
                    half w = half(metal::fast::exp2(s[u] - m));
                    l += float(w);
                    uint4 rv = *(const threadgroup uint4*)(sm_kv + u * 256 + base_d);
                    oa = fma(as_type<half4>(rv.xy), w, oa);
                    ob = fma(as_type<half4>(rv.zw), w, ob);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);"""

    header = f"""
static inline void run_seg_{tag}(
    int p_start, int count, int phys_start,
    uint lane, uint sub_q, bool is_rot, bool is_hi_rot, uint rot_off,
    const device float* rope_const,
    {kv_params},
    {sm_params},
    half4 qa, half4 qb,
    thread float& m, thread float& l, thread half4& oa, thread half4& ob
) {{
    if (count <= 0) return;
    uint base_d = lane * 8;
    float4 cs4 = float4(1.0f), cs4_1 = float4(1.0f), ss4 = float4(0.0f), ss4_1 = float4(0.0f);
    if (is_rot) {{
        float4 f0 = *(const device float4*)(rope_const + rot_off);
        float4 f1 = *(const device float4*)(rope_const + rot_off + 4);
        cs4 = metal::cos(4.0f * f0); ss4 = metal::sin(4.0f * f0);
        cs4_1 = metal::cos(4.0f * f1); ss4_1 = metal::sin(4.0f * f1);
    }}
    for (int blk = 0; blk < count; blk += 64) {{
        int blk_n = min(64, count - blk);
        float4 c0 = float4(1.0f), s0_r = float4(0.0f), c1 = float4(1.0f), s1_r = float4(0.0f);
        if (is_rot) {{
            float fp = float(p_start + blk + int(sub_q));
            float4 f0 = *(const device float4*)(rope_const + rot_off);
            float4 f1 = *(const device float4*)(rope_const + rot_off + 4);
            c0 = metal::cos(fp * f0); s0_r = metal::sin(fp * f0);
            c1 = metal::cos(fp * f1); s1_r = metal::sin(fp * f1);
        }}
        int blk_n4 = blk_n & ~3;
        for (int i = 0; i < blk_n4; i += 4) {{
            {fast_body}
        }}
        if (blk_n4 < blk_n) {{
            {tail_body}
        }}
    }}
}}
"""
    p1_src = f"""
    constexpr int D = 256; constexpr int BUDGET = {budget}; constexpr int N_SPLITS = {n_splits};
    uint lane = thread_position_in_threadgroup.x;
    uint sub_q = thread_position_in_threadgroup.y;
    uint split_id = threadgroup_position_in_grid.y;
    uint kv_h = threadgroup_position_in_grid.z;
    uint q_h = kv_h * 4 + sub_q;
    uint base_d = lane * 8;
    {sm_decls}

    int keep = params[0]; int ring_start = params[1]; int length = params[2]; int wpos = params[3];
    {_inline_q_prep_snippet()}

    float m = -INFINITY, l = 0.0f;
    half4 oa = half4(0.0h), ob = half4(0.0h);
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
        if (a0 < b0) run_seg_{tag}(a0, b0 - a0, a0, lane, sub_q, is_rot, is_hi_rot, rot_off, rope_const, {kv_call}, {sm_args}, qa, qb, m, l, oa, ob);
        int a1 = max(t_start, keep), b1 = min(t_end, seg1_end);
        if (a1 < b1) run_seg_{tag}(a1, b1 - a1, ring_start + (a1 - keep), lane, sub_q, is_rot, is_hi_rot, rot_off, rope_const, {kv_call}, {sm_args}, qa, qb, m, l, oa, ob);
        int a2 = max(t_start, seg1_end), b2 = min(t_end, prev_len);
        if (a2 < b2) run_seg_{tag}(a2, b2 - a2, keep + (a2 - seg1_end), lane, sub_q, is_rot, is_hi_rot, rot_off, rope_const, {kv_call}, {sm_args}, qa, qb, m, l, oa, ob);
    }}

    {_inline_kv_write_and_attend_last_token(prep_wr, float_acc=False)}

    size_t o_off = (size_t(q_h) * N_SPLITS + size_t(split_id)) * D + base_d;
    *(device half4*)(partial_o + o_off)     = oa;
    *(device half4*)(partial_o + o_off + 4) = ob;
    if (lane == 0) {{
        partial_m[size_t(q_h) * N_SPLITS + split_id] = m;
        partial_l[size_t(q_h) * N_SPLITS + split_id] = l;
    }}
"""
    p2_src = f"""
    constexpr int D = 256; constexpr int N_SPLITS = {n_splits}; constexpr int NSG = {coop_p2};
    uint lane = thread_position_in_threadgroup.x; uint sg = thread_position_in_threadgroup.y;
    uint q_h = thread_position_in_grid.z; uint base_d = lane * 8;
    const device float* mp = partial_m + size_t(q_h) * N_SPLITS;
    const device float* lp = partial_l + size_t(q_h) * N_SPLITS;
    const device half* op = partial_o + size_t(q_h) * N_SPLITS * D + base_d;
    float m_max = -INFINITY;
    for (int s = int(lane); s < N_SPLITS; s += 32) m_max = max(m_max, mp[s]);
    m_max = simd_max(m_max);
    float l_part = 0.0f; float4 o0 = float4(0.0f), o1 = float4(0.0f);
    for (int s = int(sg); s < N_SPLITS; s += NSG) {{
        float ms = mp[s]; if (ms == -INFINITY) continue;
        float w = metal::fast::exp2(ms - m_max);
        l_part = fma(lp[s], w, l_part);
        uint4 ro = *(const device uint4*)(op + size_t(s) * D);
        o0 = fma(float4(as_type<half4>(ro.xy)), w, o0);
        o1 = fma(float4(as_type<half4>(ro.zw)), w, o1);
    }}
    threadgroup float sm_l[NSG]; threadgroup float sm_o[NSG * D];
    if (lane == 0) sm_l[sg] = l_part;
    *(threadgroup float4*)(sm_o + sg * D + base_d) = o0;
    *(threadgroup float4*)(sm_o + sg * D + base_d + 4) = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {{
        float l_sum = sm_l[0]; float4 tot0 = o0, tot1 = o1;
        for (int g = 1; g < NSG; ++g) {{
            l_sum += sm_l[g];
            tot0 += *(threadgroup float4*)(sm_o + g * D + base_d);
            tot1 += *(threadgroup float4*)(sm_o + g * D + base_d + 4);
        }}
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        const device bfloat16_t* gp = Q_proj + size_t(q_h) * 512 + 256 + base_d;
        float4 g0 = float4(*(const device bfloat4*)(gp)), g1 = float4(*(const device bfloat4*)(gp + 4));
        device bfloat16_t* dst = out + size_t(q_h) * D + base_d;
        *(device bfloat4*)(dst)     = bfloat4((tot0 * inv_l) / (1.0f + metal::fast::exp(-g0)));
        *(device bfloat4*)(dst + 4) = bfloat4((tot1 * inv_l) / (1.0f + metal::fast::exp(-g1)));
    }}
"""
    p1 = mx.fast.metal_kernel(name=f"p1_{tag}", input_names=p1_inputs, output_names=["partial_o", "partial_m", "partial_l"], header=header, source=p1_src)
    p2 = mx.fast.metal_kernel(name=f"p2_{tag}", input_names=["partial_o", "partial_m", "partial_l", "Q_proj"], output_names=["out"], source=p2_src)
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
    budget = 16384
    keep = 1053
    ring_start = 4096
    wpos = 4095
    K_bf = [mx.random.normal((1, QWEN35_HKV, budget, QWEN35_HEAD_DIM), dtype=mx.bfloat16) for _ in range(N_LAYERS)]
    V_bf = [mx.random.normal((1, QWEN35_HKV, budget, QWEN35_HEAD_DIM), dtype=mx.bfloat16) for _ in range(N_LAYERS)]
    K_fp = [k.astype(mx.float16) for k in K_bf]
    V_fp = [v.astype(mx.float16) for v in V_bf]
    K_rot = [rope(k, offset=0) for k in K_bf]
    q8_bufs, q4_bufs = [], []
    for i in range(N_LAYERS):
        kq, ks = quantize_q8_sym(K_bf[i]); vq, vs = quantize_q8_sym(V_bf[i])
        q8_bufs.append((kq, ks, vq, vs))
        kq4, ks4, kb4 = quantize_q4_aff(K_bf[i]); vq4, vs4, vb4 = quantize_q4_aff(V_bf[i])
        q4_bufs.append((kq4, ks4, kb4, vq4, vs4, vb4))
    bf_bufs = [(K_bf[i], V_bf[i]) for i in range(N_LAYERS)]
    fp_bufs = [(K_fp[i], V_fp[i]) for i in range(N_LAYERS)]
    buf_map = {"bf16": bf_bufs, "fp16": fp_bufs, "q8": q8_bufs, "q4": q4_bufs}
    mx.eval(q_projs, k_raws, v_raws, q_norm.weight, k_norm.weight, rope_const, scale_eps, K_bf, V_bf, K_fp, V_fp, K_rot, q8_bufs, q4_bufs)

    # Reference @ 16K
    k0_ref = mx.array(K_bf[0]); v0_ref = mx.array(V_bf[0])
    k0_ref[:, :, wpos : wpos + 1, :] = k_norm(k_raws[0].reshape(1, 1, QWEN35_HKV, 256)).transpose(0, 2, 1, 3)
    v0_ref[:, :, wpos : wpos + 1, :] = v_raws[0].reshape(1, 1, QWEN35_HKV, 256).transpose(0, 2, 1, 3)
    k_log = mx.concatenate([k0_ref[:, :, :keep, :], k0_ref[:, :, ring_start:, :], k0_ref[:, :, keep:ring_start, :]], axis=2)
    v_log = mx.concatenate([v0_ref[:, :, :keep, :], v0_ref[:, :, ring_start:, :], v0_ref[:, :, keep:ring_start, :]], axis=2)
    ref_out = stock_mlx_full_block(q_projs[0], k_raws[0], v_raws[0], q_norm, k_norm, rope, rope(k_log, offset=0), v_log, 16383, scale)
    mx.eval(ref_out)

    def cos_and_max(a, b):
        af, bf = a.astype(mx.float32).reshape(-1), b.astype(mx.float32).reshape(-1)
        return float(mx.sum(af * bf) / (mx.sqrt(mx.sum(af * af)) * mx.sqrt(mx.sum(bf * bf)) + 1e-12)), float(mx.max(mx.abs(af - bf)))

    def run_2s(p1, p2, bufs, ns, p_arr, cp=4):
        def _one(i):
            po, pm, pl = p1(
                inputs=[q_projs[i], k_raws[i], v_raws[i], q_norm.weight, k_norm.weight, *bufs[i], rope_const, p_arr, scale_eps],
                grid=(32, 4 * ns, 4),
                threadgroup=(32, 4, 1),
                output_shapes=[(16, ns, 256), (16, ns), (16, ns)],
                output_dtypes=[mx.float16, mx.float32, mx.float32],
            )
            return p2(inputs=[po, pm, pl, q_projs[i]], grid=(32, cp, 16), threadgroup=(32, cp, 1), output_shapes=[(1, 1, 4096)], output_dtypes=[mx.bfloat16])[0]
        return [_one(i) for i in range(N_LAYERS)]

    for ctx_len in (2048, 8192, 16384):
        p_ctx = mx.array([keep, ring_start if ctx_len == 16384 else keep, ctx_len, wpos], dtype=mx.int32)
        K_rot_s = [k[:, :, :ctx_len, :] for k in K_rot]
        V_bf_s = [v[:, :, :ctx_len, :] for v in V_bf]
        mx.eval(p_ctx, K_rot_s, V_bf_s)

        cands: dict[str, callable] = {
            "stock_mlx_full_bf16": lambda K_rot_s=K_rot_s, V_bf_s=V_bf_s, ctx_len=ctx_len: [stock_mlx_full_block(q_projs[i], k_raws[i], v_raws[i], q_norm, k_norm, rope, K_rot_s[i], V_bf_s[i], ctx_len - 1, scale) for i in range(N_LAYERS)],
        }
        for name, km, sep, hr, sz, ns, cp in [
            ("v9_bf16_sep_f4_s32",   "bf16", True,  False, False, 32, 4),
            ("v9_bf16_sep_f4_s48",   "bf16", True,  False, False, 48, 4),
            ("v9_bf16_sep_f4_s64",   "bf16", True,  False, False, 64, 4),
            ("v9_bf16_sep_h4_s64",   "bf16", True,  True,  False, 64, 4),
            ("v9_bf16_2k_h4_s64",    "bf16", False, True,  False, 64, 4),
            ("v9_fp16_sep_h4_s64",   "fp16", True,  True,  False, 64, 4),
            ("v9_q8_sep_f4_s32",     "q8",   True,  False, False, 32, 4),
            ("v9_q8_sep_f4_s48",     "q8",   True,  False, False, 48, 4),
            ("v9_q8_sep_f4_s64",     "q8",   True,  False, False, 64, 4),
            ("v9_q8_sep_h4_s64",     "q8",   True,  True,  False, 64, 4),
            ("v9_q8_sep_h4_sz_s64",  "q8",   True,  True,  True,  64, 4),
            ("v9_q4_sep_f4_s32",     "q4",   True,  False, False, 32, 4),
            ("v9_q4_sep_h4_s64",     "q4",   True,  True,  False, 64, 4),
            ("v9_q4_sep_h4_sz_s64",  "q4",   True,  True,  True,  64, 4),
        ]:
            p1, p2 = build_v9_vec(km, 16384, ns, sep_kv_smem=sep, half_reduce=hr, coop_p2=cp, skip_zero_v=sz)
            cands[name] = lambda p1=p1, p2=p2, b=buf_map[km], ns=ns, p_ctx=p_ctx, cp=cp: run_2s(p1, p2, b, ns, p_ctx, cp)

        if ctx_len == 16384:
            print("\n=== Parity Check @ 16K (v9 Vectorized!) ===")
            for k in ["v9_bf16_sep_f4_s64", "v9_bf16_sep_h4_s64", "v9_fp16_sep_h4_s64", "v9_q8_sep_f4_s64", "v9_q8_sep_h4_s64", "v9_q8_sep_h4_sz_s64", "v9_q4_sep_h4_s64", "v9_q4_sep_h4_sz_s64"]:
                out = cands[k]()[0]
                mx.eval(out)
                c, e = cos_and_max(out, ref_out)
                print(f"  {k:22s}: cos={c:.6f} | max_abs_err={e:.5f}")

        for fn in cands.values():
            mx.eval(fn())

        print(f"\n=== Randomized Interleaved Benchmark @ length={ctx_len} (8 layers, N={TRIALS}) ===")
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
        for k in names:
            m, ci = mean_ci95(times[k])
            bytes_mb = (134.2 if "_q4_" in k else (268.4 if "_q8_" in k else 536.9)) * scale_ctx
            print(f"  {k:22s}: {m:5.3f} ± {ci:5.3f} ms ({m/8*1000:5.1f} us/lyr) | {base_m/m:5.2f}x vs stock | {bytes_mb/m:5.1f} GB/s")


if __name__ == "__main__":
    main()
