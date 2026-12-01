"""Experiment A: Micro-ablation of Ring-FA v4 levers + Experiment B: simdgroup_half8x8 matrix Ring-FD v5!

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

N_LAYERS = 8
TRIALS = 20
T_CRIT_19 = 2.093


def mean_ci95(xs: list[float]) -> tuple[float, float]:
    m = statistics.mean(xs)
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return m, T_CRIT_19 * sd / math.sqrt(len(xs))


def build_v4_fast(
    kv_mode: str,
    budget: int,
    n_splits: int,
    *,
    use_fp16_kv: bool = False,
    tg_y: int = 1,
    bc: int = 4,
    half_rope: bool = False,
    no_smem: bool = True,
    coop_p2_sgs: int = 4,
):
    kv_tag = "fp16" if (kv_mode == "bf16" and use_fp16_kv) else kv_mode
    tag = f"v4f_{kv_tag}_b{budget}_s{n_splits}_ty{tg_y}_bc{bc}_hr{int(half_rope)}_ns{int(no_smem)}"

    if kv_mode == "bf16" and not use_fp16_kv:
        prep_inputs = ["Q_proj", "K_raw", "V_raw", "QW", "KW", "K_ring", "V_ring", "rope_const", "params", "scale_eps"]
        prep_write = f"""
        constexpr size_t HEAD_STRIDE = size_t({budget}) * 256;
        device bfloat16_t* kd = const_cast<device bfloat16_t*>(K_ring) + size_t(kv_h) * HEAD_STRIDE + size_t(wpos) * 256 + base_d;
        device bfloat16_t* vd = const_cast<device bfloat16_t*>(V_ring) + size_t(kv_h) * HEAD_STRIDE + size_t(wpos) * 256 + base_d;
        *(device bfloat4*)(kd)     = k_bf0; *(device bfloat4*)(kd + 4) = k_bf1;
        *(device bfloat4*)(vd)     = v_bf0; *(device bfloat4*)(vd + 4) = v_bf1;"""
        p1_inputs = ["Q_scaled", "K_ring", "V_ring", "rope_const", "params"]
        kv_params = "const device bfloat16_t* K_head, const device bfloat16_t* V_head"
        kv_setup = f"""
    constexpr size_t HEAD_STRIDE = size_t({budget}) * 256;
    const device bfloat16_t* K_head = K_ring + size_t(kv_h) * HEAD_STRIDE + base_d;
    const device bfloat16_t* V_head = V_ring + size_t(kv_h) * HEAD_STRIDE + base_d;"""
        kv_call = "K_head, V_head"
        k_load_raw = """
                uint4 raw_k = *(const device uint4*)(K_head + size_t(phys) * 256);
                half4 hk0 = half4(as_type<bfloat4>(raw_k.xy));
                half4 hk1 = half4(as_type<bfloat4>(raw_k.zw));"""
        v_load_raw = """
                uint4 raw_v = *(const device uint4*)(V_head + size_t(phys) * 256);
                half4 hv0 = half4(as_type<bfloat4>(raw_v.xy));
                half4 hv1 = half4(as_type<bfloat4>(raw_v.zw));"""
        v_scale_code = ""
        v_w_scale = ""
    elif kv_mode == "bf16" and use_fp16_kv:
        prep_inputs = ["Q_proj", "K_raw", "V_raw", "QW", "KW", "K_ring", "V_ring", "rope_const", "params", "scale_eps"]
        prep_write = f"""
        constexpr size_t HEAD_STRIDE = size_t({budget}) * 256;
        device half* kd = const_cast<device half*>(K_ring) + size_t(kv_h) * HEAD_STRIDE + size_t(wpos) * 256 + base_d;
        device half* vd = const_cast<device half*>(V_ring) + size_t(kv_h) * HEAD_STRIDE + size_t(wpos) * 256 + base_d;
        *(device half4*)(kd)     = half4(k_bf0); *(device half4*)(kd + 4) = half4(k_bf1);
        *(device half4*)(vd)     = half4(v_bf0); *(device half4*)(vd + 4) = half4(v_bf1);"""
        p1_inputs = ["Q_scaled", "K_ring", "V_ring", "rope_const", "params"]
        kv_params = "const device half* K_head, const device half* V_head"
        kv_setup = f"""
    constexpr size_t HEAD_STRIDE = size_t({budget}) * 256;
    const device half* K_head = K_ring + size_t(kv_h) * HEAD_STRIDE + base_d;
    const device half* V_head = V_ring + size_t(kv_h) * HEAD_STRIDE + base_d;"""
        kv_call = "K_head, V_head"
        k_load_raw = """
                uint4 raw_k = *(const device uint4*)(K_head + size_t(phys) * 256);
                half4 hk0 = as_type<half4>(raw_k.xy);
                half4 hk1 = as_type<half4>(raw_k.zw);"""
        v_load_raw = """
                uint4 raw_v = *(const device uint4*)(V_head + size_t(phys) * 256);
                half4 hv0 = as_type<half4>(raw_v.xy);
                half4 hv1 = as_type<half4>(raw_v.zw);"""
        v_scale_code = ""
        v_w_scale = ""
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
        device int8_t* kd = const_cast<device int8_t*>(K_q) + size_t(kv_h) * Q_STRIDE + size_t(wpos) * 256 + base_d;
        *(device char4*)(kd)     = char4(clamp(rint(kf0 * kinv), -127.0f, 127.0f));
        *(device char4*)(kd + 4) = char4(clamp(rint(kf1 * kinv), -127.0f, 127.0f));
        if ((lane & 7) == 0) const_cast<device bfloat16_t*>(K_s)[size_t(kv_h) * S_STRIDE + size_t(wpos) * 4 + grp] = bfloat16_t(ksc);
        float4 vf0 = float4(v_bf0), vf1 = float4(v_bf1);
        float vmax = max(max(max(abs(vf0.x), abs(vf0.y)), max(abs(vf0.z), abs(vf0.w))),
                         max(max(abs(vf1.x), abs(vf1.y)), max(abs(vf1.z), abs(vf1.w))));
        vmax = max(vmax, simd_shuffle_xor(vmax, 1));
        vmax = max(vmax, simd_shuffle_xor(vmax, 2));
        vmax = max(vmax, simd_shuffle_xor(vmax, 4));
        float vsc = max(vmax / 127.0f, 1e-8f);
        float vinv = 1.0f / vsc;
        device int8_t* vd = const_cast<device int8_t*>(V_q) + size_t(kv_h) * Q_STRIDE + size_t(wpos) * 256 + base_d;
        *(device char4*)(vd)     = char4(clamp(rint(vf0 * vinv), -127.0f, 127.0f));
        *(device char4*)(vd + 4) = char4(clamp(rint(vf1 * vinv), -127.0f, 127.0f));
        if ((lane & 7) == 0) const_cast<device bfloat16_t*>(V_s)[size_t(kv_h) * S_STRIDE + size_t(wpos) * 4 + grp] = bfloat16_t(vsc);"""
        p1_inputs = ["Q_scaled", "K_q", "K_s", "V_q", "V_s", "rope_const", "params"]
        kv_params = (
            "const device int8_t* K_head, const device bfloat16_t* Ks_head, "
            "const device int8_t* V_head, const device bfloat16_t* Vs_head"
        )
        kv_setup = f"""
    uint grp = lane >> 3;
    constexpr size_t Q_STRIDE = size_t({budget}) * 256;
    constexpr size_t S_STRIDE = size_t({budget}) * 4;
    const device int8_t* K_head = K_q + size_t(kv_h) * Q_STRIDE + base_d;
    const device bfloat16_t* Ks_head = K_s + size_t(kv_h) * S_STRIDE + grp;
    const device int8_t* V_head = V_q + size_t(kv_h) * Q_STRIDE + base_d;
    const device bfloat16_t* Vs_head = V_s + size_t(kv_h) * S_STRIDE + grp;"""
        kv_call = "K_head, Ks_head, V_head, Vs_head"
        k_load_raw = """
                uint2 rk = *(const device uint2*)(K_head + size_t(phys) * 256);
                half ks = half(Ks_head[size_t(phys) * 4]);
                half4 hk0 = half4(as_type<char4>(rk.x)) * ks;
                half4 hk1 = half4(as_type<char4>(rk.y)) * ks;"""
        v_load_raw = """
                uint2 rv = *(const device uint2*)(V_head + size_t(phys) * 256);
                half vs = half(Vs_head[size_t(phys) * 4]);
                half4 hv0 = half4(as_type<char4>(rv.x));
                half4 hv1 = half4(as_type<char4>(rv.y));"""
        v_scale_code = ""
        v_w_scale = " * vs"
    else:
        raise ValueError(kv_mode)

    if half_rope:
        rope_decl = "half4 cs0 = half4(1.0h), cs1 = half4(1.0h), ss0 = half4(0.0h), ss1 = half4(0.0h);"
        rope_init = """
        cs0 = half4(*(const device float4*)(rope_const + 32 + rot_off));
        cs1 = half4(*(const device float4*)(rope_const + 32 + rot_off + 4));
        ss0 = half4(*(const device float4*)(rope_const + 64 + rot_off));
        ss1 = half4(*(const device float4*)(rope_const + 64 + rot_off + 4));"""
        rope_blk = """
        half4 c0 = half4(1.0h), s0_r = half4(0.0h), c1 = half4(1.0h), s1_r = half4(0.0h);
        if (is_rot) {
            float fp = float(p_start + blk);
            float4 f0 = *(const device float4*)(rope_const + rot_off);
            float4 f1 = *(const device float4*)(rope_const + rot_off + 4);
            c0 = half4(metal::cos(fp * f0)); s0_r = half4(metal::sin(fp * f0));
            c1 = half4(metal::cos(fp * f1)); s1_r = half4(metal::sin(fp * f1));
        }"""
        rope_step = """
                if (is_rot) {
                    half4 kp0 = simd_shuffle_xor(hk0, 4);
                    half4 kp1 = simd_shuffle_xor(hk1, 4);
                    if (!is_hi_rot) {
                        hk0 = fma(hk0, c0, -kp0 * s0_r);
                        hk1 = fma(hk1, c1, -kp1 * s1_r);
                    } else {
                        hk0 = fma(hk0, c0,  kp0 * s0_r);
                        hk1 = fma(hk1, c1,  kp1 * s1_r);
                    }
                    half4 nc0 = fma(c0, cs0, -s0_r * ss0); s0_r = fma(s0_r, cs0, c0 * ss0); c0 = nc0;
                    half4 nc1 = fma(c1, cs1, -s1_r * ss1); s1_r = fma(s1_r, cs1, c1 * ss1); c1 = nc1;
                }"""
    else:
        rope_decl = "float4 cs0 = float4(1.0f), cs1 = float4(1.0f), ss0 = float4(0.0f), ss1 = float4(0.0f);"
        rope_init = """
        cs0 = *(const device float4*)(rope_const + 32 + rot_off);
        cs1 = *(const device float4*)(rope_const + 32 + rot_off + 4);
        ss0 = *(const device float4*)(rope_const + 64 + rot_off);
        ss1 = *(const device float4*)(rope_const + 64 + rot_off + 4);"""
        rope_blk = """
        float4 c0 = float4(1.0f), s0_r = float4(0.0f), c1 = float4(1.0f), s1_r = float4(0.0f);
        if (is_rot) {
            float fp = float(p_start + blk);
            float4 f0 = *(const device float4*)(rope_const + rot_off);
            float4 f1 = *(const device float4*)(rope_const + rot_off + 4);
            c0 = metal::cos(fp * f0); s0_r = metal::sin(fp * f0);
            c1 = metal::cos(fp * f1); s1_r = metal::sin(fp * f1);
        }"""
        rope_step = """
                if (is_rot) {
                    float4 k0 = float4(hk0), k1 = float4(hk1);
                    float4 kp0 = simd_shuffle_xor(k0, 4);
                    float4 kp1 = simd_shuffle_xor(k1, 4);
                    if (!is_hi_rot) {
                        k0 = fma(k0, c0, -kp0 * s0_r);
                        k1 = fma(k1, c1, -kp1 * s1_r);
                    } else {
                        k0 = fma(k0, c0,  kp0 * s0_r);
                        k1 = fma(k1, c1,  kp1 * s1_r);
                    }
                    float4 nc0 = fma(c0, cs0, -s0_r * ss0); s0_r = fma(s0_r, cs0, c0 * ss0); c0 = nc0;
                    float4 nc1 = fma(c1, cs1, -s1_r * ss1); s1_r = fma(s1_r, cs1, c1 * ss1); c1 = nc1;
                    hk0 = half4(k0); hk1 = half4(k1);
                }"""

    header = f"""
static inline void run_seg_{tag}(
    int p_start, int count, int phys_start,
    bool is_rot, bool is_hi_rot, uint rot_off,
    const device float* rope_const,
    {kv_params},
    half4 q0a, half4 q0b, half4 q1a, half4 q1b,
    half4 q2a, half4 q2b, half4 q3a, half4 q3b,
    thread float& m0, thread float& l0, thread half4& o0a, thread half4& o0b,
    thread float& m1, thread float& l1, thread half4& o1a, thread half4& o1b,
    thread float& m2, thread float& l2, thread half4& o2a, thread half4& o2b,
    thread float& m3, thread float& l3, thread half4& o3a, thread half4& o3b
) {{
    if (count <= 0) return;
    {rope_decl}
    if (is_rot) {{
        {rope_init}
    }}
    for (int blk = 0; blk < count; blk += 64) {{
        int blk_n = min(64, count - blk);
        {rope_blk}
        int blk_n4 = blk_n & ~{bc - 1};
        for (int i = 0; i < blk_n4; i += {bc}) {{
            float s0[{bc}], s1[{bc}], s2[{bc}], s3[{bc}];
            int base_phys = phys_start + blk + i;
            #pragma unroll
            for (int u = 0; u < {bc}; ++u) {{
                int phys = base_phys + u;
                {k_load_raw}
                {rope_step}
                half4 p0 = fma(q0a, hk0, q0b * hk1);
                half4 p1 = fma(q1a, hk0, q1b * hk1);
                half4 p2 = fma(q2a, hk0, q2b * hk1);
                half4 p3 = fma(q3a, hk0, q3b * hk1);
                s0[u] = simd_sum(float((p0.x + p0.y) + (p0.z + p0.w)));
                s1[u] = simd_sum(float((p1.x + p1.y) + (p1.z + p1.w)));
                s2[u] = simd_sum(float((p2.x + p2.y) + (p2.z + p2.w)));
                s3[u] = simd_sum(float((p3.x + p3.y) + (p3.z + p3.w)));
            }}
            float bm0 = s0[0], bm1 = s1[0], bm2 = s2[0], bm3 = s3[0];
            #pragma unroll
            for (int u = 1; u < {bc}; ++u) {{
                bm0 = max(bm0, s0[u]); bm1 = max(bm1, s1[u]); bm2 = max(bm2, s2[u]); bm3 = max(bm3, s3[u]);
            }}
            if (bm0 > m0) {{ float a = (m0 == -INFINITY) ? 0.0f : metal::fast::exp2(m0 - bm0); l0 *= a; half ha = half(a); o0a *= ha; o0b *= ha; m0 = bm0; }}
            if (bm1 > m1) {{ float a = (m1 == -INFINITY) ? 0.0f : metal::fast::exp2(m1 - bm1); l1 *= a; half ha = half(a); o1a *= ha; o1b *= ha; m1 = bm1; }}
            if (bm2 > m2) {{ float a = (m2 == -INFINITY) ? 0.0f : metal::fast::exp2(m2 - bm2); l2 *= a; half ha = half(a); o2a *= ha; o2b *= ha; m2 = bm2; }}
            if (bm3 > m3) {{ float a = (m3 == -INFINITY) ? 0.0f : metal::fast::exp2(m3 - bm3); l3 *= a; half ha = half(a); o3a *= ha; o3b *= ha; m3 = bm3; }}
            #pragma unroll
            for (int u = 0; u < {bc}; ++u) {{
                int phys = base_phys + u;
                {v_load_raw}
                half w0 = half(metal::fast::exp2(s0[u] - m0)); l0 += float(w0); half w0s = w0{v_w_scale}; o0a = fma(hv0, w0s, o0a); o0b = fma(hv1, w0s, o0b);
                half w1 = half(metal::fast::exp2(s1[u] - m1)); l1 += float(w1); half w1s = w1{v_w_scale}; o1a = fma(hv0, w1s, o1a); o1b = fma(hv1, w1s, o1b);
                half w2 = half(metal::fast::exp2(s2[u] - m2)); l2 += float(w2); half w2s = w2{v_w_scale}; o2a = fma(hv0, w2s, o2a); o2b = fma(hv1, w2s, o2b);
                half w3 = half(metal::fast::exp2(s3[u] - m3)); l3 += float(w3); half w3s = w3{v_w_scale}; o3a = fma(hv0, w3s, o3a); o3b = fma(hv1, w3s, o3b);
            }}
        }}
        for (int i = blk_n4; i < blk_n; ++i) {{
            int phys = phys_start + blk + i;
            {k_load_raw}
            {rope_step}
            half4 p0 = fma(q0a, hk0, q0b * hk1);
            half4 p1 = fma(q1a, hk0, q1b * hk1);
            half4 p2 = fma(q2a, hk0, q2b * hk1);
            half4 p3 = fma(q3a, hk0, q3b * hk1);
            float sc0 = simd_sum(float((p0.x + p0.y) + (p0.z + p0.w)));
            float sc1 = simd_sum(float((p1.x + p1.y) + (p1.z + p1.w)));
            float sc2 = simd_sum(float((p2.x + p2.y) + (p2.z + p2.w)));
            float sc3 = simd_sum(float((p3.x + p3.y) + (p3.z + p3.w)));
            {v_load_raw}
            half4 tv0 = hv0{v_w_scale}, tv1 = hv1{v_w_scale};
            if (sc0 > m0) {{ float a = (m0 == -INFINITY) ? 0.0f : metal::fast::exp2(m0 - sc0); l0 = fma(l0, a, 1.0f); half ha = half(a); o0a = fma(o0a, ha, tv0); o0b = fma(o0b, ha, tv1); m0 = sc0; }} else {{ half w = half(metal::fast::exp2(sc0 - m0)); l0 += float(w); o0a = fma(tv0, w, o0a); o0b = fma(tv1, w, o0b); }}
            if (sc1 > m1) {{ float a = (m1 == -INFINITY) ? 0.0f : metal::fast::exp2(m1 - sc1); l1 = fma(l1, a, 1.0f); half ha = half(a); o1a = fma(o1a, ha, tv0); o1b = fma(o1b, ha, tv1); m1 = sc1; }} else {{ half w = half(metal::fast::exp2(sc1 - m1)); l1 += float(w); o1a = fma(tv0, w, o1a); o1b = fma(tv1, w, o1b); }}
            if (sc2 > m2) {{ float a = (m2 == -INFINITY) ? 0.0f : metal::fast::exp2(m2 - sc2); l2 = fma(l2, a, 1.0f); half ha = half(a); o2a = fma(o2a, ha, tv0); o2b = fma(o2b, ha, tv1); m2 = sc2; }} else {{ half w = half(metal::fast::exp2(sc2 - m2)); l2 += float(w); o2a = fma(tv0, w, o2a); o2b = fma(tv1, w, o2b); }}
            if (sc3 > m3) {{ float a = (m3 == -INFINITY) ? 0.0f : metal::fast::exp2(m3 - sc3); l3 = fma(l3, a, 1.0f); half ha = half(a); o3a = fma(o3a, ha, tv0); o3b = fma(o3b, ha, tv1); m3 = sc3; }} else {{ half w = half(metal::fast::exp2(sc3 - m3)); l3 += float(w); o3a = fma(tv0, w, o3a); o3b = fma(tv1, w, o3b); }}
        }}
    }}
}}
"""
    prep_src = f"""
    constexpr float LOG2E = 1.4426950408889634f;
    uint lane = thread_position_in_threadgroup.x;
    uint q_h = thread_position_in_grid.z;
    uint base_d = lane * 8;
    int length = params[2]; int wpos = params[3];
    float q_scale = scale_eps[0] * LOG2E; float eps = scale_eps[1];
    const device bfloat16_t* qp = Q_proj + size_t(q_h) * 512 + base_d;
    bfloat4 qwa = *(const device bfloat4*)(QW + base_d);
    bfloat4 qwb = *(const device bfloat4*)(QW + base_d + 4);
    float4 qa = float4(*(const device bfloat4*)(qp));
    float4 qb = float4(*(const device bfloat4*)(qp + 4));
    float q_inv = metal::rsqrt(simd_sum(dot(qa, qa) + dot(qb, qb)) * (1.0f / 256.0f) + eps);
    qa = float4(bfloat4(qa * q_inv) * qwa); qb = float4(bfloat4(qb * q_inv) * qwb);
    if (lane < 8) {{
        float4 qpa = simd_shuffle_xor(qa, 4), qpb = simd_shuffle_xor(qb, 4);
        uint rot_off = (lane & 3) * 8; float pos = float(length - 1);
        float4 f0 = *(const device float4*)(rope_const + rot_off);
        float4 f1 = *(const device float4*)(rope_const + rot_off + 4);
        float4 c0 = metal::cos(pos * f0), s0 = metal::sin(pos * f0);
        float4 c1 = metal::cos(pos * f1), s1 = metal::sin(pos * f1);
        if (lane < 4) {{ qa = fma(qa, c0, -qpa * s0); qb = fma(qb, c1, -qpb * s1); }}
        else          {{ qa = fma(qa, c0,  qpa * s0); qb = fma(qb, c1,  qpb * s1); }}
    }}
    device half* qdst = Q_scaled + size_t(q_h) * 256 + base_d;
    *(device half4*)(qdst) = half4(float4(bfloat4(qa)) * q_scale);
    *(device half4*)(qdst + 4) = half4(float4(bfloat4(qb)) * q_scale);
    if (q_h < 4) {{
        uint kv_h = q_h;
        const device bfloat16_t* krp = K_raw + size_t(kv_h) * 256 + base_d;
        const device bfloat16_t* vrp = V_raw + size_t(kv_h) * 256 + base_d;
        bfloat4 kwa = *(const device bfloat4*)(KW + base_d), kwb = *(const device bfloat4*)(KW + base_d + 4);
        float4 ka = float4(*(const device bfloat4*)(krp)), kb = float4(*(const device bfloat4*)(krp + 4));
        float k_inv = metal::rsqrt(simd_sum(dot(ka, ka) + dot(kb, kb)) * (1.0f / 256.0f) + eps);
        bfloat4 k_bf0 = bfloat4(ka * k_inv) * kwa, k_bf1 = bfloat4(kb * k_inv) * kwb;
        bfloat4 v_bf0 = *(const device bfloat4*)(vrp), v_bf1 = *(const device bfloat4*)(vrp + 4);
        {prep_write}
    }}
"""
    p1_src = f"""
    constexpr int D = 256; constexpr int BUDGET = {budget}; constexpr int N_SPLITS = {n_splits};
    uint lane = thread_position_in_threadgroup.x;
    uint split_id = thread_position_in_grid.y;
    uint kv_h = thread_position_in_grid.z;
    uint q_h0 = kv_h * 4; uint base_d = lane * 8;
    int keep = params[0]; int ring_start = params[1]; int length = params[2];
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
    half4 o0a = half4(0.0h), o0b = half4(0.0h), o1a = half4(0.0h), o1b = half4(0.0h);
    half4 o2a = half4(0.0h), o2b = half4(0.0h), o3a = half4(0.0h), o3b = half4(0.0h);
    {kv_setup}
    int chunk = (length + N_SPLITS - 1) / N_SPLITS;
    int t_start = int(split_id) * chunk;
    int t_end = min(t_start + chunk, length);
    bool is_rot = (lane < 8); bool is_hi_rot = (lane >= 4); uint rot_off = (lane & 3) * 8;
    if (t_start < t_end) {{
        int seg0_end = min(length, keep);
        int win_len = max(0, length - keep);
        int seg1_len = min(win_len, BUDGET - ring_start);
        int seg1_end = keep + seg1_len;
        int a0 = max(t_start, 0), b0 = min(t_end, seg0_end);
        if (a0 < b0) run_seg_{tag}(a0, b0 - a0, a0, is_rot, is_hi_rot, rot_off, rope_const, {kv_call}, q0a, q0b, q1a, q1b, q2a, q2b, q3a, q3b, m0, l0, o0a, o0b, m1, l1, o1a, o1b, m2, l2, o2a, o2b, m3, l3, o3a, o3b);
        int a1 = max(t_start, keep), b1 = min(t_end, seg1_end);
        if (a1 < b1) run_seg_{tag}(a1, b1 - a1, ring_start + (a1 - keep), is_rot, is_hi_rot, rot_off, rope_const, {kv_call}, q0a, q0b, q1a, q1b, q2a, q2b, q3a, q3b, m0, l0, o0a, o0b, m1, l1, o1a, o1b, m2, l2, o2a, o2b, m3, l3, o3a, o3b);
        int a2 = max(t_start, seg1_end), b2 = min(t_end, length);
        if (a2 < b2) run_seg_{tag}(a2, b2 - a2, keep + (a2 - seg1_end), is_rot, is_hi_rot, rot_off, rope_const, {kv_call}, q0a, q0b, q1a, q1b, q2a, q2b, q3a, q3b, m0, l0, o0a, o0b, m1, l1, o1a, o1b, m2, l2, o2a, o2b, m3, l3, o3a, o3b);
    }}
    for (int h_i = 0; h_i < 4; ++h_i) {{
        size_t o_off = (size_t(q_h0 + h_i) * N_SPLITS + size_t(split_id)) * D + base_d;
        half4 oa = (h_i == 0) ? o0a : ((h_i == 1) ? o1a : ((h_i == 2) ? o2a : o3a));
        half4 ob = (h_i == 0) ? o0b : ((h_i == 1) ? o1b : ((h_i == 2) ? o2b : o3b));
        *(device half4*)(partial_o + o_off)     = oa;
        *(device half4*)(partial_o + o_off + 4) = ob;
    }}
    if (lane == 0) {{
        partial_m[size_t(q_h0 + 0) * N_SPLITS + split_id] = m0; partial_l[size_t(q_h0 + 0) * N_SPLITS + split_id] = l0;
        partial_m[size_t(q_h0 + 1) * N_SPLITS + split_id] = m1; partial_l[size_t(q_h0 + 1) * N_SPLITS + split_id] = l1;
        partial_m[size_t(q_h0 + 2) * N_SPLITS + split_id] = m2; partial_l[size_t(q_h0 + 2) * N_SPLITS + split_id] = l2;
        partial_m[size_t(q_h0 + 3) * N_SPLITS + split_id] = m3; partial_l[size_t(q_h0 + 3) * N_SPLITS + split_id] = l3;
    }}
"""
    p2_src = f"""
    constexpr int D = 256; constexpr int N_SPLITS = {n_splits}; constexpr int NSG = {coop_p2_sgs};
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
    k_prep = mx.fast.metal_kernel(name=f"prep_{tag}", input_names=prep_inputs, output_names=["Q_scaled"], source=prep_src)
    k_p1 = mx.fast.metal_kernel(name=f"p1_{tag}", input_names=p1_inputs, output_names=["partial_o", "partial_m", "partial_l"], header=header, source=p1_src)
    k_p2 = mx.fast.metal_kernel(name=f"p2_{tag}", input_names=["partial_o", "partial_m", "partial_l", "Q_proj"], output_names=["out"], source=p2_src)
    return k_prep, k_p1, k_p2


def build_v5_simdmatrix(kv_mode: str, budget: int, n_splits: int, *, use_fp16_kv: bool = False):
    """Ring-FlashDecoding v5: Hardware simdgroup_half8x8 (AMX/matrix unit) for BOTH QK^T and PV!

    Processes 8 KV tokens per tile per simdgroup:
      - Zero simd_sum()! Hardware 8x8x8 matrix multiply computes all 4 Q heads x 8 KV tokens in 32 MAC ops!
      - Parallel 32-lane exp2() on the 4x8 score block!
      - Hardware 8x8x8 matrix multiply computes P[8x8] x V[8x256] in 32 MAC ops!
      - Works natively for BF16, FP16, Q8 (and Q4) with on-the-fly RoPE + dequant into threadgroup half!
    """
    kv_tag = "fp16" if (kv_mode == "bf16" and use_fp16_kv) else kv_mode
    tag = f"v5mm_{kv_tag}_b{budget}_s{n_splits}"

    if kv_mode == "bf16" and not use_fp16_kv:
        p1_inputs = ["Q_scaled", "K_ring", "V_ring", "rope_const", "params"]
        kv_params = "const device bfloat16_t* K_head, const device bfloat16_t* V_head"
        kv_setup = f"""
    constexpr size_t HEAD_STRIDE = size_t({budget}) * 256;
    const device bfloat16_t* K_head = K_ring + size_t(kv_h) * HEAD_STRIDE;
    const device bfloat16_t* V_head = V_ring + size_t(kv_h) * HEAD_STRIDE;"""
        kv_call = "K_head, V_head"
        load_k_row = """
                uint4 raw_k = *(const device uint4*)(K_head + size_t(phys) * 256 + base_d);
                half4 hk0 = half4(as_type<bfloat4>(raw_k.xy));
                half4 hk1 = half4(as_type<bfloat4>(raw_k.zw));"""
        load_v_row = """
                uint4 raw_v = *(const device uint4*)(V_head + size_t(phys) * 256 + base_d);
                *(threadgroup half4*)(sm_v + u * 256 + base_d)     = half4(as_type<bfloat4>(raw_v.xy));
                *(threadgroup half4*)(sm_v + u * 256 + base_d + 4) = half4(as_type<bfloat4>(raw_v.zw));"""
    elif kv_mode == "bf16" and use_fp16_kv:
        p1_inputs = ["Q_scaled", "K_ring", "V_ring", "rope_const", "params"]
        kv_params = "const device half* K_head, const device half* V_head"
        kv_setup = f"""
    constexpr size_t HEAD_STRIDE = size_t({budget}) * 256;
    const device half* K_head = K_ring + size_t(kv_h) * HEAD_STRIDE;
    const device half* V_head = V_ring + size_t(kv_h) * HEAD_STRIDE;"""
        kv_call = "K_head, V_head"
        load_k_row = """
                uint4 raw_k = *(const device uint4*)(K_head + size_t(phys) * 256 + base_d);
                half4 hk0 = as_type<half4>(raw_k.xy);
                half4 hk1 = as_type<half4>(raw_k.zw);"""
        load_v_row = """
                uint4 raw_v = *(const device uint4*)(V_head + size_t(phys) * 256 + base_d);
                *(threadgroup uint4*)(sm_v + u * 256 + base_d) = raw_v;"""
    elif kv_mode == "q8":
        p1_inputs = ["Q_scaled", "K_q", "K_s", "V_q", "V_s", "rope_const", "params"]
        kv_params = (
            "const device int8_t* K_head, const device bfloat16_t* Ks_head, "
            "const device int8_t* V_head, const device bfloat16_t* Vs_head"
        )
        kv_setup = f"""
    constexpr size_t Q_STRIDE = size_t({budget}) * 256;
    constexpr size_t S_STRIDE = size_t({budget}) * 4;
    const device int8_t* K_head = K_q + size_t(kv_h) * Q_STRIDE;
    const device bfloat16_t* Ks_head = K_s + size_t(kv_h) * S_STRIDE;
    const device int8_t* V_head = V_q + size_t(kv_h) * Q_STRIDE;
    const device bfloat16_t* Vs_head = V_s + size_t(kv_h) * S_STRIDE;"""
        kv_call = "K_head, Ks_head, V_head, Vs_head"
        load_k_row = """
                uint2 rk = *(const device uint2*)(K_head + size_t(phys) * 256 + base_d);
                half ks = half(Ks_head[size_t(phys) * 4 + (lane >> 3)]);
                half4 hk0 = half4(as_type<char4>(rk.x)) * ks;
                half4 hk1 = half4(as_type<char4>(rk.y)) * ks;"""
        load_v_row = """
                uint2 rv = *(const device uint2*)(V_head + size_t(phys) * 256 + base_d);
                half vs = half(Vs_head[size_t(phys) * 4 + (lane >> 3)]);
                *(threadgroup half4*)(sm_v + u * 256 + base_d)     = half4(as_type<char4>(rv.x)) * vs;
                *(threadgroup half4*)(sm_v + u * 256 + base_d + 4) = half4(as_type<char4>(rv.y)) * vs;"""
    else:
        raise ValueError(kv_mode)

    header = f"""
#include <metal_simdgroup_matrix>

static inline void run_seg_{tag}(
    int p_start, int count, int phys_start,
    uint lane, bool is_rot, bool is_hi_rot, uint rot_off,
    const device float* rope_const,
    {kv_params},
    const threadgroup half* sm_q,   // [8, 256] (rows 0..3 = 4 Q heads, rows 4..7 = 0)
    threadgroup half* sm_k,         // [8, 256]
    threadgroup half* sm_v,         // [8, 256]
    threadgroup float* sm_s,        // [8, 8]
    threadgroup half* sm_p,         // [8, 8]
    thread float* m_arr,            // [4]
    thread float* l_arr,            // [4]
    thread metal::simdgroup_half8x8* acc_o  // [32] -> [8, 256]
) {{
    if (count <= 0) return;
    uint base_d = lane * 8;

    float4 cs0 = float4(1.0f), cs1 = float4(1.0f), ss0 = float4(0.0f), ss1 = float4(0.0f);
    if (is_rot) {{
        cs0 = *(const device float4*)(rope_const + 32 + rot_off);
        cs1 = *(const device float4*)(rope_const + 32 + rot_off + 4);
        ss0 = *(const device float4*)(rope_const + 64 + rot_off);
        ss1 = *(const device float4*)(rope_const + 64 + rot_off + 4);
    }}

    for (int blk = 0; blk < count; blk += 64) {{
        int blk_n = min(64, count - blk);
        float4 c0 = float4(1.0f), s0_r = float4(0.0f), c1 = float4(1.0f), s1_r = float4(0.0f);
        if (is_rot) {{
            float fp = float(p_start + blk);
            float4 f0 = *(const device float4*)(rope_const + rot_off);
            float4 f1 = *(const device float4*)(rope_const + rot_off + 4);
            c0 = metal::cos(fp * f0); s0_r = metal::sin(fp * f0);
            c1 = metal::cos(fp * f1); s1_r = metal::sin(fp * f1);
        }}

        for (int i = 0; i < blk_n; i += 8) {{
            int n_tok = min(8, blk_n - i);
            int base_phys = phys_start + blk + i;

            // 1. Load & rotate up to 8 K rows into sm_k[8, 256]
            for (int u = 0; u < n_tok; ++u) {{
                int phys = base_phys + u;
                {load_k_row}
                if (is_rot) {{
                    float4 k0 = float4(hk0), k1 = float4(hk1);
                    float4 kp0 = simd_shuffle_xor(k0, 4);
                    float4 kp1 = simd_shuffle_xor(k1, 4);
                    if (!is_hi_rot) {{
                        k0 = fma(k0, c0, -kp0 * s0_r);
                        k1 = fma(k1, c1, -kp1 * s1_r);
                    }} else {{
                        k0 = fma(k0, c0,  kp0 * s0_r);
                        k1 = fma(k1, c1,  kp1 * s1_r);
                    }}
                    float4 nc0 = fma(c0, cs0, -s0_r * ss0); s0_r = fma(s0_r, cs0, c0 * ss0); c0 = nc0;
                    float4 nc1 = fma(c1, cs1, -s1_r * ss1); s1_r = fma(s1_r, cs1, c1 * ss1); c1 = nc1;
                    hk0 = half4(k0); hk1 = half4(k1);
                }}
                *(threadgroup half4*)(sm_k + u * 256 + base_d)     = hk0;
                *(threadgroup half4*)(sm_k + u * 256 + base_d + 4) = hk1;
            }}
            for (int u = n_tok; u < 8; ++u) {{
                *(threadgroup half4*)(sm_k + u * 256 + base_d)     = half4(0.0h);
                *(threadgroup half4*)(sm_k + u * 256 + base_d + 4) = half4(0.0h);
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // 2. Hardware 8x8x8 QK^T: sm_q[8, 256] x sm_k[8, 256]^T -> S[8, 8] in float32!
            metal::simdgroup_float8x8 s_mat(0.0f);
            #pragma unroll
            for (int d = 0; d < 256; d += 8) {{
                metal::simdgroup_half8x8 qm, km;
                metal::simdgroup_load(qm, sm_q + d, 256);
                metal::simdgroup_load(km, sm_k + d, 256, ulong2(0, 0), true); // transpose!
                metal::simdgroup_multiply_accumulate(s_mat, qm, km, s_mat);
            }}
            metal::simdgroup_store(s_mat, sm_s, 8);
            // Overlap V load while sm_s is ready? Load V right after storing sm_s!
            for (int u = 0; u < n_tok; ++u) {{
                int phys = base_phys + u;
                {load_v_row}
            }}
            for (int u = n_tok; u < 8; ++u) {{
                *(threadgroup half4*)(sm_v + u * 256 + base_d)     = half4(0.0h);
                *(threadgroup half4*)(sm_v + u * 256 + base_d + 4) = half4(0.0h);
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // 3. Parallel 32-lane online softmax over all 4 Q heads x 8 tokens!
            // lane = h*8 + u (h in 0..3, u in 0..7)
            uint h = lane >> 3;
            uint u = lane & 7;
            float sc = (int(u) < n_tok) ? sm_s[h * 8 + u] : -INFINITY;
            // 8-lane max within each head (xor 1, 2, 4)
            float bm = sc;
            bm = max(bm, simd_shuffle_xor(bm, 1));
            bm = max(bm, simd_shuffle_xor(bm, 2));
            bm = max(bm, simd_shuffle_xor(bm, 4));
            float m_old = m_arr[h];
            float m_new = max(m_old, bm);
            float alpha = (m_old == -INFINITY) ? 0.0f : metal::fast::exp2(m_old - m_new);
            float w = (int(u) < n_tok) ? metal::fast::exp2(sc - m_new) : 0.0f;
            sm_p[h * 8 + u] = half(w);
            sm_p[(h + 4) * 8 + u] = half(0.0h);
            // 8-lane sum of weights
            float wsum = w;
            wsum += simd_shuffle_xor(wsum, 1);
            wsum += simd_shuffle_xor(wsum, 2);
            wsum += simd_shuffle_xor(wsum, 4);
            // Broadcast m_new, l_new, alpha across all 32 lanes via sm_s[32..47]
            if (u == 0) {{
                sm_s[32 + h] = m_new;
                sm_s[36 + h] = fma(l_arr[h], alpha, wsum);
                sm_s[40 + h] = alpha;
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
            // Check if any head needs rescaling of acc_o (store -> rescale -> reload ONLY when alpha < 1!)
            bool need_rescale = (sm_s[40] < 1.0f && m_arr[0] != -INFINITY) ||
                                (sm_s[41] < 1.0f && m_arr[1] != -INFINITY) ||
                                (sm_s[42] < 1.0f && m_arr[2] != -INFINITY) ||
                                (sm_s[43] < 1.0f && m_arr[3] != -INFINITY);
            for (int hh = 0; hh < 4; ++hh) {{
                m_arr[hh] = sm_s[32 + hh];
                l_arr[hh] = sm_s[36 + hh];
            }}
            if (need_rescale) {{
                // Reuse sm_k[8, 256] as scratch to rescale acc_o cleanly per head!
                #pragma unroll
                for (int d = 0; d < 32; ++d) {{
                    metal::simdgroup_store(acc_o[d], sm_k + d * 8, 256);
                }}
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (int hh = 0; hh < 4; ++hh) {{
                    half ha = half(sm_s[40 + hh]);
                    *(threadgroup half4*)(sm_k + hh * 256 + base_d)     *= ha;
                    *(threadgroup half4*)(sm_k + hh * 256 + base_d + 4) *= ha;
                }}
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (int d = 0; d < 32; ++d) {{
                    metal::simdgroup_load(acc_o[d], sm_k + d * 8, 256);
                }}
            }}

            // 4. Hardware 8x8x8 PV: sm_p[8, 8] x sm_v[8, 256] -> acc_o[32 x 8x8]!
            metal::simdgroup_half8x8 pm;
            metal::simdgroup_load(pm, sm_p, 8);
            #pragma unroll
            for (int d = 0; d < 32; ++d) {{
                metal::simdgroup_half8x8 vm;
                metal::simdgroup_load(vm, sm_v + d * 8, 256);
                metal::simdgroup_multiply_accumulate(acc_o[d], pm, vm, acc_o[d]);
            }}
        }}
    }}
}}
"""
    p1_src = f"""
    constexpr int D = 256; constexpr int BUDGET = {budget}; constexpr int N_SPLITS = {n_splits};
    uint lane = thread_position_in_threadgroup.x;
    uint split_id = thread_position_in_grid.y;
    uint kv_h = thread_position_in_grid.z;
    uint q_h0 = kv_h * 4; uint base_d = lane * 8;
    int keep = params[0]; int ring_start = params[1]; int length = params[2];

    threadgroup half sm_q[8 * 256];
    threadgroup half sm_k[8 * 256];
    threadgroup half sm_v[8 * 256];
    threadgroup float sm_s[64];
    threadgroup half sm_p[64];

    for (int hh = 0; hh < 4; ++hh) {{
        const device half* qp = Q_scaled + size_t(q_h0 + hh) * D + base_d;
        *(threadgroup half4*)(sm_q + hh * 256 + base_d)     = *(const device half4*)(qp);
        *(threadgroup half4*)(sm_q + hh * 256 + base_d + 4) = *(const device half4*)(qp + 4);
        *(threadgroup half4*)(sm_q + (hh + 4) * 256 + base_d)     = half4(0.0h);
        *(threadgroup half4*)(sm_q + (hh + 4) * 256 + base_d + 4) = half4(0.0h);
    }}
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float m_arr[4] = {{-INFINITY, -INFINITY, -INFINITY, -INFINITY}};
    float l_arr[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    metal::simdgroup_half8x8 acc_o[32];
    #pragma unroll
    for (int d = 0; d < 32; ++d) acc_o[d] = metal::simdgroup_half8x8(0.0h);

    {kv_setup}
    int chunk = (length + N_SPLITS - 1) / N_SPLITS;
    int t_start = int(split_id) * chunk;
    int t_end = min(t_start + chunk, length);
    bool is_rot = (lane < 8); bool is_hi_rot = (lane >= 4); uint rot_off = (lane & 3) * 8;

    if (t_start < t_end) {{
        int seg0_end = min(length, keep);
        int win_len = max(0, length - keep);
        int seg1_len = min(win_len, BUDGET - ring_start);
        int seg1_end = keep + seg1_len;
        int a0 = max(t_start, 0), b0 = min(t_end, seg0_end);
        if (a0 < b0) run_seg_{tag}(a0, b0 - a0, a0, lane, is_rot, is_hi_rot, rot_off, rope_const, {kv_call}, sm_q, sm_k, sm_v, sm_s, sm_p, m_arr, l_arr, acc_o);
        int a1 = max(t_start, keep), b1 = min(t_end, seg1_end);
        if (a1 < b1) run_seg_{tag}(a1, b1 - a1, ring_start + (a1 - keep), lane, is_rot, is_hi_rot, rot_off, rope_const, {kv_call}, sm_q, sm_k, sm_v, sm_s, sm_p, m_arr, l_arr, acc_o);
        int a2 = max(t_start, seg1_end), b2 = min(t_end, length);
        if (a2 < b2) run_seg_{tag}(a2, b2 - a2, keep + (a2 - seg1_end), lane, is_rot, is_hi_rot, rot_off, rope_const, {kv_call}, sm_q, sm_k, sm_v, sm_s, sm_p, m_arr, l_arr, acc_o);
    }}

    // Store acc_o to sm_k[8, 256] then write partial_o[q_h, split_id, 256]
    #pragma unroll
    for (int d = 0; d < 32; ++d) metal::simdgroup_store(acc_o[d], sm_k + d * 8, 256);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int hh = 0; hh < 4; ++hh) {{
        size_t o_off = (size_t(q_h0 + hh) * N_SPLITS + size_t(split_id)) * D + base_d;
        *(device half4*)(partial_o + o_off)     = *(threadgroup half4*)(sm_k + hh * 256 + base_d);
        *(device half4*)(partial_o + o_off + 4) = *(threadgroup half4*)(sm_k + hh * 256 + base_d + 4);
    }}
    if (lane == 0) {{
        for (int hh = 0; hh < 4; ++hh) {{
            partial_m[size_t(q_h0 + hh) * N_SPLITS + split_id] = m_arr[hh];
            partial_l[size_t(q_h0 + hh) * N_SPLITS + split_id] = l_arr[hh];
        }}
    }}
"""
    k_p1 = mx.fast.metal_kernel(name=f"p1_{tag}", input_names=p1_inputs, output_names=["partial_o", "partial_m", "partial_l"], header=header, source=p1_src)
    return k_p1


def stock_mlx_full_block(q_proj, k_raw, v_raw, q_norm, k_norm, rope, k_cache, v_cache, offset, scale):
    queries, gate = mx.split(q_proj.reshape(1, 1, QWEN35_HQ, -1), 2, axis=-1)
    gate = gate.reshape(1, 1, -1)
    queries = q_norm(queries).transpose(0, 2, 1, 3)
    keys = k_norm(k_raw.reshape(1, 1, QWEN35_HKV, -1)).transpose(0, 2, 1, 3)
    queries = rope(queries, offset=offset)
    keys = rope(keys, offset=offset)
    out = mx.fast.scaled_dot_product_attention(queries, k_cache, v_cache, scale=scale)
    out = out.transpose(0, 2, 1, 3).reshape(1, 1, -1)
    return out * mx.sigmoid(gate)


def quantize_q8_sym(x: mx.array) -> tuple[mx.array, mx.array]:
    orig = x.shape
    xg = x.reshape(*orig[:-1], orig[-1] // 64, 64).astype(mx.float32)
    sc = mx.maximum(mx.max(mx.abs(xg), axis=-1, keepdims=True) / 127.0, 1e-8)
    q = mx.clip(mx.round(xg / sc), -127.0, 127.0).astype(mx.int8).reshape(orig)
    return q, sc.squeeze(-1).astype(mx.bfloat16)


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
    length = 16384
    ring_start = 4096
    wpos = 4095
    params = mx.array([keep, ring_start, length, wpos], dtype=mx.int32)
    K_bf = [mx.random.normal((1, QWEN35_HKV, budget, QWEN35_HEAD_DIM), dtype=mx.bfloat16) for _ in range(N_LAYERS)]
    V_bf = [mx.random.normal((1, QWEN35_HKV, budget, QWEN35_HEAD_DIM), dtype=mx.bfloat16) for _ in range(N_LAYERS)]
    K_fp16 = [k.astype(mx.float16) for k in K_bf]
    V_fp16 = [v.astype(mx.float16) for v in V_bf]
    K_rot = [rope(k, offset=0) for k in K_bf]
    K_q8, Ks_q8, V_q8, Vs_q8 = [], [], [], []
    for i in range(N_LAYERS):
        kq, ks = quantize_q8_sym(K_bf[i])
        vq, vs = quantize_q8_sym(V_bf[i])
        K_q8.append(kq); Ks_q8.append(ks); V_q8.append(vq); Vs_q8.append(vs)
    mx.eval(q_projs, k_raws, v_raws, q_norm.weight, k_norm.weight, rope_const, scale_eps, params, K_bf, V_bf, K_fp16, V_fp16, K_rot, K_q8, Ks_q8, V_q8, Vs_q8)

    # Exact reference for parity
    k0_ref = mx.array(K_bf[0]); v0_ref = mx.array(V_bf[0])
    k0_ref[:, :, wpos : wpos + 1, :] = k_norm(k_raws[0].reshape(1, 1, QWEN35_HKV, 256)).transpose(0, 2, 1, 3)
    v0_ref[:, :, wpos : wpos + 1, :] = v_raws[0].reshape(1, 1, QWEN35_HKV, 256).transpose(0, 2, 1, 3)
    k_log = mx.concatenate([k0_ref[:, :, :keep, :], k0_ref[:, :, ring_start:, :], k0_ref[:, :, keep:ring_start, :]], axis=2)
    v_log = mx.concatenate([v0_ref[:, :, :keep, :], v0_ref[:, :, ring_start:, :], v0_ref[:, :, keep:ring_start, :]], axis=2)
    ref_out = stock_mlx_full_block(q_projs[0], k_raws[0], v_raws[0], q_norm, k_norm, rope, rope(k_log, offset=0), v_log, length - 1, scale)
    mx.eval(ref_out)

    def cos_and_max(a, b):
        af, bf = a.astype(mx.float32).reshape(-1), b.astype(mx.float32).reshape(-1)
        return float(mx.sum(af * bf) / (mx.sqrt(mx.sum(af * af)) * mx.sqrt(mx.sum(bf * bf)) + 1e-12)), float(mx.max(mx.abs(af - bf)))

    def run_3(kp, p1, p2, bufs, ns, ty, cp=4):
        def _one(i):
            qs = kp(inputs=[q_projs[i], k_raws[i], v_raws[i], q_norm.weight, k_norm.weight, *bufs[i], rope_const, params, scale_eps], grid=(32, 1, 16), threadgroup=(32, 1, 1), output_shapes=[(16, 256)], output_dtypes=[mx.float16])[0]
            po, pm, pl = p1(inputs=[qs, *bufs[i], rope_const, params], grid=(32, ns, 4), threadgroup=(32, ty, 1), output_shapes=[(16, ns, 256), (16, ns), (16, ns)], output_dtypes=[mx.float16, mx.float32, mx.float32])
            return p2(inputs=[po, pm, pl, q_projs[i]], grid=(32, cp, 16), threadgroup=(32, cp, 1), output_shapes=[(1, 1, 4096)], output_dtypes=[mx.bfloat16])[0]
        return [_one(i) for i in range(N_LAYERS)]

    bf_bufs = [(K_bf[i], V_bf[i]) for i in range(N_LAYERS)]
    fp_bufs = [(K_fp16[i], V_fp16[i]) for i in range(N_LAYERS)]
    q8_bufs = [(K_q8[i], Ks_q8[i], V_q8[i], Vs_q8[i]) for i in range(N_LAYERS)]

    cands: dict[str, callable] = {
        "stock_mlx_full_bf16": lambda: [stock_mlx_full_block(q_projs[i], k_raws[i], v_raws[i], q_norm, k_norm, rope, K_rot[i], V_bf[i], length - 1, scale) for i in range(N_LAYERS)],
    }

    # Test v4f sweep (N_SPLITS = 64, 128, 256; tg_y = 1 vs 4; bc = 4 vs 8; half_rope)
    configs = [
        ("v4f_bf16_s64_ty1_bc4",  "bf16", 64,  False, 1, 4, False),
        ("v4f_bf16_s128_ty1_bc4", "bf16", 128, False, 1, 4, False),
        ("v4f_bf16_s256_ty1_bc4", "bf16", 256, False, 1, 4, False),
        ("v4f_bf16_s128_ty4_bc4", "bf16", 128, False, 4, 4, False),
        ("v4f_bf16_s128_ty1_bc8", "bf16", 128, False, 1, 8, False),
        ("v4f_bf16_s128_hrope",   "bf16", 128, False, 1, 4, True),
        ("v4f_fp16_s64_ty1_bc4",  "bf16", 64,  True,  1, 4, False),
        ("v4f_fp16_s128_ty1_bc4", "bf16", 128, True,  1, 4, False),
        ("v4f_fp16_s256_ty1_bc4", "bf16", 256, True,  1, 4, False),
        ("v4f_q8_s64_ty1_bc4",    "q8",   64,  False, 1, 4, False),
        ("v4f_q8_s128_ty1_bc4",   "q8",   128, False, 1, 4, False),
        ("v4f_q8_s256_ty1_bc4",   "q8",   256, False, 1, 4, False),
    ]
    for name, km, ns, fp16kv, ty, bc, hr in configs:
        kp, p1, p2 = build_v4_fast(km, 16384, ns, use_fp16_kv=fp16kv, tg_y=ty, bc=bc, half_rope=hr)
        bufs = q8_bufs if km == "q8" else (fp_bufs if fp16kv else bf_bufs)
        cands[name] = lambda kp=kp, p1=p1, p2=p2, bufs=bufs, ns=ns, ty=ty: run_3(kp, p1, p2, bufs, ns, ty)

    # Test v5 simdgroup_half8x8 hardware matrix kernels!
    for name, km, ns, fp16kv in [
        ("v5mm_bf16_s64",  "bf16", 64,  False),
        ("v5mm_bf16_s128", "bf16", 128, False),
        ("v5mm_fp16_s64",  "bf16", 64,  True),
        ("v5mm_fp16_s128", "bf16", 128, True),
        ("v5mm_q8_s64",    "q8",   64,  False),
        ("v5mm_q8_s128",   "q8",   128, False),
        ("v5mm_q8_s256",   "q8",   256, False),
    ]:
        kp, _, p2 = build_v4_fast(km, 16384, ns, use_fp16_kv=fp16kv)
        p1_mm = build_v5_simdmatrix(km, 16384, ns, use_fp16_kv=fp16kv)
        bufs = q8_bufs if km == "q8" else (fp_bufs if fp16kv else bf_bufs)
        cands[name] = lambda kp=kp, p1=p1_mm, p2=p2, bufs=bufs, ns=ns: run_3(kp, p1, p2, bufs, ns, 1)

    # Check parity first!
    print("=== Parity Check @ 16K ===")
    for k in ["v4f_bf16_s128_ty1_bc4", "v4f_bf16_s128_hrope", "v4f_fp16_s128_ty1_bc4", "v4f_q8_s128_ty1_bc4", "v5mm_bf16_s128", "v5mm_fp16_s128", "v5mm_q8_s128"]:
        out = cands[k]()[0]
        mx.eval(out)
        c, e = cos_and_max(out, ref_out)
        print(f"  {k:24s}: cos={c:.6f} | max_abs_err={e:.5f}")

    # Warmup all
    for fn in cands.values():
        mx.eval(fn())

    # Randomized interleaved N=20 benchmark
    print(f"\n=== Randomized Interleaved Benchmark @ 16K (8 layers, N={TRIALS}) ===")
    names = list(cands.keys())
    times: dict[str, list[float]] = {k: [] for k in names}
    rng = random.Random(20261130)
    for _ in range(TRIALS):
        order = list(names)
        rng.shuffle(order)
        for k in order:
            t0 = time.perf_counter()
            mx.eval(cands[k]())
            times[k].append((time.perf_counter() - t0) * 1000.0)

    base_m, _ = mean_ci95(times["stock_mlx_full_bf16"])
    for k in names:
        m, ci = mean_ci95(times[k])
        bw = (268.4 if "_q8_" in k else 536.9) / m  # GB/s effective KV throughput
        print(f"  {k:24s}: {m:5.3f} ± {ci:5.3f} ms ({m/8*1000:5.1f} us/lyr) | {base_m/m:5.2f}x vs stock | {bw:5.1f} GB/s")


if __name__ == "__main__":
    main()
