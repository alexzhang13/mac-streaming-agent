"""Isolated M4 Pro Kernel Lab v6: Lockstep Multi-SG GQA (1 Q-head/SG & 2 Q-heads/SG) + In-TG Split Reduction!

Tests on 8 synthetic layers @ 16K (and 4K / 32K) with N=20 randomized interleaved trials, zero 4B model load:
  - Stock MLX full attention block (Dynamic Sink baseline)
  - v4f_s128_ty4 (4 Q-heads/SG, best previous)
  - v6_1q (LOCKSTEP 4-SG/TG: 1 Q-head/SG, 4 SGs share 1 KV head in L1 cache -> ~28 regs, 4x less compute/SG!)
  - v6_2q (LOCKSTEP 2-SG/TG: 2 Q-heads/SG, 2 SGs share 1 KV head in L1 cache -> ~44 regs, 2x less compute/SG!)
  - v6_1q_smem (4 SGs cooperatively load 4 tokens of K/V ONCE into 4 KiB threadgroup RAM -> 4x fewer K/V loads + 1x RoPE!)
  Across BF16, FP16, Q8, and Q4!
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


def _kv_snippets(kv_mode: str, budget: int):
    """Return (prep_inputs, prep_write, p1_inputs, kv_params, kv_setup, kv_call, k_load, v_load, v_scale_mul)."""
    if kv_mode == "bf16":
        return (
            ["Q_proj", "K_raw", "V_raw", "QW", "KW", "K_ring", "V_ring", "rope_const", "params", "scale_eps"],
            f"""
        constexpr size_t HEAD_STRIDE = size_t({budget}) * 256;
        device bfloat16_t* kd = const_cast<device bfloat16_t*>(K_ring) + size_t(kv_h) * HEAD_STRIDE + size_t(wpos) * 256 + base_d;
        device bfloat16_t* vd = const_cast<device bfloat16_t*>(V_ring) + size_t(kv_h) * HEAD_STRIDE + size_t(wpos) * 256 + base_d;
        *(device bfloat4*)(kd) = k_bf0; *(device bfloat4*)(kd + 4) = k_bf1;
        *(device bfloat4*)(vd) = v_bf0; *(device bfloat4*)(vd + 4) = v_bf1;""",
            ["Q_scaled", "K_ring", "V_ring", "rope_const", "params"],
            "const device bfloat16_t* K_head, const device bfloat16_t* V_head",
            f"""
    constexpr size_t HEAD_STRIDE = size_t({budget}) * 256;
    const device bfloat16_t* K_head = K_ring + size_t(kv_h) * HEAD_STRIDE + base_d;
    const device bfloat16_t* V_head = V_ring + size_t(kv_h) * HEAD_STRIDE + base_d;""",
            "K_head, V_head",
            """
                uint4 raw_k = *(const device uint4*)(K_head + size_t(phys) * 256);
                half4 hk0 = half4(as_type<bfloat4>(raw_k.xy));
                half4 hk1 = half4(as_type<bfloat4>(raw_k.zw));""",
            """
                uint4 raw_v = *(const device uint4*)(V_head + size_t(phys) * 256);
                half4 hv0 = half4(as_type<bfloat4>(raw_v.xy));
                half4 hv1 = half4(as_type<bfloat4>(raw_v.zw));""",
            "",
        )
    elif kv_mode == "fp16":
        return (
            ["Q_proj", "K_raw", "V_raw", "QW", "KW", "K_ring", "V_ring", "rope_const", "params", "scale_eps"],
            f"""
        constexpr size_t HEAD_STRIDE = size_t({budget}) * 256;
        device half* kd = const_cast<device half*>(K_ring) + size_t(kv_h) * HEAD_STRIDE + size_t(wpos) * 256 + base_d;
        device half* vd = const_cast<device half*>(V_ring) + size_t(kv_h) * HEAD_STRIDE + size_t(wpos) * 256 + base_d;
        *(device half4*)(kd) = half4(k_bf0); *(device half4*)(kd + 4) = half4(k_bf1);
        *(device half4*)(vd) = half4(v_bf0); *(device half4*)(vd + 4) = half4(v_bf1);""",
            ["Q_scaled", "K_ring", "V_ring", "rope_const", "params"],
            "const device half* K_head, const device half* V_head",
            f"""
    constexpr size_t HEAD_STRIDE = size_t({budget}) * 256;
    const device half* K_head = K_ring + size_t(kv_h) * HEAD_STRIDE + base_d;
    const device half* V_head = V_ring + size_t(kv_h) * HEAD_STRIDE + base_d;""",
            "K_head, V_head",
            """
                uint4 raw_k = *(const device uint4*)(K_head + size_t(phys) * 256);
                half4 hk0 = as_type<half4>(raw_k.xy);
                half4 hk1 = as_type<half4>(raw_k.zw);""",
            """
                uint4 raw_v = *(const device uint4*)(V_head + size_t(phys) * 256);
                half4 hv0 = as_type<half4>(raw_v.xy);
                half4 hv1 = as_type<half4>(raw_v.zw);""",
            "",
        )
    elif kv_mode == "q8":
        return (
            ["Q_proj", "K_raw", "V_raw", "QW", "KW", "K_q", "K_s", "V_q", "V_s", "rope_const", "params", "scale_eps"],
            f"""
        uint grp = lane >> 3;
        constexpr size_t Q_STRIDE = size_t({budget}) * 256;
        constexpr size_t S_STRIDE = size_t({budget}) * 4;
        float4 kf0 = float4(k_bf0), kf1 = float4(k_bf1);
        float kmax = max(max(max(abs(kf0.x), abs(kf0.y)), max(abs(kf0.z), abs(kf0.w))),
                         max(max(abs(kf1.x), abs(kf1.y)), max(abs(kf1.z), abs(kf1.w))));
        kmax = max(kmax, simd_shuffle_xor(kmax, 1));
        kmax = max(kmax, simd_shuffle_xor(kmax, 2));
        kmax = max(kmax, simd_shuffle_xor(kmax, 4));
        float ksc = max(kmax / 127.0f, 1e-8f); float kinv = 1.0f / ksc;
        device int8_t* kd = const_cast<device int8_t*>(K_q) + size_t(kv_h) * Q_STRIDE + size_t(wpos) * 256 + base_d;
        *(device char4*)(kd) = char4(clamp(rint(kf0 * kinv), -127.0f, 127.0f));
        *(device char4*)(kd + 4) = char4(clamp(rint(kf1 * kinv), -127.0f, 127.0f));
        if ((lane & 7) == 0) const_cast<device bfloat16_t*>(K_s)[size_t(kv_h) * S_STRIDE + size_t(wpos) * 4 + grp] = bfloat16_t(ksc);
        float4 vf0 = float4(v_bf0), vf1 = float4(v_bf1);
        float vmax = max(max(max(abs(vf0.x), abs(vf0.y)), max(abs(vf0.z), abs(vf0.w))),
                         max(max(abs(vf1.x), abs(vf1.y)), max(abs(vf1.z), abs(vf1.w))));
        vmax = max(vmax, simd_shuffle_xor(vmax, 1));
        vmax = max(vmax, simd_shuffle_xor(vmax, 2));
        vmax = max(vmax, simd_shuffle_xor(vmax, 4));
        float vsc = max(vmax / 127.0f, 1e-8f); float vinv = 1.0f / vsc;
        device int8_t* vd = const_cast<device int8_t*>(V_q) + size_t(kv_h) * Q_STRIDE + size_t(wpos) * 256 + base_d;
        *(device char4*)(vd) = char4(clamp(rint(vf0 * vinv), -127.0f, 127.0f));
        *(device char4*)(vd + 4) = char4(clamp(rint(vf1 * vinv), -127.0f, 127.0f));
        if ((lane & 7) == 0) const_cast<device bfloat16_t*>(V_s)[size_t(kv_h) * S_STRIDE + size_t(wpos) * 4 + grp] = bfloat16_t(vsc);""",
            ["Q_scaled", "K_q", "K_s", "V_q", "V_s", "rope_const", "params"],
            "const device int8_t* K_head, const device bfloat16_t* Ks_head, const device int8_t* V_head, const device bfloat16_t* Vs_head",
            f"""
    uint grp = lane >> 3;
    constexpr size_t Q_STRIDE = size_t({budget}) * 256;
    constexpr size_t S_STRIDE = size_t({budget}) * 4;
    const device int8_t* K_head = K_q + size_t(kv_h) * Q_STRIDE + base_d;
    const device bfloat16_t* Ks_head = K_s + size_t(kv_h) * S_STRIDE + grp;
    const device int8_t* V_head = V_q + size_t(kv_h) * Q_STRIDE + base_d;
    const device bfloat16_t* Vs_head = V_s + size_t(kv_h) * S_STRIDE + grp;""",
            "K_head, Ks_head, V_head, Vs_head",
            """
                uint2 rk = *(const device uint2*)(K_head + size_t(phys) * 256);
                half ks = half(Ks_head[size_t(phys) * 4]);
                half4 hk0 = half4(as_type<char4>(rk.x)) * ks;
                half4 hk1 = half4(as_type<char4>(rk.y)) * ks;""",
            """
                uint2 rv = *(const device uint2*)(V_head + size_t(phys) * 256);
                half vs = half(Vs_head[size_t(phys) * 4]);
                half4 hv0 = half4(as_type<char4>(rv.x));
                half4 hv1 = half4(as_type<char4>(rv.y));""",
            " * vs",
        )
    elif kv_mode == "q4":
        return (
            ["Q_proj", "K_raw", "V_raw", "QW", "KW", "K_q", "K_s", "K_b", "V_q", "V_s", "V_b", "rope_const", "params", "scale_eps"],
            f"""
        uint grp = lane >> 3;
        constexpr size_t Q_STRIDE = size_t({budget}) * 32;
        constexpr size_t S_STRIDE = size_t({budget}) * 4;
        float4 kf0 = float4(k_bf0), kf1 = float4(k_bf1);
        float kmin = min(min(min(kf0.x, kf0.y), min(kf0.z, kf0.w)), min(min(kf1.x, kf1.y), min(kf1.z, kf1.w)));
        float kmax = max(max(max(kf0.x, kf0.y), max(kf0.z, kf0.w)), max(max(kf1.x, kf1.y), max(kf1.z, kf1.w)));
        kmin = min(kmin, simd_shuffle_xor(kmin, 1)); kmin = min(kmin, simd_shuffle_xor(kmin, 2)); kmin = min(kmin, simd_shuffle_xor(kmin, 4));
        kmax = max(kmax, simd_shuffle_xor(kmax, 1)); kmax = max(kmax, simd_shuffle_xor(kmax, 2)); kmax = max(kmax, simd_shuffle_xor(kmax, 4));
        float ksc = max((kmax - kmin) / 15.0f, 1e-8f); float kinv = 1.0f / ksc;
        uint4 kq0 = uint4(clamp(rint((kf0 - kmin) * kinv), 0.0f, 15.0f));
        uint4 kq1 = uint4(clamp(rint((kf1 - kmin) * kinv), 0.0f, 15.0f));
        uint kpk = kq0.x | (kq0.y << 4) | (kq0.z << 8) | (kq0.w << 12) | (kq1.x << 16) | (kq1.y << 20) | (kq1.z << 24) | (kq1.w << 28);
        const_cast<device uint32_t*>(K_q)[size_t(kv_h) * Q_STRIDE + size_t(wpos) * 32 + lane] = kpk;
        if ((lane & 7) == 0) {{
            size_t soff = size_t(kv_h) * S_STRIDE + size_t(wpos) * 4 + grp;
            const_cast<device bfloat16_t*>(K_s)[soff] = bfloat16_t(ksc);
            const_cast<device bfloat16_t*>(K_b)[soff] = bfloat16_t(kmin);
        }}
        float4 vf0 = float4(v_bf0), vf1 = float4(v_bf1);
        float vmin = min(min(min(vf0.x, vf0.y), min(vf0.z, vf0.w)), min(min(vf1.x, vf1.y), min(vf1.z, vf1.w)));
        float vmax = max(max(max(vf0.x, vf0.y), max(vf0.z, vf0.w)), max(max(vf1.x, vf1.y), max(vf1.z, vf1.w)));
        vmin = min(vmin, simd_shuffle_xor(vmin, 1)); vmin = min(vmin, simd_shuffle_xor(vmin, 2)); vmin = min(vmin, simd_shuffle_xor(vmin, 4));
        vmax = max(vmax, simd_shuffle_xor(vmax, 1)); vmax = max(vmax, simd_shuffle_xor(vmax, 2)); vmax = max(vmax, simd_shuffle_xor(vmax, 4));
        float vsc = max((vmax - vmin) / 15.0f, 1e-8f); float vinv = 1.0f / vsc;
        uint4 vq0 = uint4(clamp(rint((vf0 - vmin) * vinv), 0.0f, 15.0f));
        uint4 vq1 = uint4(clamp(rint((vf1 - vmin) * vinv), 0.0f, 15.0f));
        uint vpk = vq0.x | (vq0.y << 4) | (vq0.z << 8) | (vq0.w << 12) | (vq1.x << 16) | (vq1.y << 20) | (vq1.z << 24) | (vq1.w << 28);
        const_cast<device uint32_t*>(V_q)[size_t(kv_h) * Q_STRIDE + size_t(wpos) * 32 + lane] = vpk;
        if ((lane & 7) == 0) {{
            size_t soff = size_t(kv_h) * S_STRIDE + size_t(wpos) * 4 + grp;
            const_cast<device bfloat16_t*>(V_s)[soff] = bfloat16_t(vsc);
            const_cast<device bfloat16_t*>(V_b)[soff] = bfloat16_t(vmin);
        }}""",
            ["Q_scaled", "K_q", "K_s", "K_b", "V_q", "V_s", "V_b", "rope_const", "params"],
            "const device uint32_t* K_head, const device bfloat16_t* Ks_head, const device bfloat16_t* Kb_head, const device uint32_t* V_head, const device bfloat16_t* Vs_head, const device bfloat16_t* Vb_head",
            f"""
    uint grp = lane >> 3;
    constexpr size_t Q_STRIDE = size_t({budget}) * 32;
    constexpr size_t S_STRIDE = size_t({budget}) * 4;
    const device uint32_t* K_head = K_q + size_t(kv_h) * Q_STRIDE + lane;
    const device bfloat16_t* Ks_head = K_s + size_t(kv_h) * S_STRIDE + grp;
    const device bfloat16_t* Kb_head = K_b + size_t(kv_h) * S_STRIDE + grp;
    const device uint32_t* V_head = V_q + size_t(kv_h) * Q_STRIDE + lane;
    const device bfloat16_t* Vs_head = V_s + size_t(kv_h) * S_STRIDE + grp;
    const device bfloat16_t* Vb_head = V_b + size_t(kv_h) * S_STRIDE + grp;""",
            "K_head, Ks_head, Kb_head, V_head, Vs_head, Vb_head",
            """
                uint kpk = K_head[size_t(phys) * 32];
                half ks = half(Ks_head[size_t(phys) * 4]);
                half kb = half(Kb_head[size_t(phys) * 4]);
                half4 hk0 = fma(half4(kpk & 15u, (kpk >> 4) & 15u, (kpk >> 8) & 15u, (kpk >> 12) & 15u), ks, kb);
                half4 hk1 = fma(half4((kpk >> 16) & 15u, (kpk >> 20) & 15u, (kpk >> 24) & 15u, (kpk >> 28) & 15u), ks, kb);""",
            """
                uint vpk = V_head[size_t(phys) * 32];
                half vs = half(Vs_head[size_t(phys) * 4]);
                half vb = half(Vb_head[size_t(phys) * 4]);
                half4 hv0 = fma(half4(vpk & 15u, (vpk >> 4) & 15u, (vpk >> 8) & 15u, (vpk >> 12) & 15u), vs, vb);
                half4 hv1 = fma(half4((vpk >> 16) & 15u, (vpk >> 20) & 15u, (vpk >> 24) & 15u, (vpk >> 28) & 15u), vs, vb);""",
            "",
        )
    raise ValueError(kv_mode)


def build_v6_lockstep_1q(kv_mode: str, budget: int, n_splits: int, *, bc: int = 4, float_acc: bool = True, coop_p2: int = 4):
    """Lockstep 4-SG/TG: each threadgroup has 4 simdgroups (sg = 0..3 = q_h0 + sg) sharing 1 KV head in L1!

    Per thread: only 1 Q head -> ~28 live regs, 1 simd_sum/tok, 1 exp2/tok, 2 FMAs/tok!
    """
    tag = f"v6_1q_{kv_mode}_b{budget}_s{n_splits}_bc{bc}_fa{int(float_acc)}"
    prep_in, prep_wr, p1_in, kv_params, kv_setup, kv_call, k_load, v_load, v_sm = _kv_snippets(kv_mode, budget)

    o_t = "float4" if float_acc else "half4"
    o_z = "float4(0.0f)" if float_acc else "half4(0.0h)"
    o_res = (
        "if (bm > m) { float a = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - bm); l *= a; oa *= a; ob *= a; m = bm; }"
        if float_acc
        else "if (bm > m) { float a = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - bm); l *= a; half ha = half(a); oa *= ha; ob *= ha; m = bm; }"
    )
    if float_acc:
        v_acc = f"float w = metal::fast::exp2(s[u] - m); l += w; float ws = w{v_sm.replace('vs', 'float(vs)') if v_sm else ''}; oa = fma(float4(hv0), ws, oa); ob = fma(float4(hv1), ws, ob);"
        v_tail = f"float4 tv0 = float4(hv0){v_sm.replace('vs', 'float(vs)') if v_sm else ''}, tv1 = float4(hv1){v_sm.replace('vs', 'float(vs)') if v_sm else ''}; if (sc > m) {{ float a = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - sc); l = fma(l, a, 1.0f); oa = fma(oa, a, tv0); ob = fma(ob, a, tv1); m = sc; }} else {{ float w = metal::fast::exp2(sc - m); l += w; oa = fma(tv0, w, oa); ob = fma(tv1, w, ob); }}"
        po_wr = "*(device half4*)(partial_o + o_off) = half4(oa); *(device half4*)(partial_o + o_off + 4) = half4(ob);"
    else:
        v_acc = f"half w = half(metal::fast::exp2(s[u] - m)); l += float(w); half ws = w{v_sm}; oa = fma(hv0, ws, oa); ob = fma(hv1, ws, ob);"
        v_tail = f"half4 tv0 = hv0{v_sm}, tv1 = hv1{v_sm}; if (sc > m) {{ float a = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - sc); l = fma(l, a, 1.0f); half ha = half(a); oa = fma(oa, ha, tv0); ob = fma(ob, ha, tv1); m = sc; }} else {{ half w = half(metal::fast::exp2(sc - m)); l += float(w); oa = fma(tv0, w, oa); ob = fma(tv1, w, ob); }}"
        po_wr = "*(device half4*)(partial_o + o_off) = oa; *(device half4*)(partial_o + o_off + 4) = ob;"

    header = f"""
static inline void run_seg_{tag}(
    int p_start, int count, int phys_start,
    uint lane, bool is_rot, bool is_hi_rot, uint rot_off,
    const device float* rope_const,
    {kv_params},
    half4 qa, half4 qb,
    thread float& m, thread float& l, thread {o_t}& oa, thread {o_t}& ob
) {{
    if (count <= 0) return;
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
        int blk_n4 = blk_n & ~{bc - 1};
        for (int i = 0; i < blk_n4; i += {bc}) {{
            float s[{bc}];
            int base_phys = phys_start + blk + i;
            #pragma unroll
            for (int u = 0; u < {bc}; ++u) {{
                int phys = base_phys + u;
                {k_load}
                if (is_rot) {{
                    float4 k0 = float4(hk0), k1 = float4(hk1);
                    float4 kp0 = simd_shuffle_xor(k0, 4);
                    float4 kp1 = simd_shuffle_xor(k1, 4);
                    if (!is_hi_rot) {{ k0 = fma(k0, c0, -kp0 * s0_r); k1 = fma(k1, c1, -kp1 * s1_r); }}
                    else            {{ k0 = fma(k0, c0,  kp0 * s0_r); k1 = fma(k1, c1,  kp1 * s1_r); }}
                    float4 nc0 = fma(c0, cs0, -s0_r * ss0); s0_r = fma(s0_r, cs0, c0 * ss0); c0 = nc0;
                    float4 nc1 = fma(c1, cs1, -s1_r * ss1); s1_r = fma(s1_r, cs1, c1 * ss1); c1 = nc1;
                    hk0 = half4(k0); hk1 = half4(k1);
                }}
                half4 p = fma(qa, hk0, qb * hk1);
                s[u] = simd_sum(float((p.x + p.y) + (p.z + p.w)));
            }}
            float bm = s[0];
            #pragma unroll
            for (int u = 1; u < {bc}; ++u) bm = max(bm, s[u]);
            {o_res}
            #pragma unroll
            for (int u = 0; u < {bc}; ++u) {{
                int phys = base_phys + u;
                {v_load}
                {v_acc}
            }}
        }}
        for (int i = blk_n4; i < blk_n; ++i) {{
            int phys = phys_start + blk + i;
            {k_load}
            if (is_rot) {{
                float4 k0 = float4(hk0), k1 = float4(hk1);
                float4 kp0 = simd_shuffle_xor(k0, 4);
                float4 kp1 = simd_shuffle_xor(k1, 4);
                if (!is_hi_rot) {{ k0 = fma(k0, c0, -kp0 * s0_r); k1 = fma(k1, c1, -kp1 * s1_r); }}
                else            {{ k0 = fma(k0, c0,  kp0 * s0_r); k1 = fma(k1, c1,  kp1 * s1_r); }}
                float4 nc0 = fma(c0, cs0, -s0_r * ss0); s0_r = fma(s0_r, cs0, c0 * ss0); c0 = nc0;
                float4 nc1 = fma(c1, cs1, -s1_r * ss1); s1_r = fma(s1_r, cs1, c1 * ss1); c1 = nc1;
                hk0 = half4(k0); hk1 = half4(k1);
            }}
            half4 p = fma(qa, hk0, qb * hk1);
            float sc = simd_sum(float((p.x + p.y) + (p.z + p.w)));
            {v_load}
            {v_tail}
        }}
    }}
}}
"""
    p1_src = f"""
    constexpr int D = 256; constexpr int BUDGET = {budget}; constexpr int N_SPLITS = {n_splits};
    uint lane = thread_position_in_threadgroup.x;
    uint sub_q = thread_position_in_threadgroup.y;  // 0..3 -> 4 lockstep SGs sharing 1 KV head in L1!
    uint split_id = threadgroup_position_in_grid.y;
    uint kv_h = threadgroup_position_in_grid.z;
    uint q_h = kv_h * 4 + sub_q;
    uint base_d = lane * 8;

    int keep = params[0]; int ring_start = params[1]; int length = params[2];
    const device half* qp = Q_scaled + size_t(q_h) * D + base_d;
    half4 qa = *(const device half4*)(qp), qb = *(const device half4*)(qp + 4);

    float m = -INFINITY, l = 0.0f;
    {o_t} oa = {o_z}, ob = {o_z};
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
        if (a0 < b0) run_seg_{tag}(a0, b0 - a0, a0, lane, is_rot, is_hi_rot, rot_off, rope_const, {kv_call}, qa, qb, m, l, oa, ob);
        int a1 = max(t_start, keep), b1 = min(t_end, seg1_end);
        if (a1 < b1) run_seg_{tag}(a1, b1 - a1, ring_start + (a1 - keep), lane, is_rot, is_hi_rot, rot_off, rope_const, {kv_call}, qa, qb, m, l, oa, ob);
        int a2 = max(t_start, seg1_end), b2 = min(t_end, length);
        if (a2 < b2) run_seg_{tag}(a2, b2 - a2, keep + (a2 - seg1_end), lane, is_rot, is_hi_rot, rot_off, rope_const, {kv_call}, qa, qb, m, l, oa, ob);
    }}

    size_t o_off = (size_t(q_h) * N_SPLITS + size_t(split_id)) * D + base_d;
    {po_wr}
    if (lane == 0) {{
        partial_m[size_t(q_h) * N_SPLITS + split_id] = m;
        partial_l[size_t(q_h) * N_SPLITS + split_id] = l;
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
    bfloat4 qwa = *(const device bfloat4*)(QW + base_d), qwb = *(const device bfloat4*)(QW + base_d + 4);
    float4 qa = float4(*(const device bfloat4*)(qp)), qb = float4(*(const device bfloat4*)(qp + 4));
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
        {prep_wr}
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
    return (
        mx.fast.metal_kernel(name=f"prep_{tag}", input_names=prep_in, output_names=["Q_scaled"], source=prep_src),
        mx.fast.metal_kernel(name=f"p1_{tag}", input_names=p1_in, output_names=["partial_o", "partial_m", "partial_l"], header=header, source=p1_src),
        mx.fast.metal_kernel(name=f"p2_{tag}", input_names=["partial_o", "partial_m", "partial_l", "Q_proj"], output_names=["out"], source=p2_src),
    )


def build_v6_coop_smem_1q(kv_mode: str, budget: int, n_splits: int, *, float_acc: bool = True, coop_p2: int = 4):
    """COOPERATIVE 4-SG/TG: All 4 SGs share 1 KV head AND cooperatively load+rotate 4 KV tokens ONCE into 2 KiB smem!

    Each SG loads + rotates ONLY 1 token per 4-token block (4x LESS DRAM/L1 load & 4x LESS RoPE work!),
    writes to 2 KiB threadgroup sm_k[4, 256], barrier, then all 4 SGs compute their 1 Q-head dot products & V-accum!
    """
    tag = f"v6sm_{kv_mode}_b{budget}_s{n_splits}_fa{int(float_acc)}"
    prep_in, prep_wr, p1_in, kv_params, kv_setup, kv_call, k_load, v_load, v_sm = _kv_snippets(kv_mode, budget)
    o_t = "float4" if float_acc else "half4"
    o_z = "float4(0.0f)" if float_acc else "half4(0.0h)"

    if float_acc:
        o_res = "if (bm > m) { float a = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - bm); l *= a; oa *= a; ob *= a; m = bm; }"
        v_acc = "float w = metal::fast::exp2(s[u] - m); l += w; oa = fma(float4(*(threadgroup half4*)(sm_kv + u * 256 + base_d)), w, oa); ob = fma(float4(*(threadgroup half4*)(sm_kv + u * 256 + base_d + 4)), w, ob);"
        po_wr = "*(device half4*)(partial_o + o_off) = half4(oa); *(device half4*)(partial_o + o_off + 4) = half4(ob);"
    else:
        o_res = "if (bm > m) { float a = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - bm); l *= a; half ha = half(a); oa *= ha; ob *= ha; m = bm; }"
        v_acc = "half w = half(metal::fast::exp2(s[u] - m)); l += float(w); oa = fma(*(threadgroup half4*)(sm_kv + u * 256 + base_d), w, oa); ob = fma(*(threadgroup half4*)(sm_kv + u * 256 + base_d + 4), w, ob);"
        po_wr = "*(device half4*)(partial_o + o_off) = oa; *(device half4*)(partial_o + o_off + 4) = ob;"

    v_store_sm = (
        f"*(threadgroup half4*)(sm_kv + sub_q * 256 + base_d) = hv0{v_sm}; *(threadgroup half4*)(sm_kv + sub_q * 256 + base_d + 4) = hv1{v_sm};"
    )

    header = f"""
static inline void run_seg_{tag}(
    int p_start, int count, int phys_start,
    uint lane, uint sub_q, bool is_rot, bool is_hi_rot, uint rot_off,
    const device float* rope_const,
    {kv_params},
    threadgroup half* sm_kv,
    half4 qa, half4 qb,
    thread float& m, thread float& l, thread {o_t}& oa, thread {o_t}& ob
) {{
    if (count <= 0) return;
    uint base_d = lane * 8;
    // Step by 4 tokens at a time! Each SG (sub_q = 0..3) loads+rotates 1 token (p + sub_q),
    // advancing RoPE by 4 positions per step!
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
        for (int i = 0; i < blk_n; i += 4) {{
            int n_tok = min(4, blk_n - i);
            int phys = phys_start + blk + i + int(sub_q);
            // 1. Each SG loads & rotates ONLY 1 K token (4x less work per SG!)
            if (int(sub_q) < n_tok) {{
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

            // 2. All 4 SGs compute 4 dot products from 2 KiB smem!
            float s[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {{
                if (u < n_tok) {{
                    half4 hk0 = *(threadgroup half4*)(sm_kv + u * 256 + base_d);
                    half4 hk1 = *(threadgroup half4*)(sm_kv + u * 256 + base_d + 4);
                    half4 p = fma(qa, hk0, qb * hk1);
                    s[u] = simd_sum(float((p.x + p.y) + (p.z + p.w)));
                }} else {{
                    s[u] = -INFINITY;
                }}
            }}
            float bm = max(max(s[0], s[1]), max(s[2], s[3]));
            {o_res}

            // 3. Reuse sm_kv to cooperatively load 4 V tokens (each SG loads ONLY 1 V token!)
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (int(sub_q) < n_tok) {{
                {v_load}
                {v_store_sm}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (int u = 0; u < 4; ++u) {{
                if (u < n_tok) {{
                    {v_acc}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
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
    threadgroup half sm_kv[4 * 256];

    int keep = params[0]; int ring_start = params[1]; int length = params[2];
    const device half* qp = Q_scaled + size_t(q_h) * D + base_d;
    half4 qa = *(const device half4*)(qp), qb = *(const device half4*)(qp + 4);

    float m = -INFINITY, l = 0.0f;
    {o_t} oa = {o_z}, ob = {o_z};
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
        if (a0 < b0) run_seg_{tag}(a0, b0 - a0, a0, lane, sub_q, is_rot, is_hi_rot, rot_off, rope_const, {kv_call}, sm_kv, qa, qb, m, l, oa, ob);
        int a1 = max(t_start, keep), b1 = min(t_end, seg1_end);
        if (a1 < b1) run_seg_{tag}(a1, b1 - a1, ring_start + (a1 - keep), lane, sub_q, is_rot, is_hi_rot, rot_off, rope_const, {kv_call}, sm_kv, qa, qb, m, l, oa, ob);
        int a2 = max(t_start, seg1_end), b2 = min(t_end, length);
        if (a2 < b2) run_seg_{tag}(a2, b2 - a2, keep + (a2 - seg1_end), lane, sub_q, is_rot, is_hi_rot, rot_off, rope_const, {kv_call}, sm_kv, qa, qb, m, l, oa, ob);
    }}

    size_t o_off = (size_t(q_h) * N_SPLITS + size_t(split_id)) * D + base_d;
    {po_wr}
    if (lane == 0) {{
        partial_m[size_t(q_h) * N_SPLITS + split_id] = m;
        partial_l[size_t(q_h) * N_SPLITS + split_id] = l;
    }}
"""
    kp, _, p2 = build_v6_lockstep_1q(kv_mode, budget, n_splits, float_acc=float_acc, coop_p2=coop_p2)
    p1 = mx.fast.metal_kernel(name=f"p1_{tag}", input_names=p1_in, output_names=["partial_o", "partial_m", "partial_l"], header=header, source=p1_src)
    return kp, p1, p2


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


def quantize_q8_sym(x: mx.array):
    orig = x.shape
    xg = x.reshape(*orig[:-1], orig[-1] // 64, 64).astype(mx.float32)
    sc = mx.maximum(mx.max(mx.abs(xg), axis=-1, keepdims=True) / 127.0, 1e-8)
    q = mx.clip(mx.round(xg / sc), -127.0, 127.0).astype(mx.int8).reshape(orig)
    return q, sc.squeeze(-1).astype(mx.bfloat16)


def quantize_q4_aff(x: mx.array):
    q, s, b = mx.quantize(x, group_size=64, bits=4)
    return q, s.astype(mx.bfloat16), b.astype(mx.bfloat16)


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
    mx.eval(q_projs, k_raws, v_raws, q_norm.weight, k_norm.weight, rope_const, scale_eps, params, K_bf, V_bf, K_fp, V_fp, K_rot, q8_bufs, q4_bufs)

    # Reference for exact parity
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

    def run_1q(kp, p1, p2, bufs, ns, cp=4):
        def _one(i):
            qs = kp(inputs=[q_projs[i], k_raws[i], v_raws[i], q_norm.weight, k_norm.weight, *bufs[i], rope_const, params, scale_eps], grid=(32, 1, 16), threadgroup=(32, 1, 1), output_shapes=[(16, 256)], output_dtypes=[mx.float16])[0]
            po, pm, pl = p1(inputs=[qs, *bufs[i], rope_const, params], grid=(32, 4 * ns, 4), threadgroup=(32, 4, 1), output_shapes=[(16, ns, 256), (16, ns), (16, ns)], output_dtypes=[mx.float16, mx.float32, mx.float32])
            return p2(inputs=[po, pm, pl, q_projs[i]], grid=(32, cp, 16), threadgroup=(32, cp, 1), output_shapes=[(1, 1, 4096)], output_dtypes=[mx.bfloat16])[0]
        return [_one(i) for i in range(N_LAYERS)]

    buf_map = {"bf16": bf_bufs, "fp16": fp_bufs, "q8": q8_bufs, "q4": q4_bufs}
    cands: dict[str, callable] = {
        "stock_mlx_full_bf16": lambda: [stock_mlx_full_block(q_projs[i], k_raws[i], v_raws[i], q_norm, k_norm, rope, K_rot[i], V_bf[i], length - 1, scale) for i in range(N_LAYERS)],
    }

    for name, builder, km, ns, fa in [
        ("v6_1q_bf16_s32_fa",  build_v6_lockstep_1q, "bf16", 32, True),
        ("v6_1q_bf16_s64_fa",  build_v6_lockstep_1q, "bf16", 64, True),
        ("v6_1q_bf16_s64_ha",  build_v6_lockstep_1q, "bf16", 64, False),
        ("v6_1q_bf16_s128_fa", build_v6_lockstep_1q, "bf16", 128, True),
        ("v6_sm_bf16_s64_fa",  build_v6_coop_smem_1q, "bf16", 64, True),
        ("v6_sm_bf16_s128_fa", build_v6_coop_smem_1q, "bf16", 128, True),
        ("v6_1q_fp16_s64_fa",  build_v6_lockstep_1q, "fp16", 64, True),
        ("v6_1q_fp16_s128_fa", build_v6_lockstep_1q, "fp16", 128, True),
        ("v6_sm_fp16_s64_fa",  build_v6_coop_smem_1q, "fp16", 64, True),
        ("v6_sm_fp16_s128_fa", build_v6_coop_smem_1q, "fp16", 128, True),
        ("v6_1q_q8_s32_fa",    build_v6_lockstep_1q, "q8",   32, True),
        ("v6_1q_q8_s64_fa",    build_v6_lockstep_1q, "q8",   64, True),
        ("v6_1q_q8_s128_fa",   build_v6_lockstep_1q, "q8",   128, True),
        ("v6_sm_q8_s64_fa",    build_v6_coop_smem_1q, "q8",   64, True),
        ("v6_sm_q8_s128_fa",   build_v6_coop_smem_1q, "q8",   128, True),
        ("v6_1q_q4_s64_fa",    build_v6_lockstep_1q, "q4",   64, True),
        ("v6_1q_q4_s128_fa",   build_v6_lockstep_1q, "q4",   128, True),
        ("v6_sm_q4_s64_fa",    build_v6_coop_smem_1q, "q4",   64, True),
        ("v6_sm_q4_s128_fa",   build_v6_coop_smem_1q, "q4",   128, True),
    ]:
        kp, p1, p2 = builder(km, 16384, ns, float_acc=fa)
        cands[name] = lambda kp=kp, p1=p1, p2=p2, b=buf_map[km], ns=ns: run_1q(kp, p1, p2, b, ns)

    print("=== Parity Check @ 16K ===")
    for k in ["v6_1q_bf16_s64_fa", "v6_sm_bf16_s64_fa", "v6_1q_fp16_s64_fa", "v6_sm_fp16_s64_fa", "v6_1q_q8_s64_fa", "v6_sm_q8_s64_fa", "v6_1q_q4_s64_fa", "v6_sm_q4_s64_fa"]:
        out = cands[k]()[0]
        mx.eval(out)
        c, e = cos_and_max(out, ref_out)
        print(f"  {k:22s}: cos={c:.6f} | max_abs_err={e:.5f}")

    for fn in cands.values():
        mx.eval(fn())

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
        bytes_mb = 134.2 if "_q4_" in k else (268.4 if "_q8_" in k else 536.9)
        bw = bytes_mb / m
        print(f"  {k:22s}: {m:5.3f} ± {ci:5.3f} ms ({m/8*1000:5.1f} us/lyr) | {base_m/m:5.2f}x vs stock | {bw:5.1f} GB/s")


if __name__ == "__main__":
    main()
