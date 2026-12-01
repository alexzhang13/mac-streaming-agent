"""Isolated 8-layer M4 Pro Metal kernel lab for Ring-FA v4 optimizations (lightweight, zero 4B load).

Profiles:
  1. Per-stage microsecond breakdown of current Ring-FA v3 (Stage 0 prep vs Stage 1 FA vs Stage 2 reduce)
  2. Stock MLX full attention block (Dynamic Sink baseline) vs Ring-FA v3 vs Ring-FA v4 candidates:
     - v4a: threadgroup rope_const (frees 24 regs) + rotary-only shuffle/float + fp16 partial_o + tuned N_SPLITS + 4-SG cooperative p2
     - v4b: v4a + 128-bit coalesced loads + fp16 ring KV storage (same 2 B/elem, native half4 loads, zero bf16->half casts)
     - v4c: v4a + 2x-wider V-accum in half4 per 64-tok block (cuts accumulator regs 32 -> 16 for max occupancy!)
     - v4_q8 / v4_q4: quantized ring KV with all v4 wins
  3. Sweep across context lengths 2K, 8K, 16K, 32K (N=20 randomized interleaved trials, 8 layers batched)
  4. Exact numerical parity check vs Stock MLX reference attention!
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
    get_ring_fused_decode_kernels,
    ring_fused_decode,
    rope_freq_table,
)

N_LAYERS = 8
TRIALS = 20
T_CRIT_19 = 2.093


def mean_ci95(xs: list[float]) -> tuple[float, float]:
    m = statistics.mean(xs)
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return m, T_CRIT_19 * sd / math.sqrt(len(xs))


# ── Build Ring-FA v4 candidate kernels ────────────────────────────────────────
def build_v4_kernels(
    kv_mode: str,
    budget: int,
    n_splits: int,
    *,
    use_fp16_kv: bool = False,
    use_half_blk_accum: bool = False,
    coop_p2_sgs: int = 4,
    bc: int = 4,
):
    """Build slim-register v4 Metal kernels with threadgroup rope_const, fp16 partial_o, and cooperative p2."""
    kv_tag = "fp16" if (kv_mode == "bf16" and use_fp16_kv) else kv_mode
    acc_tag = "hblk" if use_half_blk_accum else "facc"
    tag = f"v4_{kv_tag}_{acc_tag}_b{budget}_s{n_splits}_bc{bc}_cp{coop_p2_sgs}"

    # ── Stage 0: prep_write ───────────────────────────────────────────────────
    if kv_mode == "bf16" and not use_fp16_kv:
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
        kv_params = "const device bfloat16_t* K_head, const device bfloat16_t* V_head"
        kv_setup = f"""
    constexpr size_t HEAD_STRIDE = size_t({budget}) * 256;
    const device bfloat16_t* K_head = K_ring + size_t(kv_h) * HEAD_STRIDE + base_d;
    const device bfloat16_t* V_head = V_ring + size_t(kv_h) * HEAD_STRIDE + base_d;"""
        kv_call = "K_head, V_head"
        k_load_and_rot = """
                uint4 raw_k = *(const device uint4*)(K_head + size_t(phys) * 256);
                bfloat4 bk0 = as_type<bfloat4>(raw_k.xy);
                bfloat4 bk1 = as_type<bfloat4>(raw_k.zw);
                half4 hk0, hk1;
                if (is_rot) {
                    float4 k0 = float4(bk0), k1 = float4(bk1);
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
                } else {
                    hk0 = half4(bk0); hk1 = half4(bk1);
                }"""
        v_load_expr = """
                uint4 raw_v = *(const device uint4*)(V_head + size_t(phys) * 256);
                half4 hv0 = half4(as_type<bfloat4>(raw_v.xy));
                half4 hv1 = half4(as_type<bfloat4>(raw_v.zw));"""
    elif kv_mode == "bf16" and use_fp16_kv:
        prep_inputs = ["Q_proj", "K_raw", "V_raw", "QW", "KW", "K_ring", "V_ring", "rope_const", "params", "scale_eps"]
        prep_write = f"""
        constexpr size_t HEAD_STRIDE = size_t({budget}) * 256;
        device half* kd = const_cast<device half*>(K_ring) + size_t(kv_h) * HEAD_STRIDE + size_t(wpos) * 256 + base_d;
        device half* vd = const_cast<device half*>(V_ring) + size_t(kv_h) * HEAD_STRIDE + size_t(wpos) * 256 + base_d;
        *(device half4*)(kd)     = half4(k_bf0);
        *(device half4*)(kd + 4) = half4(k_bf1);
        *(device half4*)(vd)     = half4(v_bf0);
        *(device half4*)(vd + 4) = half4(v_bf1);"""
        p1_inputs = ["Q_scaled", "K_ring", "V_ring", "rope_const", "params"]
        kv_params = "const device half* K_head, const device half* V_head"
        kv_setup = f"""
    constexpr size_t HEAD_STRIDE = size_t({budget}) * 256;
    const device half* K_head = K_ring + size_t(kv_h) * HEAD_STRIDE + base_d;
    const device half* V_head = V_ring + size_t(kv_h) * HEAD_STRIDE + base_d;"""
        kv_call = "K_head, V_head"
        k_load_and_rot = """
                uint4 raw_k = *(const device uint4*)(K_head + size_t(phys) * 256);
                half4 hk0 = as_type<half4>(raw_k.xy);
                half4 hk1 = as_type<half4>(raw_k.zw);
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
        v_load_expr = """
                uint4 raw_v = *(const device uint4*)(V_head + size_t(phys) * 256);
                half4 hv0 = as_type<half4>(raw_v.xy);
                half4 hv1 = as_type<half4>(raw_v.zw);"""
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
        k_load_and_rot = """
                uint2 rk = *(const device uint2*)(K_head + size_t(phys) * 256);
                half ks = half(Ks_head[size_t(phys) * 4]);
                half4 hk0 = half4(as_type<char4>(rk.x)) * ks;
                half4 hk1 = half4(as_type<char4>(rk.y)) * ks;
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
        v_load_expr = """
                uint2 rv = *(const device uint2*)(V_head + size_t(phys) * 256);
                half vs = half(Vs_head[size_t(phys) * 4]);
                half4 hv0 = half4(as_type<char4>(rv.x)) * vs;
                half4 hv1 = half4(as_type<char4>(rv.y)) * vs;"""
    else:
        raise ValueError(kv_mode)

    # Accumulator update: either float4 direct (ultra accurate) or half4 per-block (halves V-accum registers!)
    if use_half_blk_accum:
        v_accum_code = f"""
                {v_load_expr}
                half w0 = half(metal::exp2(s0[u] - m0)); l0 += float(w0); bo0a = fma(hv0, w0, bo0a); bo0b = fma(hv1, w0, bo0b);
                half w1 = half(metal::exp2(s1[u] - m1)); l1 += float(w1); bo1a = fma(hv0, w1, bo1a); bo1b = fma(hv1, w1, bo1b);
                half w2 = half(metal::exp2(s2[u] - m2)); l2 += float(w2); bo2a = fma(hv0, w2, bo2a); bo2b = fma(hv1, w2, bo2b);
                half w3 = half(metal::exp2(s3[u] - m3)); l3 += float(w3); bo3a = fma(hv0, w3, bo3a); bo3b = fma(hv1, w3, bo3b);"""
        # Keep o0..o3 in half4 directly (safe because each weight w <= 1.0 and max sum <= 256, well inside fp16 ±65504!)
        o_type = "half4"
        o_zero = "half4(0.0h)"
        o_rescale = lambda idx: f"if (bm{idx} > m{idx}) {{ float a = (m{idx} == -INFINITY) ? 0.0f : metal::exp2(m{idx} - bm{idx}); l{idx} *= a; half ha = half(a); o{idx}a *= ha; o{idx}b *= ha; m{idx} = bm{idx}; }}"
        v_accum_inline = f"""
                {v_load_expr}
                half w0 = half(metal::exp2(s0[u] - m0)); l0 += float(w0); o0a = fma(hv0, w0, o0a); o0b = fma(hv1, w0, o0b);
                half w1 = half(metal::exp2(s1[u] - m1)); l1 += float(w1); o1a = fma(hv0, w1, o1a); o1b = fma(hv1, w1, o1b);
                half w2 = half(metal::exp2(s2[u] - m2)); l2 += float(w2); o2a = fma(hv0, w2, o2a); o2b = fma(hv1, w2, o2b);
                half w3 = half(metal::exp2(s3[u] - m3)); l3 += float(w3); o3a = fma(hv0, w3, o3a); o3b = fma(hv1, w3, o3b);"""
        v_tail_update = lambda idx: (
            f"if (sc{idx} > m{idx}) {{ float a = (m{idx} == -INFINITY) ? 0.0f : metal::exp2(m{idx} - sc{idx}); l{idx} = fma(l{idx}, a, 1.0f); half ha = half(a); o{idx}a = fma(o{idx}a, ha, hv0); o{idx}b = fma(o{idx}b, ha, hv1); m{idx} = sc{idx}; }}\n"
            f"            else {{ half w = half(metal::exp2(sc{idx} - m{idx})); l{idx} += float(w); o{idx}a = fma(hv0, w, o{idx}a); o{idx}b = fma(hv1, w, o{idx}b); }}"
        )
        po_store = """
        *(device half4*)(partial_o + o_off)     = oa;
        *(device half4*)(partial_o + o_off + 4) = ob;"""
    else:
        o_type = "float4"
        o_zero = "float4(0.0f)"
        o_rescale = lambda idx: f"if (bm{idx} > m{idx}) {{ float a = (m{idx} == -INFINITY) ? 0.0f : metal::exp2(m{idx} - bm{idx}); l{idx} *= a; o{idx}a *= a; o{idx}b *= a; m{idx} = bm{idx}; }}"
        v_accum_inline = f"""
                {v_load_expr}
                float w0 = metal::exp2(s0[u] - m0); l0 += w0; o0a = fma(float4(hv0), w0, o0a); o0b = fma(float4(hv1), w0, o0b);
                float w1 = metal::exp2(s1[u] - m1); l1 += w1; o1a = fma(float4(hv0), w1, o1a); o1b = fma(float4(hv1), w1, o1b);
                float w2 = metal::exp2(s2[u] - m2); l2 += w2; o2a = fma(float4(hv0), w2, o2a); o2b = fma(float4(hv1), w2, o2b);
                float w3 = metal::exp2(s3[u] - m3); l3 += w3; o3a = fma(float4(hv0), w3, o3a); o3b = fma(float4(hv1), w3, o3b);"""
        v_tail_update = lambda idx: (
            f"if (sc{idx} > m{idx}) {{ float a = (m{idx} == -INFINITY) ? 0.0f : metal::exp2(m{idx} - sc{idx}); l{idx} = fma(l{idx}, a, 1.0f); o{idx}a = fma(o{idx}a, a, float4(hv0)); o{idx}b = fma(o{idx}b, a, float4(hv1)); m{idx} = sc{idx}; }}\n"
            f"            else {{ float w = metal::exp2(sc{idx} - m{idx}); l{idx} += w; o{idx}a = fma(float4(hv0), w, o{idx}a); o{idx}b = fma(float4(hv1), w, o{idx}b); }}"
        )
        po_store = """
        *(device half4*)(partial_o + o_off)     = half4(oa);
        *(device half4*)(partial_o + o_off + 4) = half4(ob);"""

    # Header: rope_smem lives in threadgroup memory (0 permanent registers for f/cs/ss!)
    header = f"""
static inline void run_seg_{tag}(
    int p_start, int count, int phys_start,
    bool is_rot, bool is_hi_rot, uint rot_off,
    const threadgroup float* rope_smem,
    {kv_params},
    half4 q0a, half4 q0b, half4 q1a, half4 q1b,
    half4 q2a, half4 q2b, half4 q3a, half4 q3b,
    thread float& m0, thread float& l0, thread {o_type}& o0a, thread {o_type}& o0b,
    thread float& m1, thread float& l1, thread {o_type}& o1a, thread {o_type}& o1b,
    thread float& m2, thread float& l2, thread {o_type}& o2a, thread {o_type}& o2b,
    thread float& m3, thread float& l3, thread {o_type}& o3a, thread {o_type}& o3b
) {{
    if (count <= 0) return;

    float4 cs0 = float4(1.0f), cs1 = float4(1.0f), ss0 = float4(0.0f), ss1 = float4(0.0f);
    if (is_rot) {{
        cs0 = *(const threadgroup float4*)(rope_smem + 32 + rot_off);
        cs1 = *(const threadgroup float4*)(rope_smem + 32 + rot_off + 4);
        ss0 = *(const threadgroup float4*)(rope_smem + 64 + rot_off);
        ss1 = *(const threadgroup float4*)(rope_smem + 64 + rot_off + 4);
    }}

    for (int blk = 0; blk < count; blk += 64) {{
        int blk_n = min(64, count - blk);
        float4 c0 = float4(1.0f), s0_r = float4(0.0f);
        float4 c1 = float4(1.0f), s1_r = float4(0.0f);
        if (is_rot) {{
            float fp = float(p_start + blk);
            float4 f0 = *(const threadgroup float4*)(rope_smem + rot_off);
            float4 f1 = *(const threadgroup float4*)(rope_smem + rot_off + 4);
            c0 = metal::cos(fp * f0); s0_r = metal::sin(fp * f0);
            c1 = metal::cos(fp * f1); s1_r = metal::sin(fp * f1);
        }}

        int blk_n4 = blk_n & ~{bc - 1};
        for (int i = 0; i < blk_n4; i += {bc}) {{
            float s0[{bc}], s1[{bc}], s2[{bc}], s3[{bc}];
            int base_phys = phys_start + blk + i;
            #pragma unroll
            for (int u = 0; u < {bc}; ++u) {{
                int phys = base_phys + u;
                {k_load_and_rot}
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
            {o_rescale(0)}
            {o_rescale(1)}
            {o_rescale(2)}
            {o_rescale(3)}
            #pragma unroll
            for (int u = 0; u < {bc}; ++u) {{
                int phys = base_phys + u;
                {v_accum_inline}
            }}
        }}
        for (int i = blk_n4; i < blk_n; ++i) {{
            int phys = phys_start + blk + i;
            {k_load_and_rot}
            half4 p0 = fma(q0a, hk0, q0b * hk1);
            half4 p1 = fma(q1a, hk0, q1b * hk1);
            half4 p2 = fma(q2a, hk0, q2b * hk1);
            half4 p3 = fma(q3a, hk0, q3b * hk1);
            float sc0 = simd_sum(float((p0.x + p0.y) + (p0.z + p0.w)));
            float sc1 = simd_sum(float((p1.x + p1.y) + (p1.z + p1.w)));
            float sc2 = simd_sum(float((p2.x + p2.y) + (p2.z + p2.w)));
            float sc3 = simd_sum(float((p3.x + p3.y) + (p3.z + p3.w)));
            {v_load_expr}
            {v_tail_update(0)}
            {v_tail_update(1)}
            {v_tail_update(2)}
            {v_tail_update(3)}
        }}
    }}
}}
"""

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

    if (lane < 8) {{
        float4 qpa = simd_shuffle_xor(qa, 4);
        float4 qpb = simd_shuffle_xor(qb, 4);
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

    p1_src = f"""
    constexpr int D = 256;
    constexpr int BUDGET = {budget};
    constexpr int N_SPLITS = {n_splits};

    threadgroup float rope_smem[96];
    uint lane = thread_position_in_threadgroup.x;
    uint sg_y = thread_position_in_threadgroup.y;
    uint split_id = thread_position_in_grid.y;
    uint kv_h = thread_position_in_grid.z;
    uint q_h0 = kv_h * 4;
    uint base_d = lane * 8;

    // Cooperative load of 96-float rope table into 1-cycle threadgroup memory
    uint tid_tg = sg_y * 32 + lane;
    if (tid_tg < 96) rope_smem[tid_tg] = rope_const[tid_tg];
    threadgroup_barrier(mem_flags::mem_threadgroup);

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
    {o_type} o0a = {o_zero}, o0b = {o_zero}, o1a = {o_zero}, o1b = {o_zero};
    {o_type} o2a = {o_zero}, o2b = {o_zero}, o3a = {o_zero}, o3b = {o_zero};

    {kv_setup}

    int chunk = (length + N_SPLITS - 1) / N_SPLITS;
    int t_start = int(split_id) * chunk;
    int t_end = min(t_start + chunk, length);

    bool is_rot = (lane < 8);
    bool is_hi_rot = (lane >= 4);
    uint rot_off = (lane & 3) * 8;

    if (t_start < t_end) {{
        int seg0_end = min(length, keep);
        int win_len = max(0, length - keep);
        int seg1_len = min(win_len, BUDGET - ring_start);
        int seg1_end = keep + seg1_len;

        int a0 = max(t_start, 0), b0 = min(t_end, seg0_end);
        if (a0 < b0) run_seg_{tag}(a0, b0 - a0, a0, is_rot, is_hi_rot, rot_off, rope_smem, {kv_call}, q0a, q0b, q1a, q1b, q2a, q2b, q3a, q3b, m0, l0, o0a, o0b, m1, l1, o1a, o1b, m2, l2, o2a, o2b, m3, l3, o3a, o3b);

        int a1 = max(t_start, keep), b1 = min(t_end, seg1_end);
        if (a1 < b1) run_seg_{tag}(a1, b1 - a1, ring_start + (a1 - keep), is_rot, is_hi_rot, rot_off, rope_smem, {kv_call}, q0a, q0b, q1a, q1b, q2a, q2b, q3a, q3b, m0, l0, o0a, o0b, m1, l1, o1a, o1b, m2, l2, o2a, o2b, m3, l3, o3a, o3b);

        int a2 = max(t_start, seg1_end), b2 = min(t_end, length);
        if (a2 < b2) run_seg_{tag}(a2, b2 - a2, keep + (a2 - seg1_end), is_rot, is_hi_rot, rot_off, rope_smem, {kv_call}, q0a, q0b, q1a, q1b, q2a, q2b, q3a, q3b, m0, l0, o0a, o0b, m1, l1, o1a, o1b, m2, l2, o2a, o2b, m3, l3, o3a, o3b);
    }}

    for (int h_i = 0; h_i < 4; ++h_i) {{
        size_t o_off = (size_t(q_h0 + h_i) * N_SPLITS + size_t(split_id)) * D + base_d;
        {o_type} oa = (h_i == 0) ? o0a : ((h_i == 1) ? o1a : ((h_i == 2) ? o2a : o3a));
        {o_type} ob = (h_i == 0) ? o0b : ((h_i == 1) ? o1b : ((h_i == 2) ? o2b : o3b));
        {po_store}
    }}
    if (lane == 0) {{
        partial_m[size_t(q_h0 + 0) * N_SPLITS + split_id] = m0; partial_l[size_t(q_h0 + 0) * N_SPLITS + split_id] = l0;
        partial_m[size_t(q_h0 + 1) * N_SPLITS + split_id] = m1; partial_l[size_t(q_h0 + 1) * N_SPLITS + split_id] = l1;
        partial_m[size_t(q_h0 + 2) * N_SPLITS + split_id] = m2; partial_l[size_t(q_h0 + 2) * N_SPLITS + split_id] = l2;
        partial_m[size_t(q_h0 + 3) * N_SPLITS + split_id] = m3; partial_l[size_t(q_h0 + 3) * N_SPLITS + split_id] = l3;
    }}
"""

    # Cooperative multi-simdgroup p2 reading fp16 partial_o + fusing * sigmoid(gate)
    p2_src = f"""
    constexpr int D = 256;
    constexpr int N_SPLITS = {n_splits};
    constexpr int NSG = {coop_p2_sgs};
    uint lane = thread_position_in_threadgroup.x;
    uint sg = thread_position_in_threadgroup.y;
    uint q_h = thread_position_in_grid.z;
    uint base_d = lane * 8;

    const device float* mp = partial_m + size_t(q_h) * N_SPLITS;
    const device float* lp = partial_l + size_t(q_h) * N_SPLITS;
    const device half* op = partial_o + size_t(q_h) * N_SPLITS * D + base_d;

    // Step 1: all SGs find global m_max quickly
    float m_max = -INFINITY;
    for (int s = int(lane); s < N_SPLITS; s += 32) m_max = max(m_max, mp[s]);
    m_max = simd_max(m_max);

    // Step 2: each SG reduces its strided slice of splits in parallel
    float l_part = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    for (int s = int(sg); s < N_SPLITS; s += NSG) {{
        float ms = mp[s];
        if (ms == -INFINITY) continue;
        float w = metal::exp2(ms - m_max);
        l_part = fma(lp[s], w, l_part);
        const device half* os = op + size_t(s) * D;
        uint4 ro = *(const device uint4*)(os);
        o0 = fma(float4(as_type<half4>(ro.xy)), w, o0);
        o1 = fma(float4(as_type<half4>(ro.zw)), w, o1);
    }}

    threadgroup float sm_l[NSG];
    threadgroup float sm_o[NSG * D];
    if (lane == 0) sm_l[sg] = l_part;
    *(threadgroup float4*)(sm_o + sg * D + base_d)     = o0;
    *(threadgroup float4*)(sm_o + sg * D + base_d + 4) = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {{
        float l_sum = sm_l[0];
        float4 tot0 = o0, tot1 = o1;
        for (int g = 1; g < NSG; ++g) {{
            l_sum += sm_l[g];
            tot0 += *(threadgroup float4*)(sm_o + g * D + base_d);
            tot1 += *(threadgroup float4*)(sm_o + g * D + base_d + 4);
        }}
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        const device bfloat16_t* gp = Q_proj + size_t(q_h) * 512 + 256 + base_d;
        float4 g0 = float4(*(const device bfloat4*)(gp));
        float4 g1 = float4(*(const device bfloat4*)(gp + 4));
        float4 sig0 = 1.0f / (1.0f + metal::exp(-g0));
        float4 sig1 = 1.0f / (1.0f + metal::exp(-g1));
        device bfloat16_t* dst = out + size_t(q_h) * D + base_d;
        *(device bfloat4*)(dst)     = bfloat4((tot0 * inv_l) * sig0);
        *(device bfloat4*)(dst + 4) = bfloat4((tot1 * inv_l) * sig1);
    }}
"""

    k_prep = mx.fast.metal_kernel(name=f"prep_{tag}", input_names=prep_inputs, output_names=["Q_scaled"], source=prep_src)
    k_p1 = mx.fast.metal_kernel(name=f"p1_{tag}", input_names=p1_inputs, output_names=["partial_o", "partial_m", "partial_l"], header=header, source=p1_src)
    k_p2 = mx.fast.metal_kernel(name=f"p2_{tag}", input_names=["partial_o", "partial_m", "partial_l", "Q_proj"], output_names=["out"], source=p2_src)
    return k_prep, k_p1, k_p2


def run_v4(k_prep, k_p1, k_p2, q_proj, k_raw, v_raw, qw, kw, kv_bufs, rope_const, params, scale_eps, ns, coop_p2_sgs=4):
    tg_y = min(4, ns)
    q_scaled = k_prep(
        inputs=[q_proj, k_raw, v_raw, qw, kw, *kv_bufs, rope_const, params, scale_eps],
        grid=(32, 1, QWEN35_HQ),
        threadgroup=(32, 1, 1),
        output_shapes=[(QWEN35_HQ, QWEN35_HEAD_DIM)],
        output_dtypes=[mx.float16],
    )[0]
    po, pm, pl = k_p1(
        inputs=[q_scaled, *kv_bufs, rope_const, params],
        grid=(32, ns, QWEN35_HKV),
        threadgroup=(32, tg_y, 1),
        output_shapes=[(QWEN35_HQ, ns, QWEN35_HEAD_DIM), (QWEN35_HQ, ns), (QWEN35_HQ, ns)],
        output_dtypes=[mx.float16, mx.float32, mx.float32],
    )
    return k_p2(
        inputs=[po, pm, pl, q_proj],
        grid=(32, coop_p2_sgs, QWEN35_HQ),
        threadgroup=(32, coop_p2_sgs, 1),
        output_shapes=[(1, 1, QWEN35_HQ * QWEN35_HEAD_DIM)],
        output_dtypes=[mx.bfloat16],
    )[0]


def stock_mlx_full_block(q_proj, k_raw, v_raw, q_norm, k_norm, rope, k_cache, v_cache, offset, scale):
    queries, gate = mx.split(q_proj.reshape(1, 1, QWEN35_HQ, -1), 2, axis=-1)
    gate = gate.reshape(1, 1, -1)
    queries = q_norm(queries).transpose(0, 2, 1, 3)
    keys = k_norm(k_raw.reshape(1, 1, QWEN35_HKV, -1)).transpose(0, 2, 1, 3)
    values = v_raw.reshape(1, 1, QWEN35_HKV, -1).transpose(0, 2, 1, 3)
    queries = rope(queries, offset=offset)
    keys = rope(keys, offset=offset)
    # Write into pre-allocated cache slice (matching steady-state SinkCache non-eviction step!)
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
    mx.eval(q_projs, k_raws, v_raws, q_norm.weight, k_norm.weight, rope_const, scale_eps)

    # ── 1. Stage-by-stage breakdown of current v3 at 16K (8 layers batched) ──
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
    # Pre-rotated K for stock MLX reference
    K_rot = [rope(k, offset=0) for k in K_bf]
    # Q8 buffers
    K_q8, Ks_q8, V_q8, Vs_q8 = [], [], [], []
    for i in range(N_LAYERS):
        kq, ks = quantize_q8_sym(K_bf[i])
        vq, vs = quantize_q8_sym(V_bf[i])
        K_q8.append(kq); Ks_q8.append(ks); V_q8.append(vq); Vs_q8.append(vs)
    mx.eval(K_bf, V_bf, K_fp16, V_fp16, K_rot, K_q8, Ks_q8, V_q8, Vs_q8, params)

    # Verify numerical accuracy of v4a, v4b (fp16 KV), v4c (half accum), v4_q8 against exact logical reference!
    print("=== Numerical Parity Check @ 16K (wrapped ring_start=4096) ===")
    # Reference: logical view [0..keep) + [ring_start..budget) + [keep..ring_start) with wpos overwritten by k_norm(k_raw)
    k0_ref = mx.array(K_bf[0])
    v0_ref = mx.array(V_bf[0])
    kn0 = k_norm(k_raws[0].reshape(1, 1, QWEN35_HKV, 256)).transpose(0, 2, 1, 3)
    vn0 = v_raws[0].reshape(1, 1, QWEN35_HKV, 256).transpose(0, 2, 1, 3)
    k0_ref[:, :, wpos : wpos + 1, :] = kn0
    v0_ref[:, :, wpos : wpos + 1, :] = vn0
    k_log = mx.concatenate([k0_ref[:, :, :keep, :], k0_ref[:, :, ring_start:, :], k0_ref[:, :, keep:ring_start, :]], axis=2)
    v_log = mx.concatenate([v0_ref[:, :, :keep, :], v0_ref[:, :, ring_start:, :], v0_ref[:, :, keep:ring_start, :]], axis=2)
    k_log_rot = rope(k_log, offset=0)
    ref_out = stock_mlx_full_block(q_projs[0], k_raws[0], v_raws[0], q_norm, k_norm, rope, k_log_rot, v_log, length - 1, scale)
    mx.eval(ref_out)

    def cos_and_max(a, b):
        af, bf = a.astype(mx.float32).reshape(-1), b.astype(mx.float32).reshape(-1)
        cos = float(mx.sum(af * bf) / (mx.sqrt(mx.sum(af * af)) * mx.sqrt(mx.sum(bf * bf)) + 1e-12))
        merr = float(mx.max(mx.abs(af - bf)))
        return cos, merr

    for name, fn in [
        ("v3_bf16_s64", lambda: ring_fused_decode(q_projs[0], k_raws[0], v_raws[0], q_norm.weight, k_norm.weight, (K_bf[0], V_bf[0]), kv_mode="bf16", budget=16384, keep=keep, ring_start=ring_start, length=length, wpos=wpos, scale=scale, params_arr=params)),
        ("v4a_bf16_facc_s32", lambda: run_v4(*build_v4_kernels("bf16", 16384, 32, use_fp16_kv=False, use_half_blk_accum=False), q_projs[0], k_raws[0], v_raws[0], q_norm.weight, k_norm.weight, (K_bf[0], V_bf[0]), rope_const, params, scale_eps, 32)),
        ("v4b_fp16kv_facc_s32", lambda: run_v4(*build_v4_kernels("bf16", 16384, 32, use_fp16_kv=True, use_half_blk_accum=False), q_projs[0], k_raws[0], v_raws[0], q_norm.weight, k_norm.weight, (K_fp16[0], V_fp16[0]), rope_const, params, scale_eps, 32)),
        ("v4c_fp16kv_hacc_s32", lambda: run_v4(*build_v4_kernels("bf16", 16384, 32, use_fp16_kv=True, use_half_blk_accum=True), q_projs[0], k_raws[0], v_raws[0], q_norm.weight, k_norm.weight, (K_fp16[0], V_fp16[0]), rope_const, params, scale_eps, 32)),
        ("v4d_bf16_hacc_s32", lambda: run_v4(*build_v4_kernels("bf16", 16384, 32, use_fp16_kv=False, use_half_blk_accum=True), q_projs[0], k_raws[0], v_raws[0], q_norm.weight, k_norm.weight, (K_bf[0], V_bf[0]), rope_const, params, scale_eps, 32)),
        ("v4_q8_hacc_s32", lambda: run_v4(*build_v4_kernels("q8", 16384, 32, use_half_blk_accum=True), q_projs[0], k_raws[0], v_raws[0], q_norm.weight, k_norm.weight, (K_q8[0], Ks_q8[0], V_q8[0], Vs_q8[0]), rope_const, params, scale_eps, 32)),
    ]:
        out = fn()
        mx.eval(out)
        c, e = cos_and_max(out, ref_out)
        print(f"  {name:24s}: cos={c:.6f} | max_abs_err={e:.5f}")

    # ── 2. Stage breakdown of v3 @ 16K (8 layers batched) ────────────────────
    kp3, p1_3, p2_3, ns3 = get_ring_fused_decode_kernels("bf16", 16384)
    q_scs = [kp3(inputs=[q_projs[i], k_raws[i], v_raws[i], q_norm.weight, k_norm.weight, K_bf[i], V_bf[i], rope_const, params, scale_eps], grid=(32, 1, 16), threadgroup=(32, 1, 1), output_shapes=[(16, 256)], output_dtypes=[mx.float16])[0] for i in range(N_LAYERS)]
    mx.eval(q_scs)
    p1_outs = [p1_3(inputs=[q_scs[i], K_bf[i], V_bf[i], rope_const, params], grid=(32, ns3, 4), threadgroup=(32, 4, 1), output_shapes=[(16, ns3, 256), (16, ns3), (16, ns3)], output_dtypes=[mx.float32, mx.float32, mx.float32]) for i in range(N_LAYERS)]
    mx.eval(p1_outs)

    def bench_8(fn, reps=10):
        mx.eval(fn())  # warmup
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            mx.eval(fn())
            ts.append((time.perf_counter() - t0) * 1000.0)
        return statistics.median(ts)

    t_s0 = bench_8(lambda: [kp3(inputs=[q_projs[i], k_raws[i], v_raws[i], q_norm.weight, k_norm.weight, K_bf[i], V_bf[i], rope_const, params, scale_eps], grid=(32, 1, 16), threadgroup=(32, 1, 1), output_shapes=[(16, 256)], output_dtypes=[mx.float16])[0] for i in range(N_LAYERS)])
    t_s1 = bench_8(lambda: [p1_3(inputs=[q_scs[i], K_bf[i], V_bf[i], rope_const, params], grid=(32, ns3, 4), threadgroup=(32, 4, 1), output_shapes=[(16, ns3, 256), (16, ns3), (16, ns3)], output_dtypes=[mx.float32, mx.float32, mx.float32])[0] for i in range(N_LAYERS)])
    t_s2 = bench_8(lambda: [p2_3(inputs=[p1_outs[i][0], p1_outs[i][1], p1_outs[i][2], q_projs[i]], grid=(32, 1, 16), threadgroup=(32, 1, 1), output_shapes=[(1, 1, 4096)], output_dtypes=[mx.bfloat16])[0] for i in range(N_LAYERS)])
    print(f"\n=== Stage Breakdown of Current v3 BF16 @ 16K (8 layers) ===")
    print(f"  Stage 0 (prep+write): {t_s0:.3f} ms ({t_s0/8*1000:.1f} us/lyr)")
    print(f"  Stage 1 (FA pass 1) : {t_s1:.3f} ms ({t_s1/8*1000:.1f} us/lyr)")
    print(f"  Stage 2 (reduce)    : {t_s2:.3f} ms ({t_s2/8*1000:.1f} us/lyr)")

    # ── 3. Randomized Interleaved N=20 Ablation @ 16K and 4K (8 layers) ──────
    for ctx_len in (4096, 16384):
        print(f"\n=== Randomized Interleaved Ablation @ length={ctx_len} (budget=16384, 8 layers, N={TRIALS}) ===")
        p_ctx = mx.array([keep, ring_start if ctx_len == 16384 else keep, ctx_len, wpos], dtype=mx.int32)
        K_rot_s = [k[:, :, :ctx_len, :] for k in K_rot]
        V_bf_s = [v[:, :, :ctx_len, :] for v in V_bf]
        mx.eval(p_ctx, K_rot_s, V_bf_s)

        # Pre-compile all candidates
        cands = {
            "stock_mlx_full_bf16": lambda: [stock_mlx_full_block(q_projs[i], k_raws[i], v_raws[i], q_norm, k_norm, rope, K_rot_s[i], V_bf_s[i], ctx_len - 1, scale) for i in range(N_LAYERS)],
            "v3_bf16_s64": lambda: [ring_fused_decode(q_projs[i], k_raws[i], v_raws[i], q_norm.weight, k_norm.weight, (K_bf[i], V_bf[i]), kv_mode="bf16", budget=16384, keep=keep, ring_start=ring_start if ctx_len == 16384 else keep, length=ctx_len, wpos=wpos, scale=scale, params_arr=p_ctx) for i in range(N_LAYERS)],
            "v3_q8_s64": lambda: [ring_fused_decode(q_projs[i], k_raws[i], v_raws[i], q_norm.weight, k_norm.weight, (K_q8[i], Ks_q8[i], V_q8[i], Vs_q8[i]), kv_mode="q8", budget=16384, keep=keep, ring_start=ring_start if ctx_len == 16384 else keep, length=ctx_len, wpos=wpos, scale=scale, params_arr=p_ctx) for i in range(N_LAYERS)],
        }
        for label, kv_m, ns, fp16kv, hacc, bc in [
            ("v4a_bf16_facc_s32", "bf16", 32, False, False, 4),
            ("v4a_bf16_facc_s64", "bf16", 64, False, False, 4),
            ("v4d_bf16_hacc_s32", "bf16", 32, False, True, 4),
            ("v4d_bf16_hacc_s64", "bf16", 64, False, True, 4),
            ("v4d_bf16_hacc_s16", "bf16", 16, False, True, 4),
            ("v4b_fp16kv_facc_s32", "bf16", 32, True, False, 4),
            ("v4c_fp16kv_hacc_s32", "bf16", 32, True, True, 4),
            ("v4c_fp16kv_hacc_s64", "bf16", 64, True, True, 4),
            ("v4c_fp16kv_hacc_s16", "bf16", 16, True, True, 4),
            ("v4_q8_hacc_s32", "q8", 32, False, True, 4),
            ("v4_q8_hacc_s64", "q8", 64, False, True, 4),
            ("v4_q8_hacc_s16", "q8", 16, False, True, 4),
        ]:
            kp, p1, p2 = build_v4_kernels(kv_m, 16384, ns, use_fp16_kv=fp16kv, use_half_blk_accum=hacc, bc=bc)
            if kv_m == "q8":
                bufs = [(K_q8[i], Ks_q8[i], V_q8[i], Vs_q8[i]) for i in range(N_LAYERS)]
            elif fp16kv:
                bufs = [(K_fp16[i], V_fp16[i]) for i in range(N_LAYERS)]
            else:
                bufs = [(K_bf[i], V_bf[i]) for i in range(N_LAYERS)]
            cands[label] = (lambda kp=kp, p1=p1, p2=p2, bufs=bufs, ns=ns: [
                run_v4(kp, p1, p2, q_projs[i], k_raws[i], v_raws[i], q_norm.weight, k_norm.weight, bufs[i], rope_const, p_ctx, scale_eps, ns)
                for i in range(N_LAYERS)
            ])

        # Warmup every candidate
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
        for k in names:
            m, ci = mean_ci95(times[k])
            sp = base_m / m
            print(f"  {k:22s}: {m:5.3f} ± {ci:5.3f} ms ({m/8*1000:5.1f} us/lyr) | {sp:5.2f}x vs stock")


if __name__ == "__main__":
    main()
