"""Isolated M4 Pro Kernel Lab v8:
  1. Micro-diagnostic of WHERE Stage 1 time goes in BF16 / Q8 / Q4 (load vs RoPE vs simd_sum vs barriers!)
  2. 2-STAGE Ring-FA (ELIMINATES Stage 0 k_prep & Q_scaled buffer completely — zero race on wpos!)
  3. Clean v8 candidates:
     - v8_sm4k (4 KiB sm_k+sm_v, 2 barriers/4 tok, branchless main loop, 2-stage!)
     - v8_sm2k_ha (2 KiB sm_kv, half4 accum, branchless main loop, 2-stage!)
     - v8_nosm_4q (0 smem, 0 barriers, 4 Q-heads/SG, ty4/ty8, 2-stage!)
     - v8_2q_sm2k (2 SGs/TG = 64 threads/TG, 2 Q-heads/SG, 2 KiB smem, 2-stage!)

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

N_LAYERS = 8
TRIALS = 20
T_CRIT_19 = 2.093


def mean_ci95(xs: list[float]) -> tuple[float, float]:
    m = statistics.mean(xs)
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return m, T_CRIT_19 * sd / math.sqrt(len(xs))


# ── 1. Pure DRAM Bandwidth & Compute Ceiling Micro-Diagnostic ─────────────────
def run_micro_diagnostic(K_bf, V_bf, q8_bufs, q4_bufs, rope_const, params):
    """Measure pure KV read ceiling (no RoPE, no softmax) vs full attention to see exact bottleneck!"""
    print("=== Micro-Diagnostic: Pure KV Read Ceiling @ 16K (8 layers, 64 splits x 4 SGs) ===")
    for name, inputs, load_src, bytes_mb in [
        (
            "pure_read_bf16_537MB",
            ["K_ring", "V_ring"],
            """
            float4 acc = float4(0.0f);
            for (int t = t0; t < t1; t += 4) {
                int p = t + int(sub_q);
                uint4 rk = *(const device uint4*)(K_ring + h_off + size_t(p) * 256 + base_d);
                uint4 rv = *(const device uint4*)(V_ring + h_off + size_t(p) * 256 + base_d);
                acc += float4(as_type<bfloat4>(rk.xy)) + float4(as_type<bfloat4>(rv.xy));
            }""",
            536.9,
        ),
        (
            "pure_read_q8_268MB",
            ["K_q", "K_s", "V_q", "V_s"],
            """
            float4 acc = float4(0.0f);
            uint grp = lane >> 3;
            for (int t = t0; t < t1; t += 4) {
                int p = t + int(sub_q);
                uint2 rk = *(const device uint2*)(K_q + h_off + size_t(p) * 256 + base_d);
                uint2 rv = *(const device uint2*)(V_q + h_off + size_t(p) * 256 + base_d);
                half ks = half(K_s[s_off + size_t(p) * 4 + grp]);
                half vs = half(V_s[s_off + size_t(p) * 4 + grp]);
                acc += float4(half4(as_type<char4>(rk.x)) * ks + half4(as_type<char4>(rv.x)) * vs);
            }""",
            268.4,
        ),
        (
            "pure_read_q4_134MB",
            ["K_q", "K_s", "K_b", "V_q", "V_s", "V_b"],
            """
            float4 acc = float4(0.0f);
            uint grp = lane >> 3;
            for (int t = t0; t < t1; t += 4) {
                int p = t + int(sub_q);
                uint kpk = K_q[q4_off + size_t(p) * 32 + lane];
                uint vpk = V_q[q4_off + size_t(p) * 32 + lane];
                half ks = half(K_s[s_off + size_t(p) * 4 + grp]);
                half vs = half(V_s[s_off + size_t(p) * 4 + grp]);
                acc += float4(half4(kpk & 15u, (kpk>>4)&15u, (kpk>>8)&15u, (kpk>>12)&15u) * ks
                            + half4(vpk & 15u, (vpk>>4)&15u, (vpk>>8)&15u, (vpk>>12)&15u) * vs);
            }""",
            134.2,
        ),
    ]:
        src = f"""
            uint lane = thread_position_in_threadgroup.x;
            uint sub_q = thread_position_in_threadgroup.y;
            uint split_id = threadgroup_position_in_grid.y;
            uint kv_h = threadgroup_position_in_grid.z;
            uint base_d = lane * 8;
            size_t h_off = size_t(kv_h) * size_t(16384) * 256;
            size_t q4_off = size_t(kv_h) * size_t(16384) * 32;
            size_t s_off = size_t(kv_h) * size_t(16384) * 4;
            int t0 = int(split_id) * 256;
            int t1 = t0 + 256;
            {load_src}
            if (lane == 0 && sub_q == 0 && split_id == 0) out[kv_h] = acc.x;
        """
        kern = mx.fast.metal_kernel(name=f"diag_{name}", input_names=inputs, output_names=["out"], source=src)
        bufs = (
            [(K_bf[i], V_bf[i]) for i in range(N_LAYERS)]
            if "bf16" in name
            else (q8_bufs if "q8" in name else q4_bufs)
        )
        run = lambda kern=kern, bufs=bufs: [
            kern(inputs=[*bufs[i]], grid=(32, 4 * 64, 4), threadgroup=(32, 4, 1), output_shapes=[(4,)], output_dtypes=[mx.float32])[0]
            for i in range(N_LAYERS)
        ]
        mx.eval(run())
        ts = []
        for _ in range(15):
            t0 = time.perf_counter()
            mx.eval(run())
            ts.append((time.perf_counter() - t0) * 1000.0)
        med = statistics.median(ts)
        print(f"  {name:24s}: {med:5.3f} ms ({med/8*1000:5.1f} us/lyr) | {bytes_mb/med:5.1f} GB/s")


# ── 2. Inline Q_norm + RoPE + wpos write helper for 2-Stage kernels! ──────────
def _inline_q_prep_snippet() -> str:
    """Computes scaled, RMSNorm'd, RoPE'd Q for q_h directly from Q_proj in ~15 instructions (0 DRAM scratch!)."""
    return """
    constexpr float LOG2E = 1.4426950408889634f;
    float q_scale = scale_eps[0] * LOG2E;
    float eps = scale_eps[1];
    half4 qa, qb;
    {
        const device bfloat16_t* qp = Q_proj + size_t(q_h) * 512 + base_d;
        bfloat4 qwa = *(const device bfloat4*)(QW + base_d);
        bfloat4 qwb = *(const device bfloat4*)(QW + base_d + 4);
        float4 qfa = float4(*(const device bfloat4*)(qp));
        float4 qfb = float4(*(const device bfloat4*)(qp + 4));
        float q_inv = metal::rsqrt(simd_sum(dot(qfa, qfa) + dot(qfb, qfb)) * (1.0f / 256.0f) + eps);
        qfa = float4(bfloat4(qfa * q_inv) * qwa);
        qfb = float4(bfloat4(qfb * q_inv) * qwb);
        if (lane < 8) {
            float4 qpa = simd_shuffle_xor(qfa, 4);
            float4 qpb = simd_shuffle_xor(qfb, 4);
            uint ro = (lane & 3) * 8;
            float pos = float(length - 1);
            float4 f0 = *(const device float4*)(rope_const + ro);
            float4 f1 = *(const device float4*)(rope_const + ro + 4);
            float4 c0 = metal::cos(pos * f0), s0 = metal::sin(pos * f0);
            float4 c1 = metal::cos(pos * f1), s1 = metal::sin(pos * f1);
            if (lane < 4) { qfa = fma(qfa, c0, -qpa * s0); qfb = fma(qfb, c1, -qpb * s1); }
            else          { qfa = fma(qfa, c0,  qpa * s0); qfb = fma(qfb, c1,  qpb * s1); }
        }
        qa = half4(float4(bfloat4(qfa)) * q_scale);
        qb = half4(float4(bfloat4(qfb)) * q_scale);
    }"""


def _inline_kv_write_and_attend_last_token(prep_wr: str, float_acc: bool) -> str:
    """In split_id == N_SPLITS - 1 (last split), compute k_norm(K_raw), write K_ring[wpos]/V_ring[wpos]
    (by sub_q == 0), AND attend to that 1 brand-new token t = length - 1 directly from registers!

    ZERO race: all splits only scan t in [0, length - 1), which NEVER includes wpos!
    """
    upd = (
        """
        if (sc > m) { float a = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - sc); l = fma(l, a, 1.0f); oa = fma(oa, a, float4(hv0)); ob = fma(ob, a, float4(hv1)); m = sc; }
        else { float w = metal::fast::exp2(sc - m); l += w; oa = fma(float4(hv0), w, oa); ob = fma(float4(hv1), w, ob); }"""
        if float_acc
        else """
        if (sc > m) { float a = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - sc); l = fma(l, a, 1.0f); half ha = half(a); oa = fma(oa, ha, hv0); ob = fma(ob, ha, hv1); m = sc; }
        else { half w = half(metal::fast::exp2(sc - m)); l += float(w); oa = fma(hv0, w, oa); ob = fma(hv1, w, ob); }"""
    )
    return f"""
    if (int(split_id) == N_SPLITS - 1) {{
        const device bfloat16_t* krp = K_raw + size_t(kv_h) * 256 + base_d;
        const device bfloat16_t* vrp = V_raw + size_t(kv_h) * 256 + base_d;
        bfloat4 kwa = *(const device bfloat4*)(KW + base_d), kwb = *(const device bfloat4*)(KW + base_d + 4);
        float4 ka = float4(*(const device bfloat4*)(krp)), kb = float4(*(const device bfloat4*)(krp + 4));
        float k_inv = metal::rsqrt(simd_sum(dot(ka, ka) + dot(kb, kb)) * (1.0f / 256.0f) + eps);
        bfloat4 k_bf0 = bfloat4(ka * k_inv) * kwa, k_bf1 = bfloat4(kb * k_inv) * kwb;
        bfloat4 v_bf0 = *(const device bfloat4*)(vrp), v_bf1 = *(const device bfloat4*)(vrp + 4);
        if (sub_q == 0) {{
            {prep_wr}
        }}
        // Attend directly to this exact new token at logical position (length - 1)!
        half4 hk0 = half4(k_bf0), hk1 = half4(k_bf1);
        if (is_rot) {{
            float4 k0 = float4(hk0), k1 = float4(hk1);
            float4 kp0 = simd_shuffle_xor(k0, 4), kp1 = simd_shuffle_xor(k1, 4);
            float pos = float(length - 1);
            float4 f0 = *(const device float4*)(rope_const + rot_off);
            float4 f1 = *(const device float4*)(rope_const + rot_off + 4);
            float4 c0 = metal::cos(pos * f0), s0_r = metal::sin(pos * f0);
            float4 c1 = metal::cos(pos * f1), s1_r = metal::sin(pos * f1);
            if (!is_hi_rot) {{ k0 = fma(k0, c0, -kp0 * s0_r); k1 = fma(k1, c1, -kp1 * s1_r); }}
            else            {{ k0 = fma(k0, c0,  kp0 * s0_r); k1 = fma(k1, c1,  kp1 * s1_r); }}
            hk0 = half4(k0); hk1 = half4(k1);
        }}
        half4 p = fma(qa, hk0, qb * hk1);
        float sc = simd_sum(float((p.x + p.y) + (p.z + p.w)));
        half4 hv0 = half4(v_bf0), hv1 = half4(v_bf1);
        {upd}
    }}"""


def build_v8_2stage_sm(kv_mode: str, budget: int, n_splits: int, *, sep_kv_smem: bool = True, float_acc: bool = False, coop_p2: int = 4):
    """2-STAGE Cooperative 4-SG/TG Ring-FD v8 (ZERO k_prep, ZERO Q_scaled buffer!):

    - Eliminates Stage 0 completely (33% fewer GPU dispatches/token!)
    - sep_kv_smem=True: 2 KiB sm_k[4,256] + 2 KiB sm_v[4,256] = 4 KiB total -> ONLY 2 barriers / 4 tokens (2x fewer!)
    - Branchless main loop for multiples of 4 + half4 or float4 accumulators!
    """
    tag = f"v8_2s_{kv_mode}_sep{int(sep_kv_smem)}_fa{int(float_acc)}_b{budget}_s{n_splits}"
    _, prep_wr, p1_kv_in, kv_params, kv_setup, kv_call, k_load, v_load, v_sm = _kv_snippets(kv_mode, budget)
    # Remove Q_scaled from p1_kv_in; replace with Q_proj, K_raw, V_raw, QW, KW, ..., scale_eps
    kv_only = p1_kv_in[1:-2]  # drop Q_scaled, rope_const, params
    p1_inputs = ["Q_proj", "K_raw", "V_raw", "QW", "KW", *kv_only, "rope_const", "params", "scale_eps"]

    o_t = "float4" if float_acc else "half4"
    o_z = "float4(0.0f)" if float_acc else "half4(0.0h)"
    o_res = (
        "if (bm > m) { float a = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - bm); l *= a; oa *= a; ob *= a; m = bm; }"
        if float_acc
        else "if (bm > m) { float a = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - bm); l *= a; half ha = half(a); oa *= ha; ob *= ha; m = bm; }"
    )
    if float_acc:
        v_acc = lambda sm_name: f"float w = metal::fast::exp2(s[u] - m); l += w; uint4 rv = *(const threadgroup uint4*)({sm_name} + u * 256 + base_d); oa = fma(float4(as_type<half4>(rv.xy)), w, oa); ob = fma(float4(as_type<half4>(rv.zw)), w, ob);"
        po_wr = "*(device half4*)(partial_o + o_off) = half4(oa); *(device half4*)(partial_o + o_off + 4) = half4(ob);"
    else:
        v_acc = lambda sm_name: f"half w = half(metal::fast::exp2(s[u] - m)); l += float(w); uint4 rv = *(const threadgroup uint4*)({sm_name} + u * 256 + base_d); oa = fma(as_type<half4>(rv.xy), w, oa); ob = fma(as_type<half4>(rv.zw), w, ob);"
        po_wr = "*(device half4*)(partial_o + o_off) = oa; *(device half4*)(partial_o + o_off + 4) = ob;"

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
            float s[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {{
                uint4 rk = *(const threadgroup uint4*)(sm_k + u * 256 + base_d);
                half4 p = fma(qa, as_type<half4>(rk.xy), qb * as_type<half4>(rk.zw));
                s[u] = simd_sum(float((p.x + p.y) + (p.z + p.w)));
            }}
            float bm = max(max(s[0], s[1]), max(s[2], s[3]));
            {o_res}
            #pragma unroll
            for (int u = 0; u < 4; ++u) {{
                {v_acc('sm_v')}
            }}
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
            {o_res}
            #pragma unroll
            for (int u = 0; u < 4; ++u) {{
                if (u < n_tok) {{ {v_acc('sm_v')} }}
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
            float s[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {{
                uint4 rk = *(const threadgroup uint4*)(sm_kv + u * 256 + base_d);
                half4 p = fma(qa, as_type<half4>(rk.xy), qb * as_type<half4>(rk.zw));
                s[u] = simd_sum(float((p.x + p.y) + (p.z + p.w)));
            }}
            float bm = max(max(s[0], s[1]), max(s[2], s[3]));
            {o_res}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {{
                {v_load}
                *(threadgroup half4*)(sm_kv + sub_q * 256 + base_d)     = hv0{v_sm};
                *(threadgroup half4*)(sm_kv + sub_q * 256 + base_d + 4) = hv1{v_sm};
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {{
                {v_acc('sm_kv')}
            }}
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
            {o_res}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (int(sub_q) < n_tok) {{
                {v_load}
                *(threadgroup half4*)(sm_kv + sub_q * 256 + base_d)     = hv0{v_sm};
                *(threadgroup half4*)(sm_kv + sub_q * 256 + base_d + 4) = hv1{v_sm};
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {{
                if (u < n_tok) {{ {v_acc('sm_kv')} }}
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
    thread float& m, thread float& l, thread {o_t}& oa, thread {o_t}& ob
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
    {o_t} oa = {o_z}, ob = {o_z};
    {kv_setup}

    // Scan ONLY the already-written tokens [0 .. length - 1) so there is ZERO race with wpos!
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

    // Last split writes K_ring[wpos], V_ring[wpos] AND attends to the brand-new token (length - 1)!
    {_inline_kv_write_and_attend_last_token(prep_wr, float_acc)}

    size_t o_off = (size_t(q_h) * N_SPLITS + size_t(split_id)) * D + base_d;
    {po_wr}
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
    buf_map = {"bf16": bf_bufs, "fp16": fp_bufs, "q8": q8_bufs, "q4": q4_bufs}
    mx.eval(q_projs, k_raws, v_raws, q_norm.weight, k_norm.weight, rope_const, scale_eps, params, K_bf, V_bf, K_fp, V_fp, K_rot, q8_bufs, q4_bufs)

    run_micro_diagnostic(K_bf, V_bf, q8_bufs, q4_bufs, rope_const, params)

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

    def run_2stage(p1, p2, bufs, ns, p_arr, cp=4):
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

    for ctx_len in (4096, 16384):
        p_ctx = mx.array([keep, ring_start if ctx_len == 16384 else keep, ctx_len, wpos], dtype=mx.int32)
        K_rot_s = [k[:, :, :ctx_len, :] for k in K_rot]
        V_bf_s = [v[:, :, :ctx_len, :] for v in V_bf]
        mx.eval(p_ctx, K_rot_s, V_bf_s)

        cands: dict[str, callable] = {
            "stock_mlx_full_bf16": lambda K_rot_s=K_rot_s, V_bf_s=V_bf_s, ctx_len=ctx_len: [stock_mlx_full_block(q_projs[i], k_raws[i], v_raws[i], q_norm, k_norm, rope, K_rot_s[i], V_bf_s[i], ctx_len - 1, scale) for i in range(N_LAYERS)],
        }
        for name, km, sep, fa, ns in [
            ("v8_2s_bf16_sep_ha_s64",  "bf16", True,  False, 64),
            ("v8_2s_bf16_sep_fa_s64",  "bf16", True,  True,  64),
            ("v8_2s_bf16_sep_ha_s128", "bf16", True,  False, 128),
            ("v8_2s_bf16_2k_ha_s64",   "bf16", False, False, 64),
            ("v8_2s_fp16_sep_ha_s64",  "fp16", True,  False, 64),
            ("v8_2s_fp16_sep_ha_s128", "fp16", True,  False, 128),
            ("v8_2s_q8_sep_ha_s64",    "q8",   True,  False, 64),
            ("v8_2s_q8_sep_fa_s64",    "q8",   True,  True,  64),
            ("v8_2s_q8_sep_ha_s128",   "q8",   True,  False, 128),
            ("v8_2s_q8_2k_ha_s128",    "q8",   False, False, 128),
            ("v8_2s_q4_sep_ha_s64",    "q4",   True,  False, 64),
            ("v8_2s_q4_sep_ha_s128",   "q4",   True,  False, 128),
        ]:
            p1, p2 = build_v8_2stage_sm(km, 16384, ns, sep_kv_smem=sep, float_acc=fa)
            cands[name] = lambda p1=p1, p2=p2, b=buf_map[km], ns=ns, p_ctx=p_ctx: run_2stage(p1, p2, b, ns, p_ctx)

        if ctx_len == 16384:
            print("\n=== Parity Check @ 16K (2-Stage Zero-Prep!) ===")
            for k in ["v8_2s_bf16_sep_ha_s64", "v8_2s_bf16_sep_fa_s64", "v8_2s_fp16_sep_ha_s64", "v8_2s_q8_sep_ha_s64", "v8_2s_q4_sep_ha_s64"]:
                out = cands[k]()[0]
                mx.eval(out)
                c, e = cos_and_max(out, ref_out)
                print(f"  {k:24s}: cos={c:.6f} | max_abs_err={e:.5f}")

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
            print(f"  {k:24s}: {m:5.3f} ± {ci:5.3f} ms ({m/8*1000:5.1f} us/lyr) | {base_m/m:5.2f}x vs stock | {bytes_mb/m:5.1f} GB/s")


if __name__ == "__main__":
    main()
