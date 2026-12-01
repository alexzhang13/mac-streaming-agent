"""Isolated M4 Pro Kernel Lab v7: Half-Warp (2-tok/SG) & Quarter-Warp (4-tok/SG) Token-Parallel Cooperative Ring-FD!

Breaks the compute/simd_sum/barrier wall we just discovered in v6_sm:
  1. Separate sm_k[8, 256] + sm_v[8, 256] (8 KiB total -> 4 TGs/core still fit!)
     -> 2 barriers per 8 tokens (4x fewer barriers than v6_sm!) + K & V loads overlapped!
  2. Half-warp token parallelism (16 lanes/tok, 2 tokens in parallel per SG):
     -> Only 4 shuffles (xor 1,2,4,8) for 2 tokens = 2.5x faster reduction + 2x fewer exp2!
  3. Quarter-warp token parallelism (8 lanes/tok, 4 tokens in parallel per SG):
     -> Only 3 shuffles (xor 1,2,4) for 4 tokens = 6.6x faster reduction + 4x fewer exp2!
     -> Zero cross-quarter-warp comms inside the 16K loop; ONE final merge at end of split!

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
    build_v6_lockstep_1q,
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


def build_v7_parallel(kv_mode: str, budget: int, n_splits: int, *, sub_toks: int = 2, bc: int = 8, coop_p2: int = 4):
    """Cooperative 4-SG/TG Ring-FD v7 with separate sm_k/sm_v (bc=8) + sub-warp token parallelism!

    sub_toks = 1: 32 lanes/tok (8 dims/lane), baseline with separate sm_k+sm_v (4x fewer barriers!)
    sub_toks = 2: 16 lanes/tok (16 dims/lane), 2 tokens in parallel per SG (half-warp)
    sub_toks = 4:  8 lanes/tok (32 dims/lane), 4 tokens in parallel per SG (quarter-warp)
    """
    assert sub_toks in (1, 2, 4)
    assert bc % 4 == 0 and bc % sub_toks == 0
    tag = f"v7_{kv_mode}_st{sub_toks}_bc{bc}_b{budget}_s{n_splits}"
    _, _, p1_in, kv_params, kv_setup, kv_call, k_load, v_load, v_sm = _kv_snippets(kv_mode, budget)
    n_tok_per_sg_load = bc // 4  # each of the 4 SGs loads bc/4 tokens of K and bc/4 tokens of V!
    dims_per_lane = 256 // (32 // sub_toks)  # 8 (st1), 16 (st2), 32 (st4)
    n_h4 = dims_per_lane // 4                # 2 (st1), 4 (st2), 8 (st4)
    n_u_steps = bc // sub_toks               # iterations per bc-token block per sub-warp

    # Build Q register declarations & loads for sub-warp layout
    # lane_d = lane & (32/sub_toks - 1), tok_sub = lane >> log2(32/sub_toks)
    lanes_per_tok = 32 // sub_toks
    d_mask = lanes_per_tok - 1
    sub_shift = {1: 5, 2: 4, 4: 3}[sub_toks]

    q_decl = ", ".join(f"q{k}" for k in range(n_h4))
    o_decl = ", ".join(f"o{k}" for k in range(n_h4))
    o_params = ", ".join(f"thread half4& o{k}" for k in range(n_h4))
    q_params = ", ".join(f"half4 q{k}" for k in range(n_h4))
    q_args = ", ".join(f"q{k}" for k in range(n_h4))
    o_args = ", ".join(f"o{k}" for k in range(n_h4))

    q_load_lines = "\n    ".join(
        f"half4 q{k} = *(const device half4*)(qp + {k * 4});" for k in range(n_h4)
    )
    o_init_lines = ", ".join(f"o{k} = half4(0.0h)" for k in range(n_h4))

    # Sub-warp dot product over n_h4 half4 vectors loaded via 128-bit uint4 from sm_k
    dot_lines = []
    for k in range(0, n_h4, 2):
        dot_lines.append(f"uint4 rk{k} = *(const threadgroup uint4*)(sm_k + u_tok * 256 + sub_base_d + {k * 4});")
        if k == 0:
            dot_lines.append(f"half4 acc = fma(q0, as_type<half4>(rk0.xy), q1 * as_type<half4>(rk0.zw));")
        else:
            dot_lines.append(f"acc = fma(q{k}, as_type<half4>(rk{k}.xy), acc);")
            dot_lines.append(f"acc = fma(q{k+1}, as_type<half4>(rk{k}.zw), acc);")
    dot_code = "\n                    ".join(dot_lines)

    # Sub-warp reduction (5 steps for st1, 4 for st2, 3 for st4)
    if sub_toks == 1:
        red_code = "float sc = simd_sum(float((acc.x + acc.y) + (acc.z + acc.w)));"
    elif sub_toks == 2:
        red_code = """float sc = float((acc.x + acc.y) + (acc.z + acc.w));
                    sc += simd_shuffle_xor(sc, 1);
                    sc += simd_shuffle_xor(sc, 2);
                    sc += simd_shuffle_xor(sc, 4);
                    sc += simd_shuffle_xor(sc, 8);"""
    else:
        red_code = """float sc = float((acc.x + acc.y) + (acc.z + acc.w));
                    sc += simd_shuffle_xor(sc, 1);
                    sc += simd_shuffle_xor(sc, 2);
                    sc += simd_shuffle_xor(sc, 4);"""

    # V accumulation over n_h4 half4 vectors loaded via 128-bit uint4 from sm_v
    v_acc_lines = []
    for k in range(0, n_h4, 2):
        v_acc_lines.append(f"uint4 rv{k} = *(const threadgroup uint4*)(sm_v + u_tok * 256 + sub_base_d + {k * 4});")
        v_acc_lines.append(f"o{k} = fma(as_type<half4>(rv{k}.xy), w, o{k});")
        v_acc_lines.append(f"o{k+1} = fma(as_type<half4>(rv{k}.zw), w, o{k+1});")
    v_acc_code = "\n                    ".join(v_acc_lines)

    o_rescale_code = " ".join(f"o{k} *= ha;" for k in range(n_h4))

    # Cooperative K+V load body for each SG (loads n_tok_per_sg_load tokens per step)
    kv_coop_load = f"""
            #pragma unroll
            for (int r = 0; r < {n_tok_per_sg_load}; ++r) {{
                int slot = r * 4 + int(sub_q);
                if (slot < n_tok) {{
                    int phys = base_phys + slot;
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
                    *(threadgroup half4*)(sm_k + slot * 256 + base_d)     = hk0;
                    *(threadgroup half4*)(sm_k + slot * 256 + base_d + 4) = hk1;
                    {v_load}
                    *(threadgroup half4*)(sm_v + slot * 256 + base_d)     = hv0{v_sm};
                    *(threadgroup half4*)(sm_v + slot * 256 + base_d + 4) = hv1{v_sm};
                }}
            }}"""

    # Final merge across sub-warps at end of split (done ONCE after all 16K/N_SPLITS tokens!)
    if sub_toks == 1:
        merge_and_store = """
    size_t o_off = (size_t(q_h) * N_SPLITS + size_t(split_id)) * D + base_d;
    *(device half4*)(partial_o + o_off)     = o0;
    *(device half4*)(partial_o + o_off + 4) = o1;
    if (lane == 0) {
        partial_m[size_t(q_h) * N_SPLITS + split_id] = m;
        partial_l[size_t(q_h) * N_SPLITS + split_id] = l;
    }"""
    else:
        # Merge sub-warps using simd_shuffle_xor(16) [and (8) for sub_toks=4]!
        merge_steps = []
        if sub_toks == 4:
            # Step A: merge xor 8 (pairs 0<->1 and 2<->3)
            merge_steps.append("""
    {
        float m_o = simd_shuffle_xor(m, 8);
        float l_o = simd_shuffle_xor(l, 8);
        float mn = max(m, m_o);
        float a0 = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - mn);
        float a1 = (m_o == -INFINITY) ? 0.0f : metal::fast::exp2(m_o - mn);
        half ha0 = half(a0), ha1 = half(a1);
        m = mn; l = l * a0 + l_o * a1;
        """ + "\n        ".join(f"o{k} = fma(o{k}, ha0, simd_shuffle_xor(o{k}, 8) * ha1);" for k in range(n_h4)) + """
    }""")
        # Step B: merge xor 16 (half 0 <-> half 1)
        merge_steps.append("""
    {
        float m_o = simd_shuffle_xor(m, 16);
        float l_o = simd_shuffle_xor(l, 16);
        float mn = max(m, m_o);
        float a0 = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - mn);
        float a1 = (m_o == -INFINITY) ? 0.0f : metal::fast::exp2(m_o - mn);
        half ha0 = half(a0), ha1 = half(a1);
        m = mn; l = l * a0 + l_o * a1;
        """ + "\n        ".join(f"o{k} = fma(o{k}, ha0, simd_shuffle_xor(o{k}, 16) * ha1);" for k in range(n_h4)) + """
    }""")
        store_lines = "\n        ".join(
            f"*(device half4*)(partial_o + o_off + {k * 4}) = o{k};" for k in range(n_h4)
        )
        merge_and_store = "\n".join(merge_steps) + f"""
    if (tok_sub == 0) {{
        size_t o_off = (size_t(q_h) * N_SPLITS + size_t(split_id)) * D + sub_base_d;
        {store_lines}
    }}
    if (lane == 0) {{
        partial_m[size_t(q_h) * N_SPLITS + split_id] = m;
        partial_l[size_t(q_h) * N_SPLITS + split_id] = l;
    }}"""

    header = f"""
static inline void run_seg_{tag}(
    int p_start, int count, int phys_start,
    uint lane, uint sub_q, uint tok_sub, uint sub_base_d,
    bool is_rot, bool is_hi_rot, uint rot_off,
    const device float* rope_const,
    {kv_params},
    threadgroup half* sm_k,
    threadgroup half* sm_v,
    {q_params},
    thread float& m, thread float& l, {o_params}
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
        for (int i = 0; i < blk_n; i += {bc}) {{
            int n_tok = min({bc}, blk_n - i);
            int base_phys = phys_start + blk + i;
            // 1. Cooperative K + V load into separate sm_k & sm_v (ONE barrier!)
            {kv_coop_load}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2. Sub-warp parallel QK^T + online softmax + PV (ZERO barriers inside!)
            float s[{n_u_steps}];
            float bm = -INFINITY;
            #pragma unroll
            for (int u = 0; u < {n_u_steps}; ++u) {{
                int u_tok = u * {sub_toks} + int(tok_sub);
                if (u_tok < n_tok) {{
                    {dot_code}
                    {red_code}
                    s[u] = sc;
                    bm = max(bm, sc);
                }} else {{
                    s[u] = -INFINITY;
                }}
            }}
            if (bm > m) {{
                float a = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - bm);
                l *= a; half ha = half(a);
                {o_rescale_code}
                m = bm;
            }}
            #pragma unroll
            for (int u = 0; u < {n_u_steps}; ++u) {{
                int u_tok = u * {sub_toks} + int(tok_sub);
                if (u_tok < n_tok) {{
                    half w = half(metal::fast::exp2(s[u] - m));
                    l += float(w);
                    {v_acc_code}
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
    uint tok_sub = lane >> {sub_shift};
    uint sub_base_d = (lane & {d_mask}) * {dims_per_lane};

    threadgroup half sm_k[{bc} * 256];
    threadgroup half sm_v[{bc} * 256];

    int keep = params[0]; int ring_start = params[1]; int length = params[2];
    const device half* qp = Q_scaled + size_t(q_h) * D + sub_base_d;
    {q_load_lines}

    float m = -INFINITY, l = 0.0f;
    half4 {o_init_lines};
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
        if (a0 < b0) run_seg_{tag}(a0, b0 - a0, a0, lane, sub_q, tok_sub, sub_base_d, is_rot, is_hi_rot, rot_off, rope_const, {kv_call}, sm_k, sm_v, {q_args}, m, l, {o_args});
        int a1 = max(t_start, keep), b1 = min(t_end, seg1_end);
        if (a1 < b1) run_seg_{tag}(a1, b1 - a1, ring_start + (a1 - keep), lane, sub_q, tok_sub, sub_base_d, is_rot, is_hi_rot, rot_off, rope_const, {kv_call}, sm_k, sm_v, {q_args}, m, l, {o_args});
        int a2 = max(t_start, seg1_end), b2 = min(t_end, length);
        if (a2 < b2) run_seg_{tag}(a2, b2 - a2, keep + (a2 - seg1_end), lane, sub_q, tok_sub, sub_base_d, is_rot, is_hi_rot, rot_off, rope_const, {kv_call}, sm_k, sm_v, {q_args}, m, l, {o_args});
    }}
    {merge_and_store}
"""
    kp, _, p2 = build_v6_lockstep_1q(kv_mode, budget, n_splits, coop_p2=coop_p2)
    p1 = mx.fast.metal_kernel(name=f"p1_{tag}", input_names=p1_in, output_names=["partial_o", "partial_m", "partial_l"], header=header, source=p1_src)
    return kp, p1, p2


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

    # Exact reference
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

    def run_v7(kp, p1, p2, bufs, ns, p_arr, cp=4):
        def _one(i):
            qs = kp(inputs=[q_projs[i], k_raws[i], v_raws[i], q_norm.weight, k_norm.weight, *bufs[i], rope_const, p_arr, scale_eps], grid=(32, 1, 16), threadgroup=(32, 1, 1), output_shapes=[(16, 256)], output_dtypes=[mx.float16])[0]
            po, pm, pl = p1(inputs=[qs, *bufs[i], rope_const, p_arr], grid=(32, 4 * ns, 4), threadgroup=(32, 4, 1), output_shapes=[(16, ns, 256), (16, ns), (16, ns)], output_dtypes=[mx.float16, mx.float32, mx.float32])
            return p2(inputs=[po, pm, pl, q_projs[i]], grid=(32, cp, 16), threadgroup=(32, cp, 1), output_shapes=[(1, 1, 4096)], output_dtypes=[mx.bfloat16])[0]
        return [_one(i) for i in range(N_LAYERS)]

    cands: dict[str, callable] = {
        "stock_mlx_full_bf16": lambda: [stock_mlx_full_block(q_projs[i], k_raws[i], v_raws[i], q_norm, k_norm, rope, K_rot[i], V_bf[i], length - 1, scale) for i in range(N_LAYERS)],
    }

    configs = [
        ("v7_bf16_st1_bc8_s64",  "bf16", 1, 8, 64),
        ("v7_bf16_st2_bc8_s64",  "bf16", 2, 8, 64),
        ("v7_bf16_st4_bc8_s64",  "bf16", 4, 8, 64),
        ("v7_bf16_st2_bc8_s128", "bf16", 2, 8, 128),
        ("v7_bf16_st4_bc8_s128", "bf16", 4, 8, 128),
        ("v7_fp16_st2_bc8_s64",  "fp16", 2, 8, 64),
        ("v7_fp16_st4_bc8_s64",  "fp16", 4, 8, 64),
        ("v7_fp16_st4_bc8_s128", "fp16", 4, 8, 128),
        ("v7_q8_st1_bc8_s64",    "q8",   1, 8, 64),
        ("v7_q8_st2_bc8_s64",    "q8",   2, 8, 64),
        ("v7_q8_st4_bc8_s64",    "q8",   4, 8, 64),
        ("v7_q8_st4_bc8_s128",   "q8",   4, 8, 128),
        ("v7_q8_st4_bc16_s64",   "q8",   4, 16, 64),
        ("v7_q4_st2_bc8_s64",    "q4",   2, 8, 64),
        ("v7_q4_st4_bc8_s64",    "q4",   4, 8, 64),
        ("v7_q4_st4_bc8_s128",   "q4",   4, 8, 128),
        ("v7_q4_st4_bc16_s64",   "q4",   4, 16, 64),
    ]
    for name, km, st, bc, ns in configs:
        kp, p1, p2 = build_v7_parallel(km, 16384, ns, sub_toks=st, bc=bc)
        cands[name] = lambda kp=kp, p1=p1, p2=p2, b=buf_map[km], ns=ns: run_v7(kp, p1, p2, b, ns, params)

    print("=== Parity Check @ 16K ===")
    for k in ["v7_bf16_st1_bc8_s64", "v7_bf16_st2_bc8_s64", "v7_bf16_st4_bc8_s64", "v7_fp16_st4_bc8_s64", "v7_q8_st2_bc8_s64", "v7_q8_st4_bc8_s64", "v7_q4_st4_bc8_s64"]:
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
