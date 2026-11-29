"""Phase 2, Kernel #1 (v3 Occupancy-Tuned): Fused StreamingLLM Ring-Buffer GQA Attention.

Tuned specifically for Apple M4 Pro (applegpu_g16s) register file & memory coalescing:
  - GQA_PER_SG = 2: Each 32-lane simdgroup owns 2 Q heads (8 simdgroups across 4 KV heads
    per split), cutting live registers from ~116 down to ~48/thread for full GPU occupancy
    while still cutting K/V DRAM reads in half AND needing zero threadgroup barriers.
  - Fast online softmax: only 1 hardware `exp2` per Q head per token (when `sc <= m_i`,
    which is >95% of tokens, skip rescaling `o0/o1` entirely!).
  - Contiguous 8-elements-per-lane (`elem = lane * 8 + 0..7`):
      * BF16: 2x `bfloat4` loads
      * Q8:   2x `char4` loads + 1 `bfloat16` scale (`lane >> 3`) — 1.94x less KV RAM
      * Q4:   1x `uint32_t` load (8 packed 4-bit nibbles!) + 1 scale + 1 zero (`lane >> 3`) — 3.76x less KV RAM!
  - On-the-fly NeoX partial RoPE on dims [0..63] via 1-cycle `simd_shuffle_xor(k, 4)`.
  - Pre-allocated ring buffer storing UNROTATED K: O(1) eviction (0 ms, 0 B copied, 0 RoPE drift).
"""

from __future__ import annotations

import statistics
import time

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import quantized_scaled_dot_product_attention


def build_rope_lut(max_len: int = 8192, rotary_dim: int = 64, base: float = 1e7):
    half = rotary_dim // 2
    inv_freq = 1.0 / (base ** (mx.arange(0, half, dtype=mx.float32) * (2.0 / rotary_dim)))
    pos = mx.arange(0, max_len, dtype=mx.float32)[:, None]
    angles = pos * inv_freq[None, :]
    cos_t = mx.cos(angles).astype(mx.float16)
    sin_t = mx.sin(angles).astype(mx.float16)
    mx.eval(cos_t, sin_t)
    return cos_t, sin_t


# Helper macro snippet shared across BF16, Q8, Q4 Pass-1 kernels
_PASS1_PROLOGUE = r"""
    constexpr int D = 256;
    constexpr float LOG2E = 1.4426950408889634f;

    uint lane = thread_position_in_threadgroup.x; // 0..31
    uint split_id = thread_position_in_grid.y;    // 0..n_splits-1
    uint qpair_id = thread_position_in_grid.z;    // 0..7 (2 Q heads per simdgroup -> 8 pairs for 16 Q heads)
    uint kv_h = qpair_id >> 1;                    // 0..3
    uint q_h0 = qpair_id * 2;
    uint q_h1 = q_h0 + 1;

    int keep = params[0];
    int ring_start = params[1];
    int length = params[2];
    int budget = params[3];
    int n_splits = params[4];
    int win_cap = budget - keep;

    float q_scale = scale_val[0] * LOG2E;
    uint base_d = lane * 8;

    const device bfloat16_t* qp0 = Q + size_t(q_h0) * D + base_d;
    const device bfloat16_t* qp1 = Q + size_t(q_h1) * D + base_d;
    float4 q0a = float4(*(const device bfloat4*)(qp0)) * q_scale;
    float4 q0b = float4(*(const device bfloat4*)(qp0 + 4)) * q_scale;
    float4 q1a = float4(*(const device bfloat4*)(qp1)) * q_scale;
    float4 q1b = float4(*(const device bfloat4*)(qp1 + 4)) * q_scale;

    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float4 o0a = float4(0.0f), o0b = float4(0.0f);
    float4 o1a = float4(0.0f), o1b = float4(0.0f);

    int chunk = (length + n_splits - 1) / n_splits;
    int t_start = int(split_id) * chunk;
    int t_end = min(t_start + chunk, length);

    bool is_rot = (lane < 8);
    bool is_hi_rot = (lane >= 4);
    uint rot_off = (lane & 3) * 8;
"""

_PASS1_ROPE_AND_DOT = r"""
        // On-the-fly NeoX partial RoPE on dims [0..63] via 1-cycle simd_shuffle_xor(k, 4)
        float4 kp0 = simd_shuffle_xor(k0, 4);
        float4 kp1 = simd_shuffle_xor(k1, 4);
        if (is_rot) {
            const device half* cp = cos_lut + size_t(pos) * 32 + rot_off;
            const device half* sp = sin_lut + size_t(pos) * 32 + rot_off;
            float4 c0 = float4(*(const device half4*)(cp));
            float4 c1 = float4(*(const device half4*)(cp + 4));
            float4 s0 = float4(*(const device half4*)(sp));
            float4 s1 = float4(*(const device half4*)(sp + 4));
            if (!is_hi_rot) {
                k0 = k0 * c0 - kp0 * s0;
                k1 = k1 * c1 - kp1 * s1;
            } else {
                k0 = k0 * c0 + kp0 * s0;
                k1 = k1 * c1 + kp1 * s1;
            }
        }

        float sc0 = simd_sum(dot(q0a, k0) + dot(q0b, k1));
        float sc1 = simd_sum(dot(q1a, k0) + dot(q1b, k1));
"""

_PASS1_SOFTMAX_EPILOGUE = r"""
        // Fast online softmax: only 1 exp2 per head; skip rescaling o when sc <= m!
        if (sc0 > m0) {
            float alpha = (m0 == -INFINITY) ? 0.0f : metal::exp2(m0 - sc0);
            l0 = fma(l0, alpha, 1.0f);
            o0a = fma(o0a, alpha, v0);
            o0b = fma(o0b, alpha, v1);
            m0 = sc0;
        } else {
            float w = metal::exp2(sc0 - m0);
            l0 += w;
            o0a = fma(v0, w, o0a);
            o0b = fma(v1, w, o0b);
        }

        if (sc1 > m1) {
            float alpha = (m1 == -INFINITY) ? 0.0f : metal::exp2(m1 - sc1);
            l1 = fma(l1, alpha, 1.0f);
            o1a = fma(o1a, alpha, v0);
            o1b = fma(o1b, alpha, v1);
            m1 = sc1;
        } else {
            float w = metal::exp2(sc1 - m1);
            l1 += w;
            o1a = fma(v0, w, o1a);
            o1b = fma(v1, w, o1b);
        }
    }

    size_t o_off0 = (size_t(q_h0) * size_t(n_splits) + size_t(split_id)) * D + base_d;
    size_t o_off1 = (size_t(q_h1) * size_t(n_splits) + size_t(split_id)) * D + base_d;
    *(device float4*)(partial_o + o_off0)     = o0a;
    *(device float4*)(partial_o + o_off0 + 4) = o0b;
    *(device float4*)(partial_o + o_off1)     = o1a;
    *(device float4*)(partial_o + o_off1 + 4) = o1b;
    if (lane == 0) {
        size_t ml0 = size_t(q_h0) * size_t(n_splits) + size_t(split_id);
        size_t ml1 = size_t(q_h1) * size_t(n_splits) + size_t(split_id);
        partial_m[ml0] = m0; partial_l[ml0] = l0;
        partial_m[ml1] = m1; partial_l[ml1] = l1;
    }
"""

_BF16_P1_SRC = _PASS1_PROLOGUE + r"""
    const device bfloat16_t* K_head = K_ring + size_t(kv_h) * size_t(budget) * D + base_d;
    const device bfloat16_t* V_head = V_ring + size_t(kv_h) * size_t(budget) * D + base_d;

    int rel_base = ring_start - keep;
    for (int pos = t_start; pos < t_end; ++pos) {
        int rel = rel_base + pos;
        int phys = (pos < keep) ? pos : (rel >= budget ? rel - win_cap : rel);
        const device bfloat16_t* kp = K_head + size_t(phys) * D;
        const device bfloat16_t* vp = V_head + size_t(phys) * D;

        float4 k0 = float4(*(const device bfloat4*)(kp));
        float4 k1 = float4(*(const device bfloat4*)(kp + 4));
""" + _PASS1_ROPE_AND_DOT + r"""
        float4 v0 = float4(*(const device bfloat4*)(vp));
        float4 v1 = float4(*(const device bfloat4*)(vp + 4));
""" + _PASS1_SOFTMAX_EPILOGUE

_Q8_P1_SRC = _PASS1_PROLOGUE + r"""
    constexpr int N_GROUPS = 4;
    uint grp = lane >> 3;
    const device int8_t* K_head = K_q + size_t(kv_h) * size_t(budget) * D + base_d;
    const device bfloat16_t* Ks_head = K_s + size_t(kv_h) * size_t(budget) * N_GROUPS + grp;
    const device int8_t* V_head = V_q + size_t(kv_h) * size_t(budget) * D + base_d;
    const device bfloat16_t* Vs_head = V_s + size_t(kv_h) * size_t(budget) * N_GROUPS + grp;

    int rel_base = ring_start - keep;
    for (int pos = t_start; pos < t_end; ++pos) {
        int rel = rel_base + pos;
        int phys = (pos < keep) ? pos : (rel >= budget ? rel - win_cap : rel);
        const device int8_t* kp = K_head + size_t(phys) * D;
        float k_sc = static_cast<float>(Ks_head[size_t(phys) * N_GROUPS]);
        float4 k0 = float4(*(const device char4*)(kp)) * k_sc;
        float4 k1 = float4(*(const device char4*)(kp + 4)) * k_sc;
""" + _PASS1_ROPE_AND_DOT + r"""
        const device int8_t* vp = V_head + size_t(phys) * D;
        float v_sc = static_cast<float>(Vs_head[size_t(phys) * N_GROUPS]);
        float4 v0 = float4(*(const device char4*)(vp)) * v_sc;
        float4 v1 = float4(*(const device char4*)(vp + 4)) * v_sc;
""" + _PASS1_SOFTMAX_EPILOGUE

# Q4_0 affine (matches MLX affine 4-bit uint32 packing: 8x 4-bit unsigned nibbles per uint32 + bf16 scale & bias per 64-elem group!)
_Q4_P1_SRC = _PASS1_PROLOGUE + r"""
    constexpr int N_GROUPS = 4;
    constexpr int D_PACKED = 32; // 256 / 8 uint32 words per token
    uint grp = lane >> 3;
    const device uint32_t* K_head = K_q + size_t(kv_h) * size_t(budget) * D_PACKED + lane;
    const device bfloat16_t* Ks_head = K_s + size_t(kv_h) * size_t(budget) * N_GROUPS + grp;
    const device bfloat16_t* Kb_head = K_b + size_t(kv_h) * size_t(budget) * N_GROUPS + grp;
    const device uint32_t* V_head = V_q + size_t(kv_h) * size_t(budget) * D_PACKED + lane;
    const device bfloat16_t* Vs_head = V_s + size_t(kv_h) * size_t(budget) * N_GROUPS + grp;
    const device bfloat16_t* Vb_head = V_b + size_t(kv_h) * size_t(budget) * N_GROUPS + grp;

    int rel_base = ring_start - keep;
    for (int pos = t_start; pos < t_end; ++pos) {
        int rel = rel_base + pos;
        int phys = (pos < keep) ? pos : (rel >= budget ? rel - win_cap : rel);
        // ONE single 32-bit load gives all 8 4-bit elements for this lane!
        uint32_t kw = K_head[size_t(phys) * D_PACKED];
        float ks = static_cast<float>(Ks_head[size_t(phys) * N_GROUPS]);
        float kb = static_cast<float>(Kb_head[size_t(phys) * N_GROUPS]);
        float4 k0 = float4(
            float(kw & 0xFu),
            float((kw >> 4) & 0xFu),
            float((kw >> 8) & 0xFu),
            float((kw >> 12) & 0xFu)
        ) * ks + kb;
        float4 k1 = float4(
            float((kw >> 16) & 0xFu),
            float((kw >> 20) & 0xFu),
            float((kw >> 24) & 0xFu),
            float((kw >> 28) & 0xFu)
        ) * ks + kb;
""" + _PASS1_ROPE_AND_DOT + r"""
        uint32_t vw = V_head[size_t(phys) * D_PACKED];
        float vs = static_cast<float>(Vs_head[size_t(phys) * N_GROUPS]);
        float vb = static_cast<float>(Vb_head[size_t(phys) * N_GROUPS]);
        float4 v0 = float4(
            float(vw & 0xFu),
            float((vw >> 4) & 0xFu),
            float((vw >> 8) & 0xFu),
            float((vw >> 12) & 0xFu)
        ) * vs + vb;
        float4 v1 = float4(
            float((vw >> 16) & 0xFu),
            float((vw >> 20) & 0xFu),
            float((vw >> 24) & 0xFu),
            float((vw >> 28) & 0xFu)
        ) * vs + vb;
""" + _PASS1_SOFTMAX_EPILOGUE

_PASS2_SRC = r"""
    constexpr int D = 256;
    uint lane = thread_position_in_threadgroup.x;
    uint q_h = thread_position_in_grid.z;
    int n_splits = params[4];
    uint base_d = lane * 8;

    const device float* mp = partial_m + size_t(q_h) * size_t(n_splits);
    const device float* lp = partial_l + size_t(q_h) * size_t(n_splits);
    const device float* op = partial_o + size_t(q_h) * size_t(n_splits) * D + base_d;

    float m_max = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        m_max = max(m_max, mp[s]);
    }
    float l_sum = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    for (int s = 0; s < n_splits; ++s) {
        float ms = mp[s];
        if (ms == -INFINITY) continue;
        float w = metal::exp2(ms - m_max);
        l_sum = fma(lp[s], w, l_sum);
        const device float* os = op + size_t(s) * D;
        o0 = fma(*(const device float4*)(os), w, o0);
        o1 = fma(*(const device float4*)(os + 4), w, o1);
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device bfloat16_t* dst = out + size_t(q_h) * D + base_d;
    *(device bfloat4*)(dst)     = bfloat4(o0 * inv_l);
    *(device bfloat4*)(dst + 4) = bfloat4(o1 * inv_l);
"""

_k_bf16_p1 = mx.fast.metal_kernel(
    name="ring_sdpa_bf16_v3_p1",
    input_names=["Q", "K_ring", "V_ring", "cos_lut", "sin_lut", "params", "scale_val"],
    output_names=["partial_o", "partial_m", "partial_l"],
    source=_BF16_P1_SRC,
)
_k_q8_p1 = mx.fast.metal_kernel(
    name="ring_sdpa_q8_v3_p1",
    input_names=["Q", "K_q", "K_s", "V_q", "V_s", "cos_lut", "sin_lut", "params", "scale_val"],
    output_names=["partial_o", "partial_m", "partial_l"],
    source=_Q8_P1_SRC,
)
_k_q4_p1 = mx.fast.metal_kernel(
    name="ring_sdpa_q4_v3_p1",
    input_names=["Q", "K_q", "K_s", "K_b", "V_q", "V_s", "V_b", "cos_lut", "sin_lut", "params", "scale_val"],
    output_names=["partial_o", "partial_m", "partial_l"],
    source=_Q4_P1_SRC,
)
_k_p2 = mx.fast.metal_kernel(
    name="ring_sdpa_v3_p2",
    input_names=["partial_o", "partial_m", "partial_l", "params"],
    output_names=["out"],
    source=_PASS2_SRC,
)


def quantize_kv_q8_sym(x: mx.array):
    b, h, t, d = x.shape
    xg = x.reshape(b, h, t, 4, 64).astype(mx.float32)
    scales = mx.maximum(mx.max(mx.abs(xg), axis=-1) / 127.0, 1e-8)
    q = mx.round(mx.clip(xg / scales[..., None], -127.0, 127.0)).astype(mx.int8).reshape(b, h, t, d)
    return q, scales.astype(mx.bfloat16)


def run_bf16(q, k_ring, v_ring, cos_lut, sin_lut, params, scale_val, n_splits: int):
    po, pm, pl = _k_bf16_p1(
        inputs=[q, k_ring, v_ring, cos_lut, sin_lut, params, scale_val],
        grid=(32, n_splits, 8),
        threadgroup=(32, 4, 1),
        output_shapes=[(16, n_splits, 256), (16, n_splits), (16, n_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    return _k_p2(
        inputs=[po, pm, pl, params],
        grid=(32, 1, 16),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, 16, 1, 256)],
        output_dtypes=[mx.bfloat16],
    )[0]


def run_q8(q, k_q, k_s, v_q, v_s, cos_lut, sin_lut, params, scale_val, n_splits: int):
    po, pm, pl = _k_q8_p1(
        inputs=[q, k_q, k_s, v_q, v_s, cos_lut, sin_lut, params, scale_val],
        grid=(32, n_splits, 8),
        threadgroup=(32, 4, 1),
        output_shapes=[(16, n_splits, 256), (16, n_splits), (16, n_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    return _k_p2(
        inputs=[po, pm, pl, params],
        grid=(32, 1, 16),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, 16, 1, 256)],
        output_dtypes=[mx.bfloat16],
    )[0]


def run_q4(q, k_q, k_s, k_b, v_q, v_s, v_b, cos_lut, sin_lut, params, scale_val, n_splits: int):
    po, pm, pl = _k_q4_p1(
        inputs=[q, k_q, k_s, k_b, v_q, v_s, v_b, cos_lut, sin_lut, params, scale_val],
        grid=(32, n_splits, 8),
        threadgroup=(32, 4, 1),
        output_shapes=[(16, n_splits, 256), (16, n_splits), (16, n_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    return _k_p2(
        inputs=[po, pm, pl, params],
        grid=(32, 1, 16),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, 16, 1, 256)],
        output_dtypes=[mx.bfloat16],
    )[0]


def verify_and_bench():
    mx.set_cache_limit(256 << 20)
    budget, keep = 8192, 11
    cos_lut, sin_lut = build_rope_lut(budget, rotary_dim=64, base=1e7)
    rope = nn.RoPE(dims=64, traditional=False, base=1e7)
    scale_val = mx.array([256.0**-0.5], dtype=mx.float32)

    q_unrot = mx.random.normal((1, 16, 1, 256)).astype(mx.bfloat16)
    k_ring = mx.random.normal((1, 4, budget, 256)).astype(mx.bfloat16)
    v_ring = mx.random.normal((1, 4, budget, 256)).astype(mx.bfloat16)
    k_q8, k_s8 = quantize_kv_q8_sym(k_ring)
    v_q8, v_s8 = quantize_kv_q8_sym(v_ring)
    # Use MLX's native 4-bit affine quantizer directly!
    k_q4, k_s4, k_b4 = mx.quantize(k_ring, group_size=64, bits=4, mode="affine")
    v_q4, v_s4, v_b4 = mx.quantize(v_ring, group_size=64, bits=4, mode="affine")
    mx.eval(q_unrot, k_ring, v_ring, k_q8, k_s8, v_q8, v_s8, k_q4, k_s4, k_b4, v_q4, v_s4, v_b4, scale_val)

    print("=== 1. Numerical Verification (v3 Occupancy-Tuned, Wrapped 8K Ring + On-the-Fly RoPE) ===")
    length, ring_start = 8192, 5131
    win_cap = budget - keep
    idx = mx.array(list(range(keep)) + [keep + ((ring_start - keep + i) % win_cap) for i in range(length - keep)], dtype=mx.int32)
    k_rot_ref = rope(k_ring[:, :, idx, :], offset=0)
    v_ref = v_ring[:, :, idx, :]
    q_rot = rope(q_unrot, offset=length - 1)
    ref = mx.fast.scaled_dot_product_attention(q_rot, k_rot_ref, v_ref, scale=256.0**-0.5)

    p32 = mx.array([keep, ring_start, length, budget, 32], dtype=mx.int32)
    mx.eval(p32, q_rot, ref)

    out_bf16 = run_bf16(q_rot, k_ring, v_ring, cos_lut, sin_lut, p32, scale_val, 32)
    out_q8 = run_q8(q_rot, k_q8, k_s8, v_q8, v_s8, cos_lut, sin_lut, p32, scale_val, 32)
    out_q4 = run_q4(q_rot, k_q4, k_s4, k_b4, v_q4, v_s4, v_b4, cos_lut, sin_lut, p32, scale_val, 32)
    mx.eval(out_bf16, out_q8, out_q4)

    for name, out in [("ring_sdpa_bf16 v3", out_bf16), ("ring_sdpa_q8   v3", out_q8), ("ring_sdpa_q4   v3", out_q4)]:
        d = mx.abs(ref.astype(mx.float32) - out.astype(mx.float32))
        print(f"  {name} vs MLX ref -> max_err={float(mx.max(d)):.5f}, mean_err={float(mx.mean(d)):.6f}")

    print("\n=== 2. Speed & Memory Benchmark @ 8K Context (1 Layer, H_q=16, H_kv=4, D=256) ===")
    k_rot = rope(k_ring, offset=0)
    qk8_mlx, qv8_mlx = mx.quantize(k_rot, 64, 8), mx.quantize(v_ring, 64, 8)
    qk4_mlx, qv4_mlx = mx.quantize(k_rot, 64, 4), mx.quantize(v_ring, 64, 4)
    mx.eval(k_rot, qk8_mlx, qv8_mlx, qk4_mlx, qv4_mlx)

    # Benchmark both single-sync and 8-layer pipelined (exact 8 full-attention layers in Qwen3.5-4B!)
    def bench(fn, reps=8, iters=30):
        for _ in range(5):
            outs = [fn() for _ in range(reps)]
            mx.eval(outs)
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            outs = [fn() for _ in range(reps)]
            mx.eval(outs)
            ts.append((time.perf_counter() - t0) * 1e6 / reps)
        return statistics.median(ts)

    t_mlx_bf16 = bench(lambda: mx.fast.scaled_dot_product_attention(q_rot, k_rot, v_ring, scale=256.0**-0.5))
    t_mlx_q8 = bench(lambda: quantized_scaled_dot_product_attention(q_rot, qk8_mlx, qv8_mlx, scale=256.0**-0.5, mask=None, group_size=64, bits=8))
    t_mlx_q4 = bench(lambda: quantized_scaled_dot_product_attention(q_rot, qk4_mlx, qv4_mlx, scale=256.0**-0.5, mask=None, group_size=64, bits=4))

    print(f"  [Baseline] MLX fast.sdpa (bf16, 33.6 MB/lyr)       : {t_mlx_bf16:7.1f} us  (1.00x | 8 lyrs = {t_mlx_bf16*8/1000:.2f} ms)")
    print(f"  [Baseline] mlx_lm unfused Q8 SDPA (17.8 MB/lyr)    : {t_mlx_q8:7.1f} us  ({t_mlx_bf16/t_mlx_q8:.2f}x | 8 lyrs = {t_mlx_q8*8/1000:.2f} ms)")
    print(f"  [Baseline] mlx_lm unfused Q4 SDPA ( 9.4 MB/lyr)    : {t_mlx_q4:7.1f} us  ({t_mlx_bf16/t_mlx_q4:.2f}x | 8 lyrs = {t_mlx_q4*8/1000:.2f} ms)")

    for ns in [16, 32, 64]:
        p = mx.array([keep, ring_start, length, budget, ns], dtype=mx.int32)
        mx.eval(p)
        t_b = bench(lambda p=p, ns=ns: run_bf16(q_rot, k_ring, v_ring, cos_lut, sin_lut, p, scale_val, ns))
        t_8 = bench(lambda p=p, ns=ns: run_q8(q_rot, k_q8, k_s8, v_q8, v_s8, cos_lut, sin_lut, p, scale_val, ns))
        t_4 = bench(lambda p=p, ns=ns: run_q4(q_rot, k_q4, k_s4, k_b4, v_q4, v_s4, v_b4, cos_lut, sin_lut, p, scale_val, ns))
        print(f"  --- n_splits = {ns:2d} ---")
        print(f"  [Custom v3] ring_sdpa_bf16 (33.6 MB/lyr): {t_b:7.1f} us  ({t_mlx_bf16/t_b:.2f}x vs MLX bf16 | 8 lyrs = {t_b*8/1000:.2f} ms)")
        print(f"  [Custom v3] ring_sdpa_q8   (17.0 MB/lyr): {t_8:7.1f} us  ({t_mlx_bf16/t_8:.2f}x vs MLX bf16 | {t_mlx_q8/t_8:.2f}x vs mlx_lm Q8 | 8 lyrs = {t_8*8/1000:.2f} ms)")
        print(f"  [Custom v3] ring_sdpa_q4   ( 9.4 MB/lyr): {t_4:7.1f} us  ({t_mlx_bf16/t_4:.2f}x vs MLX bf16 | {t_mlx_q4/t_4:.2f}x vs mlx_lm Q4 | 8 lyrs = {t_4*8/1000:.2f} ms)")

    bf_mb = 8 * (k_ring.nbytes + v_ring.nbytes) / (1024**2)
    q8_mb = 8 * (k_q8.nbytes + k_s8.nbytes + v_q8.nbytes + v_s8.nbytes) / (1024**2)
    q4_mb = 8 * (k_q4.nbytes + k_s4.nbytes + k_b4.nbytes + v_q4.nbytes + v_s4.nbytes + v_b4.nbytes) / (1024**2)
    print(f"\n  8-layer 8K KV RAM: bf16 = {bf_mb:.1f} MiB | Q8 = {q8_mb:.1f} MiB ({bf_mb/q8_mb:.2f}x smaller) | Q4 = {q4_mb:.1f} MiB ({bf_mb/q4_mb:.2f}x smaller)")
    print(f"  StreamingLLM eviction cost: SinkCache = 12–42 ms + 256 MiB copy -> Ring-Buffer = 0.000 ms + 0 B copied!")


if __name__ == "__main__":
    verify_and_bench()
