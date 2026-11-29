"""Phase 1: Low-RAM single-layer Metal kernel hotspot profiler for Qwen3.5-4B-MLX-4bit.

Instantiates ONE layer at a time with exact Qwen3.5-4B dimensions and 4-bit affine
quantization (group_size=64, bfloat16 activations, float32 GDN state), keeping peak
process memory well under ~500 MB (safe on a busy 24 GB MacBook Pro).

Key methodology safeguards:
  - Warms up the M4 Pro GPU P-state before timing so DVFS doesn't skew early ops.
  - Uses true sequential dependency chaining for pipelined multi-step timings (no MLX lazy
    dead-code elimination, and no simultaneous N-way live-buffer explosion).
  - Separates GPU-execution time (pipelined sequential chain) from single-sync latency.
  - Measures both 256 MB cache cap (production) and 64 MB cache cap (pressure mode).
"""

from __future__ import annotations

import gc
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import quantized_scaled_dot_product_attention
from mlx_lm.models.gated_delta import compute_g, gated_delta_kernel, normalize_qk
from mlx_lm.models.qwen3_5 import GatedDeltaNet, TextModelArgs
from mlx_lm.models.qwen3_next import Qwen3NextAttention, Qwen3NextMLP

from core.harness.streaming import SinkCache
from core.monitor import process_bytes


def qwen35_4b_args() -> TextModelArgs:
    return TextModelArgs(
        model_type="qwen3_5_text",
        hidden_size=2560,
        intermediate_size=9216,
        num_hidden_layers=32,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=256,
        rms_norm_eps=1e-6,
        vocab_size=248320,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        tie_word_embeddings=True,
        attention_bias=False,
        full_attention_interval=4,
        max_position_embeddings=262144,
        rope_parameters={
            "type": "default",
            "mrope_section": [11, 11, 10],
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
        },
    )


def warmup_gpu():
    """Pin M4 Pro GPU to active P-state before microbenchmarking."""
    a = mx.random.normal((2048, 2048)).astype(mx.bfloat16)
    mx.eval(a)
    for _ in range(12):
        mx.eval(a @ a)
    del a
    mx.clear_cache()


def quantize_4bit(module: nn.Module) -> nn.Module:
    # Real Qwen3.5-4B-MLX-4bit stores scales/biases & norm weights in bfloat16 (only A_log is f32).
    module.set_dtype(mx.bfloat16)
    if hasattr(module, "A_log"):
        module.A_log = module.A_log.astype(mx.float32)
    nn.quantize(module, group_size=64, bits=4, mode="affine")
    mx.eval(module.parameters())
    return module


def bench_sync_us(fn, warmup: int = 8, iters: int = 40) -> dict:
    """Single-dispatch sync latency (includes command-buffer submit + wait)."""
    for _ in range(warmup):
        mx.eval(fn())
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        mx.eval(fn())
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1e6)
    times.sort()
    return {
        "median_us": round(statistics.median(times), 1),
        "p10_us": round(times[int(0.1 * len(times))], 1),
        "p90_us": round(times[int(0.9 * len(times))], 1),
    }


def bench_chain_us(step_fn, init_state, steps: int = 8, warmup: int = 4, iters: int = 25) -> dict:
    """Sequential chain of `steps` dependent invocations inside ONE mx.eval().

    Accurately models a multi-layer forward pass where each layer feeds the next
    without CPU-GPU sync in between and without blowing up live scratch memory.
    """
    def run_once():
        st = init_state
        for _ in range(steps):
            st = step_fn(st)
        return st

    for _ in range(warmup):
        mx.eval(run_once())
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        mx.eval(run_once())
        t1 = time.perf_counter()
        times.append(((t1 - t0) * 1e6) / steps)
    times.sort()
    return {
        "median_us": round(statistics.median(times), 1),
        "p10_us": round(times[int(0.1 * len(times))], 1),
        "p90_us": round(times[int(0.9 * len(times))], 1),
    }


def make_packed_qlinear(layers: list[nn.QuantizedLinear]):
    """Offline-pack multiple QuantizedLinear layers sharing the same input (zero fp32 temp)."""
    w = mx.concatenate([l["weight"] for l in layers], axis=0)
    scales = mx.concatenate([l["scales"] for l in layers], axis=0)
    biases = mx.concatenate([l["biases"] for l in layers], axis=0)
    mx.eval(w, scales, biases)
    return lambda x: mx.quantized_matmul(
        x, w, scales=scales, biases=biases, transpose=True, group_size=64, bits=4, mode="affine"
    )


def profile_gdn(args: TextModelArgs) -> dict:
    print("\n=== Section A: 1x GatedDeltaNet Layer (24 layers in Qwen3.5-4B) ===")
    gdn = quantize_4bit(GatedDeltaNet(args))
    ln = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
    ln.set_dtype(mx.bfloat16)
    mx.eval(ln.parameters())

    x = mx.random.normal((1, 1, args.hidden_size)).astype(mx.bfloat16)
    conv_state = mx.zeros((1, 3, gdn.conv_dim), dtype=mx.bfloat16)
    ssm_state = mx.zeros((1, gdn.num_v_heads, gdn.head_v_dim, gdn.head_k_dim), dtype=mx.float32)
    mx.eval(x, conv_state, ssm_state)

    packed_in = make_packed_qlinear([gdn.in_proj_qkv, gdn.in_proj_z, gdn.in_proj_b, gdn.in_proj_a])

    # Intermediate activations for isolated sub-op benchmarks
    xn = ln(x)
    qkv = gdn.in_proj_qkv(xn)
    z = gdn.in_proj_z(xn).reshape(1, 1, gdn.num_v_heads, gdn.head_v_dim)
    b = gdn.in_proj_b(xn)
    a = gdn.in_proj_a(xn)
    conv_in = mx.concatenate([conv_state, qkv], axis=1)
    conv_out = nn.silu(gdn.conv1d(conv_in))
    q, k, v = [
        t.reshape(1, 1, h, d)
        for t, h, d in zip(
            mx.split(conv_out, [gdn.key_dim, 2 * gdn.key_dim], -1),
            [gdn.num_k_heads, gdn.num_k_heads, gdn.num_v_heads],
            [gdn.head_k_dim, gdn.head_k_dim, gdn.head_v_dim],
        )
    ]
    qn, kn = normalize_qk(q, k, inv_scale=gdn.head_k_dim**-0.5, eps=1e-6)
    beta = mx.sigmoid(b)
    g = compute_g(gdn.A_log, a, gdn.dt_bias)
    y_ref, st_ref = gated_delta_kernel(qn, kn, v, g, beta, ssm_state, None)
    y_nat, st_nat = mx.fast.gated_delta_update(qn, kn, v, g, beta, ssm_state, None)
    mx.eval(xn, qkv, z, b, a, conv_in, conv_out, qn, kn, v, beta, g, y_ref, st_ref, y_nat, st_nat)

    y_diff = float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_nat.astype(mx.float32))).item())
    st_diff = float(mx.max(mx.abs(st_ref - st_nat)).item())
    print(f"  [Check] mlx_lm packed kernel vs mx.fast.gated_delta_update: max |dy|={y_diff:.2e}, max |dstate|={st_diff:.2e}")

    class _ArrCache:
        def __init__(self, c0, c1):
            self.arrs = [c0, c1]
            self.lengths = None
        def __getitem__(self, i): return self.arrs[i]
        def __setitem__(self, i, v): self.arrs[i] = v
        def advance(self, n): pass

    def step_baseline(st):
        h, cs, ss = st
        c = _ArrCache(cs, ss)
        out = h + gdn(ln(h), None, c)
        return (out, c[0], c[1])

    def step_native_gdn_and_packed_in(st):
        h, cs, ss = st
        hn = ln(h)
        all_in = packed_in(hn)
        qkv_, z_, b_, a_ = mx.split(all_in, [8192, 12288, 12320], axis=-1)
        z_ = z_.reshape(1, 1, gdn.num_v_heads, gdn.head_v_dim)
        ci = mx.concatenate([cs, qkv_], axis=1)
        cs_next = mx.contiguous(ci[:, -3:, :])
        co = nn.silu(gdn.conv1d(ci))
        q_, k_, v_ = [
            t.reshape(1, 1, hh, dd)
            for t, hh, dd in zip(
                mx.split(co, [gdn.key_dim, 2 * gdn.key_dim], -1),
                [gdn.num_k_heads, gdn.num_k_heads, gdn.num_v_heads],
                [gdn.head_k_dim, gdn.head_k_dim, gdn.head_v_dim],
            )
        ]
        q_, k_ = normalize_qk(q_, k_, inv_scale=gdn.head_k_dim**-0.5, eps=1e-6)
        g_ = compute_g(gdn.A_log, a_, gdn.dt_bias)
        beta_ = mx.sigmoid(b_)
        out_, ss_next = mx.fast.gated_delta_update(q_, k_, v_, g_, beta_, ss, None)
        out_ = gdn.norm(out_, z_)
        return (h + gdn.out_proj(out_.reshape(1, 1, -1)), cs_next, ss_next)

    # Sequential micro-benchmarks (true chained GPU cost per op, 8 steps per eval)
    sub = {
        "input_rms_norm": bench_chain_us(lambda h: ln(h), x, steps=16),
        "4x_separate_in_proj": bench_chain_us(
            lambda h: (
                gdn.in_proj_qkv(h),
                gdn.in_proj_z(h),
                gdn.in_proj_b(h),
                gdn.in_proj_a(h),
            )[0][..., :2560],  # light slice to preserve dep without adding work
            xn,
            steps=8,
        ),
        "1x_packed_in_proj": bench_chain_us(lambda h: packed_in(h)[..., :2560], xn, steps=8),
        "conv_concat_copy_conv1d_silu": bench_chain_us(
            lambda cs: (
                mx.contiguous(mx.concatenate([cs, qkv], axis=1)[:, -3:, :]),
                nn.silu(gdn.conv1d(mx.concatenate([cs, qkv], axis=1))),
            )[0],
            conv_state,
            steps=16,
        ),
        "normalize_qk": bench_chain_us(
            lambda qk: normalize_qk(qk[0], qk[1], inv_scale=gdn.head_k_dim**-0.5, eps=1e-6),
            (q, k),
            steps=16,
        ),
        "compute_g_and_beta": bench_chain_us(
            lambda ab: (compute_g(gdn.A_log, ab[0], gdn.dt_bias), mx.sigmoid(ab[1])),
            (a, b),
            steps=16,
        ),
        "recurrence_mlx_lm_packed_kernel": bench_chain_us(
            lambda ss: gated_delta_kernel(qn, kn, v, g, beta, ss, None)[1],
            ssm_state,
            steps=12,
        ),
        "recurrence_mlx_native_fast_gdn": bench_chain_us(
            lambda ss: mx.fast.gated_delta_update(qn, kn, v, g, beta, ss, None)[1],
            ssm_state,
            steps=12,
        ),
        "rms_norm_gated": bench_chain_us(lambda yy: gdn.norm(yy, z), y_ref, steps=16),
        "out_proj": bench_chain_us(lambda h: gdn.out_proj(h).repeat(1, axis=-1) if False else gdn.out_proj(mx.concatenate([h, h[..., :1536]], axis=-1)), x, steps=8),
    }
    # Clean single-sync out_proj too (no concat overhead)
    y_flat = y_ref.reshape(1, 1, -1)
    mx.eval(y_flat)
    sub["out_proj"] = bench_sync_us(lambda: gdn.out_proj(y_flat))
    sub["4x_separate_in_proj_sync"] = bench_sync_us(
        lambda: (gdn.in_proj_qkv(xn), gdn.in_proj_z(xn), gdn.in_proj_b(xn), gdn.in_proj_a(xn))
    )
    sub["1x_packed_in_proj_sync"] = bench_sync_us(lambda: packed_in(xn))

    full_base = bench_chain_us(step_baseline, (x, conv_state, ssm_state), steps=8)
    full_opt = bench_chain_us(step_native_gdn_and_packed_in, (x, conv_state, ssm_state), steps=8)

    for k_name, v_val in sub.items():
        print(f"  {k_name:36s}: {v_val['median_us']:7.1f} us")
    print(f"  -> Full GDN layer (baseline 8-chain): {full_base['median_us']:7.1f} us")
    print(f"  -> Full GDN (packed_in + fast.gdn)  : {full_opt['median_us']:7.1f} us ({full_base['median_us']/full_opt['median_us']:.2f}x)")

    res = {
        "full_layer_chain_8x": full_base,
        "full_layer_packed_native_chain_8x": full_opt,
        "sub_ops": sub,
        "native_vs_mlxlm_max_diff": {"y": y_diff, "state": st_diff},
    }
    del gdn, packed_in, ln, x, conv_state, ssm_state
    gc.collect()
    mx.clear_cache()
    return res


def profile_full_attn(args: TextModelArgs) -> dict:
    print("\n=== Section B: 1x FullAttention Layer (8 layers in Qwen3.5-4B) ===")
    attn = quantize_4bit(Qwen3NextAttention(args))
    ln = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
    ln.set_dtype(mx.bfloat16)
    mx.eval(ln.parameters())
    packed_qkv = make_packed_qlinear([attn.q_proj, attn.k_proj, attn.v_proj])

    x = mx.random.normal((1, 1, args.hidden_size)).astype(mx.bfloat16)
    xn = ln(x)
    q_raw = attn.q_proj(xn)
    q_s, gate = mx.split(q_raw.reshape(1, 1, 16, -1), 2, axis=-1)
    gate = gate.reshape(1, 1, -1)
    k_raw = attn.k_proj(xn)
    v_raw = attn.v_proj(xn)
    q_n = attn.q_norm(q_s).transpose(0, 2, 1, 3)
    k_n = attn.k_norm(k_raw.reshape(1, 1, 4, 256)).transpose(0, 2, 1, 3)
    v_n = v_raw.reshape(1, 1, 4, 256).transpose(0, 2, 1, 3)
    q_r = attn.rope(q_n, offset=8191)
    k_r = attn.rope(k_n, offset=8191)
    mx.eval(x, xn, q_raw, q_s, gate, k_raw, v_raw, q_n, k_n, v_n, q_r, k_r)

    k_2k = mx.random.normal((1, 4, 2048, 256)).astype(mx.bfloat16)
    v_2k = mx.random.normal((1, 4, 2048, 256)).astype(mx.bfloat16)
    k_8k = mx.random.normal((1, 4, 8192, 256)).astype(mx.bfloat16)
    v_8k = mx.random.normal((1, 4, 8192, 256)).astype(mx.bfloat16)
    mx.eval(k_2k, v_2k, k_8k, v_8k)

    qk8_8k, qv8_8k = mx.quantize(k_8k, 64, 8), mx.quantize(v_8k, 64, 8)
    qk4_8k, qv4_8k = mx.quantize(k_8k, 64, 4), mx.quantize(v_8k, 64, 4)
    mx.eval(qk8_8k, qv8_8k, qk4_8k, qv4_8k)

    # SinkCache eviction test at 8192 budget (1 layer = 32 MiB)
    sc = SinkCache(keep=11, size=8192, rope=attn.rope)
    def sink_evict_once():
        sc.keys = k_8k
        sc.values = v_8k
        sc.offset = 8192
        sc.evict_for_space(256)
        return sc.keys, sc.values

    # Full layer step (read-only KV so 8-step chain doesn't allocate 8x 32 MB copies!)
    class _ReadOnlyCache:
        def __init__(self, kk, vv):
            self.keys, self.values = kk, vv
            self.offset = kk.shape[2] - 1
        def update_and_fetch(self, k_new, v_new):
            return self.keys, self.values

    ro2 = _ReadOnlyCache(k_2k, v_2k)
    ro8 = _ReadOnlyCache(k_8k, v_8k)
    attn_out_dummy = mx.random.normal((1, 1, 4096)).astype(mx.bfloat16)
    mx.eval(attn_out_dummy)

    sub = {
        "3x_separate_qkv_proj_sync": bench_sync_us(lambda: (attn.q_proj(xn), attn.k_proj(xn), attn.v_proj(xn))),
        "1x_packed_qkv_proj_sync": bench_sync_us(lambda: packed_qkv(xn)),
        "q_norm_k_norm_rope_chain": bench_chain_us(
            lambda qk: (
                attn.rope(attn.q_norm(qk[0]).transpose(0, 2, 1, 3), offset=8191).transpose(0, 2, 1, 3),
                attn.rope(attn.k_norm(qk[1]).transpose(0, 2, 1, 3), offset=8191).transpose(0, 2, 1, 3),
            ),
            (q_s, k_raw.reshape(1, 1, 4, 256)),
            steps=16,
        ),
        "sdpa_vector_bf16_2k": bench_sync_us(
            lambda: mx.fast.scaled_dot_product_attention(q_r, k_2k, v_2k, scale=attn.scale, mask=None)
        ),
        "sdpa_vector_bf16_8k": bench_sync_us(
            lambda: mx.fast.scaled_dot_product_attention(q_r, k_8k, v_8k, scale=attn.scale, mask=None)
        ),
        "sdpa_mlxlm_q8_unfused_8k": bench_sync_us(
            lambda: quantized_scaled_dot_product_attention(q_r, qk8_8k, qv8_8k, scale=attn.scale, mask=None, group_size=64, bits=8)
        ),
        "sdpa_mlxlm_q4_unfused_8k": bench_sync_us(
            lambda: quantized_scaled_dot_product_attention(q_r, qk4_8k, qv4_8k, scale=attn.scale, mask=None, group_size=64, bits=4)
        ),
        "sigmoid_gate_and_o_proj_sync": bench_sync_us(
            lambda: attn.o_proj(attn_out_dummy * mx.sigmoid(gate))
        ),
    }

    full_2k = bench_chain_us(lambda h: h + attn(ln(h), None, ro2), x, steps=8)
    full_8k = bench_chain_us(lambda h: h + attn(ln(h), None, ro8), x, steps=8)
    evict_1l = bench_sync_us(sink_evict_once, warmup=3, iters=15)

    for k_name, v_val in sub.items():
        print(f"  {k_name:36s}: {v_val['median_us']:7.1f} us")
    print(f"  -> Full Attn layer @ 2K (8-chain)   : {full_2k['median_us']:7.1f} us")
    print(f"  -> Full Attn layer @ 8K (8-chain)   : {full_8k['median_us']:7.1f} us")
    print(f"  -> SinkCache evict_for_space (1 lyr): {evict_1l['median_us']:7.1f} us (x8 layers = {evict_1l['median_us']*8/1000:.2f} ms)")

    res = {
        "full_layer_2k_chain_8x": full_2k,
        "full_layer_8k_chain_8x": full_8k,
        "sink_evict_256_1layer_8k": evict_1l,
        "sub_ops": sub,
    }
    del attn, packed_qkv, ln, k_2k, v_2k, k_8k, v_8k, qk8_8k, qv8_8k, qk4_8k, qv4_8k, sc
    gc.collect()
    mx.clear_cache()
    return res


def profile_mlp(args: TextModelArgs) -> dict:
    print("\n=== Section C: 1x SwiGLU MLP Layer (32 layers in Qwen3.5-4B) ===")
    mlp = quantize_4bit(Qwen3NextMLP(args.hidden_size, args.intermediate_size))
    ln = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
    ln.set_dtype(mx.bfloat16)
    mx.eval(ln.parameters())
    packed_gu = make_packed_qlinear([mlp.gate_proj, mlp.up_proj])

    x = mx.random.normal((1, 1, args.hidden_size)).astype(mx.bfloat16)
    xn = ln(x)
    g_out = mlp.gate_proj(xn)
    u_out = mlp.up_proj(xn)
    mx.eval(x, xn, g_out, u_out)

    def packed_mlp(h):
        hn = ln(h)
        gu = packed_gu(hn)
        g_, u_ = mx.split(gu, 2, axis=-1)
        return h + mlp.down_proj(nn.silu(g_) * u_)

    sub = {
        "post_attn_rms_norm_chain": bench_chain_us(lambda h: ln(h), x, steps=16),
        "2x_separate_gate_up_sync": bench_sync_us(lambda: (mlp.gate_proj(xn), mlp.up_proj(xn))),
        "1x_packed_gate_up_sync": bench_sync_us(lambda: packed_gu(xn)),
        "swiglu_act_chain": bench_chain_us(lambda g_: nn.silu(g_) * u_out, g_out, steps=16),
        "down_proj_sync": bench_sync_us(lambda: mlp.down_proj(g_out)),
    }
    full_sep = bench_chain_us(lambda h: h + mlp(ln(h)), x, steps=8)
    full_pack = bench_chain_us(packed_mlp, x, steps=8)

    for k_name, v_val in sub.items():
        print(f"  {k_name:36s}: {v_val['median_us']:7.1f} us")
    print(f"  -> Full MLP (separate, 8-chain)     : {full_sep['median_us']:7.1f} us")
    print(f"  -> Full MLP (packed gate/up 8-chain): {full_pack['median_us']:7.1f} us ({full_sep['median_us']/full_pack['median_us']:.2f}x)")

    res = {
        "full_mlp_chain_8x": full_sep,
        "packed_gu_mlp_chain_8x": full_pack,
        "sub_ops": sub,
    }
    del mlp, packed_gu, ln, x, xn, g_out, u_out
    gc.collect()
    mx.clear_cache()
    return res


def profile_lm_head(args: TextModelArgs) -> dict:
    print("\n=== Section D: Tied LM Head (2560 -> 248,320, 4-bit = 357.6 MB) ===")
    w = mx.zeros((args.vocab_size, args.hidden_size // 8), dtype=mx.uint32)
    scales = mx.ones((args.vocab_size, args.hidden_size // 64), dtype=mx.bfloat16)
    biases = mx.zeros((args.vocab_size, args.hidden_size // 64), dtype=mx.bfloat16)
    x = mx.random.normal((1, 1, args.hidden_size)).astype(mx.bfloat16)
    mx.eval(w, scales, biases, x)

    res = {
        "lm_head_sync": bench_sync_us(
            lambda: mx.quantized_matmul(x, w, scales=scales, biases=biases, transpose=True, group_size=64, bits=4, mode="affine"),
            warmup=5,
            iters=25,
        )
    }
    bw = 357.6e6 / res["lm_head_sync"]["median_us"] / 1e3
    print(f"  lm_head (357.6 MB)                  : {res['lm_head_sync']['median_us']:7.1f} us (eff BW = {bw:.1f} GB/s)")
    del w, scales, biases, x
    gc.collect()
    mx.clear_cache()
    return res


def main():
    mx.set_cache_limit(256 << 20)
    args = qwen35_4b_args()
    print(f"Device: {mx.device_info()['device_name']} ({mx.device_info()['architecture']}), MLX {mx.__version__}")
    warmup_gpu()
    print(f"Initial process footprint: {process_bytes() / (1024**2):.1f} MB")

    gdn = profile_gdn(args)
    attn = profile_full_attn(args)
    mlp = profile_mlp(args)
    lm_head = profile_lm_head(args)

    t_gdn = 24 * gdn["full_layer_chain_8x"]["median_us"] / 1000.0
    t_gdn_opt = 24 * gdn["full_layer_packed_native_chain_8x"]["median_us"] / 1000.0
    t_attn_2k = 8 * attn["full_layer_2k_chain_8x"]["median_us"] / 1000.0
    t_attn_8k = 8 * attn["full_layer_8k_chain_8x"]["median_us"] / 1000.0
    t_mlp = 32 * mlp["full_mlp_chain_8x"]["median_us"] / 1000.0
    t_mlp_opt = 32 * mlp["packed_gu_mlp_chain_8x"]["median_us"] / 1000.0
    t_lm = lm_head["lm_head_sync"]["median_us"] / 1000.0

    t_2k = t_gdn + t_attn_2k + t_mlp + t_lm
    t_8k = t_gdn + t_attn_8k + t_mlp + t_lm

    print("\n=== Projected 32-Layer Decode Breakdown (Sequential Chained Sum @ 8K ctx) ===")
    print(f"  24x GatedDeltaNet : {t_gdn:6.2f} ms ({100*t_gdn/t_8k:4.1f}%)  [w/ packed+native: {t_gdn_opt:.2f} ms]")
    print(f"   8x FullAttention : {t_attn_8k:6.2f} ms ({100*t_attn_8k/t_8k:4.1f}%)  [@ 2K: {t_attn_2k:.2f} ms]")
    print(f"  32x SwiGLU MLP    : {t_mlp:6.2f} ms ({100*t_mlp/t_8k:4.1f}%)  [w/ packed g/u:    {t_mlp_opt:.2f} ms]")
    print(f"   1x LM Head       : {t_lm:6.2f} ms ({100*t_lm/t_8k:4.1f}%)")
    print(f"  SUM @ 2K ctx      : {t_2k:6.2f} ms ({1000/t_2k:5.1f} tok/s; measured real 2K: 15.1 ms / 66.4 tok/s)")
    print(f"  SUM @ 8K ctx      : {t_8k:6.2f} ms ({1000/t_8k:5.1f} tok/s; measured real 8K: 16.1 ms / 61.9 tok/s)")

    out_dir = Path("experiments/metal_kernels/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase1_op_profile.json"
    out_path.write_text(
        json.dumps(
            {
                "device": mx.device_info(),
                "mlx_version": mx.__version__,
                "gdn": gdn,
                "full_attn": attn,
                "mlp": mlp,
                "lm_head": lm_head,
                "projected_ms": {
                    "gdn_24x": round(t_gdn, 3),
                    "gdn_24x_packed_native": round(t_gdn_opt, 3),
                    "attn_8x_2k": round(t_attn_2k, 3),
                    "attn_8x_8k": round(t_attn_8k, 3),
                    "mlp_32x": round(t_mlp, 3),
                    "mlp_32x_packed": round(t_mlp_opt, 3),
                    "lm_head": round(t_lm, 3),
                    "sum_2k_ms": round(t_2k, 3),
                    "sum_8k_ms": round(t_8k, 3),
                },
            },
            indent=2,
        )
    )
    print(f"\nSaved raw results to {out_path}")


if __name__ == "__main__":
    main()
