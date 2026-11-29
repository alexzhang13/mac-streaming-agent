"""Phase 2, Kernel #2: Fused Gated DeltaNet Decode Kernels in Metal (24 of 32 layers in Qwen3.5-4B).

Replaces ~13 separate MLX dispatches per GDN layer (~312 dispatches/token across 24 layers!)
with TWO fused Metal kernels + 1 packed input projection + 1 output projection:

  1. `fused_gdn_prep`:
       Fuses `conv_state concat` + `conv_state shift` + `depthwise Conv1d(k=4)` + `SiLU`
       + `L2 normalize_qk` (with `inv_scale = 128**-0.5`) + `beta = sigmoid(b)`
       + `g = exp(-exp(A_log) * softplus(a + dt_bias))` into ONE Metal dispatch!
       - Grid: 64 simdgroups (16 Q heads + 16 K heads + 32 V heads = 64 x 128 = 8,192 channels)
       - Each 32-lane simdgroup owns one 128-dim head (4 elements/lane), keeping conv_out
         completely in registers for Q/K L2-normalization via `simd_sum`.

  2. `fused_gdn_step_norm_gated`:
       Fuses the Gated DeltaNet recurrence (single decode token `T=1`, `Hk=16, Hv=32, Dk=Dv=128`)
       DIRECTLY with `Qwen3NextRMSNormGated(out, z, norm_weight)` into ONE Metal dispatch!
       - Each threadgroup owns ONE value head `hv` (4 simdgroups = 128 threads, 1 thread per
         row `dv`? No: 4 lanes/row x 8 rows/simdgroup x 4 simdgroups = 32 rows? Even better:
         8 simdgroups = 256 threads -> 2 lanes/row x 128 rows = full head in 1 threadgroup,
         so all 128 `y[dv]` values live in threadgroup SRAM (512 bytes) for instant RMSNorm +
         `silu(z)` gating with zero intermediate DRAM round-trip!)
       - Also benchmarks `float32` state (49.1 MiB / 98.2 MiB/tok bus traffic) vs `float16`
         state storage with `float32` register math (24.5 MiB / 49.1 MiB/tok bus traffic!).
"""

from __future__ import annotations

import statistics
import time

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen3_5 import GatedDeltaNet, TextModelArgs


# ---------------------------------------------------------------------------
# Kernel 2A: Fused conv1d(k=4) + conv_state shift + SiLU + normalize_qk + beta/g
# Inputs:
#   qkv_new:   [8192] bfloat16         (raw output of in_proj_qkv for T=1)
#   conv_st:   [3, 8192] bfloat16      (previous 3 timesteps)
#   conv_w:    [8192, 4] bfloat16      (depthwise conv1d weights, sanitized [C, 4, 1])
#   a_in:      [32] bfloat16
#   b_in:      [32] bfloat16
#   A_log:     [32] float32
#   dt_bias:   [32] bfloat16
# Outputs:
#   q_out:     [1, 1, 16, 128] bfloat16
#   k_out:     [1, 1, 16, 128] bfloat16
#   v_out:     [1, 1, 32, 128] bfloat16
#   conv_next: [1, 3, 8192] bfloat16
#   g_out:     [1, 1, 32] float32
#   beta_out:  [1, 1, 32] bfloat16
# ---------------------------------------------------------------------------
_FUSED_GDN_PREP_SRC = r"""
    constexpr int C = 8192;
    constexpr int D = 128;
    constexpr float INV_SCALE = 0.08838834764831845f; // 128^-0.5
    constexpr float INV_SCALE_SQ = 0.0078125f;        // 1 / 128
    constexpr float RMS_EPS = 1e-6f * INV_SCALE_SQ;   // matches normalize_qk()

    uint lane = thread_position_in_threadgroup.x; // 0..31
    uint head = thread_position_in_grid.y;        // 0..63 (0..15=Q, 16..31=K, 32..63=V)

    uint base_c = head * D + lane * 4;

    // Load 4 elements from conv_st[0..2] and qkv_new
    float4 s0 = float4(*(const device bfloat4*)(conv_st + 0 * C + base_c));
    float4 s1 = float4(*(const device bfloat4*)(conv_st + 1 * C + base_c));
    float4 s2 = float4(*(const device bfloat4*)(conv_st + 2 * C + base_c));
    float4 s3 = float4(*(const device bfloat4*)(qkv_new + base_c));

    // Write shifted conv_state_next: [s1, s2, s3]
    *(device bfloat4*)(conv_next + 0 * C + base_c) = bfloat4(s1);
    *(device bfloat4*)(conv_next + 1 * C + base_c) = bfloat4(s2);
    *(device bfloat4*)(conv_next + 2 * C + base_c) = bfloat4(s3);

    // Depthwise Conv1d (k=4): conv_w layout is [8192, 4] bfloat16
    float4 acc;
    for (int i = 0; i < 4; ++i) {
        const device bfloat16_t* wp = conv_w + (base_c + i) * 4;
        bfloat4 w = *(const device bfloat4*)(wp);
        acc[i] = s0[i] * float(w[0]) + s1[i] * float(w[1]) + s2[i] * float(w[2]) + s3[i] * float(w[3]);
    }

    // SiLU(x) = x / (1 + exp(-x))
    float4 y = acc / (1.0f + metal::exp(-acc));

    if (head < 32) {
        // Q (head 0..15) or K (head 16..31): L2 normalize via rms_norm + inv_scale
        float ss = simd_sum(dot(y, y));
        float rrms = metal::rsqrt(ss * (1.0f / 128.0f) + RMS_EPS);
        float mult = (head < 16) ? (INV_SCALE_SQ * rrms) : (INV_SCALE * rrms);
        bfloat4 out4 = bfloat4(y * mult);
        if (head < 16) {
            *(device bfloat4*)(q_out + head * D + lane * 4) = out4;
        } else {
            *(device bfloat4*)(k_out + (head - 16) * D + lane * 4) = out4;
        }
    } else {
        // V (head 32..63): write directly
        *(device bfloat4*)(v_out + (head - 32) * D + lane * 4) = bfloat4(y);
    }

    // Head 0 piggybacks computing g[0..31] and beta[0..31] (32 lanes = 32 V-heads!)
    if (head == 0) {
        float av = float(a_in[lane]) + float(dt_bias[lane]);
        // Numerically stable softplus(x) = x > 20 ? x : log(1 + exp(x))
        float sp = (av > 20.0f) ? av : metal::log(1.0f + metal::exp(av));
        float g_val = metal::exp(-metal::exp(A_log[lane]) * sp);
        g_out[lane] = g_val;

        float bv = float(b_in[lane]);
        beta_out[lane] = bfloat16_t(1.0f / (1.0f + metal::exp(-bv)));
    }
"""

# ---------------------------------------------------------------------------
# Kernel 2B: Fused GDN single-token recurrence + RMSNormGated(out, z, norm_w)
# Template: StT = float32 or float16 (tests 2x smaller state RAM & bus traffic!)
# Grid: 1 threadgroup per value head `hv` (32 threadgroups total):
#   - threadgroup = (32, 8, 1) = 256 threads = 8 simdgroups per head
#   - Each simdgroup handles 16 rows of Dv=128 (4 lanes/row -> 8 rows per pass x 2 passes = 16 rows)
#   - All 128 output values y_shared[128] land in threadgroup SRAM -> 1 barrier ->
#     exact RMSNorm + precise_swiglu(y, z) written directly as [1, 1, 4096] bf16 for out_proj!
# ---------------------------------------------------------------------------
_FUSED_GDN_STEP_NORM_SRC = r"""
    constexpr int Dk = 128;
    constexpr int Dv = 128;
    constexpr int Hv = 32;
    constexpr int Hk = 16;
    constexpr int LANES_PER_ROW = 4;
    constexpr int ROWS_PER_SG = 8;      // 32 / 4
    constexpr int VALS_PER_LANE = 32;   // 128 / 4
    constexpr float EPS = 1e-6f;

    uint lane = thread_position_in_threadgroup.x; // 0..31
    uint sg   = thread_position_in_threadgroup.y; // 0..7 (8 simdgroups per head)
    uint hv   = thread_position_in_grid.z;        // 0..31
    uint hk   = hv >> 1;                          // Hv / Hk = 2

    uint row_in_sg = lane >> 2;                   // 0..7
    uint lane_in_row = lane & 3;                  // 0..3
    uint k_off = lane_in_row * VALS_PER_LANE;     // 0, 32, 64, 96

    // Shared buffer for all 128 y[dv] elements of this value head (512 bytes)
    threadgroup float y_shared[Dv];
    threadgroup float sg_sq[8];

    // Load this lane's 32-element slice of q and k into registers ONCE (reused across 2 row passes!)
    const device bfloat16_t* qp = q_in + hk * Dk + k_off;
    const device bfloat16_t* kp = k_in + hk * Dk + k_off;
    float q_reg[VALS_PER_LANE];
    float k_reg[VALS_PER_LANE];
    for (int i = 0; i < VALS_PER_LANE; i += 4) {
        float4 qv = float4(*(const device bfloat4*)(qp + i));
        float4 kv = float4(*(const device bfloat4*)(kp + i));
        q_reg[i]   = qv[0]; q_reg[i+1] = qv[1]; q_reg[i+2] = qv[2]; q_reg[i+3] = qv[3];
        k_reg[i]   = kv[0]; k_reg[i+1] = kv[1]; k_reg[i+2] = kv[2]; k_reg[i+3] = kv[3];
    }

    float gt = g_in[hv];
    float bt = float(beta_in[hv]);
    const device bfloat16_t* vp = v_in + hv * Dv;

    // 8 simdgroups x 8 rows/pass x 2 passes = all 128 rows of Dv!
    for (int pass = 0; pass < 2; ++pass) {
        uint dv = (pass * 64) + sg * ROWS_PER_SG + row_in_sg;
        size_t st_off = (size_t(hv) * Dv + dv) * Dk + k_off;
        const device StT* ist = state_in + st_off;
        device StT* ost = state_out + st_off;

        float st[VALS_PER_LANE];
        float kv_mem = 0.0f;
        for (int i = 0; i < VALS_PER_LANE; ++i) {
            float s = static_cast<float>(ist[i]) * gt;
            st[i] = s;
            kv_mem = fma(s, k_reg[i], kv_mem);
        }
        kv_mem += simd_shuffle_xor(kv_mem, 1);
        kv_mem += simd_shuffle_xor(kv_mem, 2);

        float delta = (float(vp[dv]) - kv_mem) * bt;

        float out_v = 0.0f;
        for (int i = 0; i < VALS_PER_LANE; ++i) {
            float s = fma(k_reg[i], delta, st[i]);
            ost[i] = static_cast<StT>(s);
            out_v = fma(s, q_reg[i], out_v);
        }
        out_v += simd_shuffle_xor(out_v, 1);
        out_v += simd_shuffle_xor(out_v, 2);

        if (lane_in_row == 0) {
            // Round through bfloat16 like stock mlx_lm before RMSNorm? Keep f32 for even cleaner precision!
            y_shared[dv] = out_v;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fused RMSNormGated(y_shared, z[hv], norm_w):
    // First 4 simdgroups (sg 0..3, 128 threads total) each take 1 element dv = sg*32 + lane!
    if (sg < 4) {
        uint dv = sg * 32 + lane;
        float yv = y_shared[dv];
        float ss = simd_sum(yv * yv);
        if (lane == 0) {
            sg_sq[sg] = ss;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 4) {
        uint dv = sg * 32 + lane;
        float total_sq = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3];
        float rrms = metal::rsqrt(total_sq * (1.0f / 128.0f) + EPS);
        float normed = y_shared[dv] * rrms * float(norm_w[dv]);
        float zv = float(z_in[hv * Dv + dv]);
        float silu_z = zv / (1.0f + metal::exp(-zv));
        out_gated[hv * Dv + dv] = bfloat16_t(normed * silu_z);
    }
"""

_k_gdn_prep = mx.fast.metal_kernel(
    name="fused_gdn_prep_qwen35",
    input_names=["qkv_new", "conv_st", "conv_w", "a_in", "b_in", "A_log", "dt_bias"],
    output_names=["q_out", "k_out", "v_out", "conv_next", "g_out", "beta_out"],
    source=_FUSED_GDN_PREP_SRC,
)

_k_gdn_step_norm = mx.fast.metal_kernel(
    name="fused_gdn_step_norm_qwen35",
    input_names=["q_in", "k_in", "v_in", "g_in", "beta_in", "state_in", "z_in", "norm_w"],
    output_names=["out_gated", "state_out"],
    source=_FUSED_GDN_STEP_NORM_SRC,
)


def run_fused_gdn_core(qkv, z, a, b, conv_st, conv_w, A_log, dt_bias, ssm_st, norm_w, state_dtype=mx.float32):
    q, k, v, conv_next, g, beta = _k_gdn_prep(
        inputs=[qkv, conv_st, conv_w, a, b, A_log, dt_bias],
        grid=(32, 64, 1),
        threadgroup=(32, 4, 1),
        output_shapes=[
            (1, 1, 16, 128),
            (1, 1, 16, 128),
            (1, 1, 32, 128),
            (1, 3, 8192),
            (1, 1, 32),
            (1, 1, 32),
        ],
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16, mx.bfloat16, mx.float32, mx.bfloat16],
    )
    out_gated, st_next = _k_gdn_step_norm(
        inputs=[q, k, v, g, beta, ssm_st, z, norm_w],
        template=[("StT", state_dtype)],
        grid=(32, 8, 32),
        threadgroup=(32, 8, 1),
        output_shapes=[(1, 1, 4096), ssm_st.shape],
        output_dtypes=[mx.bfloat16, state_dtype],
    )
    return out_gated, conv_next, st_next


def verify_and_bench():
    mx.set_cache_limit(256 << 20)
    args = TextModelArgs(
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
    )
    gdn = GatedDeltaNet(args)
    gdn.set_dtype(mx.bfloat16)
    gdn.A_log = gdn.A_log.astype(mx.float32)
    nn.quantize(gdn, group_size=64, bits=4, mode="affine")
    mx.eval(gdn.parameters())

    # Offline-packed 4->1 input projection
    w_in = mx.concatenate([gdn.in_proj_qkv["weight"], gdn.in_proj_z["weight"], gdn.in_proj_b["weight"], gdn.in_proj_a["weight"]], axis=0)
    s_in = mx.concatenate([gdn.in_proj_qkv["scales"], gdn.in_proj_z["scales"], gdn.in_proj_b["scales"], gdn.in_proj_a["scales"]], axis=0)
    b_in = mx.concatenate([gdn.in_proj_qkv["biases"], gdn.in_proj_z["biases"], gdn.in_proj_b["biases"], gdn.in_proj_a["biases"]], axis=0)
    conv_w_flat = mx.contiguous(gdn.conv1d.weight.squeeze(-1))  # [8192, 4] bf16
    norm_w = gdn.norm.weight
    mx.eval(w_in, s_in, b_in, conv_w_flat, norm_w)

    x = mx.random.normal((1, 1, 2560)).astype(mx.bfloat16)
    conv_st = mx.random.normal((1, 3, 8192)).astype(mx.bfloat16) * 0.1
    ssm_st_f32 = mx.random.normal((1, 32, 128, 128)).astype(mx.float32) * 0.05
    ssm_st_f16 = ssm_st_f32.astype(mx.float16)
    mx.eval(x, conv_st, ssm_st_f32, ssm_st_f16)

    # Stock mlx_lm forward
    class _Cache:
        def __init__(self, c0, c1):
            self.arrs = [c0, c1]
            self.lengths = None
        def __getitem__(self, i): return self.arrs[i]
        def __setitem__(self, i, v): self.arrs[i] = v
        def advance(self, n): pass

    c_ref = _Cache(conv_st, ssm_st_f32)
    y_ref = gdn(x, None, c_ref)
    mx.eval(y_ref, c_ref[0], c_ref[1])

    # Custom fused forward (f32 state and f16 state)
    def fused_gdn_layer(h, cs, ss, st_dtype=mx.float32):
        all_in = mx.quantized_matmul(h, w_in, scales=s_in, biases=b_in, transpose=True, group_size=64, bits=4, mode="affine")
        qkv, z, b, a = mx.split(all_in, [8192, 12288, 12320], axis=-1)
        out_gated, cs_next, ss_next = run_fused_gdn_core(
            qkv, z, a, b, cs, conv_w_flat, gdn.A_log, gdn.dt_bias, ss, norm_w, state_dtype=st_dtype
        )
        return gdn.out_proj(out_gated), cs_next, ss_next

    y_f32, cs_f32, ss_f32 = fused_gdn_layer(x, conv_st, ssm_st_f32, mx.float32)
    y_f16, cs_f16, ss_f16 = fused_gdn_layer(x, conv_st, ssm_st_f16, mx.float16)
    mx.eval(y_f32, cs_f32, ss_f32, y_f16, cs_f16, ss_f16)

    print("=== 1. Full GatedDeltaNet Layer Numerical Verification ===")
    for label, y_t, cs_t, ss_t in [
        ("Custom Fused GDN (fp32 state)", y_f32, cs_f32, ss_f32),
        ("Custom Fused GDN (fp16 state)", y_f16, cs_f16, ss_f16.astype(mx.float32)),
    ]:
        dy = mx.abs(y_ref.astype(mx.float32) - y_t.astype(mx.float32))
        dcs = mx.abs(c_ref[0].astype(mx.float32) - cs_t.astype(mx.float32))
        dss = mx.abs(c_ref[1] - ss_t)
        print(
            f"  {label}:\n"
            f"    out   max_err={float(mx.max(dy)):.5f}, mean_err={float(mx.mean(dy)):.6f}\n"
            f"    conv  max_err={float(mx.max(dcs)):.5f}\n"
            f"    state max_err={float(mx.max(dss)):.5f}, mean_err={float(mx.mean(dss)):.6f}"
        )

    print("\n=== 2. Full GatedDeltaNet Layer Speed Benchmark (24 layers in Qwen3.5-4B) ===")
    # 12-step sequential chain (half of the 24 GDN layers inside one command buffer)
    def bench_chain(step_fn, init_st, steps=12, iters=30):
        def run():
            st = init_st
            for _ in range(steps):
                st = step_fn(st)
            return st
        for _ in range(6):
            mx.eval(run())
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            mx.eval(run())
            ts.append((time.perf_counter() - t0) * 1e6 / steps)
        return statistics.median(ts)

    def stock_step(st):
        h, cs, ss = st
        c = _Cache(cs, ss)
        out = h + gdn(h, None, c)
        return (out, c[0], c[1])

    def fused_f32_step(st):
        h, cs, ss = st
        out, cs_n, ss_n = fused_gdn_layer(h, cs, ss, mx.float32)
        return (h + out, cs_n, ss_n)

    def fused_f16_step(st):
        h, cs, ss = st
        out, cs_n, ss_n = fused_gdn_layer(h, cs, ss, mx.float16)
        return (h + out, cs_n, ss_n)

    # Also compare JUST the non-GEMV core (excluding in_proj and out_proj)
    qkv_0 = gdn.in_proj_qkv(x)
    z_0 = gdn.in_proj_z(x)
    b_0 = gdn.in_proj_b(x)
    a_0 = gdn.in_proj_a(x)
    mx.eval(qkv_0, z_0, b_0, a_0)

    t_stock = bench_chain(stock_step, (x, conv_st, ssm_st_f32))
    t_f32 = bench_chain(fused_f32_step, (x, conv_st, ssm_st_f32))
    t_f16 = bench_chain(fused_f16_step, (x, conv_st, ssm_st_f16))

    print(f"  [Baseline] Stock mlx_lm GatedDeltaNet (fp32 state) : {t_stock:7.1f} us/lyr  (x24 = {t_stock*24/1000:5.2f} ms | 1.00x)")
    print(f"  [Custom]   Fused GDN (packed in + 2 Metal, fp32)   : {t_f32:7.1f} us/lyr  (x24 = {t_f32*24/1000:5.2f} ms | {t_stock/t_f32:.2f}x faster!)")
    print(f"  [Custom]   Fused GDN (packed in + 2 Metal, fp16)   : {t_f16:7.1f} us/lyr  (x24 = {t_f16*24/1000:5.2f} ms | {t_stock/t_f16:.2f}x faster!)")
    print(f"\n  24-layer GDN state RAM: fp32 = 49.1 MiB (98.2 MiB/tok bus) -> fp16 = 24.5 MiB (49.1 MiB/tok bus, 2x less!)")


if __name__ == "__main__":
    verify_and_bench()
