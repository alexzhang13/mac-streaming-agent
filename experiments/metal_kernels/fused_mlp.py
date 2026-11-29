"""Phase 2, Kernel #3: Native 4-Bit Affine QMV + Fused RMSNorm-Gate-Up-SwiGLU & Down+Residual.

Reads the EXACT `mlx-community/Qwen3.5-4B-MLX-4bit` weight format (4-bit affine packed uint32,
group_size=64, bfloat16 scales & biases) with ZERO weight conversion!

Replaces 6 separate MLX dispatches per MLP layer (x32 layers = 192 dispatches/token)
with TWO custom Metal kernels:
  1. `fused_rmsnorm_qmv4_swiglu`:
       Cooperatively computes RMSNorm(x, rms_w) into 5 KB threadgroup SRAM, then streams
       `W_gate` and `W_up` in coalesced 128-byte cache-line loads while sharing `x_norm`
       in registers across rows, using the algebraic factoring:
           sum((q_i * s + b) * x_i) = s * sum(q_i * x_i) + b * sum(x_i)
       and outputs `SiLU(gate) * up` directly!
  2. `fused_qmv4_residual`:
       General 4-bit affine GEMV (`down_proj`, and reusable for EVERY linear layer in Phase 3's
       standalone zero-allocation native Metal runner!) with fused residual add in the epilogue.
"""

from __future__ import annotations

import statistics
import time

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen3_next import Qwen3NextMLP


# ---------------------------------------------------------------------------
# Kernel 3A: Fused RMSNorm(x, rms_w) + gate_proj + up_proj + SiLU(gate) * up
# Shapes (Qwen3.5-4B): K = 2560 (10 blocks of 256), N = 9216
# Threadgroup: (32, 4, 1) = 4 simdgroups (128 threads)
# Each simdgroup produces ROWS_PER_SG = 2 output elements (2 gate + 2 up rows -> 4 weight rows)
# Grid: (32, 4 * ceil(N / (4 * ROWS_PER_SG)), 1)
# ---------------------------------------------------------------------------
_FUSED_RMSNORM_SWIGLU_SRC = r"""
    constexpr int K = 2560;
    constexpr int K_W = K / 8;     // 320 uint32 words per row
    constexpr int K_G = K / 64;    // 40 scale/bias groups per row
    constexpr int ROWS_PER_SG = 2;
    constexpr float EPS = 1e-6f;

    uint lane = thread_position_in_threadgroup.x; // 0..31
    uint sg   = thread_position_in_threadgroup.y; // 0..3
    uint tid  = sg * 32 + lane;                   // 0..127
    uint tg_y = threadgroup_position_in_grid.y;

    // 1) Cooperative RMSNorm(x, rms_w) -> threadgroup float x_norm[K] (10 KB SRAM)
    threadgroup float x_norm[K];
    threadgroup float sg_sq[4];

    // 128 threads x 20 elements = 2560 (5 vectorized bfloat4 loads per thread)
    float local_sq = 0.0f;
    for (int i = tid * 4; i < K; i += 128 * 4) {
        float4 xv = float4(*(const device bfloat4*)(x_in + i));
        local_sq += dot(xv, xv);
        *(threadgroup float4*)(x_norm + i) = xv;
    }
    float sg_sum = simd_sum(local_sq);
    if (lane == 0) sg_sq[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3];
    float rrms = metal::rsqrt(total_sq * (1.0f / float(K)) + EPS);

    for (int i = tid * 4; i < K; i += 128 * 4) {
        float4 xv = *(threadgroup float4*)(x_norm + i);
        float4 wv = float4(*(const device bfloat4*)(rms_w + i));
        *(threadgroup float4*)(x_norm + i) = xv * (rrms * wv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2) Fused Gate + Up QMV4 with shared x_norm in registers!
    uint row_base = (tg_y * 4 + sg) * ROWS_PER_SG;
    if (row_base >= uint(N_out)) return;

    uint grp_in_blk = lane >> 3; // 0..3 (4 groups of 64 = 256 elems per step)

    float g_acc[ROWS_PER_SG];
    float u_acc[ROWS_PER_SG];
    for (int r = 0; r < ROWS_PER_SG; ++r) {
        g_acc[r] = 0.0f;
        u_acc[r] = 0.0f;
    }

    // Stream K = 2560 in 10 steps of 256 elements (each lane owns 8 elements = 1 uint32)
    for (int step = 0; step < K / 256; ++step) {
        int x_off = step * 256 + int(lane) * 8;
        float4 x0 = *(threadgroup float4*)(x_norm + x_off);
        float4 x1 = *(threadgroup float4*)(x_norm + x_off + 4);
        float x_sum = (x0[0] + x0[1]) + (x0[2] + x0[3]) + (x1[0] + x1[1]) + (x1[2] + x1[3]);

        int w_off = step * 32 + int(lane);
        int g_off = step * 4 + int(grp_in_blk);

        for (int r = 0; r < ROWS_PER_SG; ++r) {
            uint row = row_base + r;
            // Gate weight
            uint32_t gw = W_gate[size_t(row) * K_W + w_off];
            float gs = float(S_gate[size_t(row) * K_G + g_off]);
            float gb = float(B_gate[size_t(row) * K_G + g_off]);
            float4 g0 = float4(float(gw & 0xFu), float((gw >> 4) & 0xFu), float((gw >> 8) & 0xFu), float((gw >> 12) & 0xFu));
            float4 g1 = float4(float((gw >> 16) & 0xFu), float((gw >> 20) & 0xFu), float((gw >> 24) & 0xFu), float((gw >> 28) & 0xFu));
            g_acc[r] = fma(gs, dot(g0, x0) + dot(g1, x1), fma(gb, x_sum, g_acc[r]));

            // Up weight
            uint32_t uw = W_up[size_t(row) * K_W + w_off];
            float us = float(S_up[size_t(row) * K_G + g_off]);
            float ub = float(B_up[size_t(row) * K_G + g_off]);
            float4 u0 = float4(float(uw & 0xFu), float((uw >> 4) & 0xFu), float((uw >> 8) & 0xFu), float((uw >> 12) & 0xFu));
            float4 u1 = float4(float((uw >> 16) & 0xFu), float((uw >> 20) & 0xFu), float((uw >> 24) & 0xFu), float((uw >> 28) & 0xFu));
            u_acc[r] = fma(us, dot(u0, x0) + dot(u1, x1), fma(ub, x_sum, u_acc[r]));
        }
    }

    for (int r = 0; r < ROWS_PER_SG; ++r) {
        float g_val = simd_sum(g_acc[r]);
        float u_val = simd_sum(u_acc[r]);
        if (lane == 0) {
            float silu_g = g_val / (1.0f + metal::exp(-g_val));
            out[row_base + r] = bfloat16_t(silu_g * u_val);
        }
    }
"""

# ---------------------------------------------------------------------------
# Kernel 3B: General 4-bit Affine QMV + Fused Residual Add (`down_proj + x`)
# Template: K_dim (must be multiple of 256, e.g. 9216 or 2560), ROWS_PER_SG = 4
# Threadgroup: (32, 4, 1) = 4 simdgroups -> 16 output rows per threadgroup
# ---------------------------------------------------------------------------
_FUSED_QMV4_RES_SRC = r"""
    constexpr int K_W = K_dim / 8;
    constexpr int K_G = K_dim / 64;
    constexpr int ROWS_PER_SG = 4;

    uint lane = thread_position_in_threadgroup.x; // 0..31
    uint sg   = thread_position_in_threadgroup.y; // 0..3
    uint tg_y = threadgroup_position_in_grid.y;

    uint row_base = (tg_y * 4 + sg) * ROWS_PER_SG;
    if (row_base >= uint(N_out)) return;

    uint grp_in_blk = lane >> 3;

    float acc[ROWS_PER_SG] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int step = 0; step < K_dim / 256; ++step) {
        int x_off = step * 256 + int(lane) * 8;
        float4 x0 = float4(*(const device bfloat4*)(x_in + x_off));
        float4 x1 = float4(*(const device bfloat4*)(x_in + x_off + 4));
        float x_sum = (x0[0] + x0[1]) + (x0[2] + x0[3]) + (x1[0] + x1[1]) + (x1[2] + x1[3]);

        int w_off = step * 32 + int(lane);
        int g_off = step * 4 + int(grp_in_blk);

        for (int r = 0; r < ROWS_PER_SG; ++r) {
            uint row = row_base + r;
            uint32_t w = W[size_t(row) * K_W + w_off];
            float s = float(S[size_t(row) * K_G + g_off]);
            float b = float(B[size_t(row) * K_G + g_off]);
            float4 w0 = float4(float(w & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
            float4 w1 = float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float((w >> 28) & 0xFu));
            acc[r] = fma(s, dot(w0, x0) + dot(w1, x1), fma(b, x_sum, acc[r]));
        }
    }

    for (int r = 0; r < ROWS_PER_SG; ++r) {
        float val = simd_sum(acc[r]);
        if (lane == 0) {
            out[row_base + r] = bfloat16_t(val + float(res_in[row_base + r]));
        }
    }
"""

_k_rmsnorm_swiglu = mx.fast.metal_kernel(
    name="fused_rmsnorm_qmv4_swiglu",
    input_names=["x_in", "rms_w", "W_gate", "S_gate", "B_gate", "W_up", "S_up", "B_up"],
    output_names=["out"],
    source=_FUSED_RMSNORM_SWIGLU_SRC,
)

_k_qmv4_res = mx.fast.metal_kernel(
    name="fused_qmv4_residual",
    input_names=["x_in", "res_in", "W", "S", "B"],
    output_names=["out"],
    source=_FUSED_QMV4_RES_SRC,
)


def fused_mlp_step(x, rms_w, wg, sg, bg, wu, su, bu, wd, sd, bd):
    N_mid = wg.shape[0]   # 9216
    N_out = wd.shape[0]   # 2560
    # 4 simdgroups x 2 rows/sg = 8 rows per threadgroup -> N_mid/8 threadgroups
    (act,) = _k_rmsnorm_swiglu(
        inputs=[x, rms_w, wg, sg, bg, wu, su, bu],
        template=[("N_out", N_mid)],
        grid=(32, (N_mid // 8) * 4, 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(1, 1, N_mid)],
        output_dtypes=[mx.bfloat16],
    )
    # 4 simdgroups x 4 rows/sg = 16 rows per threadgroup -> N_out/16 threadgroups
    (out,) = _k_qmv4_res(
        inputs=[act, x, wd, sd, bd],
        template=[("K_dim", N_mid), ("N_out", N_out)],
        grid=(32, (N_out // 16) * 4, 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(1, 1, N_out)],
        output_dtypes=[mx.bfloat16],
    )
    return out


def verify_and_bench():
    mx.set_cache_limit(256 << 20)
    mlp = Qwen3NextMLP(2560, 9216)
    ln = nn.RMSNorm(2560, eps=1e-6)
    mlp.set_dtype(mx.bfloat16)
    ln.set_dtype(mx.bfloat16)
    nn.quantize(mlp, group_size=64, bits=4, mode="affine")
    mx.eval(mlp.parameters(), ln.parameters())

    x = mx.random.normal((1, 1, 2560)).astype(mx.bfloat16)
    mx.eval(x)

    y_ref = x + mlp(ln(x))
    y_custom = fused_mlp_step(
        x,
        ln.weight,
        mlp.gate_proj["weight"], mlp.gate_proj["scales"], mlp.gate_proj["biases"],
        mlp.up_proj["weight"], mlp.up_proj["scales"], mlp.up_proj["biases"],
        mlp.down_proj["weight"], mlp.down_proj["scales"], mlp.down_proj["biases"],
    )
    mx.eval(y_ref, y_custom)

    diff = mx.abs(y_ref.astype(mx.float32) - y_custom.astype(mx.float32))
    print("=== 1. Full SwiGLU MLP + RMSNorm + Residual Numerical Verification ===")
    print(f"  Custom 2-dispatch Metal MLP vs stock MLX -> max_err={float(mx.max(diff)):.5f}, mean_err={float(mx.mean(diff)):.6f}")

    # 16-step sequential chain (half of the 32 MLPs in Qwen3.5-4B)
    def bench_chain(step_fn, steps=16, iters=30):
        def run():
            h = x
            for _ in range(steps):
                h = step_fn(h)
            return h
        for _ in range(6):
            mx.eval(run())
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            mx.eval(run())
            ts.append((time.perf_counter() - t0) * 1e6 / steps)
        return statistics.median(ts)

    t_stock = bench_chain(lambda h: h + mlp(ln(h)))
    t_custom = bench_chain(
        lambda h: fused_mlp_step(
            h,
            ln.weight,
            mlp.gate_proj["weight"], mlp.gate_proj["scales"], mlp.gate_proj["biases"],
            mlp.up_proj["weight"], mlp.up_proj["scales"], mlp.up_proj["biases"],
            mlp.down_proj["weight"], mlp.down_proj["scales"], mlp.down_proj["biases"],
        )
    )
    mlp_bytes = sum(
        p["weight"].nbytes + p["scales"].nbytes + p["biases"].nbytes
        for p in (mlp.gate_proj, mlp.up_proj, mlp.down_proj)
    )
    print("\n=== 2. Full SwiGLU MLP Speed Benchmark (32 layers in Qwen3.5-4B, 39.8 MB/layer) ===")
    print(f"  [Baseline] Stock MLX MLP (6 dispatches)  : {t_stock:7.1f} us/lyr  (x32 = {t_stock*32/1000:5.2f} ms | {mlp_bytes/t_stock/1e3:5.1f} GB/s | 1.00x)")
    print(f"  [Custom]   Fused Metal MLP (2 dispatches): {t_custom:7.1f} us/lyr  (x32 = {t_custom*32/1000:5.2f} ms | {mlp_bytes/t_custom/1e3:5.1f} GB/s | {t_stock/t_custom:.2f}x faster!)")


if __name__ == "__main__":
    verify_and_bench()
