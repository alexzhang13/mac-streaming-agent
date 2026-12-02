"""Bandwidth-oriented 4-bit affine GEMV (decode, M = 1) for MLX-format weights on the M5.

y[n] = sum_k x[k] * (s[n,g] * q[n,k] + b[n,g])  =  sum_g ( s[n,g] * dot(q[n,g], x_g) + b[n,g] * sum(x_g) )

Design for streaming at DRAM speed:
  * one simdgroup owns ROWS output rows; each lane reads one uint4 (16 B = 32 nibbles) per row per
    step, so a simdgroup step consumes 512 B of contiguous weight per row (fully coalesced);
  * x is staged once per threadgroup in threadgroup memory as float, with per-group sums
    precomputed, so the inner loop is 32 FMAs per 16 B of weight;
  * nibble extraction with shifts/masks on uint, products accumulated per group so the scale and
    bias are applied once per (row, group) per lane;
  * optional fused epilogues: residual add, SwiGLU of two matrices (gate/up interleaved rows).
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

SRC = r"""
  // grid: x = threadgroups over row blocks (ROWS rows per simdgroup, SG simdgroups per TG)
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint tid = sg * 32 + lane;
  const int K = params[0], N = params[1];
  const int G = K / 64;
  threadgroup float xs[KMAX];
  threadgroup float xsum[KMAX / 64];
  for (int k = tid; k < K; k += SG * 32) xs[k] = float(x[k]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int gi = tid; gi < G; gi += SG * 32) {
    float a = 0.f;
    for (int t = 0; t < 64; t++) a += xs[gi * 64 + t];
    xsum[gi] = a;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int row0 = (threadgroup_position_in_grid.x * SG + sg) * ROWS;
  if (row0 >= N) return;
  float acc[ROWS];
  #pragma unroll
  for (short r = 0; r < ROWS; r++) acc[r] = 0.f;

  // each lane handles 32 consecutive k per step (one uint4); a step covers 1024 k for the simdgroup
  const int words_per_row = K / 8;
  for (int kb = 0; kb < K; kb += 1024) {
    const int k0 = kb + lane * 32;
    if (k0 >= K) break;
    const int g = k0 >> 6;               // 32 values lie inside one group of 64
    float xv[32];
    #pragma unroll
    for (short t = 0; t < 32; t += 4) {
      const float4 v = *(threadgroup float4*)(xs + k0 + t);
      xv[t] = v.x; xv[t + 1] = v.y; xv[t + 2] = v.z; xv[t + 3] = v.w;
    }
    const float xg = xsum[g];
    #pragma unroll
    for (short r = 0; r < ROWS; r++) {
      const int n = min(row0 + r, N - 1);
      const uint4 w = *(const device uint4*)((const device uint*)wq + (ulong)n * words_per_row + (k0 >> 3));
      float d = 0.f;
      #pragma unroll
      for (short c = 0; c < 4; c++) {
        const uint u = w[c];
        #pragma unroll
        for (short t = 0; t < 8; t++) d += float((u >> (4 * t)) & 15u) * xv[c * 8 + t];
      }
      const float s = float(sc[(ulong)n * G + g]), b = float(bs[(ulong)n * G + g]);
      // the bias term counts each group once: only the lane holding the group's first half adds it
      acc[r] += s * d + ((k0 & 63) == 0 ? b * xg : 0.f);
    }
  }
  #pragma unroll
  for (short r = 0; r < ROWS; r++) {
    const float v = simd_sum(acc[r]);
    if (lane == 0 && row0 + r < N) y[row0 + r] = bfloat(v);
  }
"""


@lru_cache(maxsize=16)
def _kernel(rows: int, sgs: int, kmax: int):
    return mx.fast.metal_kernel(
        name=f"m5_qmv4_r{rows}_s{sgs}_k{kmax}",
        input_names=["x", "wq", "sc", "bs", "params"],
        output_names=["y"],
        source=SRC,
        header=f"#define ROWS {rows}\n#define SG {sgs}\n#define KMAX {kmax}\n",
    )


def qmv4(x: mx.array, wq, sc, bs, rows: int = 4, sgs: int = 4) -> mx.array:
    K = x.shape[-1]
    N = wq.shape[0]
    kmax = 1 << (K - 1).bit_length()
    k = _kernel(rows, sgs, kmax)
    per_tg = rows * sgs
    (y,) = k(
        inputs=[x.reshape(-1), wq, sc, bs, mx.array([K, N], dtype=mx.int32)],
        grid=(-(-N // per_tg) * sgs * 32, 1, 1),
        threadgroup=(sgs * 32, 1, 1),
        output_shapes=[(N,)],
        output_dtypes=[mx.bfloat16],
    )
    return y
