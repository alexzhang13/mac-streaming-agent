"""W4A8 prefill GEMM v2 for the M5 neural accelerators, tiled like MLX's qmm_t_nax.

y[m, n] = sum_g ( sx[m,g] * s[n,g] * I_g[m,n] + xsum[m,g] * b[n,g] ),  I_g = int8(x_g) . q_g (int32 on NAX)

  * TG = 4 simdgroups (2 x 2), output tile 64 x 64, K-step = one 64-wide quantization group.
  * Weights: each step's 64 x 64 nibble tile is staged into threadgroup memory as int8 (0..15) in a
    permuted K order (lane quad f4 owns k 16*f4..16*f4+15 in nibble-unpack order), double-buffered,
    with the next step's packed words prefetched into registers before this step's MMAs.
  * Activations: pre-quantized (w4a8_gemm.quantize_x) to int8 per (row, group) in the same permuted
    order, so each lane reads 16 contiguous bytes per row per group.
  * Per step each simdgroup does 2 (rows) x 1 (cols) x 4 (k) int8 MMAs of 16x32x16 into int32, then a
    float epilogue with the row and column scales.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

from experiments.m5_kernels.w4a8_gemm import HEADER, quantize_x

SRC = r"""
  const int M = params[0], G = params[1], N = params[2];
  const int K = G * 64;
  const int sg = simdgroup_index_in_threadgroup;
  const int wm = sg >> 1, wn = sg & 1;
  const ushort lane = thread_index_in_simdgroup;
  const ushort tid = sg * 32 + lane;
  const short qid = lane >> 2;
  const short fm = ((qid & 4) | ((lane >> 1) & 3));
  const short fn = ((qid & 2) | (lane & 1)) * 4;
  const short f4 = fn >> 2;
  const int y_row = threadgroup_position_in_grid.y * 64;
  const int y_col = threadgroup_position_in_grid.x * 64;

  threadgroup char Ws[2][64 * WLD];
  threadgroup float Ss[2][64], Bs[2][64];

  // ---- weight staging role: row tr = tid/2, half th = tid&1 (32 k-values = 4 packed words)
  const int tr = tid >> 1, th = tid & 1;
  const device uint* wrow = (const device uint*)wq + (ulong)(y_col + tr) * (K / 8) + th * 4;
  uint4 raw = *(const device uint4*)(wrow);
  float rs = 0.f, rb = 0.f;
  if (tid < 64) { rs = float(sc[(ulong)(y_col + tid) * G]); rb = float(bs[(ulong)(y_col + tid) * G]); }
  #define STAGE(buf) {                                                                                \
    threadgroup char* d = Ws[buf] + tr * WLD + th * 32;                                               \
    *(threadgroup uint4*)(d) = uint4(raw.x & 0x0F0F0F0Fu, (raw.x >> 4) & 0x0F0F0F0Fu,                 \
                                     raw.y & 0x0F0F0F0Fu, (raw.y >> 4) & 0x0F0F0F0Fu);                \
    *(threadgroup uint4*)(d + 16) = uint4(raw.z & 0x0F0F0F0Fu, (raw.z >> 4) & 0x0F0F0F0Fu,            \
                                          raw.w & 0x0F0F0F0Fu, (raw.w >> 4) & 0x0F0F0F0Fu);           \
    if (tid < 64) { Ss[buf][tid] = rs; Bs[buf][tid] = rb; } }
  STAGE(0);

  // ---- this lane's activation rows: 2 row-frags x rows (fm, fm+8)
  int xr[4];
  #pragma unroll
  for (short i = 0; i < 4; i++) xr[i] = min(y_row + wm * 32 + (i >> 1) * 16 + fm + (i & 1) * 8, M - 1);

  float acc[2][2][8];   // [row-frag][n-half][elem]
  #pragma unroll
  for (short a = 0; a < 2; a++)
    #pragma unroll
    for (short b = 0; b < 2; b++)
      #pragma unroll
      for (short e = 0; e < 8; e++) acc[a][b][e] = 0.f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int g = 0; g < G; g++) {
    const int buf = g & 1;
    const bool more = g + 1 < G;
    if (more) {
      raw = *(const device uint4*)(wrow + (g + 1) * 8);
      if (tid < 64) { rs = float(sc[(ulong)(y_col + tid) * G + g + 1]); rb = float(bs[(ulong)(y_col + tid) * G + g + 1]); }
    }
    // activations for this group
    int8_t xa[4][16];
    float sx[4], sxs[4];
    #pragma unroll
    for (short i = 0; i < 4; i++) {
      const uint4 u = *(const device uint4*)((const device char*)xq + (ulong)xr[i] * K + g * 64 + f4 * 16);
      C4(xa[i], 0, u.x); C4(xa[i], 4, u.y); C4(xa[i], 8, u.z); C4(xa[i], 12, u.w);
      const float2 p = ((const device float2*)xs)[(ulong)xr[i] * G + g];
      sx[i] = p.x; sxs[i] = p.y;
    }
    // weights: rows n = wn*32 + {fm, fm+8, 16+fm, 24+fm}
    int8_t wv[4][16];
    #pragma unroll
    for (short r = 0; r < 4; r++) {
      const uint4 u = *(const threadgroup uint4*)(Ws[buf] + (wn * 32 + fm + 8 * r) * WLD + f4 * 16);
      C4(wv[r], 0, u.x); C4(wv[r], 4, u.y); C4(wv[r], 8, u.z); C4(wv[r], 12, u.w);
    }
    #pragma unroll
    for (short rf = 0; rf < 2; rf++) {
      int I0[8], I1[8];
      #pragma unroll
      for (short e = 0; e < 8; e++) { I0[e] = 0; I1[e] = 0; }
      #pragma unroll
      for (short ks = 0; ks < 4; ks++) {
        int8_t a8[8], b0[8], b1[8];
        #pragma unroll
        for (short j = 0; j < 4; j++) {
          a8[j] = xa[rf * 2][ks * 4 + j]; a8[4 + j] = xa[rf * 2 + 1][ks * 4 + j];
          b0[j] = wv[0][ks * 4 + j]; b0[4 + j] = wv[1][ks * 4 + j];
          b1[j] = wv[2][ks * 4 + j]; b1[4 + j] = wv[3][ks * 4 + j];
        }
        nax_mma_i8<true>(I0, I1, a8, b0, b1);
      }
      // epilogue: output cols n = wn*32 + {fn + j, 16 + fn + j}
      #pragma unroll
      for (short j = 0; j < 4; j++) {
        const float s0 = Ss[buf][wn * 32 + fn + j], b0f = Bs[buf][wn * 32 + fn + j];
        const float s1 = Ss[buf][wn * 32 + 16 + fn + j], b1f = Bs[buf][wn * 32 + 16 + fn + j];
        acc[rf][0][j]     += float(I0[j]) * (sx[rf * 2] * s0) + sxs[rf * 2] * b0f;
        acc[rf][0][4 + j] += float(I0[4 + j]) * (sx[rf * 2 + 1] * s0) + sxs[rf * 2 + 1] * b0f;
        acc[rf][1][j]     += float(I1[j]) * (sx[rf * 2] * s1) + sxs[rf * 2] * b1f;
        acc[rf][1][4 + j] += float(I1[4 + j]) * (sx[rf * 2 + 1] * s1) + sxs[rf * 2 + 1] * b1f;
      }
    }
    if (more) STAGE(buf ^ 1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  #pragma unroll
  for (short rf = 0; rf < 2; rf++) {
    const int ma = y_row + wm * 32 + rf * 16 + fm, mb = ma + 8;
    #pragma unroll
    for (short h = 0; h < 2; h++) {
      const int n = y_col + wn * 32 + h * 16 + fn;
      if (ma < M) *(device bfloat4*)(y + (ulong)ma * N + n) = bfloat4(float4(acc[rf][h][0], acc[rf][h][1], acc[rf][h][2], acc[rf][h][3]));
      if (mb < M) *(device bfloat4*)(y + (ulong)mb * N + n) = bfloat4(float4(acc[rf][h][4], acc[rf][h][5], acc[rf][h][6], acc[rf][h][7]));
    }
  }
"""


@lru_cache(maxsize=2)
def _kernel():
    return mx.fast.metal_kernel(
        name="m5_w4a8_gemm_v2",
        input_names=["xq", "xs", "wq", "sc", "bs", "params"],
        output_names=["y"],
        source=SRC,
        header=HEADER + "#define WLD 80\n",
    )


def w4a8_matmul_v2(x2d, wq, scales, biases, xqs=None):
    M, K = x2d.shape
    N = wq.shape[0]
    G = K // 64
    assert N % 64 == 0 and K % 64 == 0
    xq, xs = xqs if xqs is not None else quantize_x(x2d)
    (y,) = _kernel()(
        inputs=[xq, xs, wq, scales, biases, mx.array([M, G, N], dtype=mx.int32)],
        grid=(N // 64 * 128, -(-M // 64), 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(M, N)],
        output_dtypes=[mx.bfloat16],
    )
    return y
