"""W4A8 prefill GEMM on the M5 neural accelerators (int8 x int8 -> int32, 2x the fp16 rate).

y[m, n] = sum_k x[m, k] * W[n, k],  W stored as MLX 4-bit affine (group 64): w = s * q + b, q in [0, 15].

  * Pre-pass (`xquant`): per (row m, group g) symmetric int8 x with scale sx[m, g] and the exact
    float group sum xs[m, g]; the 64 values of a group are written in a *permuted* order that
    matches how a lane unpacks nibbles (see below).
  * Main kernel: per group g, I = int8(x_g) . q_g (q used as int8 0..15) on the NAX, then
    y += sx * s * I + xs * b in a float epilogue.
  * Contraction-dim permutation: lane with column-quad f4 = fn/4 owns k-values 16*f4 .. 16*f4+15 of
    every 64-group. It reads them as one uint2 (two packed uint32 words) per weight row and unpacks
    with 4 ops: (w & 0x0F0F0F0F) and ((w >> 4) & 0x0F0F0F0F) per word give the int8 operands of the 4
    k-steps directly. k-step ks, lane column j  <->  k_local = 16*f4 + 8*(ks >> 1) + 2*j + (ks & 1).
    x is pre-permuted to the same order, so the dot products are unchanged.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

template <bool TB>
METAL_FUNC void nax_mma_i8(thread int (&c0)[8], thread int (&c1)[8],
                           thread const int8_t (&a)[8],
                           thread const int8_t (&b0)[8], thread const int8_t (&b1)[8]) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, TB, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ca = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto cb = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, int32_t>();
  #pragma unroll
  for (short i = 0; i < 8; i++) { ca[i] = a[i]; cb[i] = b0[i]; cb[8 + i] = b1[i]; cc[i] = c0[i]; cc[8 + i] = c1[i]; }
  op.run(ca, cb, cc);
  #pragma unroll
  for (short i = 0; i < 8; i++) { c0[i] = cc[i]; c1[i] = cc[8 + i]; }
}

#define C4(dst, off, WRD) { const char4 _t = as_type<char4>((uint)(WRD)); dst[(off)] = _t.x; dst[(off) + 1] = _t.y; dst[(off) + 2] = _t.z; dst[(off) + 3] = _t.w; }
"""

XQUANT_SRC = r"""
  // one simdgroup per (row, group of 64); lane handles 2 values
  const uint gid = threadgroup_position_in_grid.x;        // row * G + g
  const uint lane = thread_index_in_simdgroup;
  const uint G = params[1];
  const device bfloat* src = x + (ulong)gid * 64;
  const float a = float(src[lane * 2]), b = float(src[lane * 2 + 1]);
  float m = simd_max(max(abs(a), abs(b)));
  const float sum = simd_sum(a + b);
  const float inv = m > 0.f ? 127.f / m : 0.f;
  // destination position of k_local within the permuted group:
  //   k_local = 16*f4 + 8*(ks>>1) + 2*j + (ks&1)  ->  p = 16*f4 + 4*ks + j
  device char* dst = (device char*)xq + (ulong)gid * 64;
  for (short t = 0; t < 2; t++) {
    const uint kl = lane * 2 + t;
    const uint f4 = kl >> 4, r = kl & 15;
    const uint hi = r >> 3, rem = r & 7;
    const uint j = rem >> 1, par = rem & 1;
    const uint ks = hi * 2 + par;
    dst[f4 * 16 + ks * 4 + j] = char(rint((t == 0 ? a : b) * inv));
  }
  if (lane == 0) { xs[gid * 2] = m / 127.f; xs[gid * 2 + 1] = sum; }
"""

GEMM_SRC = r"""
  // TG = 4 simdgroups x 16 rows (BM = 64) ; each simdgroup computes 16 x BN (BN = 32 * NB)
  const int M = params[0], G = params[1], N = params[2];
  const int K = G * 64;
  const int n0 = threadgroup_position_in_grid.x * BN;
  const int sg = simdgroup_index_in_threadgroup;
  const int m0 = threadgroup_position_in_grid.y * 64 + sg * 16;
  const ushort lane = thread_index_in_simdgroup;
  const short qid = lane >> 2;
  const short fm = ((qid & 4) | ((lane >> 1) & 3));
  const short fn = ((qid & 2) | (lane & 1)) * 4;
  const short f4 = fn >> 2;
  const int ra = min(m0 + fm, M - 1), rb = min(m0 + fm + 8, M - 1);
  if (m0 >= M) return;

  const device char* xa = (const device char*)xq + (ulong)ra * K + f4 * 16;
  const device char* xb = (const device char*)xq + (ulong)rb * K + f4 * 16;
  const device float2* xsa = (const device float2*)xs + (ulong)ra * G;
  const device float2* xsb = (const device float2*)xs + (ulong)rb * G;

  // weight rows this lane loads (as B^T fragment rows): n0 + nb*32 + {fm, fm+8, 16+fm, 24+fm}
  // weight cols (outputs) this lane accumulates: n0 + nb*32 + {fn+j, 16+fn+j}
  float acc[NB][2][8];
  #pragma unroll
  for (short nb = 0; nb < NB; nb++)
    #pragma unroll
    for (short h = 0; h < 2; h++)
      #pragma unroll
      for (short e = 0; e < 8; e++) acc[nb][h][e] = 0.f;

  const device uint2* wrow[NB][4];
  #pragma unroll
  for (short nb = 0; nb < NB; nb++)
    #pragma unroll
    for (short r = 0; r < 4; r++)
      wrow[nb][r] = (const device uint2*)((const device uint*)wq + (ulong)(n0 + nb * 32 + fm + 8 * r) * (K / 8)) + f4;

  for (int g = 0; g < G; g++) {
    int8_t xa8[16], xb8[16];
    {
      const uint4 ua = *(const device uint4*)(xa + (ulong)g * 64);
      const uint4 ub = *(const device uint4*)(xb + (ulong)g * 64);
      C4(xa8, 0, ua.x); C4(xa8, 4, ua.y); C4(xa8, 8, ua.z); C4(xa8, 12, ua.w);
      C4(xb8, 0, ub.x); C4(xb8, 4, ub.y); C4(xb8, 8, ub.z); C4(xb8, 12, ub.w);
    }
    const float2 pa = xsa[g], pb = xsb[g];   // (scale, sum)
    #pragma unroll
    for (short nb = 0; nb < NB; nb++) {
      int8_t w8[4][16];
      #pragma unroll
      for (short r = 0; r < 4; r++) {
        const uint2 u = wrow[nb][r][g * 4];          // 8 words per group per row; lane takes words 2*f4, 2*f4+1
        C4(w8[r], 0, u.x & 0x0F0F0F0Fu); C4(w8[r], 4, (u.x >> 4) & 0x0F0F0F0Fu);
        C4(w8[r], 8, u.y & 0x0F0F0F0Fu); C4(w8[r], 12, (u.y >> 4) & 0x0F0F0F0Fu);
      }
      int I0[8], I1[8];
      #pragma unroll
      for (short e = 0; e < 8; e++) { I0[e] = 0; I1[e] = 0; }
      #pragma unroll
      for (short ks = 0; ks < 4; ks++) {
        int8_t a8[8], b0[8], b1[8];
        #pragma unroll
        for (short j = 0; j < 4; j++) {
          a8[j] = xa8[ks * 4 + j]; a8[4 + j] = xb8[ks * 4 + j];
          b0[j] = w8[0][ks * 4 + j]; b0[4 + j] = w8[1][ks * 4 + j];
          b1[j] = w8[2][ks * 4 + j]; b1[4 + j] = w8[3][ks * 4 + j];
        }
        nax_mma_i8<true>(I0, I1, a8, b0, b1);
      }
      // epilogue for this group: outputs n = n0 + nb*32 + {fn + j, 16 + fn + j}
      #pragma unroll
      for (short h = 0; h < 2; h++) {
        #pragma unroll
        for (short j = 0; j < 4; j++) {
          const int n = n0 + nb * 32 + h * 16 + fn + j;
          const float s = float(sc[(ulong)n * G + g]), bi = float(bs[(ulong)n * G + g]);
          const int Ia = h ? I1[j] : I0[j], Ib = h ? I1[4 + j] : I0[4 + j];
          acc[nb][h][j] += float(Ia) * (pa.x * s) + pa.y * bi;
          acc[nb][h][4 + j] += float(Ib) * (pb.x * s) + pb.y * bi;
        }
      }
    }
  }
  const bool oka = (m0 + fm) < M, okb = (m0 + fm + 8) < M;
  #pragma unroll
  for (short nb = 0; nb < NB; nb++)
    #pragma unroll
    for (short h = 0; h < 2; h++) {
      const int n = n0 + nb * 32 + h * 16 + fn;
      if (oka) *(device bfloat4*)(y + (ulong)(m0 + fm) * N + n) = bfloat4(float4(acc[nb][h][0], acc[nb][h][1], acc[nb][h][2], acc[nb][h][3]));
      if (okb) *(device bfloat4*)(y + (ulong)(m0 + fm + 8) * N + n) = bfloat4(float4(acc[nb][h][4], acc[nb][h][5], acc[nb][h][6], acc[nb][h][7]));
    }
"""


@lru_cache(maxsize=8)
def _kernels(nb: int):
    xquant = mx.fast.metal_kernel(
        name="m5_w4a8_xquant", input_names=["x", "params"], output_names=["xq", "xs"], source=XQUANT_SRC, header=HEADER
    )
    gemm = mx.fast.metal_kernel(
        name=f"m5_w4a8_gemm_nb{nb}",
        input_names=["xq", "xs", "wq", "sc", "bs", "params"],
        output_names=["y"],
        source=GEMM_SRC,
        header=HEADER + f"#define NB {nb}\n#define BN {32 * nb}\n",
    )
    return xquant, gemm


def quantize_x(x2d: mx.array, nb: int = 2):
    M, K = x2d.shape
    G = K // 64
    xquant, _ = _kernels(nb)
    params = mx.array([M, G, 0], dtype=mx.int32)
    return xquant(
        inputs=[mx.contiguous(x2d.astype(mx.bfloat16)), params],
        grid=(M * G * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(M, K), (M, G, 2)],
        output_dtypes=[mx.int8, mx.float32],
    )


def w4a8_matmul(x2d: mx.array, wq: mx.array, scales: mx.array, biases: mx.array, nb: int = 2, xqs=None) -> mx.array:
    """x2d [M, K] bf16, MLX 4-bit affine weight [N, K/8] uint32 (+ [N, K/64] scales/biases) -> [M, N] bf16."""
    M, K = x2d.shape
    N = wq.shape[0]
    G = K // 64
    assert N % (32 * nb) == 0 and K % 64 == 0
    xq, xs = xqs if xqs is not None else quantize_x(x2d, nb)
    _, gemm = _kernels(nb)
    params = mx.array([M, G, N], dtype=mx.int32)
    (y,) = gemm(
        inputs=[xq, xs, wq, scales, biases, params],
        grid=(N // (32 * nb) * 128, -(-M // 64), 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(M, N)],
        output_dtypes=[mx.bfloat16],
    )
    return y
