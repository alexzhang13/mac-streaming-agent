"""M5 Neural-Accelerator ring-buffer chunked-prefill attention (Qwen3.5 full-attention layers).

Replaces the L > 1 path of `RingSinkCache.attend`, which materialized the whole logical ring per
layer per chunk (dequantize, concatenate the wrapped segments, re-RoPE every key, then SDPA).
These kernels read the pre-allocated ring in place:

  * BF16 ring: bf16 Q x bf16 K straight into the GPU neural accelerators (MetalPerformancePrimitives
    `matmul2d`, simdgroup scope, 16x32x16 fragments); P (half) x V (bf16) -> f32.
  * Q8 ring: int8 K/V straight into the accelerators (half x int8 -> f32). Per-(key, 64-dim group)
    key scales are applied to S, value scales are folded into P.
  * Q4 ring (affine, group 64): nibbles unpacked to int8 0..15 for the accelerators; key scale on S
    plus a key-minimum x (Q group sum) term; value scale folded into P plus a per-row running
    sum_j P_j * vmin_j added to each group's output at the end.
  * NeoX partial RoPE (dims [0, 64), base 1e7) applied to K at its logical position while staging
    the 64 rotary dims in threadgroup memory; cos/sin via angle addition from two small tables.
  * Split-D simdgroup pairs: a threadgroup is 8 simdgroups = 4 GQA heads x 2 head-dim halves.
    Each simdgroup contracts QK^T over its 128 dims and the partial S is exchanged with its partner
    in fragment order; each owns 16 queries x 128 output dims (64 accumulator registers).
  * FA4-style lazy rescale (only when a row max grows by more than 2^8), causal mask for the chunk,
    flash-decoding split-K over the ring when the chunk is too short to fill the GPU.

Development history, ablations and the experimental variants (v1-v6, int8 QK) live in
`experiments/m5_kernels/ring_prefill_nax.py`; measurements in `wiki/experiments/m5-nax-kernels.md`.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

HQ, HKV, D, ROT = 16, 4, 256, 64

HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define NEG_BIG (-3.0e38f)


template <bool TB, typename BT>
METAL_FUNC void nax_mma_b(thread float (&c0)[8], thread float (&c1)[8],
                          thread const half (&a)[8],
                          thread const BT (&b0)[8], thread const BT (&b1)[8]) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, TB, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ca = op.template get_left_input_cooperative_tensor<half, BT, float>();
  auto cb = op.template get_right_input_cooperative_tensor<half, BT, float>();
  auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
  #pragma unroll
  for (short i = 0; i < 8; i++) { ca[i] = a[i]; cb[i] = b0[i]; cb[8 + i] = b1[i]; cc[i] = c0[i]; cc[8 + i] = c1[i]; }
  op.run(ca, cb, cc);
  #pragma unroll
  for (short i = 0; i < 8; i++) { c0[i] = cc[i]; c1[i] = cc[8 + i]; }
}


template <bool TB, typename AT, typename BT>
METAL_FUNC void nax_mma_g(thread float (&c0)[8], thread float (&c1)[8],
                          thread const AT (&a)[8],
                          thread const BT (&b0)[8], thread const BT (&b1)[8]) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, TB, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ca = op.template get_left_input_cooperative_tensor<AT, BT, float>();
  auto cb = op.template get_right_input_cooperative_tensor<AT, BT, float>();
  auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
  #pragma unroll
  for (short i = 0; i < 8; i++) { ca[i] = a[i]; cb[i] = b0[i]; cb[8 + i] = b1[i]; cc[i] = c0[i]; cc[8 + i] = c1[i]; }
  op.run(ca, cb, cc);
  #pragma unroll
  for (short i = 0; i < 8; i++) { c0[i] = cc[i]; c1[i] = cc[8 + i]; }
}

METAL_FUNC int ring_slot(int j, int keep, int rs_off, int win) {
  if (j < keep) return j;
  int w = rs_off + (j - keep);
  w = (w >= win) ? (w - win) : w;
  return keep + w;
}
"""

V3_HELPERS = r"""
#define QLOAD(qa, dc) {                                                                    \
    half4 _a4 = ra_ok ? half4(*(const device bfloat4*)(Qh + (ulong)row_a * D + (dc))) : half4(0); \
    half4 _b4 = rb_ok ? half4(*(const device bfloat4*)(Qh + (ulong)row_b * D + (dc))) : half4(0); \
    qa[0] = _a4.x; qa[1] = _a4.y; qa[2] = _a4.z; qa[3] = _a4.w;                           \
    qa[4] = _b4.x; qa[5] = _b4.y; qa[6] = _b4.z; qa[7] = _b4.w; }
#define SMLOADR(dst, row, col) {                                                           \
    half4 _x = *(threadgroup half4*)(smr + (row) * RSMS + (col));                          \
    half4 _y = *(threadgroup half4*)(smr + ((row) + 8) * RSMS + (col));                    \
    dst[0]=_x.x; dst[1]=_x.y; dst[2]=_x.z; dst[3]=_x.w; dst[4]=_y.x; dst[5]=_y.y; dst[6]=_y.z; dst[7]=_y.w; }
#define I8LOAD(dst, BUF, s0, s1, col) {                                                    \
    char4 _x = *(const device char4*)(BUF + (ulong)(s0) * D + (col));                      \
    char4 _y = *(const device char4*)(BUF + (ulong)(s1) * D + (col));                      \
    dst[0]=_x.x; dst[1]=_x.y; dst[2]=_x.z; dst[3]=_x.w; dst[4]=_y.x; dst[5]=_y.y; dst[6]=_y.z; dst[7]=_y.w; }
"""

BF16_HELPERS = r"""
#define BFLOAD(dst, BUF, s0, s1, col) {                                                   \
    bfloat4 _x = *(const device bfloat4*)(BUF + (ulong)(s0) * D + (col));                  \
    bfloat4 _y = *(const device bfloat4*)(BUF + (ulong)(s1) * D + (col));                  \
    dst[0]=_x.x; dst[1]=_x.y; dst[2]=_x.z; dst[3]=_x.w; dst[4]=_y.x; dst[5]=_y.y; dst[6]=_y.z; dst[7]=_y.w; }
"""

EPILOGUE_V5 = r"""
  // ---- epilogue: O[i] -> dims dh*128 + i*16 + fn + j
  const float ia = l_a > 0.f ? 1.f / l_a : 0.f, ib = l_b > 0.f ? 1.f / l_b : 0.f;
  if (NS == 1) {
    #pragma unroll
    for (short i = 0; i < 8; i++) {
      const int dc = dh * 128 + i * 16 + fn;
      if (ra_ok) *(device bfloat4*)(out + ((ulong)row_a * HQ_ + h) * D + dc) = bfloat4(float4(O[i][0], O[i][1], O[i][2], O[i][3]) * ia);
      if (rb_ok) *(device bfloat4*)(out + ((ulong)row_b * HQ_ + h) * D + dc) = bfloat4(float4(O[i][4], O[i][5], O[i][6], O[i][7]) * ib);
    }
  } else {
    #pragma unroll
    for (short i = 0; i < 8; i++) {
      const int dc = dh * 128 + i * 16 + fn;
      if (ra_ok) *(device half4*)(part_o + (((ulong)split * L + row_a) * HQ_ + h) * D + dc) = half4(float4(O[i][0], O[i][1], O[i][2], O[i][3]) * ia);
      if (rb_ok) *(device half4*)(part_o + (((ulong)split * L + row_b) * HQ_ + h) * D + dc) = half4(float4(O[i][4], O[i][5], O[i][6], O[i][7]) * ib);
    }
    if (fn == 0 && dh == 0) {
      if (ra_ok) { part_ml[(((ulong)split * L + row_a) * HQ_ + h) * 2] = m_a; part_ml[(((ulong)split * L + row_a) * HQ_ + h) * 2 + 1] = l_a; }
      if (rb_ok) { part_ml[(((ulong)split * L + row_b) * HQ_ + h) * 2] = m_b; part_ml[(((ulong)split * L + row_b) * HQ_ + h) * 2 + 1] = l_b; }
    }
  }
"""

P1_V5_SRC = r"""
  const int keep = params[0], cap = params[1], ring_start = params[2], length = params[3];
  const int L = params[4], chunk = params[5], NS = params[6];
  const int win = cap - keep, rs_off = ring_start - keep;
  const float sc2 = scale_arr[0] * 1.44269504089f;

  const int split = threadgroup_position_in_grid.x;
  const int qt = threadgroup_position_in_grid.y;
  const int kvh = threadgroup_position_in_grid.z;
  const int g = simdgroup_index_in_threadgroup;
  const int h = kvh * 4 + (g & 3);
  const int dh = g >> 2;
  const ushort lane = thread_index_in_simdgroup;
  const ushort tid = g * 32 + lane;
  const short qid = lane >> 2;
  const short fm = ((qid & 4) | ((lane >> 1) & 3));
  const short fn = ((qid & 2) | (lane & 1)) * 4;

  const int q0 = qt * 16;
  const int qpos0 = length - L;
  const int row_a = q0 + fm, row_b = q0 + fm + 8;
  const int pos_a = qpos0 + row_a, pos_b = qpos0 + row_b;
  const int last_pos = qpos0 + min(q0 + 15, L - 1);
  const bool ra_ok = row_a < L, rb_ok = row_b < L;

  int k_begin = split * chunk;
  int k_end = min(length, k_begin + chunk);
  k_end = min(k_end, last_pos + 1);

  const device bfloat* Qa = Q + ((ulong)h * L + min(row_a, L - 1)) * D;
  const device bfloat* Qb = Q + ((ulong)h * L + min(row_b, L - 1)) * D;
  const device char* Kq = (const device char*)kq + (ulong)kvh * cap * D;
  const device char* Vq = (const device char*)vq + (ulong)kvh * cap * D;
  auto Ks = ks + (ulong)kvh * cap * NGRP;
  auto Vs = vs + (ulong)kvh * cap * NGRP;

  threadgroup half smr[32 * RSMS];
  threadgroup float ssc[32 * 8];
  threadgroup float sx[8 * 16 * 32];
  const short sr = tid >> 3, sp = tid & 7;

  float O[8][8];
  #pragma unroll
  for (short i = 0; i < 8; i++)
    #pragma unroll
    for (short e = 0; e < 8; e++) O[i][e] = 0.f;
  float m_a = NEG_BIG, m_b = NEG_BIG, l_a = 0.f, l_b = 0.f;

  for (int kb = k_begin; kb < k_end; kb += 32) {
    // ---- stage rotated K[0:64) + scales: 8 threads per key, 4 rotary pairs each
    {
      const int j = kb + sr;
      const int slot = ring_slot(min(j, length - 1), keep, rs_off, win);
      const char4 a4 = *(const device char4*)(Kq + (ulong)slot * D + sp * 4);
      const char4 b4 = *(const device char4*)(Kq + (ulong)slot * D + 32 + sp * 4);
      const float s0 = float(Ks[(ulong)slot * NGRP]);
      // angle addition: cs(kb + r) = cs_base[kb/32] (x) cs_off[r]   (128 KB + 8 KB, cache resident)
      const device float4* cb = (const device float4*)((const device float2*)rope_cs + (ulong)(kb >> 5) * 32 + sp * 4);
      const device float4* co = (const device float4*)((const device float2*)rope_cs + (ulong)(NB_ROWS + sr) * 32 + sp * 4);
      const float4 b01 = cb[0], b23 = cb[1], o01 = co[0], o23 = co[1];
      const float4 c01 = float4(b01.x * o01.x - b01.y * o01.y, b01.y * o01.x + b01.x * o01.y,
                                b01.z * o01.z - b01.w * o01.w, b01.w * o01.z + b01.z * o01.w);
      const float4 c23 = float4(b23.x * o23.x - b23.y * o23.y, b23.y * o23.x + b23.x * o23.y,
                                b23.z * o23.z - b23.w * o23.w, b23.w * o23.z + b23.z * o23.w);
      const float x0 = a4.x * s0, x1 = a4.y * s0, x2 = a4.z * s0, x3 = a4.w * s0;
      const float y0 = b4.x * s0, y1 = b4.y * s0, y2 = b4.z * s0, y3 = b4.w * s0;
      threadgroup half* dst = smr + sr * RSMS;
      *(threadgroup half4*)(dst + sp * 4) = half4(x0 * c01.x - y0 * c01.y, x1 * c01.z - y1 * c01.w,
                                                  x2 * c23.x - y2 * c23.y, x3 * c23.z - y3 * c23.w);
      *(threadgroup half4*)(dst + 32 + sp * 4) = half4(y0 * c01.x + x0 * c01.y, y1 * c01.z + x1 * c01.w,
                                                       y2 * c23.x + x2 * c23.y, y3 * c23.z + x3 * c23.w);
      ssc[sr * 8 + sp] = (sp < 4) ? float(Ks[(ulong)slot * NGRP + sp]) : float(Vs[(ulong)slot * NGRP + sp - 4]);
    }
    int sl[4];
    #pragma unroll
    for (short r = 0; r < 4; r++) sl[r] = ring_slot(min(kb + fm + 8 * r, length - 1), keep, rs_off, win);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- partial S over this SG's 128 dims
    float S0[8], S1[8];
    #pragma unroll
    for (short e = 0; e < 8; e++) { S0[e] = 0.f; S1[e] = 0.f; }
    #pragma unroll
    for (short gi = 0; gi < 2; gi++) {
      const short gq = dh * 2 + gi;
      if (gq == 0) {
        #pragma unroll
        for (short id = 0; id < 4; id++) {
          const int dc = id * 16 + fn;
          half qa[8], k0[8], k1[8];
          const half4 a4 = half4(*(const device bfloat4*)(Qa + dc));
          const half4 b4 = half4(*(const device bfloat4*)(Qb + dc));
          qa[0] = a4.x; qa[1] = a4.y; qa[2] = a4.z; qa[3] = a4.w; qa[4] = b4.x; qa[5] = b4.y; qa[6] = b4.z; qa[7] = b4.w;
          SMLOADR(k0, fm, dc); SMLOADR(k1, 16 + fm, dc);
          nax_mma_b<true, half>(S0, S1, qa, k0, k1);
        }
      } else {
        float T0[8], T1[8];
        #pragma unroll
        for (short e = 0; e < 8; e++) { T0[e] = 0.f; T1[e] = 0.f; }
        #pragma unroll
        for (short id = 0; id < 4; id++) {
          const int dc = gq * 64 + id * 16 + fn;
          half qa[8]; int8_t k0[8], k1[8];
          const half4 a4 = half4(*(const device bfloat4*)(Qa + dc));
          const half4 b4 = half4(*(const device bfloat4*)(Qb + dc));
          qa[0] = a4.x; qa[1] = a4.y; qa[2] = a4.z; qa[3] = a4.w; qa[4] = b4.x; qa[5] = b4.y; qa[6] = b4.z; qa[7] = b4.w;
          I8LOAD(k0, Kq, sl[0], sl[1], dc); I8LOAD(k1, Kq, sl[2], sl[3], dc);
          nax_mma_b<true, int8_t>(T0, T1, qa, k0, k1);
        }
        #pragma unroll
        for (short j = 0; j < 4; j++) {
          const float s0 = ssc[(fn + j) * 8 + gq], s1 = ssc[(16 + fn + j) * 8 + gq];
          S0[j] += T0[j] * s0; S0[4 + j] += T0[4 + j] * s0;
          S1[j] += T1[j] * s1; S1[4 + j] += T1[4 + j] * s1;
        }
      }
    }
    // ---- exchange partial S with the partner SG (fragment order)
    #pragma unroll
    for (short e = 0; e < 8; e++) { sx[(g * 16 + e) * 32 + lane] = S0[e]; sx[(g * 16 + 8 + e) * 32 + lane] = S1[e]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (short e = 0; e < 8; e++) { S0[e] += sx[((g ^ 4) * 16 + e) * 32 + lane]; S1[e] += sx[((g ^ 4) * 16 + 8 + e) * 32 + lane]; }

    // ---- mask + online softmax (lazy rescale); identical in both SGs of a pair
    float mxa = NEG_BIG, mxb = NEG_BIG;
    #pragma unroll
    for (short j = 0; j < 4; j++) {
      const int c0 = kb + fn + j, c1 = kb + 16 + fn + j;
      S0[j]     = (c0 < k_end && c0 <= pos_a) ? S0[j] * sc2 : NEG_BIG;
      S1[j]     = (c1 < k_end && c1 <= pos_a) ? S1[j] * sc2 : NEG_BIG;
      S0[4 + j] = (c0 < k_end && c0 <= pos_b) ? S0[4 + j] * sc2 : NEG_BIG;
      S1[4 + j] = (c1 < k_end && c1 <= pos_b) ? S1[4 + j] * sc2 : NEG_BIG;
      mxa = max(mxa, max(S0[j], S1[j]));
      mxb = max(mxb, max(S0[4 + j], S1[4 + j]));
    }
    mxa = max(mxa, simd_shuffle_xor(mxa, 1)); mxa = max(mxa, simd_shuffle_xor(mxa, 8));
    mxb = max(mxb, simd_shuffle_xor(mxb, 1)); mxb = max(mxb, simd_shuffle_xor(mxb, 8));
    if (simd_any((mxa > m_a + 8.f) || (mxb > m_b + 8.f))) {
      const float mna = max(m_a, mxa), mnb = max(m_b, mxb);
      const float ala = fast::exp2(m_a - mna), alb = fast::exp2(m_b - mnb);
      m_a = mna; m_b = mnb;
      l_a *= ala; l_b *= alb;
      #pragma unroll
      for (short i = 0; i < 8; i++) {
        #pragma unroll
        for (short e = 0; e < 4; e++) { O[i][e] *= ala; O[i][4 + e] *= alb; }
      }
    }
    float P0[8], P1[8];
    float sa = 0.f, sb = 0.f;
    #pragma unroll
    for (short j = 0; j < 4; j++) {
      P0[j]     = (S0[j] == NEG_BIG) ? 0.f : fast::exp2(S0[j] - m_a);
      P1[j]     = (S1[j] == NEG_BIG) ? 0.f : fast::exp2(S1[j] - m_a);
      P0[4 + j] = (S0[4 + j] == NEG_BIG) ? 0.f : fast::exp2(S0[4 + j] - m_b);
      P1[4 + j] = (S1[4 + j] == NEG_BIG) ? 0.f : fast::exp2(S1[4 + j] - m_b);
      sa += P0[j] + P1[j]; sb += P0[4 + j] + P1[4 + j];
    }
    sa += simd_shuffle_xor(sa, 1); sa += simd_shuffle_xor(sa, 8);
    sb += simd_shuffle_xor(sb, 1); sb += simd_shuffle_xor(sb, 8);
    l_a += sa; l_b += sb;

    // ---- O (own 128 dims) += (P o s^V_g) . Vq_g
    #pragma unroll
    for (short gi = 0; gi < 2; gi++) {
      const short gv = dh * 2 + gi;
      half Pg0[8], Pg1[8];
      #pragma unroll
      for (short j = 0; j < 4; j++) {
        const float s0 = ssc[(fn + j) * 8 + 4 + gv], s1 = ssc[(16 + fn + j) * 8 + 4 + gv];
        Pg0[j] = half(P0[j] * s0); Pg0[4 + j] = half(P0[4 + j] * s0);
        Pg1[j] = half(P1[j] * s1); Pg1[4 + j] = half(P1[4 + j] * s1);
      }
      #pragma unroll
      for (short dq = 0; dq < 2; dq++) {
        const int d0 = gv * 64 + dq * 32 + fn, d1 = d0 + 16;
        int8_t v00[8], v01[8], v10[8], v11[8];
        I8LOAD(v00, Vq, sl[0], sl[1], d0); I8LOAD(v01, Vq, sl[0], sl[1], d1);
        I8LOAD(v10, Vq, sl[2], sl[3], d0); I8LOAD(v11, Vq, sl[2], sl[3], d1);
        const short i0 = gi * 4 + dq * 2;
        nax_mma_b<false, int8_t>(O[i0], O[i0 + 1], Pg0, v00, v01);
        nax_mma_b<false, int8_t>(O[i0], O[i0 + 1], Pg1, v10, v11);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

""" + EPILOGUE_V5

P1_V5_BF16_SRC = r"""
  const int keep = params[0], cap = params[1], ring_start = params[2], length = params[3];
  const int L = params[4], chunk = params[5], NS = params[6];
  const int win = cap - keep, rs_off = ring_start - keep;
  const float sc2 = scale_arr[0] * 1.44269504089f;

  const int split = threadgroup_position_in_grid.x;
  const int qt = threadgroup_position_in_grid.y;
  const int kvh = threadgroup_position_in_grid.z;
  const int g = simdgroup_index_in_threadgroup;
  const int h = kvh * 4 + (g & 3);
  const int dh = g >> 2;
  const ushort lane = thread_index_in_simdgroup;
  const ushort tid = g * 32 + lane;
  const short qid = lane >> 2;
  const short fm = ((qid & 4) | ((lane >> 1) & 3));
  const short fn = ((qid & 2) | (lane & 1)) * 4;

  const int q0 = qt * 16;
  const int qpos0 = length - L;
  const int row_a = q0 + fm, row_b = q0 + fm + 8;
  const int pos_a = qpos0 + row_a, pos_b = qpos0 + row_b;
  const int last_pos = qpos0 + min(q0 + 15, L - 1);
  const bool ra_ok = row_a < L, rb_ok = row_b < L;

  int k_begin = split * chunk;
  int k_end = min(length, k_begin + chunk);
  k_end = min(k_end, last_pos + 1);

  const device bfloat* Qa = Q + ((ulong)h * L + min(row_a, L - 1)) * D;
  const device bfloat* Qb = Q + ((ulong)h * L + min(row_b, L - 1)) * D;
  const device bfloat* Kb = (const device bfloat*)kq + (ulong)kvh * cap * D;
  const device bfloat* Vb = (const device bfloat*)vq + (ulong)kvh * cap * D;

  threadgroup half smr[32 * RSMS];
  threadgroup float sx[8 * 16 * 32];
  const short sr = tid >> 3, sp = tid & 7;

  float O[8][8];
  #pragma unroll
  for (short i = 0; i < 8; i++)
    #pragma unroll
    for (short e = 0; e < 8; e++) O[i][e] = 0.f;
  float m_a = NEG_BIG, m_b = NEG_BIG, l_a = 0.f, l_b = 0.f;

  for (int kb = k_begin; kb < k_end; kb += 32) {
    {
      const int j = kb + sr;
      const int slot = ring_slot(min(j, length - 1), keep, rs_off, win);
      const float4 x = float4(*(const device bfloat4*)(Kb + (ulong)slot * D + sp * 4));
      const float4 y = float4(*(const device bfloat4*)(Kb + (ulong)slot * D + 32 + sp * 4));
      const device float4* cb = (const device float4*)((const device float2*)rope_cs + (ulong)(kb >> 5) * 32 + sp * 4);
      const device float4* co = (const device float4*)((const device float2*)rope_cs + (ulong)(NB_ROWS + sr) * 32 + sp * 4);
      const float4 b01 = cb[0], b23 = cb[1], o01 = co[0], o23 = co[1];
      const float4 c01 = float4(b01.x * o01.x - b01.y * o01.y, b01.y * o01.x + b01.x * o01.y,
                                b01.z * o01.z - b01.w * o01.w, b01.w * o01.z + b01.z * o01.w);
      const float4 c23 = float4(b23.x * o23.x - b23.y * o23.y, b23.y * o23.x + b23.x * o23.y,
                                b23.z * o23.z - b23.w * o23.w, b23.w * o23.z + b23.z * o23.w);
      threadgroup half* dst = smr + sr * RSMS;
      *(threadgroup half4*)(dst + sp * 4) = half4(x.x * c01.x - y.x * c01.y, x.y * c01.z - y.y * c01.w,
                                                  x.z * c23.x - y.z * c23.y, x.w * c23.z - y.w * c23.w);
      *(threadgroup half4*)(dst + 32 + sp * 4) = half4(y.x * c01.x + x.x * c01.y, y.y * c01.z + x.y * c01.w,
                                                       y.z * c23.x + x.z * c23.y, y.w * c23.z + x.w * c23.w);
    }
    int sl[4];
    #pragma unroll
    for (short r = 0; r < 4; r++) sl[r] = ring_slot(min(kb + fm + 8 * r, length - 1), keep, rs_off, win);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float S0[8], S1[8];
    #pragma unroll
    for (short e = 0; e < 8; e++) { S0[e] = 0.f; S1[e] = 0.f; }
    #pragma unroll
    for (short id = 0; id < 8; id++) {
      const int dc = dh * 128 + id * 16 + fn;
      bfloat qa[8];
      {
        const bfloat4 a4 = *(const device bfloat4*)(Qa + dc), b4 = *(const device bfloat4*)(Qb + dc);
        qa[0] = a4.x; qa[1] = a4.y; qa[2] = a4.z; qa[3] = a4.w; qa[4] = b4.x; qa[5] = b4.y; qa[6] = b4.z; qa[7] = b4.w;
      }
      if (dh == 0 && id < 4) {
        half k0[8], k1[8];
        SMLOADR(k0, fm, dc); SMLOADR(k1, 16 + fm, dc);
        nax_mma_g<true, bfloat, half>(S0, S1, qa, k0, k1);
      } else {
        bfloat k0[8], k1[8];
        BFLOAD(k0, Kb, sl[0], sl[1], dc); BFLOAD(k1, Kb, sl[2], sl[3], dc);
        nax_mma_g<true, bfloat, bfloat>(S0, S1, qa, k0, k1);
      }
    }
    #pragma unroll
    for (short e = 0; e < 8; e++) { sx[(g * 16 + e) * 32 + lane] = S0[e]; sx[(g * 16 + 8 + e) * 32 + lane] = S1[e]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (short e = 0; e < 8; e++) { S0[e] += sx[((g ^ 4) * 16 + e) * 32 + lane]; S1[e] += sx[((g ^ 4) * 16 + 8 + e) * 32 + lane]; }

    float mxa = NEG_BIG, mxb = NEG_BIG;
    #pragma unroll
    for (short j = 0; j < 4; j++) {
      const int c0 = kb + fn + j, c1 = kb + 16 + fn + j;
      S0[j]     = (c0 < k_end && c0 <= pos_a) ? S0[j] * sc2 : NEG_BIG;
      S1[j]     = (c1 < k_end && c1 <= pos_a) ? S1[j] * sc2 : NEG_BIG;
      S0[4 + j] = (c0 < k_end && c0 <= pos_b) ? S0[4 + j] * sc2 : NEG_BIG;
      S1[4 + j] = (c1 < k_end && c1 <= pos_b) ? S1[4 + j] * sc2 : NEG_BIG;
      mxa = max(mxa, max(S0[j], S1[j]));
      mxb = max(mxb, max(S0[4 + j], S1[4 + j]));
    }
    mxa = max(mxa, simd_shuffle_xor(mxa, 1)); mxa = max(mxa, simd_shuffle_xor(mxa, 8));
    mxb = max(mxb, simd_shuffle_xor(mxb, 1)); mxb = max(mxb, simd_shuffle_xor(mxb, 8));
    if (simd_any((mxa > m_a + 8.f) || (mxb > m_b + 8.f))) {
      const float mna = max(m_a, mxa), mnb = max(m_b, mxb);
      const float ala = fast::exp2(m_a - mna), alb = fast::exp2(m_b - mnb);
      m_a = mna; m_b = mnb;
      l_a *= ala; l_b *= alb;
      #pragma unroll
      for (short i = 0; i < 8; i++) {
        #pragma unroll
        for (short e = 0; e < 4; e++) { O[i][e] *= ala; O[i][4 + e] *= alb; }
      }
    }
    half P0[8], P1[8];
    float sa = 0.f, sb = 0.f;
    #pragma unroll
    for (short j = 0; j < 4; j++) {
      float p;
      p = (S0[j] == NEG_BIG) ? 0.f : fast::exp2(S0[j] - m_a); sa += p; P0[j] = half(p);
      p = (S1[j] == NEG_BIG) ? 0.f : fast::exp2(S1[j] - m_a); sa += p; P1[j] = half(p);
      p = (S0[4 + j] == NEG_BIG) ? 0.f : fast::exp2(S0[4 + j] - m_b); sb += p; P0[4 + j] = half(p);
      p = (S1[4 + j] == NEG_BIG) ? 0.f : fast::exp2(S1[4 + j] - m_b); sb += p; P1[4 + j] = half(p);
    }
    sa += simd_shuffle_xor(sa, 1); sa += simd_shuffle_xor(sa, 8);
    sb += simd_shuffle_xor(sb, 1); sb += simd_shuffle_xor(sb, 8);
    l_a += sa; l_b += sb;

    #pragma unroll
    for (short dp = 0; dp < 4; dp++) {
      const int d0 = dh * 128 + dp * 32 + fn, d1 = d0 + 16;
      bfloat v00[8], v01[8], v10[8], v11[8];
      BFLOAD(v00, Vb, sl[0], sl[1], d0); BFLOAD(v01, Vb, sl[0], sl[1], d1);
      BFLOAD(v10, Vb, sl[2], sl[3], d0); BFLOAD(v11, Vb, sl[2], sl[3], d1);
      nax_mma_g<false, half, bfloat>(O[dp * 2], O[dp * 2 + 1], P0, v00, v01);
      nax_mma_g<false, half, bfloat>(O[dp * 2], O[dp * 2 + 1], P1, v10, v11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
""" + EPILOGUE_V5

P1_V5_Q4_SRC = r"""
  const int keep = params[0], cap = params[1], ring_start = params[2], length = params[3];
  const int L = params[4], chunk = params[5], NS = params[6];
  const int win = cap - keep, rs_off = ring_start - keep;
  const float sc2 = scale_arr[0] * 1.44269504089f;

  const int split = threadgroup_position_in_grid.x;
  const int qt = threadgroup_position_in_grid.y;
  const int kvh = threadgroup_position_in_grid.z;
  const int g = simdgroup_index_in_threadgroup;
  const int h = kvh * 4 + (g & 3);
  const int dh = g >> 2;
  const ushort lane = thread_index_in_simdgroup;
  const ushort tid = g * 32 + lane;
  const short qid = lane >> 2;
  const short fm = ((qid & 4) | ((lane >> 1) & 3));
  const short fn = ((qid & 2) | (lane & 1)) * 4;

  const int q0 = qt * 16;
  const int qpos0 = length - L;
  const int row_a = q0 + fm, row_b = q0 + fm + 8;
  const int pos_a = qpos0 + row_a, pos_b = qpos0 + row_b;
  const int last_pos = qpos0 + min(q0 + 15, L - 1);
  const bool ra_ok = row_a < L, rb_ok = row_b < L;

  int k_begin = split * chunk;
  int k_end = min(length, k_begin + chunk);
  k_end = min(k_end, last_pos + 1);

  const device bfloat* Qa = Q + ((ulong)h * L + min(row_a, L - 1)) * D;
  const device bfloat* Qb = Q + ((ulong)h * L + min(row_b, L - 1)) * D;
  const device uint* Kw = (const device uint*)kq + (ulong)kvh * cap * (D / 8);
  const device uint* Vw = (const device uint*)vq + (ulong)kvh * cap * (D / 8);
  auto Ks = ks + (ulong)kvh * cap * NGRP;
  auto Kb4 = kb4 + (ulong)kvh * cap * NGRP;
  auto Vs = vs + (ulong)kvh * cap * NGRP;
  auto Vb4 = vb4 + (ulong)kvh * cap * NGRP;
  // per-row Q sums over this simdgroup's two 64-dim groups (for the K-minimum term)
  float qsa[2], qsb[2];
  #pragma unroll
  for (short gi = 0; gi < 2; gi++) {
    float sa_ = 0.f, sb_ = 0.f;
    #pragma unroll
    for (short id = 0; id < 4; id++) {
      const int dc = (dh * 2 + gi) * 64 + id * 16 + fn;
      const float4 a4 = float4(half4(*(const device bfloat4*)(Qa + dc)));
      const float4 b4 = float4(half4(*(const device bfloat4*)(Qb + dc)));
      sa_ += a4.x + a4.y + a4.z + a4.w; sb_ += b4.x + b4.y + b4.z + b4.w;
    }
    sa_ += simd_shuffle_xor(sa_, 1); sa_ += simd_shuffle_xor(sa_, 8);
    sb_ += simd_shuffle_xor(sb_, 1); sb_ += simd_shuffle_xor(sb_, 8);
    qsa[gi] = sa_; qsb[gi] = sb_;
  }
  float Ra[2] = {0.f, 0.f}, Rb[2] = {0.f, 0.f};   // running sum_j P_j * vmin_{j,g}

  threadgroup half smr[32 * RSMS];
  threadgroup float ssc[32 * 16];   // per key: K scale[4], K min[4], V scale[4], V min[4]
  threadgroup float sx[8 * 16 * 32];
  const short sr = tid >> 3, sp = tid & 7;

  float O[8][8];
  #pragma unroll
  for (short i = 0; i < 8; i++)
    #pragma unroll
    for (short e = 0; e < 8; e++) O[i][e] = 0.f;
  float m_a = NEG_BIG, m_b = NEG_BIG, l_a = 0.f, l_b = 0.f;

  for (int kb = k_begin; kb < k_end; kb += 32) {
    // ---- stage rotated K[0:64) + scales: 8 threads per key, 4 rotary pairs each
    {
      const int j = kb + sr;
      const int slot = ring_slot(min(j, length - 1), keep, rs_off, win);
      const uint wa = Kw[(ulong)slot * (D / 8) + (sp >> 1)] >> ((sp & 1) * 16);
      const uint wb = Kw[(ulong)slot * (D / 8) + 4 + (sp >> 1)] >> ((sp & 1) * 16);
      const float s0 = float(Ks[(ulong)slot * NGRP]), m0 = float(Kb4[(ulong)slot * NGRP]);
      // angle addition: cs(kb + r) = cs_base[kb/32] (x) cs_off[r]   (128 KB + 8 KB, cache resident)
      const device float4* cb = (const device float4*)((const device float2*)rope_cs + (ulong)(kb >> 5) * 32 + sp * 4);
      const device float4* co = (const device float4*)((const device float2*)rope_cs + (ulong)(NB_ROWS + sr) * 32 + sp * 4);
      const float4 b01 = cb[0], b23 = cb[1], o01 = co[0], o23 = co[1];
      const float4 c01 = float4(b01.x * o01.x - b01.y * o01.y, b01.y * o01.x + b01.x * o01.y,
                                b01.z * o01.z - b01.w * o01.w, b01.w * o01.z + b01.z * o01.w);
      const float4 c23 = float4(b23.x * o23.x - b23.y * o23.y, b23.y * o23.x + b23.x * o23.y,
                                b23.z * o23.z - b23.w * o23.w, b23.w * o23.z + b23.z * o23.w);
      const float x0 = float(wa & 15u) * s0 + m0, x1 = float((wa >> 4) & 15u) * s0 + m0;
      const float x2 = float((wa >> 8) & 15u) * s0 + m0, x3 = float((wa >> 12) & 15u) * s0 + m0;
      const float y0 = float(wb & 15u) * s0 + m0, y1 = float((wb >> 4) & 15u) * s0 + m0;
      const float y2 = float((wb >> 8) & 15u) * s0 + m0, y3 = float((wb >> 12) & 15u) * s0 + m0;
      threadgroup half* dst = smr + sr * RSMS;
      *(threadgroup half4*)(dst + sp * 4) = half4(x0 * c01.x - y0 * c01.y, x1 * c01.z - y1 * c01.w,
                                                  x2 * c23.x - y2 * c23.y, x3 * c23.z - y3 * c23.w);
      *(threadgroup half4*)(dst + 32 + sp * 4) = half4(y0 * c01.x + x0 * c01.y, y1 * c01.z + x1 * c01.w,
                                                       y2 * c23.x + x2 * c23.y, y3 * c23.z + x3 * c23.w);
      ssc[sr * 16 + sp] = (sp < 4) ? float(Ks[(ulong)slot * NGRP + sp]) : float(Kb4[(ulong)slot * NGRP + sp - 4]);
      ssc[sr * 16 + 8 + sp] = (sp < 4) ? float(Vs[(ulong)slot * NGRP + sp]) : float(Vb4[(ulong)slot * NGRP + sp - 4]);
    }
    int sl[4];
    #pragma unroll
    for (short r = 0; r < 4; r++) sl[r] = ring_slot(min(kb + fm + 8 * r, length - 1), keep, rs_off, win);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- partial S over this SG's 128 dims
    float S0[8], S1[8];
    #pragma unroll
    for (short e = 0; e < 8; e++) { S0[e] = 0.f; S1[e] = 0.f; }
    #pragma unroll
    for (short gi = 0; gi < 2; gi++) {
      const short gq = dh * 2 + gi;
      if (gq == 0) {
        #pragma unroll
        for (short id = 0; id < 4; id++) {
          const int dc = id * 16 + fn;
          half qa[8], k0[8], k1[8];
          const half4 a4 = half4(*(const device bfloat4*)(Qa + dc));
          const half4 b4 = half4(*(const device bfloat4*)(Qb + dc));
          qa[0] = a4.x; qa[1] = a4.y; qa[2] = a4.z; qa[3] = a4.w; qa[4] = b4.x; qa[5] = b4.y; qa[6] = b4.z; qa[7] = b4.w;
          SMLOADR(k0, fm, dc); SMLOADR(k1, 16 + fm, dc);
          nax_mma_b<true, half>(S0, S1, qa, k0, k1);
        }
      } else {
        float T0[8], T1[8];
        #pragma unroll
        for (short e = 0; e < 8; e++) { T0[e] = 0.f; T1[e] = 0.f; }
        #pragma unroll
        for (short id = 0; id < 4; id++) {
          const int dc = gq * 64 + id * 16 + fn;
          half qa[8]; int8_t k0[8], k1[8];
          const half4 a4 = half4(*(const device bfloat4*)(Qa + dc));
          const half4 b4 = half4(*(const device bfloat4*)(Qb + dc));
          qa[0] = a4.x; qa[1] = a4.y; qa[2] = a4.z; qa[3] = a4.w; qa[4] = b4.x; qa[5] = b4.y; qa[6] = b4.z; qa[7] = b4.w;
          Q4LOAD(k0, Kw, sl[0], sl[1], dc); Q4LOAD(k1, Kw, sl[2], sl[3], dc);
          nax_mma_b<true, int8_t>(T0, T1, qa, k0, k1);
        }
        #pragma unroll
        for (short j = 0; j < 4; j++) {
          const float s0 = ssc[(fn + j) * 16 + gq], s1 = ssc[(16 + fn + j) * 16 + gq];
          const float b0 = ssc[(fn + j) * 16 + 4 + gq], b1 = ssc[(16 + fn + j) * 16 + 4 + gq];
          S0[j] += T0[j] * s0 + b0 * qsa[gi]; S0[4 + j] += T0[4 + j] * s0 + b0 * qsb[gi];
          S1[j] += T1[j] * s1 + b1 * qsa[gi]; S1[4 + j] += T1[4 + j] * s1 + b1 * qsb[gi];
        }
      }
    }
    // ---- exchange partial S with the partner SG (fragment order)
    #pragma unroll
    for (short e = 0; e < 8; e++) { sx[(g * 16 + e) * 32 + lane] = S0[e]; sx[(g * 16 + 8 + e) * 32 + lane] = S1[e]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (short e = 0; e < 8; e++) { S0[e] += sx[((g ^ 4) * 16 + e) * 32 + lane]; S1[e] += sx[((g ^ 4) * 16 + 8 + e) * 32 + lane]; }

    // ---- mask + online softmax (lazy rescale); identical in both SGs of a pair
    float mxa = NEG_BIG, mxb = NEG_BIG;
    #pragma unroll
    for (short j = 0; j < 4; j++) {
      const int c0 = kb + fn + j, c1 = kb + 16 + fn + j;
      S0[j]     = (c0 < k_end && c0 <= pos_a) ? S0[j] * sc2 : NEG_BIG;
      S1[j]     = (c1 < k_end && c1 <= pos_a) ? S1[j] * sc2 : NEG_BIG;
      S0[4 + j] = (c0 < k_end && c0 <= pos_b) ? S0[4 + j] * sc2 : NEG_BIG;
      S1[4 + j] = (c1 < k_end && c1 <= pos_b) ? S1[4 + j] * sc2 : NEG_BIG;
      mxa = max(mxa, max(S0[j], S1[j]));
      mxb = max(mxb, max(S0[4 + j], S1[4 + j]));
    }
    mxa = max(mxa, simd_shuffle_xor(mxa, 1)); mxa = max(mxa, simd_shuffle_xor(mxa, 8));
    mxb = max(mxb, simd_shuffle_xor(mxb, 1)); mxb = max(mxb, simd_shuffle_xor(mxb, 8));
    if (simd_any((mxa > m_a + 8.f) || (mxb > m_b + 8.f))) {
      const float mna = max(m_a, mxa), mnb = max(m_b, mxb);
      const float ala = fast::exp2(m_a - mna), alb = fast::exp2(m_b - mnb);
      m_a = mna; m_b = mnb;
      l_a *= ala; l_b *= alb;
      #pragma unroll
      for (short i = 0; i < 8; i++) {
        #pragma unroll
        for (short e = 0; e < 4; e++) { O[i][e] *= ala; O[i][4 + e] *= alb; }
      }
      Ra[0] *= ala; Ra[1] *= ala; Rb[0] *= alb; Rb[1] *= alb;
    }
    float P0[8], P1[8];
    float sa = 0.f, sb = 0.f;
    #pragma unroll
    for (short j = 0; j < 4; j++) {
      P0[j]     = (S0[j] == NEG_BIG) ? 0.f : fast::exp2(S0[j] - m_a);
      P1[j]     = (S1[j] == NEG_BIG) ? 0.f : fast::exp2(S1[j] - m_a);
      P0[4 + j] = (S0[4 + j] == NEG_BIG) ? 0.f : fast::exp2(S0[4 + j] - m_b);
      P1[4 + j] = (S1[4 + j] == NEG_BIG) ? 0.f : fast::exp2(S1[4 + j] - m_b);
      sa += P0[j] + P1[j]; sb += P0[4 + j] + P1[4 + j];
    }
    sa += simd_shuffle_xor(sa, 1); sa += simd_shuffle_xor(sa, 8);
    sb += simd_shuffle_xor(sb, 1); sb += simd_shuffle_xor(sb, 8);
    l_a += sa; l_b += sb;

    // ---- O (own 128 dims) += (P o s^V_g) . Vq_g
    #pragma unroll
    for (short gi = 0; gi < 2; gi++) {
      const short gv = dh * 2 + gi;
      half Pg0[8], Pg1[8];
      #pragma unroll
      for (short j = 0; j < 4; j++) {
        const float s0 = ssc[(fn + j) * 16 + 8 + gv], s1 = ssc[(16 + fn + j) * 16 + 8 + gv];
        Pg0[j] = half(P0[j] * s0); Pg0[4 + j] = half(P0[4 + j] * s0);
        Pg1[j] = half(P1[j] * s1); Pg1[4 + j] = half(P1[4 + j] * s1);
      }
      {
        float ra = 0.f, rb = 0.f;
        #pragma unroll
        for (short j = 0; j < 4; j++) {
          const float b0 = ssc[(fn + j) * 16 + 12 + gv], b1 = ssc[(16 + fn + j) * 16 + 12 + gv];
          ra += P0[j] * b0 + P1[j] * b1; rb += P0[4 + j] * b0 + P1[4 + j] * b1;
        }
        ra += simd_shuffle_xor(ra, 1); ra += simd_shuffle_xor(ra, 8);
        rb += simd_shuffle_xor(rb, 1); rb += simd_shuffle_xor(rb, 8);
        Ra[gi] += ra; Rb[gi] += rb;
      }
      #pragma unroll
      for (short dq = 0; dq < 2; dq++) {
        const int d0 = gv * 64 + dq * 32 + fn, d1 = d0 + 16;
        int8_t v00[8], v01[8], v10[8], v11[8];
        Q4LOAD(v00, Vw, sl[0], sl[1], d0); Q4LOAD(v01, Vw, sl[0], sl[1], d1);
        Q4LOAD(v10, Vw, sl[2], sl[3], d0); Q4LOAD(v11, Vw, sl[2], sl[3], d1);
        const short i0 = gi * 4 + dq * 2;
        nax_mma_b<false, int8_t>(O[i0], O[i0 + 1], Pg0, v00, v01);
        nax_mma_b<false, int8_t>(O[i0], O[i0 + 1], Pg1, v10, v11);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // add the value-minimum term to every dim of its group, then the shared epilogue normalizes
  #pragma unroll
  for (short i = 0; i < 8; i++) {
    #pragma unroll
    for (short e = 0; e < 4; e++) { O[i][e] += Ra[i >> 2]; O[i][4 + e] += Rb[i >> 2]; }
  }
""" + EPILOGUE_V5

Q4_HELPERS = r"""
#define Q4LOAD(dst, BUF, s0, s1, col) {                                                    \
    const uint _x = BUF[(ulong)(s0) * (D / 8) + ((col) >> 3)] >> (((col) & 7) * 4);            \
    const uint _y = BUF[(ulong)(s1) * (D / 8) + ((col) >> 3)] >> (((col) & 7) * 4);            \
    dst[0] = int8_t(_x & 15u); dst[1] = int8_t((_x >> 4) & 15u); dst[2] = int8_t((_x >> 8) & 15u); dst[3] = int8_t((_x >> 12) & 15u); \
    dst[4] = int8_t(_y & 15u); dst[5] = int8_t((_y >> 4) & 15u); dst[6] = int8_t((_y >> 8) & 15u); dst[7] = int8_t((_y >> 12) & 15u); }
"""


# bf16 ring, L >= 64: RoPE dims pre-rotated once per chunk into a logical-order half scratch
# (HKV x length x 64; 8 MiB at 16K), no in-loop staging, double-buffered S exchange -> one barrier
# per 32-key block.  4-9% faster than the staged v5 kernel at L >= 64 on the M5; slower at L = 16.
ROTPASS_BF16_SRC = r"""
  // one thread per (kvh, logical key j, 4 rotary pairs): grid = (8, length, HKV) threads
  const int keep = params[0], cap = params[1], ring_start = params[2], length = params[3];
  const int win = cap - keep, rs_off = ring_start - keep;
  const int sp = thread_position_in_grid.x;      // 0..7 -> pairs sp*4 .. sp*4+3
  const int j = thread_position_in_grid.y;
  const int kvh = thread_position_in_grid.z;
  if (j >= length) return;
  const int slot = ring_slot(j, keep, rs_off, win);
  const device bfloat* Kb = (const device bfloat*)kq + ((ulong)kvh * cap + slot) * D;
  const float4 x = float4(*(const device bfloat4*)(Kb + sp * 4));
  const float4 y = float4(*(const device bfloat4*)(Kb + 32 + sp * 4));
  const device float4* cb = (const device float4*)((const device float2*)rope_cs + (ulong)(j >> 5) * 32 + sp * 4);
  const device float4* co = (const device float4*)((const device float2*)rope_cs + (ulong)(NB_ROWS + (j & 31)) * 32 + sp * 4);
  const float4 b01 = cb[0], b23 = cb[1], o01 = co[0], o23 = co[1];
  const float4 c01 = float4(b01.x * o01.x - b01.y * o01.y, b01.y * o01.x + b01.x * o01.y,
                            b01.z * o01.z - b01.w * o01.w, b01.w * o01.z + b01.z * o01.w);
  const float4 c23 = float4(b23.x * o23.x - b23.y * o23.y, b23.y * o23.x + b23.x * o23.y,
                            b23.z * o23.z - b23.w * o23.w, b23.w * o23.z + b23.z * o23.w);
  device half* dst = kr + ((ulong)kvh * length + j) * 64;
  *(device half4*)(dst + sp * 4) = half4(x.x * c01.x - y.x * c01.y, x.y * c01.z - y.y * c01.w,
                                         x.z * c23.x - y.z * c23.y, x.w * c23.z - y.w * c23.w);
  *(device half4*)(dst + 32 + sp * 4) = half4(y.x * c01.x + x.x * c01.y, y.y * c01.z + x.y * c01.w,
                                              y.z * c23.x + x.z * c23.y, y.w * c23.z + x.w * c23.w);
"""

P1_V9_BF16_SRC = r"""
  const int keep = params[0], cap = params[1], ring_start = params[2], length = params[3];
  const int L = params[4], chunk = params[5], NS = params[6];
  const int win = cap - keep, rs_off = ring_start - keep;
  const float sc2 = scale_arr[0] * 1.44269504089f;

  const int split = threadgroup_position_in_grid.x;
  const int qt = threadgroup_position_in_grid.y;
  const int kvh = threadgroup_position_in_grid.z;
  const int g = simdgroup_index_in_threadgroup;
  const int h = kvh * 4 + (g & 3);
  const int dh = g >> 2;
  const ushort lane = thread_index_in_simdgroup;
  const short qid = lane >> 2;
  const short fm = ((qid & 4) | ((lane >> 1) & 3));
  const short fn = ((qid & 2) | (lane & 1)) * 4;

  const int q0 = qt * 16;
  const int qpos0 = length - L;
  const int row_a = q0 + fm, row_b = q0 + fm + 8;
  const int pos_a = qpos0 + row_a, pos_b = qpos0 + row_b;
  const int last_pos = qpos0 + min(q0 + 15, L - 1);
  const bool ra_ok = row_a < L, rb_ok = row_b < L;
  int k_begin = split * chunk;
  int k_end = min(min(length, k_begin + chunk), last_pos + 1);

  const device bfloat* Qa = Q + ((ulong)h * L + min(row_a, L - 1)) * D;
  const device bfloat* Qb = Q + ((ulong)h * L + min(row_b, L - 1)) * D;
  const device half* KR = kr + (ulong)kvh * length * 64;
  const device bfloat* Kb = (const device bfloat*)kq + (ulong)kvh * cap * D;
  const device bfloat* Vb = (const device bfloat*)vq + (ulong)kvh * cap * D;
  threadgroup float sx[2][8 * 16 * 32];

  float O[8][8];
  #pragma unroll
  for (short i = 0; i < 8; i++)
    #pragma unroll
    for (short e = 0; e < 8; e++) O[i][e] = 0.f;
  float m_a = NEG_BIG, m_b = NEG_BIG, l_a = 0.f, l_b = 0.f;
  int buf = 0;

  for (int kb = k_begin; kb < k_end; kb += 32, buf ^= 1) {
    int sl[4], jr[4];
    #pragma unroll
    for (short r = 0; r < 4; r++) { jr[r] = min(kb + fm + 8 * r, length - 1); sl[r] = ring_slot(jr[r], keep, rs_off, win); }
    float S0[8], S1[8];
    #pragma unroll
    for (short e = 0; e < 8; e++) { S0[e] = 0.f; S1[e] = 0.f; }
    if (dh == 0) {
      // rotary group from the pre-rotated scratch
      #pragma unroll
      for (short id = 0; id < 4; id++) {
        const int dc = id * 16 + fn;
        half qa[8], k0[8], k1[8];
        const half4 a4 = half4(*(const device bfloat4*)(Qa + dc)), b4 = half4(*(const device bfloat4*)(Qb + dc));
        qa[0] = a4.x; qa[1] = a4.y; qa[2] = a4.z; qa[3] = a4.w; qa[4] = b4.x; qa[5] = b4.y; qa[6] = b4.z; qa[7] = b4.w;
        const half4 t0 = *(const device half4*)(KR + (ulong)jr[0] * 64 + dc), t1 = *(const device half4*)(KR + (ulong)jr[1] * 64 + dc);
        const half4 t2 = *(const device half4*)(KR + (ulong)jr[2] * 64 + dc), t3 = *(const device half4*)(KR + (ulong)jr[3] * 64 + dc);
        k0[0] = t0.x; k0[1] = t0.y; k0[2] = t0.z; k0[3] = t0.w; k0[4] = t1.x; k0[5] = t1.y; k0[6] = t1.z; k0[7] = t1.w;
        k1[0] = t2.x; k1[1] = t2.y; k1[2] = t2.z; k1[3] = t2.w; k1[4] = t3.x; k1[5] = t3.y; k1[6] = t3.z; k1[7] = t3.w;
        nax_mma_g<true, half, half>(S0, S1, qa, k0, k1);
      }
    }
    #pragma unroll
    for (short id = 0; id < 8; id++) {
      if (dh == 0 && id < 4) continue;
      const int dc = dh * 128 + id * 16 + fn;
      bfloat qa[8], k0[8], k1[8];
      const bfloat4 a4 = *(const device bfloat4*)(Qa + dc), b4 = *(const device bfloat4*)(Qb + dc);
      qa[0] = a4.x; qa[1] = a4.y; qa[2] = a4.z; qa[3] = a4.w; qa[4] = b4.x; qa[5] = b4.y; qa[6] = b4.z; qa[7] = b4.w;
      BFLOAD(k0, Kb, sl[0], sl[1], dc); BFLOAD(k1, Kb, sl[2], sl[3], dc);
      nax_mma_g<true, bfloat, bfloat>(S0, S1, qa, k0, k1);
    }
    // exchange partial S with the partner (double-buffered: one barrier per block)
    #pragma unroll
    for (short e = 0; e < 8; e++) { sx[buf][(g * 16 + e) * 32 + lane] = S0[e]; sx[buf][(g * 16 + 8 + e) * 32 + lane] = S1[e]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (short e = 0; e < 8; e++) { S0[e] += sx[buf][((g ^ 4) * 16 + e) * 32 + lane]; S1[e] += sx[buf][((g ^ 4) * 16 + 8 + e) * 32 + lane]; }

    float mxa = NEG_BIG, mxb = NEG_BIG;
    #pragma unroll
    for (short j = 0; j < 4; j++) {
      const int c0 = kb + fn + j, c1 = kb + 16 + fn + j;
      S0[j]     = (c0 < k_end && c0 <= pos_a) ? S0[j] * sc2 : NEG_BIG;
      S1[j]     = (c1 < k_end && c1 <= pos_a) ? S1[j] * sc2 : NEG_BIG;
      S0[4 + j] = (c0 < k_end && c0 <= pos_b) ? S0[4 + j] * sc2 : NEG_BIG;
      S1[4 + j] = (c1 < k_end && c1 <= pos_b) ? S1[4 + j] * sc2 : NEG_BIG;
      mxa = max(mxa, max(S0[j], S1[j]));
      mxb = max(mxb, max(S0[4 + j], S1[4 + j]));
    }
    mxa = max(mxa, simd_shuffle_xor(mxa, 1)); mxa = max(mxa, simd_shuffle_xor(mxa, 8));
    mxb = max(mxb, simd_shuffle_xor(mxb, 1)); mxb = max(mxb, simd_shuffle_xor(mxb, 8));
    if (simd_any((mxa > m_a + 8.f) || (mxb > m_b + 8.f))) {
      const float mna = max(m_a, mxa), mnb = max(m_b, mxb);
      const float ala = fast::exp2(m_a - mna), alb = fast::exp2(m_b - mnb);
      m_a = mna; m_b = mnb;
      l_a *= ala; l_b *= alb;
      #pragma unroll
      for (short i = 0; i < 8; i++) {
        #pragma unroll
        for (short e = 0; e < 4; e++) { O[i][e] *= ala; O[i][4 + e] *= alb; }
      }
    }
    float P0[8], P1[8];
    float sa = 0.f, sb = 0.f;
    #pragma unroll
    for (short j = 0; j < 4; j++) {
      P0[j]     = (S0[j] == NEG_BIG) ? 0.f : fast::exp2(S0[j] - m_a);
      P1[j]     = (S1[j] == NEG_BIG) ? 0.f : fast::exp2(S1[j] - m_a);
      P0[4 + j] = (S0[4 + j] == NEG_BIG) ? 0.f : fast::exp2(S0[4 + j] - m_b);
      P1[4 + j] = (S1[4 + j] == NEG_BIG) ? 0.f : fast::exp2(S1[4 + j] - m_b);
      sa += P0[j] + P1[j]; sb += P0[4 + j] + P1[4 + j];
    }
    sa += simd_shuffle_xor(sa, 1); sa += simd_shuffle_xor(sa, 8);
    sb += simd_shuffle_xor(sb, 1); sb += simd_shuffle_xor(sb, 8);
    l_a += sa; l_b += sb;

    half Ph0[8], Ph1[8];
    #pragma unroll
    for (short e = 0; e < 8; e++) { Ph0[e] = half(P0[e]); Ph1[e] = half(P1[e]); }
    #pragma unroll
    for (short dp = 0; dp < 4; dp++) {
      const int d0 = dh * 128 + dp * 32 + fn, d1 = d0 + 16;
      bfloat v00[8], v01[8], v10[8], v11[8];
      BFLOAD(v00, Vb, sl[0], sl[1], d0); BFLOAD(v01, Vb, sl[0], sl[1], d1);
      BFLOAD(v10, Vb, sl[2], sl[3], d0); BFLOAD(v11, Vb, sl[2], sl[3], d1);
      nax_mma_g<false, half, bfloat>(O[dp * 2], O[dp * 2 + 1], Ph0, v00, v01);
      nax_mma_g<false, half, bfloat>(O[dp * 2], O[dp * 2 + 1], Ph1, v10, v11);
    }
  }
""" + EPILOGUE_V5

P2_SRC = r"""
  // one thread per (row, head, 8 dims); grid x = L*HQ*(D/8)
  const uint t = thread_position_in_grid.x;
  const int NS = params[6], L = params[4];
  const uint d8 = t % (D / 8);
  const uint rh = t / (D / 8);            // row*HQ + h
  if (rh >= (uint)(L * HQ_)) return;
  float M = NEG_BIG;
  for (int s = 0; s < NS; s++) M = max(M, part_ml[((ulong)s * L * HQ_ + rh) * 2]);
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float den = 0.f;
  for (int s = 0; s < NS; s++) {
    const float m = part_ml[((ulong)s * L * HQ_ + rh) * 2], l = part_ml[((ulong)s * L * HQ_ + rh) * 2 + 1];
    if (l == 0.f) continue;
    const float w = l * fast::exp2(m - M);
    den += w;
    const device half* po = part_o + ((ulong)s * L * HQ_ + rh) * D + d8 * 8;
    #pragma unroll
    for (short e = 0; e < 8; e++) acc[e] += w * float(po[e]);
  }
  const float inv = den > 0.f ? 1.f / den : 0.f;
  #pragma unroll
  for (short e = 0; e < 8; e++) out[(ulong)rh * D + d8 * 8 + e] = bfloat(acc[e] * inv);
"""


def nax_available() -> bool:
    """True on GPUs with neural accelerators (Apple M5 / applegpu_g17 and later)."""
    try:
        arch = str(mx.device_info().get("architecture", ""))
    except Exception:
        return False
    digits = "".join(ch for ch in arch.split("_g")[-1] if ch.isdigit()) if "_g" in arch else ""
    return bool(digits) and int(digits) >= 17


@lru_cache(maxsize=8)
def _kernels(kv_mode: str, nb_rows: int):
    defs = (
        f"\n#define D {D}\n#define NGRP {D // 64}\n#define HQ_ {HQ}\n#define RSMS 72\n#define NB_ROWS {nb_rows}\n"
    )
    q4 = kv_mode == "q4"
    p1 = mx.fast.metal_kernel(
        name=f"tinyjarvis_ring_prefill_nax_{kv_mode}_nb{nb_rows}",
        input_names=(["Q", "kq", "ks", "kb4", "vq", "vs", "vb4", "rope_cs", "scale_arr", "params", "dep"] if q4
                     else ["Q", "kq", "ks", "vq", "vs", "rope_cs", "scale_arr", "params", "dep"]),
        output_names=["part_o", "part_ml", "out"],
        source={"q8": P1_V5_SRC, "q4": P1_V5_Q4_SRC, "bf16": P1_V5_BF16_SRC}[kv_mode],
        header=HEADER + defs + V3_HELPERS + BF16_HELPERS + Q4_HELPERS,
    )
    p2 = mx.fast.metal_kernel(
        name="tinyjarvis_ring_prefill_reduce",
        input_names=["part_o", "part_ml", "params"],
        output_names=["out"],
        source=P2_SRC,
        header=HEADER + defs,
    )
    return p1, p2


@lru_cache(maxsize=8)
def _kernels_bf16_prerot(nb_rows: int):
    defs = f"\n#define D {D}\n#define NGRP {D // 64}\n#define HQ_ {HQ}\n#define NB_ROWS {nb_rows}\n"
    rot = mx.fast.metal_kernel(
        name=f"tinyjarvis_ring_rotpass_bf16_nb{nb_rows}",
        input_names=["kq", "ks", "rope_cs", "params", "dep"],
        output_names=["kr"],
        source=ROTPASS_BF16_SRC,
        header=HEADER + defs,
    )
    p1 = mx.fast.metal_kernel(
        name=f"tinyjarvis_ring_prefill_nax_bf16_prerot_nb{nb_rows}",
        input_names=["Q", "kr", "kq", "ks", "vq", "vs", "scale_arr", "params"],
        output_names=["part_o", "part_ml", "out"],
        source=P1_V9_BF16_SRC,
        header=HEADER + defs + V3_HELPERS + BF16_HELPERS,
    )
    return rot, p1


PREROT_MIN_L = 64


@lru_cache(maxsize=4)
def rope_cos_sin_blocked(cap: int, base: float = 1e7) -> mx.array:
    """[cap/32 + 1 + 32, ROT/2] float2: rows b < cap/32+1 hold cs(32*b); row NB_ROWS + r holds cs(r)."""
    half = ROT // 2
    inv = (1.0 / (base ** (mx.arange(0, half, dtype=mx.float32) * (2.0 / ROT))))[None, :]
    nb = -(-cap // 32) + 1
    pb = (mx.arange(nb, dtype=mx.float32) * 32)[:, None] * inv
    po = mx.arange(32, dtype=mx.float32)[:, None] * inv
    ang = mx.concatenate([pb, po], axis=0)
    t = mx.stack([mx.cos(ang), mx.sin(ang)], axis=-1).astype(mx.float32)
    mx.eval(t)
    return t


def choose_splits(L: int, length: int, target_tgs: int = 160, min_chunk: int = 256) -> int:
    tgs = ((L + 15) // 16) * HKV
    ns = max(1, -(-target_tgs // tgs))
    return min(ns, max(1, length // min_chunk))


def ring_prefill_attention(
    q_rot: mx.array,
    kv: tuple[mx.array, ...],
    *,
    kv_mode: str,
    keep: int,
    capacity: int,
    ring_start: int,
    length: int,
    scale: float,
    rope_base: float = 1e7,
    n_splits: int | None = None,
    dep: mx.array | None = None,
) -> mx.array:
    """Causal chunk attention of the last L logical positions over the whole ring.

    q_rot: [1, HQ, L, D] bf16, RoPE'd at logical positions length-L .. length-1.
    kv: ring buffers *after* the chunk was appended (bf16: keys, values; q8: k_q, k_s, v_q, v_s;
        q4: k_q, k_s, k_b, v_q, v_s, v_b).
    dep: the ring-write kernel's dependency token, so the write is ordered before the read
         without a CPU sync.
    Returns [1, L, HQ, D] bf16.
    """
    L = int(q_rot.shape[2])
    if kv_mode == "q8":
        kq, ks, vq, vs = kv
        kv_in = [kq, ks, vq, vs]
    elif kv_mode == "q4":
        kv_in = list(kv)  # k_q, k_s, k_b, v_q, v_s, v_b
    elif kv_mode == "bf16":
        kq, vq = kv
        kv_in = [kq, _dummy(), vq, _dummy()]
    else:
        raise ValueError(f"ring_prefill_attention supports bf16, q8 and q4 rings, not {kv_mode!r}")
    ns = n_splits or choose_splits(L, length)
    chunk = -(-length // ns)
    chunk = -(-chunk // 32) * 32
    ns = -(-length // chunk)
    nb_rows = -(-capacity // 32) + 1
    p1, p2 = _kernels(kv_mode, nb_rows)
    params = mx.array([keep, capacity, ring_start, length, L, chunk, ns], dtype=mx.int32)
    scale_arr = mx.array([scale], dtype=mx.float32)
    dep_in = dep if dep is not None else _dummy_i32()
    part_shapes = [(1,), (1,), (1, L, HQ, D)] if ns == 1 else [(ns, L, HQ, D), (ns, L, HQ, 2), (1,)]
    if kv_mode == "bf16" and L >= PREROT_MIN_L:
        rot, p1b = _kernels_bf16_prerot(nb_rows)
        (kr,) = rot(
            inputs=[kv_in[0], kv_in[1], rope_cos_sin_blocked(capacity, rope_base), params, dep_in],
            grid=(8, length, HKV),
            threadgroup=(8, 32, 1),
            output_shapes=[(HKV, length, 64)],
            output_dtypes=[mx.float16],
        )
        part_o, part_ml, out = p1b(
            inputs=[mx.contiguous(q_rot), kr, kv_in[0], kv_in[1], kv_in[2], kv_in[3], scale_arr, params],
            grid=(ns * 256, (L + 15) // 16, HKV),
            threadgroup=(256, 1, 1),
            output_shapes=part_shapes,
            output_dtypes=[mx.float16, mx.float32, mx.bfloat16],
        )
    else:
        part_o, part_ml, out = p1(
            inputs=[mx.contiguous(q_rot), *kv_in, rope_cos_sin_blocked(capacity, rope_base), scale_arr, params, dep_in],
            grid=(ns * 256, (L + 15) // 16, HKV),
            threadgroup=(256, 1, 1),
            output_shapes=part_shapes,
            output_dtypes=[mx.float16, mx.float32, mx.bfloat16],
        )
    if ns == 1:
        return out
    n_thr = L * HQ * (D // 8)
    (out,) = p2(
        inputs=[part_o, part_ml, params],
        grid=(-(-n_thr // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, L, HQ, D)],
        output_dtypes=[mx.bfloat16],
    )
    return out


@lru_cache(maxsize=1)
def _dummy() -> mx.array:
    a = mx.zeros((1,), dtype=mx.bfloat16)
    mx.eval(a)
    return a


@lru_cache(maxsize=1)
def _dummy_i32() -> mx.array:
    a = mx.zeros((1,), dtype=mx.int32)
    mx.eval(a)
    return a
