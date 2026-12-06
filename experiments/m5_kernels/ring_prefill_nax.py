"""M5 Neural-Accelerator (NAX) ring-buffer chunked-prefill attention for Qwen3.5 full-attn layers.

The streaming agent ingests observations in chunks (L = 16..512 tokens). The current
harness path for L > 1 (`RingSinkCache.attend`) materializes the whole logical ring per
layer per chunk: dequantize Q8 -> bf16, concatenate the wrapped segments, re-apply RoPE to
every key, then call `mx.fast.scaled_dot_product_attention`. At a 16K ring that is
~100-200 MB of transient memory and DRAM traffic per layer per chunk.

This kernel reads the ring in place:
  * Q8 (or BF16) keys/values dequantized in registers (char4 loads, per-64 group scale),
  * NeoX partial RoPE (dims [0, 64), pairs (d, d+32), base 1e7) applied to K in registers
    at each key's logical position,
  * logical -> physical ring slot mapping (sink [0, keep) + circular window),
  * causal mask for the new chunk (queries are the last L logical positions),
  * QK^T and PV on the M5 GPU Neural Accelerators via MetalPerformancePrimitives
    `matmul2d` cooperative tensors (16x32x16 simdgroup fragments, MLX BaseNAXFrag layout),
  * split-K (flash-decoding) over the ring when the chunk is too short to fill the GPU,
    with a tiny reduce pass; NS == 1 writes the final bf16 output directly.

Output layout is [1, L, Hq, D] so the caller's transpose+reshape to [1, L, Hq*D] is free.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

HQ, HKV, D, ROT = 16, 4, 256, 64

HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define NEG_BIG (-3.0e38f)

// One simdgroup MMA on the M5 neural accelerators:  C[16x32] += A[16x16] * B[16x32]
// (B given as two 16x16 frags, either K-major (transpose_b) or N-major).
template <bool TB>
METAL_FUNC void nax_mma(thread float (&c0)[8], thread float (&c1)[8],
                        thread const half (&a)[8],
                        thread const half (&b0)[8], thread const half (&b1)[8]) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, TB, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
  #pragma unroll
  for (short i = 0; i < 8; i++) { ca[i] = a[i]; cb[i] = b0[i]; cb[8 + i] = b1[i]; cc[i] = c0[i]; cc[8 + i] = c1[i]; }
  op.run(ca, cb, cc);
  #pragma unroll
  for (short i = 0; i < 8; i++) { c0[i] = cc[i]; c1[i] = cc[8 + i]; }
}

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

// int8 x int8 -> int32 on the NAX (2x the fp16 rate on M5)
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

# KV loaders: fill one 16x16 frag (rows = 2 keys {fm, fm+8} of a 16-key group, cols fn..fn+3
# of a 16-dim group) as half.  `slot` is the physical ring slot of each of the 2 rows.
LOAD_Q8 = r"""
#define LOAD_KV(dst, QBUF, SBUF, slot0, slot1, dcol)                                      \
  {                                                                                        \
    char4 _a = *((const device char4*)(QBUF + (ulong)(slot0) * D + (dcol)));               \
    char4 _b = *((const device char4*)(QBUF + (ulong)(slot1) * D + (dcol)));               \
    float _sa = float(SBUF[(ulong)(slot0) * NGRP + ((dcol) >> 6)]);                        \
    float _sb = float(SBUF[(ulong)(slot1) * NGRP + ((dcol) >> 6)]);                        \
    dst[0] = half(float(_a.x) * _sa); dst[1] = half(float(_a.y) * _sa);                    \
    dst[2] = half(float(_a.z) * _sa); dst[3] = half(float(_a.w) * _sa);                    \
    dst[4] = half(float(_b.x) * _sb); dst[5] = half(float(_b.y) * _sb);                    \
    dst[6] = half(float(_b.z) * _sb); dst[7] = half(float(_b.w) * _sb);                    \
  }
"""

LOAD8_Q8 = r"""
#define LOAD8(dst, QBUF, SBUF, slot, d0)                                                   \
  {                                                                                        \
    const char4 _a = *((const device char4*)(QBUF + (ulong)(slot) * D + (d0)));            \
    const char4 _b = *((const device char4*)(QBUF + (ulong)(slot) * D + (d0) + 4));        \
    const float _s = float(SBUF[(ulong)(slot) * NGRP + ((d0) >> 6)]);                      \
    dst[0] = _a.x * _s; dst[1] = _a.y * _s; dst[2] = _a.z * _s; dst[3] = _a.w * _s;        \
    dst[4] = _b.x * _s; dst[5] = _b.y * _s; dst[6] = _b.z * _s; dst[7] = _b.w * _s;        \
  }
"""

LOAD8_BF16 = r"""
#define LOAD8(dst, QBUF, SBUF, slot, d0)                                                   \
  {                                                                                        \
    const bfloat4 _a = *((const device bfloat4*)(QBUF + (ulong)(slot) * D + (d0)));        \
    const bfloat4 _b = *((const device bfloat4*)(QBUF + (ulong)(slot) * D + (d0) + 4));    \
    dst[0] = _a.x; dst[1] = _a.y; dst[2] = _a.z; dst[3] = _a.w;                            \
    dst[4] = _b.x; dst[5] = _b.y; dst[6] = _b.z; dst[7] = _b.w;                            \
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

LOAD_BF16 = r"""
#define LOAD_KV(dst, QBUF, SBUF, slot0, slot1, dcol)                                      \
  {                                                                                        \
    const device bfloat* _pa = QBUF + (ulong)(slot0) * D + (dcol);                         \
    const device bfloat* _pb = QBUF + (ulong)(slot1) * D + (dcol);                         \
    dst[0] = half(_pa[0]); dst[1] = half(_pa[1]); dst[2] = half(_pa[2]); dst[3] = half(_pa[3]); \
    dst[4] = half(_pb[0]); dst[5] = half(_pb[1]); dst[6] = half(_pb[2]); dst[7] = half(_pb[3]); \
  }
"""

EPILOGUE = r"""
  // ---- epilogue
  if (NS == 1) {
    const float ia = l_a > 0.f ? 1.f / l_a : 0.f, ib = l_b > 0.f ? 1.f / l_b : 0.f;
    #pragma unroll
    for (short i = 0; i < 16; i++) {
      const int dc = i * 16 + fn;
      #pragma unroll
      for (short j = 0; j < 4; j++) {
        if (ra_ok) out[((ulong)row_a * HQ_ + h) * D + dc + j] = bfloat(O[i][j] * ia);
        if (rb_ok) out[((ulong)row_b * HQ_ + h) * D + dc + j] = bfloat(O[i][4 + j] * ib);
      }
    }
  } else {
    // partial (normalized, half) + (m, l) for the reduce pass; layout [NS, L, HQ, D]
    const float ia = l_a > 0.f ? 1.f / l_a : 0.f, ib = l_b > 0.f ? 1.f / l_b : 0.f;
    #pragma unroll
    for (short i = 0; i < 16; i++) {
      const int dc = i * 16 + fn;
      #pragma unroll
      for (short j = 0; j < 4; j++) {
        if (ra_ok) part_o[(((ulong)split * L + row_a) * HQ_ + h) * D + dc + j] = half(O[i][j] * ia);
        if (rb_ok) part_o[(((ulong)split * L + row_b) * HQ_ + h) * D + dc + j] = half(O[i][4 + j] * ib);
      }
    }
    if (fn == 0) {
      if (ra_ok) { part_ml[(((ulong)split * L + row_a) * HQ_ + h) * 2] = m_a; part_ml[(((ulong)split * L + row_a) * HQ_ + h) * 2 + 1] = l_a; }
      if (rb_ok) { part_ml[(((ulong)split * L + row_b) * HQ_ + h) * 2] = m_b; part_ml[(((ulong)split * L + row_b) * HQ_ + h) * 2 + 1] = l_b; }
    }
  }
"""

P1_SRC = r"""
  // grid: TG = (split, qtile, kv_head); 4 simdgroups / TG, simdgroup g -> q head kvh*4+g
  const int keep = params[0], cap = params[1], ring_start = params[2], length = params[3];
  const int L = params[4], chunk = params[5], NS = params[6];
  const int win = cap - keep, rs_off = ring_start - keep;
  const float sc2 = scale_arr[0] * 1.44269504089f;

  const int split = threadgroup_position_in_grid.x;
  const int qt = threadgroup_position_in_grid.y;
  const int kvh = threadgroup_position_in_grid.z;
  const int g = simdgroup_index_in_threadgroup;
  const int h = kvh * 4 + g;
  const ushort lane = thread_index_in_simdgroup;
  const short qid = lane >> 2;
  const short fm = ((qid & 4) | ((lane >> 1) & 3));
  const short fn = ((qid & 2) | (lane & 1)) * 4;

  const int q0 = qt * 16;                      // first query row of this tile
  const int qpos0 = length - L;                // logical position of query row 0
  const int row_a = q0 + fm, row_b = q0 + fm + 8;
  const int pos_a = qpos0 + row_a, pos_b = qpos0 + row_b;
  const int last_pos = qpos0 + min(q0 + 15, L - 1);

  int k_begin = split * chunk;
  int k_end = min(length, k_begin + chunk);
  k_end = min(k_end, last_pos + 1);           // causal: nothing past the tile's last query

  const device bfloat* Qh = Q + ((ulong)h * L) * D;
  const device KT* Kq = kq + (ulong)kvh * cap * D;
  const device KT* Vq = vq + (ulong)kvh * cap * D;
  auto Ks = ks + (ulong)kvh * cap * NGRP;
  auto Vs = vs + (ulong)kvh * cap * NGRP;

  float O[16][8];
  #pragma unroll
  for (short i = 0; i < 16; i++)
    #pragma unroll
    for (short e = 0; e < 8; e++) O[i][e] = 0.f;
  float m_a = NEG_BIG, m_b = NEG_BIG, l_a = 0.f, l_b = 0.f;

  // rope frequencies for this lane's 4 rotary columns in frags 0/1 (dims fn..fn+3, 16+fn..)
  float invf0[4], invf1[4];
  #pragma unroll
  for (short j = 0; j < 4; j++) { invf0[j] = rope_tab[fn + j]; invf1[j] = rope_tab[16 + fn + j]; }

  const bool ra_ok = row_a < L, rb_ok = row_b < L;

  for (int kb = k_begin; kb < k_end; kb += 32) {
    // physical slots of this lane's 4 key rows: (fm, fm+8) of each 16-key half
    int jk[4] = {kb + fm, kb + fm + 8, kb + 16 + fm, kb + 16 + fm + 8};
    int sl[4];
    #pragma unroll
    for (short r = 0; r < 4; r++) sl[r] = ring_slot(min(jk[r], length - 1), keep, rs_off, win);

    float S0[8], S1[8];
    #pragma unroll
    for (short e = 0; e < 8; e++) { S0[e] = 0.f; S1[e] = 0.f; }

    // ---- rotary dims [0, 64): load 4 K frags per 16-key half, rotate, 4 MMAs
    {
      half kr[2][4][8];
      #pragma unroll
      for (short hf = 0; hf < 2; hf++)
        #pragma unroll
        for (short id = 0; id < 4; id++)
          LOAD_KV(kr[hf][id], Kq, Ks, sl[hf * 2], sl[hf * 2 + 1], id * 16 + fn);
      #pragma unroll
      for (short hf = 0; hf < 2; hf++) {
        #pragma unroll
        for (short rr = 0; rr < 2; rr++) {
          const float p = float(jk[hf * 2 + rr]);
          #pragma unroll
          for (short j = 0; j < 4; j++) {
            #pragma unroll
            for (short f = 0; f < 2; f++) {      // frag f in {0,1} pairs with frag f+2
              const float th = p * (f == 0 ? invf0[j] : invf1[j]);
#ifdef NO_ROPE
              float sn = 0.f, cs = 1.f;
#else
              float sn, cs; sn = sincos(th, cs);
#endif
              const short e = rr * 4 + j;
              const float x1 = float(kr[hf][f][e]), x2 = float(kr[hf][f + 2][e]);
              kr[hf][f][e] = half(x1 * cs - x2 * sn);
              kr[hf][f + 2][e] = half(x2 * cs + x1 * sn);
            }
          }
        }
      }
      #pragma unroll
      for (short id = 0; id < 4; id++) {
        half qa[8];
        const int dc = id * 16 + fn;
        #pragma unroll
        for (short j = 0; j < 4; j++) {
          qa[j] = ra_ok ? half(Qh[(ulong)row_a * D + dc + j]) : half(0);
          qa[4 + j] = rb_ok ? half(Qh[(ulong)row_b * D + dc + j]) : half(0);
        }
        nax_mma<true>(S0, S1, qa, kr[0][id], kr[1][id]);
      }
    }
    // ---- plain dims [64, 256)
    #pragma unroll(4)
    for (short id = 4; id < 16; id++) {
      half qa[8], k0[8], k1[8];
      const int dc = id * 16 + fn;
      #pragma unroll
      for (short j = 0; j < 4; j++) {
        qa[j] = ra_ok ? half(Qh[(ulong)row_a * D + dc + j]) : half(0);
        qa[4 + j] = rb_ok ? half(Qh[(ulong)row_b * D + dc + j]) : half(0);
      }
      LOAD_KV(k0, Kq, Ks, sl[0], sl[1], dc);
      LOAD_KV(k1, Kq, Ks, sl[2], sl[3], dc);
      nax_mma<true>(S0, S1, qa, k0, k1);
    }

    // ---- scale, mask (length, causal), online softmax (rows a=fm, b=fm+8)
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
    const float mna = max(m_a, mxa), mnb = max(m_b, mxb);
    const float ala = fast::exp2(m_a - mna), alb = fast::exp2(m_b - mnb);
    m_a = mna; m_b = mnb;
    half P0[8], P1[8];
    float sa = 0.f, sb = 0.f;
    #pragma unroll
    for (short j = 0; j < 4; j++) {
      float p;
      p = (S0[j] == NEG_BIG) ? 0.f : fast::exp2(S0[j] - mna); sa += p; P0[j] = half(p);
      p = (S1[j] == NEG_BIG) ? 0.f : fast::exp2(S1[j] - mna); sa += p; P1[j] = half(p);
      p = (S0[4 + j] == NEG_BIG) ? 0.f : fast::exp2(S0[4 + j] - mnb); sb += p; P0[4 + j] = half(p);
      p = (S1[4 + j] == NEG_BIG) ? 0.f : fast::exp2(S1[4 + j] - mnb); sb += p; P1[4 + j] = half(p);
    }
    sa += simd_shuffle_xor(sa, 1); sa += simd_shuffle_xor(sa, 8);
    sb += simd_shuffle_xor(sb, 1); sb += simd_shuffle_xor(sb, 8);
    l_a = l_a * ala + sa; l_b = l_b * alb + sb;
    #pragma unroll
    for (short i = 0; i < 16; i++) {
      #pragma unroll
      for (short e = 0; e < 4; e++) { O[i][e] *= ala; O[i][4 + e] *= alb; }
    }

    // ---- O[16x256] += P[16x32] . V[32x256]
    // V frag (rows = keys fm, fm+8 of a 16-key half; cols = dims) is the N-major B operand.
#ifndef NO_PV
    #pragma unroll(2)
    for (short dp = 0; dp < 8; dp++) {
      half v00[8], v01[8], v10[8], v11[8];
      const int d0 = dp * 32 + fn, d1 = dp * 32 + 16 + fn;
      LOAD_KV(v00, Vq, Vs, sl[0], sl[1], d0);
      LOAD_KV(v01, Vq, Vs, sl[0], sl[1], d1);
      LOAD_KV(v10, Vq, Vs, sl[2], sl[3], d0);
      LOAD_KV(v11, Vq, Vs, sl[2], sl[3], d1);
      nax_mma<false>(O[dp * 2], O[dp * 2 + 1], P0, v00, v01);
      nax_mma<false>(O[dp * 2], O[dp * 2 + 1], P1, v10, v11);
    }
#endif
  }

""" + EPILOGUE



P1_V2_SRC = r"""
  // v2: per-TG cooperative staging of each 32-key K (dequant + RoPE via table) and V tile
  // into threadgroup memory, shared by the 4 GQA heads (one simdgroup each).
  const int keep = params[0], cap = params[1], ring_start = params[2], length = params[3];
  const int L = params[4], chunk = params[5], NS = params[6];
  const int win = cap - keep, rs_off = ring_start - keep;
  const float sc2 = scale_arr[0] * 1.44269504089f;

  const int split = threadgroup_position_in_grid.x;
  const int qt = threadgroup_position_in_grid.y;
  const int kvh = threadgroup_position_in_grid.z;
  const int g = simdgroup_index_in_threadgroup;
  const int h = kvh * 4 + g;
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

  const device bfloat* Qh = Q + ((ulong)h * L) * D;
  const device KT* Kq = kq + (ulong)kvh * cap * D;
  const device KT* Vq = vq + (ulong)kvh * cap * D;
  auto Ks = ks + (ulong)kvh * cap * NGRP;
  auto Vs = vs + (ulong)kvh * cap * NGRP;

  threadgroup half sm[32 * SMS];

  // staging role: key row sr = tid / 4, part sp = tid % 4
  const short sr = tid >> 2, sp = tid & 3;

#ifdef Q_REG
  half qr[16][8];
  #pragma unroll
  for (short id = 0; id < 16; id++) {
    const int dc = id * 16 + fn;
    #pragma unroll
    for (short j = 0; j < 4; j++) {
      qr[id][j] = ra_ok ? half(Qh[(ulong)row_a * D + dc + j]) : half(0);
      qr[id][4 + j] = rb_ok ? half(Qh[(ulong)row_b * D + dc + j]) : half(0);
    }
  }
#endif

  float O[16][8];
  #pragma unroll
  for (short i = 0; i < 16; i++)
    #pragma unroll
    for (short e = 0; e < 8; e++) O[i][e] = 0.f;
  float m_a = NEG_BIG, m_b = NEG_BIG, l_a = 0.f, l_b = 0.f;

  for (int kb = k_begin; kb < k_end; kb += 32) {
    // ---------------- stage K tile (dequant + RoPE) ----------------
#ifndef SKIP_STAGE
    {
      const int j = kb + sr;
      const int slot = ring_slot(min(j, length - 1), keep, rs_off, win);
      threadgroup half* dst = sm + sr * SMS;
      // rotary pairs: dims [sp*8, sp*8+8) with partners +32
      float x1[8], x2[8];
      LOAD8(x1, Kq, Ks, slot, sp * 8);
      LOAD8(x2, Kq, Ks, slot, 32 + sp * 8);
      const device float2* cs = (const device float2*)rope_cs + (ulong)min(j, cap - 1) * 32 + sp * 8;
      #pragma unroll
      for (short e = 0; e < 8; e++) {
        const float2 c = cs[e];
        const float a = x1[e], b = x2[e];
        x1[e] = a * c.x - b * c.y;
        x2[e] = b * c.x + a * c.y;
      }
      #pragma unroll
      for (short e = 0; e < 8; e += 4) {
        *(threadgroup half4*)(dst + sp * 8 + e) = half4(x1[e], x1[e + 1], x1[e + 2], x1[e + 3]);
        *(threadgroup half4*)(dst + 32 + sp * 8 + e) = half4(x2[e], x2[e + 1], x2[e + 2], x2[e + 3]);
      }
      // plain dims [64 + sp*48, +48)
      #pragma unroll
      for (short c8 = 0; c8 < 6; c8++) {
        float y[8];
        const int d0 = 64 + sp * 48 + c8 * 8;
        LOAD8(y, Kq, Ks, slot, d0);
        *(threadgroup half4*)(dst + d0) = half4(y[0], y[1], y[2], y[3]);
        *(threadgroup half4*)(dst + d0 + 4) = half4(y[4], y[5], y[6], y[7]);
      }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---------------- S = Q K^T ----------------
    float S0[8], S1[8];
    #pragma unroll
    for (short e = 0; e < 8; e++) { S0[e] = 0.f; S1[e] = 0.f; }
    #pragma unroll(4)
    for (short id = 0; id < 16; id++) {
      const int dc = id * 16 + fn;
      half qa[8], k0[8], k1[8];
#ifdef Q_REG
      #pragma unroll
      for (short e = 0; e < 8; e++) qa[e] = qr[id][e];
#else
      {
        half4 a4 = ra_ok ? half4(*(const device bfloat4*)(Qh + (ulong)row_a * D + dc)) : half4(0);
        half4 b4 = rb_ok ? half4(*(const device bfloat4*)(Qh + (ulong)row_b * D + dc)) : half4(0);
        qa[0] = a4.x; qa[1] = a4.y; qa[2] = a4.z; qa[3] = a4.w;
        qa[4] = b4.x; qa[5] = b4.y; qa[6] = b4.z; qa[7] = b4.w;
      }
#endif
      {
        half4 t0 = *(threadgroup half4*)(sm + fm * SMS + dc);
        half4 t1 = *(threadgroup half4*)(sm + (fm + 8) * SMS + dc);
        half4 t2 = *(threadgroup half4*)(sm + (16 + fm) * SMS + dc);
        half4 t3 = *(threadgroup half4*)(sm + (24 + fm) * SMS + dc);
        k0[0] = t0.x; k0[1] = t0.y; k0[2] = t0.z; k0[3] = t0.w;
        k0[4] = t1.x; k0[5] = t1.y; k0[6] = t1.z; k0[7] = t1.w;
        k1[0] = t2.x; k1[1] = t2.y; k1[2] = t2.z; k1[3] = t2.w;
        k1[4] = t3.x; k1[5] = t3.y; k1[6] = t3.z; k1[7] = t3.w;
      }
      nax_mma<true>(S0, S1, qa, k0, k1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---------------- stage V tile (dequant) ----------------
#ifndef SKIP_STAGE
    {
      const int j = kb + sr;
      const int slot = ring_slot(min(j, length - 1), keep, rs_off, win);
      threadgroup half* dst = sm + sr * SMS;
      #pragma unroll
      for (short c8 = 0; c8 < 8; c8++) {
        float y[8];
        const int d0 = sp * 64 + c8 * 8;
        LOAD8(y, Vq, Vs, slot, d0);
        *(threadgroup half4*)(dst + d0) = half4(y[0], y[1], y[2], y[3]);
        *(threadgroup half4*)(dst + d0 + 4) = half4(y[4], y[5], y[6], y[7]);
      }
    }
#endif

    // ---------------- mask + online softmax (overlaps with V staging) ----------------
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
    const float mna = max(m_a, mxa), mnb = max(m_b, mxb);
    const float ala = fast::exp2(m_a - mna), alb = fast::exp2(m_b - mnb);
    m_a = mna; m_b = mnb;
    half P0[8], P1[8];
    float sa = 0.f, sb = 0.f;
    #pragma unroll
    for (short j = 0; j < 4; j++) {
      float p;
      p = (S0[j] == NEG_BIG) ? 0.f : fast::exp2(S0[j] - mna); sa += p; P0[j] = half(p);
      p = (S1[j] == NEG_BIG) ? 0.f : fast::exp2(S1[j] - mna); sa += p; P1[j] = half(p);
      p = (S0[4 + j] == NEG_BIG) ? 0.f : fast::exp2(S0[4 + j] - mnb); sb += p; P0[4 + j] = half(p);
      p = (S1[4 + j] == NEG_BIG) ? 0.f : fast::exp2(S1[4 + j] - mnb); sb += p; P1[4 + j] = half(p);
    }
    sa += simd_shuffle_xor(sa, 1); sa += simd_shuffle_xor(sa, 8);
    sb += simd_shuffle_xor(sb, 1); sb += simd_shuffle_xor(sb, 8);
    l_a = l_a * ala + sa; l_b = l_b * alb + sb;
    #pragma unroll
    for (short i = 0; i < 16; i++) {
      #pragma unroll
      for (short e = 0; e < 4; e++) { O[i][e] *= ala; O[i][4 + e] *= alb; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---------------- O += P V ----------------
    #pragma unroll(2)
    for (short dp = 0; dp < 8; dp++) {
      half v00[8], v01[8], v10[8], v11[8];
      const int d0 = dp * 32 + fn, d1 = dp * 32 + 16 + fn;
      #define SMLOAD(dst, row, col) { half4 _x = *(threadgroup half4*)(sm + (row) * SMS + (col)); \
                                      half4 _y = *(threadgroup half4*)(sm + ((row) + 8) * SMS + (col)); \
        dst[0]=_x.x; dst[1]=_x.y; dst[2]=_x.z; dst[3]=_x.w; dst[4]=_y.x; dst[5]=_y.y; dst[6]=_y.z; dst[7]=_y.w; }
      SMLOAD(v00, fm, d0); SMLOAD(v01, fm, d1); SMLOAD(v10, 16 + fm, d0); SMLOAD(v11, 16 + fm, d1);
      nax_mma<false>(O[dp * 2], O[dp * 2 + 1], P0, v00, v01);
      nax_mma<false>(O[dp * 2], O[dp * 2 + 1], P1, v10, v11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
""" + EPILOGUE

P1_V3_SRC = r"""
  // v3 (Q8 only): int8 K/V go straight into the M5 neural accelerators (half x int8 -> f32).
  //   S  = sum_g s^K_{j,g} * (Q_g . Kq_{j,g})   (key scales applied to S columns per 64-dim group)
  //   O_g += (P o s^V_{:,g}) . Vq_g              (value scales folded into P per group)
  // Only the 64 RoPE dims of K are dequantized+rotated (staged once per TG in threadgroup mem).
  const int keep = params[0], cap = params[1], ring_start = params[2], length = params[3];
  const int L = params[4], chunk = params[5], NS = params[6];
  const int win = cap - keep, rs_off = ring_start - keep;
  const float sc2 = scale_arr[0] * 1.44269504089f;

  const int split = threadgroup_position_in_grid.x;
  const int qt = threadgroup_position_in_grid.y;
  const int kvh = threadgroup_position_in_grid.z;
  const int g = simdgroup_index_in_threadgroup;
  const int h = kvh * 4 + g;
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

  const device bfloat* Qh = Q + ((ulong)h * L) * D;
  const device char* Kq = (const device char*)kq + (ulong)kvh * cap * D;
  const device char* Vq = (const device char*)vq + (ulong)kvh * cap * D;
  auto Ks = ks + (ulong)kvh * cap * NGRP;
  auto Vs = vs + (ulong)kvh * cap * NGRP;

  threadgroup half smr[32 * RSMS];        // rotated K dims [0, 64)
  threadgroup float ssc[32 * 8];          // per key: 4 K scales, 4 V scales
  const short sr = tid >> 2, sp = tid & 3;

  float O[16][8];
  #pragma unroll
  for (short i = 0; i < 16; i++)
    #pragma unroll
    for (short e = 0; e < 8; e++) O[i][e] = 0.f;
  float m_a = NEG_BIG, m_b = NEG_BIG, l_a = 0.f, l_b = 0.f;

  for (int kb = k_begin; kb < k_end; kb += 32) {
    // ---- stage: rotated K[0:64) as half, plus scales
#ifndef X_NO_STAGE
    {
      const int j = kb + sr;
      const int slot = ring_slot(min(j, length - 1), keep, rs_off, win);
      float x1[8], x2[8];
      LOAD8(x1, Kq, Ks, slot, sp * 8);
      LOAD8(x2, Kq, Ks, slot, 32 + sp * 8);
      const device float2* cs = (const device float2*)rope_cs + (ulong)min(j, cap - 1) * 32 + sp * 8;
      threadgroup half* dst = smr + sr * RSMS;
      #pragma unroll
      for (short e = 0; e < 8; e++) {
        const float2 c = cs[e];
        const float a = x1[e], b = x2[e];
        x1[e] = a * c.x - b * c.y;
        x2[e] = b * c.x + a * c.y;
      }
      #pragma unroll
      for (short e = 0; e < 8; e += 4) {
        *(threadgroup half4*)(dst + sp * 8 + e) = half4(x1[e], x1[e + 1], x1[e + 2], x1[e + 3]);
        *(threadgroup half4*)(dst + 32 + sp * 8 + e) = half4(x2[e], x2[e + 1], x2[e + 2], x2[e + 3]);
      }
      ssc[sr * 8 + sp] = float(Ks[(ulong)slot * NGRP + sp]);
      ssc[sr * 8 + 4 + sp] = float(Vs[(ulong)slot * NGRP + sp]);
    }
#endif
    // physical slots of this lane's 4 key rows (fm, fm+8, 16+fm, 24+fm)
    int sl[4];
    #pragma unroll
    for (short r = 0; r < 4; r++) sl[r] = ring_slot(min(kb + fm + 8 * r, length - 1), keep, rs_off, win);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- S = Q K^T
    float S0[8], S1[8];
    #pragma unroll
    for (short e = 0; e < 8; e++) { S0[e] = 0.f; S1[e] = 0.f; }
#ifndef X_NO_QK
    // group 0: rotary half
    #pragma unroll
    for (short id = 0; id < 4; id++) {
      const int dc = id * 16 + fn;
      half qa[8], k0[8], k1[8];
      QLOAD(qa, dc);
      SMLOADR(k0, fm, dc); SMLOADR(k1, 16 + fm, dc);
      nax_mma_b<true, half>(S0, S1, qa, k0, k1);
    }
    // groups 1..3: int8 keys straight from the ring
    #pragma unroll
    for (short gq = 1; gq < 4; gq++) {
      float T0[8], T1[8];
      #pragma unroll
      for (short e = 0; e < 8; e++) { T0[e] = 0.f; T1[e] = 0.f; }
      #pragma unroll
      for (short id = 0; id < 4; id++) {
        const int dc = gq * 64 + id * 16 + fn;
        half qa[8]; int8_t k0[8], k1[8];
        QLOAD(qa, dc);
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
#endif

    // ---- mask + online softmax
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
#ifdef LAZY
    // FA4-style lazy rescale: keep a stale max unless some row's max grew by > 2^8.
    float ala = 1.f, alb = 1.f;
    const bool grow = (mxa > m_a + 8.f) || (mxb > m_b + 8.f);
    if (simd_any(grow)) {
      const float mna = max(m_a, mxa), mnb = max(m_b, mxb);
      ala = fast::exp2(m_a - mna); alb = fast::exp2(m_b - mnb);
      m_a = mna; m_b = mnb;
      l_a *= ala; l_b *= alb;
      #pragma unroll
      for (short i = 0; i < 16; i++) {
        #pragma unroll
        for (short e = 0; e < 4; e++) { O[i][e] *= ala; O[i][4 + e] *= alb; }
      }
    }
    const float mna = m_a, mnb = m_b;
#else
    const float mna = max(m_a, mxa), mnb = max(m_b, mxb);
    const float ala = fast::exp2(m_a - mna), alb = fast::exp2(m_b - mnb);
    m_a = mna; m_b = mnb;
#endif
    float P0[8], P1[8];
    float sa = 0.f, sb = 0.f;
    #pragma unroll
    for (short j = 0; j < 4; j++) {
      P0[j]     = (S0[j] == NEG_BIG) ? 0.f : fast::exp2(S0[j] - mna);
      P1[j]     = (S1[j] == NEG_BIG) ? 0.f : fast::exp2(S1[j] - mna);
      P0[4 + j] = (S0[4 + j] == NEG_BIG) ? 0.f : fast::exp2(S0[4 + j] - mnb);
      P1[4 + j] = (S1[4 + j] == NEG_BIG) ? 0.f : fast::exp2(S1[4 + j] - mnb);
      sa += P0[j] + P1[j]; sb += P0[4 + j] + P1[4 + j];
    }
    sa += simd_shuffle_xor(sa, 1); sa += simd_shuffle_xor(sa, 8);
    sb += simd_shuffle_xor(sb, 1); sb += simd_shuffle_xor(sb, 8);
#ifdef LAZY
    l_a += sa; l_b += sb;
#else
    l_a = l_a * ala + sa; l_b = l_b * alb + sb;
#endif
#if !defined(X_NO_RESCALE) && !defined(LAZY)
    #pragma unroll
    for (short i = 0; i < 16; i++) {
      #pragma unroll
      for (short e = 0; e < 4; e++) { O[i][e] *= ala; O[i][4 + e] *= alb; }
    }
#endif

    // ---- O_g += (P o s^V_g) . Vq_g     (int8 V straight from the ring)
#ifndef X_NO_PV
    #pragma unroll
    for (short gv = 0; gv < 4; gv++) {
      half Pg0[8], Pg1[8];
      #pragma unroll
      for (short j = 0; j < 4; j++) {
        const float s0 = ssc[(fn + j) * 8 + 4 + gv], s1 = ssc[(16 + fn + j) * 8 + 4 + gv];
        Pg0[j] = half(P0[j] * s0); Pg0[4 + j] = half(P0[4 + j] * s0);
        Pg1[j] = half(P1[j] * s1); Pg1[4 + j] = half(P1[4 + j] * s1);
      }
      #pragma unroll
      for (short dq = 0; dq < 2; dq++) {
        const short dp = gv * 2 + dq;
        const int d0 = dp * 32 + fn, d1 = dp * 32 + 16 + fn;
        int8_t v00[8], v01[8], v10[8], v11[8];
        I8LOAD(v00, Vq, sl[0], sl[1], d0); I8LOAD(v01, Vq, sl[0], sl[1], d1);
        I8LOAD(v10, Vq, sl[2], sl[3], d0); I8LOAD(v11, Vq, sl[2], sl[3], d1);
        nax_mma_b<false, int8_t>(O[dp * 2], O[dp * 2 + 1], Pg0, v00, v01);
        nax_mma_b<false, int8_t>(O[dp * 2], O[dp * 2 + 1], Pg1, v10, v11);
      }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
""" + EPILOGUE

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


@lru_cache(maxsize=32)
def _kernels(kv_mode: str, flags: tuple = (), version: int = 2, nb_rows: int = 0):
    loader = (LOAD_Q8 + LOAD8_Q8) if kv_mode == "q8" else (LOAD_BF16 + LOAD8_BF16)
    if version >= 3:
        loader += V3_HELPERS + BF16_HELPERS
    defs = f"\n#define D {D}\n#define NGRP {D // 64}\n#define HQ_ {HQ}\n#define SMS {D + 8}\n#define RSMS 72\n#define NB_ROWS {nb_rows}\n" + "".join(
        f"#define {f} 1\n" for f in flags
    )
    p1_split = mx.fast.metal_kernel(
        name=f"m5_ring_prefill_nax_v{version}_{kv_mode}_nb{nb_rows}" + "_".join(("",) + flags),
        input_names=["Q", "kq", "ks", "vq", "vs", "rope_cs" if version >= 2 else "rope_tab", "scale_arr", "params", "dep"],
        output_names=["part_o", "part_ml", "out"],
        source=(P1_V5_BF16_SRC if (version == 5 and kv_mode == "bf16")
                else {1: P1_SRC, 2: P1_V2_SRC, 3: P1_V3_SRC, 4: P1_V4_SRC, 5: P1_V5_SRC}[version]),
        header=HEADER + defs + loader,
    )
    p2 = mx.fast.metal_kernel(
        name="m5_ring_prefill_reduce",
        input_names=["part_o", "part_ml", "params"],
        output_names=["out"],
        source=P2_SRC,
        header=HEADER + defs,
    )
    return p1_split, p2


@lru_cache(maxsize=4)
def rope_inv_freq(base: float = 1e7) -> mx.array:
    half = ROT // 2
    t = (1.0 / (base ** (mx.arange(0, half, dtype=mx.float32) * (2.0 / ROT)))).astype(mx.float32)
    mx.eval(t)
    return t


@lru_cache(maxsize=4)
def rope_cos_sin(cap: int, base: float = 1e7) -> mx.array:
    """[cap, ROT/2] float2 (cos, sin) for logical positions 0..cap-1 (4 MiB at a 16K ring)."""
    pos = mx.arange(cap, dtype=mx.float32)[:, None]
    ang = pos * rope_inv_freq(base)[None, :]
    t = mx.stack([mx.cos(ang), mx.sin(ang)], axis=-1).astype(mx.float32)
    mx.eval(t)
    return t


@lru_cache(maxsize=4)
def rope_cos_sin_blocked(cap: int, base: float = 1e7) -> mx.array:
    """[cap/32 + 32, ROT/2] float2: rows [0, cap/32) = cs(32*b), rows cap/32 + r = cs(r)."""
    inv = rope_inv_freq(base)[None, :]
    nb = -(-cap // 32) + 1
    pb = (mx.arange(nb, dtype=mx.float32) * 32)[:, None] * inv
    po = mx.arange(32, dtype=mx.float32)[:, None] * inv
    ang = mx.concatenate([pb, po], axis=0)
    t = mx.stack([mx.cos(ang), mx.sin(ang)], axis=-1).astype(mx.float32)
    mx.eval(t)
    return t


def choose_splits(L: int, length: int, target_tgs: int = 160, min_chunk: int = 256) -> int:
    qtiles = (L + 15) // 16
    tgs = qtiles * HKV
    ns = max(1, -(-target_tgs // tgs))
    ns = min(ns, max(1, length // min_chunk))
    return ns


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
    flags: tuple = (),
    version: int = 2,
) -> mx.array:
    """q_rot: [1, HQ, L, D] bf16 (already RoPE'd at logical positions length-L..length-1).

    kv: ring buffers after the chunk was appended (q8: k_q, k_s, v_q, v_s; bf16: keys, values).
    Returns [1, L, HQ, D] bf16.
    """
    L = int(q_rot.shape[2])
    if kv_mode == "q8":
        kq, ks, vq, vs = kv
    elif kv_mode == "bf16":
        kq, vq = kv
        ks = vs = mx.zeros((1,), dtype=mx.bfloat16)
    else:
        raise ValueError(kv_mode)
    ns = n_splits or choose_splits(L, length)
    chunk = -(-length // ns)
    chunk = -(-chunk // 32) * 32
    ns = -(-length // chunk)
    params = mx.array([keep, capacity, ring_start, length, L, chunk, ns], dtype=mx.int32)
    scale_arr = mx.array([scale], dtype=mx.float32)
    if version >= 5 and "ROPE2" not in flags:
        flags = tuple(flags) + ("ROPE2",)
    rope2 = "ROPE2" in flags
    nb_rows = (-(-capacity // 32) + 1) if rope2 else 0
    p1, p2 = _kernels(kv_mode, tuple(flags), version, nb_rows)
    tmpl = [("KT", mx.int8 if kv_mode == "q8" else mx.bfloat16)]
    qtiles = (L + 15) // 16
    dep_in = dep if dep is not None else mx.zeros((1,), dtype=mx.int32)
    if ns == 1:
        part_shapes = [(1,), (1,), (1, L, HQ, D)]
    else:
        part_shapes = [(ns, L, HQ, D), (ns, L, HQ, 2), (1,)]
    part_o, part_ml, out = p1(
        inputs=[mx.contiguous(q_rot), kq, ks, vq, vs,
                (rope_cos_sin_blocked(capacity, rope_base) if rope2 else rope_cos_sin(capacity, rope_base))
                if version >= 2 else rope_inv_freq(rope_base),
                scale_arr, params, dep_in],
        template=tmpl,
        grid=(ns * (256 if version >= 5 else 128), qtiles, HKV),
        threadgroup=(256 if version >= 5 else 128, 1, 1),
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


# ---------------------------------------------------------------------------------------------
# v4: v3 + FA4 lazy rescale + "permuted head-dim" fragments.
#   Within each 64-dim group, fragment column (fn + j) of k-step / n-frag `f` is mapped to
#   dim  g*64 + (fn/4)*16 + f*4 + j.  The QK^T contraction is permutation-invariant (same map
#   on Q and K), and for PV the map is undone at the store.  Each lane then reads 16
#   contiguous bytes of int8 K/V per row per group (1 x 16 B load instead of 4 x 4 B loads),
#   32 contiguous bytes of Q, and writes 16 contiguous output dims.
# ---------------------------------------------------------------------------------------------
P1_V4_SRC = r"""
  const int keep = params[0], cap = params[1], ring_start = params[2], length = params[3];
  const int L = params[4], chunk = params[5], NS = params[6];
  const int win = cap - keep, rs_off = ring_start - keep;
  const float sc2 = scale_arr[0] * 1.44269504089f;

  const int split = threadgroup_position_in_grid.x;
  const int qt = threadgroup_position_in_grid.y;
  const int kvh = threadgroup_position_in_grid.z;
  const int g = simdgroup_index_in_threadgroup;
  const int h = kvh * 4 + g;
  const ushort lane = thread_index_in_simdgroup;
  const ushort tid = g * 32 + lane;
  const short qid = lane >> 2;
  const short fm = ((qid & 4) | ((lane >> 1) & 3));
  const short fn = ((qid & 2) | (lane & 1)) * 4;
  const short pc = fn * 4;                       // this lane's 16-dim slice inside a 64-group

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
  const short sr = tid >> 2, sp = tid & 3;

  float O[16][8];
  #pragma unroll
  for (short i = 0; i < 16; i++)
    #pragma unroll
    for (short e = 0; e < 8; e++) O[i][e] = 0.f;
  float m_a = NEG_BIG, m_b = NEG_BIG, l_a = 0.f, l_b = 0.f;

  for (int kb = k_begin; kb < k_end; kb += 32) {
    {
      const int j = kb + sr;
      const int slot = ring_slot(min(j, length - 1), keep, rs_off, win);
      float x1[8], x2[8];
      LOAD8(x1, Kq, Ks, slot, sp * 8);
      LOAD8(x2, Kq, Ks, slot, 32 + sp * 8);
      const device float2* cs = (const device float2*)rope_cs + (ulong)min(j, cap - 1) * 32 + sp * 8;
      threadgroup half* dst = smr + sr * RSMS;
      #pragma unroll
      for (short e = 0; e < 8; e++) {
        const float2 c = cs[e];
        const float a = x1[e], b = x2[e];
        x1[e] = a * c.x - b * c.y;
        x2[e] = b * c.x + a * c.y;
      }
      #pragma unroll
      for (short e = 0; e < 8; e += 4) {
        *(threadgroup half4*)(dst + sp * 8 + e) = half4(x1[e], x1[e + 1], x1[e + 2], x1[e + 3]);
        *(threadgroup half4*)(dst + 32 + sp * 8 + e) = half4(x2[e], x2[e + 1], x2[e + 2], x2[e + 3]);
      }
      ssc[sr * 8 + sp] = float(Ks[(ulong)slot * NGRP + sp]);
      ssc[sr * 8 + 4 + sp] = float(Vs[(ulong)slot * NGRP + sp]);
    }
    int sl[4];
    #pragma unroll
    for (short r = 0; r < 4; r++) sl[r] = ring_slot(min(kb + fm + 8 * r, length - 1), keep, rs_off, win);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float S0[8], S1[8];
    #pragma unroll
    for (short e = 0; e < 8; e++) { S0[e] = 0.f; S1[e] = 0.f; }
    #pragma unroll
    for (short gq = 0; gq < 4; gq++) {
      // Q: 16 contiguous dims of rows a, b
      half qv[2][16];
      #pragma unroll
      for (short c = 0; c < 4; c++) {
        const half4 a4 = half4(*(const device bfloat4*)(Qa + gq * 64 + pc + c * 4));
        const half4 b4 = half4(*(const device bfloat4*)(Qb + gq * 64 + pc + c * 4));
        qv[0][c * 4] = a4.x; qv[0][c * 4 + 1] = a4.y; qv[0][c * 4 + 2] = a4.z; qv[0][c * 4 + 3] = a4.w;
        qv[1][c * 4] = b4.x; qv[1][c * 4 + 1] = b4.y; qv[1][c * 4 + 2] = b4.z; qv[1][c * 4 + 3] = b4.w;
      }
      if (gq == 0) {
        half kv[4][16];
        #pragma unroll
        for (short r = 0; r < 4; r++) {
          #pragma unroll
          for (short c = 0; c < 4; c++) {
            const half4 t = *(threadgroup half4*)(smr + (fm + 8 * r) * RSMS + pc + c * 4);
            kv[r][c * 4] = t.x; kv[r][c * 4 + 1] = t.y; kv[r][c * 4 + 2] = t.z; kv[r][c * 4 + 3] = t.w;
          }
        }
        #pragma unroll
        for (short f = 0; f < 4; f++) {
          half qa[8], k0[8], k1[8];
          #pragma unroll
          for (short j = 0; j < 4; j++) {
            qa[j] = qv[0][f * 4 + j]; qa[4 + j] = qv[1][f * 4 + j];
            k0[j] = kv[0][f * 4 + j]; k0[4 + j] = kv[1][f * 4 + j];
            k1[j] = kv[2][f * 4 + j]; k1[4 + j] = kv[3][f * 4 + j];
          }
          nax_mma_b<true, half>(S0, S1, qa, k0, k1);
        }
      } else {
        int8_t kv[4][16];
        #pragma unroll
        for (short r = 0; r < 4; r++) {
          const uint4 u = *(const device uint4*)(Kq + (ulong)sl[r] * D + gq * 64 + pc);
          #pragma unroll
          for (short c = 0; c < 4; c++) {
            const char4 t = as_type<char4>(u[c]);
            kv[r][c * 4] = t.x; kv[r][c * 4 + 1] = t.y; kv[r][c * 4 + 2] = t.z; kv[r][c * 4 + 3] = t.w;
          }
        }
        float T0[8], T1[8];
        #pragma unroll
        for (short e = 0; e < 8; e++) { T0[e] = 0.f; T1[e] = 0.f; }
        #pragma unroll
        for (short f = 0; f < 4; f++) {
          half qa[8]; int8_t k0[8], k1[8];
          #pragma unroll
          for (short j = 0; j < 4; j++) {
            qa[j] = qv[0][f * 4 + j]; qa[4 + j] = qv[1][f * 4 + j];
            k0[j] = kv[0][f * 4 + j]; k0[4 + j] = kv[1][f * 4 + j];
            k1[j] = kv[2][f * 4 + j]; k1[4 + j] = kv[3][f * 4 + j];
          }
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
      for (short i = 0; i < 16; i++) {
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

    #pragma unroll
    for (short gv = 0; gv < 4; gv++) {
      half Pg0[8], Pg1[8];
      #pragma unroll
      for (short j = 0; j < 4; j++) {
        const float s0 = ssc[(fn + j) * 8 + 4 + gv], s1 = ssc[(16 + fn + j) * 8 + 4 + gv];
        Pg0[j] = half(P0[j] * s0); Pg0[4 + j] = half(P0[4 + j] * s0);
        Pg1[j] = half(P1[j] * s1); Pg1[4 + j] = half(P1[4 + j] * s1);
      }
      int8_t vv[4][16];
      #pragma unroll
      for (short r = 0; r < 4; r++) {
        const uint4 u = *(const device uint4*)(Vq + (ulong)sl[r] * D + gv * 64 + pc);
        #pragma unroll
        for (short c = 0; c < 4; c++) {
          const char4 t = as_type<char4>(u[c]);
          vv[r][c * 4] = t.x; vv[r][c * 4 + 1] = t.y; vv[r][c * 4 + 2] = t.z; vv[r][c * 4 + 3] = t.w;
        }
      }
      #pragma unroll
      for (short dq = 0; dq < 2; dq++) {
        int8_t v00[8], v01[8], v10[8], v11[8];
        #pragma unroll
        for (short j = 0; j < 4; j++) {
          // frag f = dq*2 + nh  <->  columns f*4 + j of this lane's 16-dim slice
          v00[j] = vv[0][(dq * 2) * 4 + j];     v00[4 + j] = vv[1][(dq * 2) * 4 + j];
          v01[j] = vv[0][(dq * 2 + 1) * 4 + j]; v01[4 + j] = vv[1][(dq * 2 + 1) * 4 + j];
          v10[j] = vv[2][(dq * 2) * 4 + j];     v10[4 + j] = vv[3][(dq * 2) * 4 + j];
          v11[j] = vv[2][(dq * 2 + 1) * 4 + j]; v11[4 + j] = vv[3][(dq * 2 + 1) * 4 + j];
        }
        const short i0 = gv * 4 + dq * 2;
        nax_mma_b<false, int8_t>(O[i0], O[i0 + 1], Pg0, v00, v01);
        nax_mma_b<false, int8_t>(O[i0], O[i0 + 1], Pg1, v10, v11);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // ---- epilogue: O[i] (i = gv*4 + f) element (rr, j) -> dim gv*64 + pc + f*4 + j
  const float ia = l_a > 0.f ? 1.f / l_a : 0.f, ib = l_b > 0.f ? 1.f / l_b : 0.f;
  if (NS == 1) {
    #pragma unroll
    for (short i = 0; i < 16; i++) {
      const int dc = (i >> 2) * 64 + pc + (i & 3) * 4;
      if (ra_ok) *(device bfloat4*)(out + ((ulong)row_a * HQ_ + h) * D + dc) = bfloat4(float4(O[i][0], O[i][1], O[i][2], O[i][3]) * ia);
      if (rb_ok) *(device bfloat4*)(out + ((ulong)row_b * HQ_ + h) * D + dc) = bfloat4(float4(O[i][4], O[i][5], O[i][6], O[i][7]) * ib);
    }
  } else {
    #pragma unroll
    for (short i = 0; i < 16; i++) {
      const int dc = (i >> 2) * 64 + pc + (i & 3) * 4;
      if (ra_ok) *(device half4*)(part_o + (((ulong)split * L + row_a) * HQ_ + h) * D + dc) = half4(float4(O[i][0], O[i][1], O[i][2], O[i][3]) * ia);
      if (rb_ok) *(device half4*)(part_o + (((ulong)split * L + row_b) * HQ_ + h) * D + dc) = half4(float4(O[i][4], O[i][5], O[i][6], O[i][7]) * ib);
    }
    if (fn == 0) {
      if (ra_ok) { part_ml[(((ulong)split * L + row_a) * HQ_ + h) * 2] = m_a; part_ml[(((ulong)split * L + row_a) * HQ_ + h) * 2 + 1] = l_a; }
      if (rb_ok) { part_ml[(((ulong)split * L + row_b) * HQ_ + h) * 2] = m_b; part_ml[(((ulong)split * L + row_b) * HQ_ + h) * 2 + 1] = l_b; }
    }
  }
"""


# ---------------------------------------------------------------------------------------------
# v5: split-D simdgroup pairs.  TG = 8 simdgroups (256 threads) = 4 GQA heads x 2 dim-halves.
#   SG g: head kvh*4 + (g & 3), dim half dh = g >> 2 (groups 2dh, 2dh+1).
#   QK^T: each SG contracts over its own 128 dims; partial S (16x32, frag layout) is exchanged
#   with the partner SG (g ^ 4) through threadgroup memory *in fragment order* (same lane, same
#   element), so no layout conversion.  PV: each SG owns 16 queries x 128 output dims
#   -> 64 accumulator registers instead of 128.  int8 K/V straight into the NAX, FA4 lazy rescale.
# ---------------------------------------------------------------------------------------------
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

#ifdef Q_REG
  half qreg[8][8];
  #pragma unroll
  for (short gi = 0; gi < 2; gi++)
    #pragma unroll
    for (short id = 0; id < 4; id++) {
      const int dc = (dh * 2 + gi) * 64 + id * 16 + fn;
      const half4 a4 = half4(*(const device bfloat4*)(Qa + dc));
      const half4 b4 = half4(*(const device bfloat4*)(Qb + dc));
      qreg[gi * 4 + id][0] = a4.x; qreg[gi * 4 + id][1] = a4.y; qreg[gi * 4 + id][2] = a4.z; qreg[gi * 4 + id][3] = a4.w;
      qreg[gi * 4 + id][4] = b4.x; qreg[gi * 4 + id][5] = b4.y; qreg[gi * 4 + id][6] = b4.z; qreg[gi * 4 + id][7] = b4.w;
    }
#endif
  float O[8][8];
  #pragma unroll
  for (short i = 0; i < 8; i++)
    #pragma unroll
    for (short e = 0; e < 8; e++) O[i][e] = 0.f;
  float m_a = NEG_BIG, m_b = NEG_BIG, l_a = 0.f, l_b = 0.f;

#ifdef PREFETCH
  // software pipeline: staging inputs of block kb+32 are loaded while block kb computes
  const device float4* co_p = (const device float4*)((const device float2*)rope_cs + (ulong)(NB_ROWS + sr) * 32 + sp * 4);
  const float4 o01 = co_p[0], o23 = co_p[1];
  char4 pf_a, pf_b; float pf_s0, pf_sc; float4 pf_b01, pf_b23;
  #define PF_LOAD(KB) {                                                                          \
    const int _j = (KB) + sr;                                                                    \
    const int _slot = ring_slot(min(_j, length - 1), keep, rs_off, win);                         \
    pf_a = *(const device char4*)(Kq + (ulong)_slot * D + sp * 4);                               \
    pf_b = *(const device char4*)(Kq + (ulong)_slot * D + 32 + sp * 4);                          \
    pf_s0 = float(Ks[(ulong)_slot * NGRP]);                                                      \
    pf_sc = (sp < 4) ? float(Ks[(ulong)_slot * NGRP + sp]) : float(Vs[(ulong)_slot * NGRP + sp - 4]); \
    const device float4* _cb = (const device float4*)((const device float2*)rope_cs + (ulong)((KB) >> 5) * 32 + sp * 4); \
    pf_b01 = _cb[0]; pf_b23 = _cb[1]; }
  if (k_begin < k_end) PF_LOAD(k_begin);
#endif
  for (int kb = k_begin; kb < k_end; kb += 32) {
#ifdef PREFETCH
    {
      const float4 c01 = float4(pf_b01.x * o01.x - pf_b01.y * o01.y, pf_b01.y * o01.x + pf_b01.x * o01.y,
                                pf_b01.z * o01.z - pf_b01.w * o01.w, pf_b01.w * o01.z + pf_b01.z * o01.w);
      const float4 c23 = float4(pf_b23.x * o23.x - pf_b23.y * o23.y, pf_b23.y * o23.x + pf_b23.x * o23.y,
                                pf_b23.z * o23.z - pf_b23.w * o23.w, pf_b23.w * o23.z + pf_b23.z * o23.w);
      const float4 x = float4(pf_a) * pf_s0, y = float4(pf_b) * pf_s0;
      threadgroup half* dst = smr + sr * RSMS;
      *(threadgroup half4*)(dst + sp * 4) = half4(x.x * c01.x - y.x * c01.y, x.y * c01.z - y.y * c01.w,
                                                  x.z * c23.x - y.z * c23.y, x.w * c23.z - y.w * c23.w);
      *(threadgroup half4*)(dst + 32 + sp * 4) = half4(y.x * c01.x + x.x * c01.y, y.y * c01.z + x.y * c01.w,
                                                       y.z * c23.x + x.z * c23.y, y.w * c23.z + x.w * c23.w);
      ssc[sr * 8 + sp] = pf_sc;
    }
    if (kb + 32 < k_end) PF_LOAD(kb + 32);
#endif
    // ---- stage rotated K[0:64) + scales: 8 threads per key, 4 rotary pairs each
#if !defined(X_NO_STAGE) && !defined(PREFETCH)
    {
      const int j = kb + sr;
      const int slot = ring_slot(min(j, length - 1), keep, rs_off, win);
      const char4 a4 = *(const device char4*)(Kq + (ulong)slot * D + sp * 4);
      const char4 b4 = *(const device char4*)(Kq + (ulong)slot * D + 32 + sp * 4);
      const float s0 = float(Ks[(ulong)slot * NGRP]);
#ifdef ROPE2
      // angle addition: cs(kb + r) = cs_base[kb/32] (x) cs_off[r]   (128 KB + 8 KB, cache resident)
      const device float4* cb = (const device float4*)((const device float2*)rope_cs + (ulong)(kb >> 5) * 32 + sp * 4);
      const device float4* co = (const device float4*)((const device float2*)rope_cs + (ulong)(NB_ROWS + sr) * 32 + sp * 4);
      const float4 b01 = cb[0], b23 = cb[1], o01 = co[0], o23 = co[1];
      const float4 c01 = float4(b01.x * o01.x - b01.y * o01.y, b01.y * o01.x + b01.x * o01.y,
                                b01.z * o01.z - b01.w * o01.w, b01.w * o01.z + b01.z * o01.w);
      const float4 c23 = float4(b23.x * o23.x - b23.y * o23.y, b23.y * o23.x + b23.x * o23.y,
                                b23.z * o23.z - b23.w * o23.w, b23.w * o23.z + b23.z * o23.w);
#else
      const device float4* cs = (const device float4*)((const device float2*)rope_cs + (ulong)min(j, cap - 1) * 32 + sp * 4);
      const float4 c01 = cs[0], c23 = cs[1];   // (cos0, sin0, cos1, sin1), (cos2, sin2, cos3, sin3)
#endif
      const float x0 = a4.x * s0, x1 = a4.y * s0, x2 = a4.z * s0, x3 = a4.w * s0;
      const float y0 = b4.x * s0, y1 = b4.y * s0, y2 = b4.z * s0, y3 = b4.w * s0;
      threadgroup half* dst = smr + sr * RSMS;
      *(threadgroup half4*)(dst + sp * 4) = half4(x0 * c01.x - y0 * c01.y, x1 * c01.z - y1 * c01.w,
                                                  x2 * c23.x - y2 * c23.y, x3 * c23.z - y3 * c23.w);
      *(threadgroup half4*)(dst + 32 + sp * 4) = half4(y0 * c01.x + x0 * c01.y, y1 * c01.z + x1 * c01.w,
                                                       y2 * c23.x + x2 * c23.y, y3 * c23.z + x3 * c23.w);
      ssc[sr * 8 + sp] = (sp < 4) ? float(Ks[(ulong)slot * NGRP + sp]) : float(Vs[(ulong)slot * NGRP + sp - 4]);
    }
#endif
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
#ifdef Q_REG
          for (short e = 0; e < 8; e++) qa[e] = qreg[gi * 4 + id][e];
#else
          const half4 a4 = half4(*(const device bfloat4*)(Qa + dc));
          const half4 b4 = half4(*(const device bfloat4*)(Qb + dc));
          qa[0] = a4.x; qa[1] = a4.y; qa[2] = a4.z; qa[3] = a4.w; qa[4] = b4.x; qa[5] = b4.y; qa[6] = b4.z; qa[7] = b4.w;
#endif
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
#ifdef Q_REG
          for (short e = 0; e < 8; e++) qa[e] = qreg[gi * 4 + id][e];
#else
          const half4 a4 = half4(*(const device bfloat4*)(Qa + dc));
          const half4 b4 = half4(*(const device bfloat4*)(Qb + dc));
          qa[0] = a4.x; qa[1] = a4.y; qa[2] = a4.z; qa[3] = a4.w; qa[4] = b4.x; qa[5] = b4.y; qa[6] = b4.z; qa[7] = b4.w;
#endif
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
#ifndef X_NO_XCHG
    #pragma unroll
    for (short e = 0; e < 8; e++) { sx[(g * 16 + e) * 32 + lane] = S0[e]; sx[(g * 16 + 8 + e) * 32 + lane] = S1[e]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (short e = 0; e < 8; e++) { S0[e] += sx[((g ^ 4) * 16 + e) * 32 + lane]; S1[e] += sx[((g ^ 4) * 16 + 8 + e) * 32 + lane]; }
#endif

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
#ifndef X_NO_ENDBAR
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
  }

""" + EPILOGUE_V5

P1_V5H2_SRC = r"""
  const int keep = params[0], cap = params[1], ring_start = params[2], length = params[3];
  const int L = params[4], chunk = params[5], NS = params[6];
  const int win = cap - keep, rs_off = ring_start - keep;
  const float sc2 = scale_arr[0] * 1.44269504089f;

  const int split = threadgroup_position_in_grid.x;
  const int qt = threadgroup_position_in_grid.y;
  const int kvh = threadgroup_position_in_grid.z >> 1;
  const int hsub = threadgroup_position_in_grid.z & 1;
  const int g = simdgroup_index_in_threadgroup;      // 4 simdgroups: 2 heads x 2 dim halves
  const int h = kvh * 4 + hsub * 2 + (g & 1);
  const int dh = g >> 1;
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
  threadgroup float sx[4 * 16 * 32];
  const short sr = tid >> 2, sp0 = tid & 3;

#ifdef Q_REG
  half qreg[8][8];
  #pragma unroll
  for (short gi = 0; gi < 2; gi++)
    #pragma unroll
    for (short id = 0; id < 4; id++) {
      const int dc = (dh * 2 + gi) * 64 + id * 16 + fn;
      const half4 a4 = half4(*(const device bfloat4*)(Qa + dc));
      const half4 b4 = half4(*(const device bfloat4*)(Qb + dc));
      qreg[gi * 4 + id][0] = a4.x; qreg[gi * 4 + id][1] = a4.y; qreg[gi * 4 + id][2] = a4.z; qreg[gi * 4 + id][3] = a4.w;
      qreg[gi * 4 + id][4] = b4.x; qreg[gi * 4 + id][5] = b4.y; qreg[gi * 4 + id][6] = b4.z; qreg[gi * 4 + id][7] = b4.w;
    }
#endif
  float O[8][8];
  #pragma unroll
  for (short i = 0; i < 8; i++)
    #pragma unroll
    for (short e = 0; e < 8; e++) O[i][e] = 0.f;
  float m_a = NEG_BIG, m_b = NEG_BIG, l_a = 0.f, l_b = 0.f;

#ifdef PREFETCH
  // software pipeline: staging inputs of block kb+32 are loaded while block kb computes
  const device float4* co_p = (const device float4*)((const device float2*)rope_cs + (ulong)(NB_ROWS + sr) * 32 + sp * 4);
  const float4 o01 = co_p[0], o23 = co_p[1];
  char4 pf_a, pf_b; float pf_s0, pf_sc; float4 pf_b01, pf_b23;
  #define PF_LOAD(KB) {                                                                          \
    const int _j = (KB) + sr;                                                                    \
    const int _slot = ring_slot(min(_j, length - 1), keep, rs_off, win);                         \
    pf_a = *(const device char4*)(Kq + (ulong)_slot * D + sp * 4);                               \
    pf_b = *(const device char4*)(Kq + (ulong)_slot * D + 32 + sp * 4);                          \
    pf_s0 = float(Ks[(ulong)_slot * NGRP]);                                                      \
    pf_sc = (sp < 4) ? float(Ks[(ulong)_slot * NGRP + sp]) : float(Vs[(ulong)_slot * NGRP + sp - 4]); \
    const device float4* _cb = (const device float4*)((const device float2*)rope_cs + (ulong)((KB) >> 5) * 32 + sp * 4); \
    pf_b01 = _cb[0]; pf_b23 = _cb[1]; }
  if (k_begin < k_end) PF_LOAD(k_begin);
#endif
  for (int kb = k_begin; kb < k_end; kb += 32) {
#ifdef PREFETCH
    {
      const float4 c01 = float4(pf_b01.x * o01.x - pf_b01.y * o01.y, pf_b01.y * o01.x + pf_b01.x * o01.y,
                                pf_b01.z * o01.z - pf_b01.w * o01.w, pf_b01.w * o01.z + pf_b01.z * o01.w);
      const float4 c23 = float4(pf_b23.x * o23.x - pf_b23.y * o23.y, pf_b23.y * o23.x + pf_b23.x * o23.y,
                                pf_b23.z * o23.z - pf_b23.w * o23.w, pf_b23.w * o23.z + pf_b23.z * o23.w);
      const float4 x = float4(pf_a) * pf_s0, y = float4(pf_b) * pf_s0;
      threadgroup half* dst = smr + sr * RSMS;
      *(threadgroup half4*)(dst + sp * 4) = half4(x.x * c01.x - y.x * c01.y, x.y * c01.z - y.y * c01.w,
                                                  x.z * c23.x - y.z * c23.y, x.w * c23.z - y.w * c23.w);
      *(threadgroup half4*)(dst + 32 + sp * 4) = half4(y.x * c01.x + x.x * c01.y, y.y * c01.z + x.y * c01.w,
                                                       y.z * c23.x + x.z * c23.y, y.w * c23.z + x.w * c23.w);
      ssc[sr * 8 + sp] = pf_sc;
    }
    if (kb + 32 < k_end) PF_LOAD(kb + 32);
#endif
    // ---- stage rotated K[0:64) + scales: 8 threads per key, 4 rotary pairs each
#if !defined(X_NO_STAGE) && !defined(PREFETCH)
    for (short sp = sp0; sp < 8; sp += 4) {
      const int j = kb + sr;
      const int slot = ring_slot(min(j, length - 1), keep, rs_off, win);
      const char4 a4 = *(const device char4*)(Kq + (ulong)slot * D + sp * 4);
      const char4 b4 = *(const device char4*)(Kq + (ulong)slot * D + 32 + sp * 4);
      const float s0 = float(Ks[(ulong)slot * NGRP]);
#ifdef ROPE2
      // angle addition: cs(kb + r) = cs_base[kb/32] (x) cs_off[r]   (128 KB + 8 KB, cache resident)
      const device float4* cb = (const device float4*)((const device float2*)rope_cs + (ulong)(kb >> 5) * 32 + sp * 4);
      const device float4* co = (const device float4*)((const device float2*)rope_cs + (ulong)(NB_ROWS + sr) * 32 + sp * 4);
      const float4 b01 = cb[0], b23 = cb[1], o01 = co[0], o23 = co[1];
      const float4 c01 = float4(b01.x * o01.x - b01.y * o01.y, b01.y * o01.x + b01.x * o01.y,
                                b01.z * o01.z - b01.w * o01.w, b01.w * o01.z + b01.z * o01.w);
      const float4 c23 = float4(b23.x * o23.x - b23.y * o23.y, b23.y * o23.x + b23.x * o23.y,
                                b23.z * o23.z - b23.w * o23.w, b23.w * o23.z + b23.z * o23.w);
#else
      const device float4* cs = (const device float4*)((const device float2*)rope_cs + (ulong)min(j, cap - 1) * 32 + sp * 4);
      const float4 c01 = cs[0], c23 = cs[1];   // (cos0, sin0, cos1, sin1), (cos2, sin2, cos3, sin3)
#endif
      const float x0 = a4.x * s0, x1 = a4.y * s0, x2 = a4.z * s0, x3 = a4.w * s0;
      const float y0 = b4.x * s0, y1 = b4.y * s0, y2 = b4.z * s0, y3 = b4.w * s0;
      threadgroup half* dst = smr + sr * RSMS;
      *(threadgroup half4*)(dst + sp * 4) = half4(x0 * c01.x - y0 * c01.y, x1 * c01.z - y1 * c01.w,
                                                  x2 * c23.x - y2 * c23.y, x3 * c23.z - y3 * c23.w);
      *(threadgroup half4*)(dst + 32 + sp * 4) = half4(y0 * c01.x + x0 * c01.y, y1 * c01.z + x1 * c01.w,
                                                       y2 * c23.x + x2 * c23.y, y3 * c23.z + x3 * c23.w);
      ssc[sr * 8 + sp] = (sp < 4) ? float(Ks[(ulong)slot * NGRP + sp]) : float(Vs[(ulong)slot * NGRP + sp - 4]);
    }
#endif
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
#ifdef Q_REG
          for (short e = 0; e < 8; e++) qa[e] = qreg[gi * 4 + id][e];
#else
          const half4 a4 = half4(*(const device bfloat4*)(Qa + dc));
          const half4 b4 = half4(*(const device bfloat4*)(Qb + dc));
          qa[0] = a4.x; qa[1] = a4.y; qa[2] = a4.z; qa[3] = a4.w; qa[4] = b4.x; qa[5] = b4.y; qa[6] = b4.z; qa[7] = b4.w;
#endif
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
#ifdef Q_REG
          for (short e = 0; e < 8; e++) qa[e] = qreg[gi * 4 + id][e];
#else
          const half4 a4 = half4(*(const device bfloat4*)(Qa + dc));
          const half4 b4 = half4(*(const device bfloat4*)(Qb + dc));
          qa[0] = a4.x; qa[1] = a4.y; qa[2] = a4.z; qa[3] = a4.w; qa[4] = b4.x; qa[5] = b4.y; qa[6] = b4.z; qa[7] = b4.w;
#endif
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
#ifndef X_NO_XCHG
    #pragma unroll
    for (short e = 0; e < 8; e++) { sx[(g * 16 + e) * 32 + lane] = S0[e]; sx[(g * 16 + 8 + e) * 32 + lane] = S1[e]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (short e = 0; e < 8; e++) { S0[e] += sx[((g ^ 2) * 16 + e) * 32 + lane]; S1[e] += sx[((g ^ 2) * 16 + 8 + e) * 32 + lane]; }
#endif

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
#ifndef X_NO_ENDBAR
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
  }

""" + EPILOGUE_V5



# ---------------------------------------------------------------------------------------------
# v6: v5 + SageAttention-style int8 QK^T on the NAX int8 path (2x fp16 rate on M5).
#   Q is pre-quantized per (row, 64-dim group) to int8 with the softmax scale*log2(e) folded
#   into its scale; K is the ring's int8 (group 0 is rotated in staging and re-quantized per key
#   with an exact per-key max).  S = sum_g sq[i,g] * sk[j,g] * int32(Qq_g . Kq_g).
#   PV_INT8: also quantize (P o s^V_g) per (row, 32-key block, group) to int8 -> int8 x int8 PV.
# ---------------------------------------------------------------------------------------------
P1_V6_SRC = r"""
  const int keep = params[0], cap = params[1], ring_start = params[2], length = params[3];
  const int L = params[4], chunk = params[5], NS = params[6];
  const int win = cap - keep, rs_off = ring_start - keep;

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

  const int ra_c = min(row_a, L - 1), rb_c = min(row_b, L - 1);
  const device char* Qa = (const device char*)Qq + ((ulong)h * L + ra_c) * D;
  const device char* Qb = (const device char*)Qq + ((ulong)h * L + rb_c) * D;
  float sqa[2], sqb[2];
  #pragma unroll
  for (short gi = 0; gi < 2; gi++) {
    sqa[gi] = Qsc[((ulong)h * L + ra_c) * NGRP + dh * 2 + gi];
    sqb[gi] = Qsc[((ulong)h * L + rb_c) * NGRP + dh * 2 + gi];
  }
  const device char* Kq = (const device char*)kq + (ulong)kvh * cap * D;
  const device char* Vq = (const device char*)vq + (ulong)kvh * cap * D;
  auto Ks = ks + (ulong)kvh * cap * NGRP;
  auto Vs = vs + (ulong)kvh * cap * NGRP;

  threadgroup char smr[32 * RSMS8];        // rotated + re-quantized K[0:64) (int8)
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
    {
      const int j = kb + sr;
      const int slot = ring_slot(min(j, length - 1), keep, rs_off, win);
      const char4 a4 = *(const device char4*)(Kq + (ulong)slot * D + sp * 4);
      const char4 b4 = *(const device char4*)(Kq + (ulong)slot * D + 32 + sp * 4);
      const device float4* cb = (const device float4*)((const device float2*)rope_cs + (ulong)(kb >> 5) * 32 + sp * 4);
      const device float4* co = (const device float4*)((const device float2*)rope_cs + (ulong)(NB_ROWS + sr) * 32 + sp * 4);
      const float4 b01 = cb[0], b23 = cb[1], o01 = co[0], o23 = co[1];
      const float4 c01 = float4(b01.x * o01.x - b01.y * o01.y, b01.y * o01.x + b01.x * o01.y,
                                b01.z * o01.z - b01.w * o01.w, b01.w * o01.z + b01.z * o01.w);
      const float4 c23 = float4(b23.x * o23.x - b23.y * o23.y, b23.y * o23.x + b23.x * o23.y,
                                b23.z * o23.z - b23.w * o23.w, b23.w * o23.z + b23.z * o23.w);
      // rotate in the int8 domain (scale factors out), then re-quantize with an exact per-key max
      const float4 x = float4(a4), y = float4(b4);
      const float4 xr = float4(x.x * c01.x - y.x * c01.y, x.y * c01.z - y.y * c01.w,
                               x.z * c23.x - y.z * c23.y, x.w * c23.z - y.w * c23.w);
      const float4 yr = float4(y.x * c01.x + x.x * c01.y, y.y * c01.z + x.y * c01.w,
                               y.z * c23.x + x.z * c23.y, y.w * c23.z + x.w * c23.w);
      float mx_ = max(max(max(abs(xr.x), abs(xr.y)), max(abs(xr.z), abs(xr.w))),
                      max(max(abs(yr.x), abs(yr.y)), max(abs(yr.z), abs(yr.w))));
      mx_ = max(mx_, simd_shuffle_xor(mx_, 1)); mx_ = max(mx_, simd_shuffle_xor(mx_, 2)); mx_ = max(mx_, simd_shuffle_xor(mx_, 4));
      const float inv = mx_ > 0.f ? 127.f / mx_ : 0.f;
      threadgroup char* dst = smr + sr * RSMS8;
      *(threadgroup char4*)(dst + sp * 4) = char4(rint(xr * inv));
      *(threadgroup char4*)(dst + 32 + sp * 4) = char4(rint(yr * inv));
      const float s0 = float(Ks[(ulong)slot * NGRP]);
      ssc[sr * 8 + sp] = (sp == 0) ? s0 * mx_ / 127.f : (sp < 4) ? float(Ks[(ulong)slot * NGRP + sp]) : float(Vs[(ulong)slot * NGRP + sp - 4]);
    }
    int sl[4];
    #pragma unroll
    for (short r = 0; r < 4; r++) sl[r] = ring_slot(min(kb + fm + 8 * r, length - 1), keep, rs_off, win);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float S0[8], S1[8];
    #pragma unroll
    for (short e = 0; e < 8; e++) { S0[e] = 0.f; S1[e] = 0.f; }
    #pragma unroll
    for (short gi = 0; gi < 2; gi++) {
      const short gq = dh * 2 + gi;
      int T0[8], T1[8];
      #pragma unroll
      for (short e = 0; e < 8; e++) { T0[e] = 0; T1[e] = 0; }
      #pragma unroll
      for (short id = 0; id < 4; id++) {
        const int dc = gq * 64 + id * 16 + fn;
        int8_t qa[8], k0[8], k1[8];
        const char4 a4 = *(const device char4*)(Qa + dc), b4 = *(const device char4*)(Qb + dc);
        qa[0] = a4.x; qa[1] = a4.y; qa[2] = a4.z; qa[3] = a4.w; qa[4] = b4.x; qa[5] = b4.y; qa[6] = b4.z; qa[7] = b4.w;
        if (gq == 0) {
          const char4 t0 = *(threadgroup char4*)(smr + fm * RSMS8 + dc), t1 = *(threadgroup char4*)(smr + (fm + 8) * RSMS8 + dc);
          const char4 t2 = *(threadgroup char4*)(smr + (16 + fm) * RSMS8 + dc), t3 = *(threadgroup char4*)(smr + (24 + fm) * RSMS8 + dc);
          k0[0] = t0.x; k0[1] = t0.y; k0[2] = t0.z; k0[3] = t0.w; k0[4] = t1.x; k0[5] = t1.y; k0[6] = t1.z; k0[7] = t1.w;
          k1[0] = t2.x; k1[1] = t2.y; k1[2] = t2.z; k1[3] = t2.w; k1[4] = t3.x; k1[5] = t3.y; k1[6] = t3.z; k1[7] = t3.w;
        } else {
          I8LOAD(k0, Kq, sl[0], sl[1], dc); I8LOAD(k1, Kq, sl[2], sl[3], dc);
        }
        nax_mma_i8<true>(T0, T1, qa, k0, k1);
      }
      #pragma unroll
      for (short j = 0; j < 4; j++) {
        const float s0 = ssc[(fn + j) * 8 + gq], s1 = ssc[(16 + fn + j) * 8 + gq];
        S0[j] += float(T0[j]) * (s0 * sqa[gi]); S0[4 + j] += float(T0[4 + j]) * (s0 * sqb[gi]);
        S1[j] += float(T1[j]) * (s1 * sqa[gi]); S1[4 + j] += float(T1[4 + j]) * (s1 * sqb[gi]);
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
      S0[j]     = (c0 < k_end && c0 <= pos_a) ? S0[j] : NEG_BIG;
      S1[j]     = (c1 < k_end && c1 <= pos_a) ? S1[j] : NEG_BIG;
      S0[4 + j] = (c0 < k_end && c0 <= pos_b) ? S0[4 + j] : NEG_BIG;
      S1[4 + j] = (c1 < k_end && c1 <= pos_b) ? S1[4 + j] : NEG_BIG;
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

    #pragma unroll
    for (short gi = 0; gi < 2; gi++) {
      const short gv = dh * 2 + gi;
#ifdef PV_INT8
      float Pf0[8], Pf1[8];
      float pa = 0.f, pb = 0.f;
      #pragma unroll
      for (short j = 0; j < 4; j++) {
        const float s0 = ssc[(fn + j) * 8 + 4 + gv], s1 = ssc[(16 + fn + j) * 8 + 4 + gv];
        Pf0[j] = P0[j] * s0; Pf0[4 + j] = P0[4 + j] * s0;
        Pf1[j] = P1[j] * s1; Pf1[4 + j] = P1[4 + j] * s1;
        pa = max(pa, max(Pf0[j], Pf1[j])); pb = max(pb, max(Pf0[4 + j], Pf1[4 + j]));
      }
      pa = max(pa, simd_shuffle_xor(pa, 1)); pa = max(pa, simd_shuffle_xor(pa, 8));
      pb = max(pb, simd_shuffle_xor(pb, 1)); pb = max(pb, simd_shuffle_xor(pb, 8));
      const float qa_ = pa > 0.f ? 127.f / pa : 0.f, qb_ = pb > 0.f ? 127.f / pb : 0.f;
      const float da = pa / 127.f, db = pb / 127.f;
      int8_t Pq0[8], Pq1[8];
      #pragma unroll
      for (short j = 0; j < 4; j++) {
        Pq0[j] = int8_t(rint(Pf0[j] * qa_)); Pq0[4 + j] = int8_t(rint(Pf0[4 + j] * qb_));
        Pq1[j] = int8_t(rint(Pf1[j] * qa_)); Pq1[4 + j] = int8_t(rint(Pf1[4 + j] * qb_));
      }
      #pragma unroll
      for (short dq = 0; dq < 2; dq++) {
        const int d0 = gv * 64 + dq * 32 + fn, d1 = d0 + 16;
        int8_t v00[8], v01[8], v10[8], v11[8];
        I8LOAD(v00, Vq, sl[0], sl[1], d0); I8LOAD(v01, Vq, sl[0], sl[1], d1);
        I8LOAD(v10, Vq, sl[2], sl[3], d0); I8LOAD(v11, Vq, sl[2], sl[3], d1);
        int U0[8], U1[8];
        #pragma unroll
        for (short e = 0; e < 8; e++) { U0[e] = 0; U1[e] = 0; }
        nax_mma_i8<false>(U0, U1, Pq0, v00, v01);
        nax_mma_i8<false>(U0, U1, Pq1, v10, v11);
        const short i0 = gi * 4 + dq * 2;
        #pragma unroll
        for (short e = 0; e < 4; e++) {
          O[i0][e] += float(U0[e]) * da; O[i0][4 + e] += float(U0[4 + e]) * db;
          O[i0 + 1][e] += float(U1[e]) * da; O[i0 + 1][4 + e] += float(U1[4 + e]) * db;
        }
      }
#else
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
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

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

QQUANT_SRC = r"""
  // one simdgroup per (head, row, 64-group): int8 Q with scale (softmax scale * log2e folded in)
  const uint gidx = threadgroup_position_in_grid.x;       // (h*L + row)*NGRP + grp
  const uint lane = thread_index_in_simdgroup;
  const float sc2 = scale_arr[0] * 1.44269504089f;
  const device bfloat* src = q + (ulong)gidx * 64 + lane * 2;
  const float a = float(src[0]), b = float(src[1]);
  float m = max(abs(a), abs(b));
  m = simd_max(m);
  const float inv = m > 0.f ? 127.f / m : 0.f;
  device char* dst = (device char*)qq + (ulong)gidx * 64 + lane * 2;
  dst[0] = char(rint(a * inv)); dst[1] = char(rint(b * inv));
  if (lane == 0) qs[gidx] = m / 127.f * sc2;
"""


@lru_cache(maxsize=8)
def _kernels_v6(flags: tuple, nb_rows: int):
    defs = f"\n#define D {D}\n#define NGRP {D // 64}\n#define HQ_ {HQ}\n#define RSMS8 80\n#define NB_ROWS {nb_rows}\n" + "".join(
        f"#define {f} 1\n" for f in flags
    )
    p1 = mx.fast.metal_kernel(
        name=f"m5_ring_prefill_nax_v6_q8_nb{nb_rows}" + "_".join(("",) + flags),
        input_names=["Qq", "Qsc", "kq", "ks", "vq", "vs", "rope_cs", "params", "dep"],
        output_names=["part_o", "part_ml", "out"],
        source=P1_V6_SRC,
        header=HEADER + defs + V3_HELPERS,
    )
    qquant = mx.fast.metal_kernel(
        name="m5_q_quant_int8_g64",
        input_names=["q", "scale_arr"],
        output_names=["qq", "qs"],
        source=QQUANT_SRC,
        header=HEADER,
    )
    return p1, qquant


def ring_prefill_attention_int8(
    q_rot, kv, *, keep, capacity, ring_start, length, scale, rope_base=1e7, n_splits=None, dep=None, pv_int8=False
):
    """SageAttention-style int8 QK^T (and optionally int8 PV) ring prefill for a Q8 ring."""
    L = int(q_rot.shape[2])
    kq, ks, vq, vs = kv
    ns = n_splits or choose_splits(L, length)
    chunk = -(-length // ns)
    chunk = -(-chunk // 32) * 32
    ns = -(-length // chunk)
    nb_rows = -(-capacity // 32) + 1
    flags = ("PV_INT8",) if pv_int8 else ()
    p1, qquant = _kernels_v6(flags, nb_rows)
    _, p2 = _kernels("q8", (), 5, 0)
    params = mx.array([keep, capacity, ring_start, length, L, chunk, ns], dtype=mx.int32)
    scale_arr = mx.array([scale], dtype=mx.float32)
    n_grp = HQ * L * (D // 64)
    qq, qs = qquant(
        inputs=[mx.contiguous(q_rot), scale_arr],
        grid=(n_grp * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(HQ, L, D), (HQ, L, D // 64)],
        output_dtypes=[mx.int8, mx.float32],
    )
    dep_in = dep if dep is not None else mx.zeros((1,), dtype=mx.int32)
    part_shapes = [(1,), (1,), (1, L, HQ, D)] if ns == 1 else [(ns, L, HQ, D), (ns, L, HQ, 2), (1,)]
    qtiles = (L + 15) // 16
    part_o, part_ml, out = p1(
        inputs=[qq, qs, kq, ks, vq, vs, rope_cos_sin_blocked(capacity, rope_base), params, dep_in],
        grid=(ns * 256, qtiles, HKV),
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


# ---------------------------------------------------------------------------------------------
# v5 for a BF16 ring (the harness default): bf16 Q x bf16 K straight into the NAX (no scales),
# rotary dims staged as half (bf16 x half -> f32), P (half) x V (bf16) -> f32.
# ---------------------------------------------------------------------------------------------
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

BF16_HELPERS = r"""
#define BFLOAD(dst, BUF, s0, s1, col) {                                                   \
    bfloat4 _x = *(const device bfloat4*)(BUF + (ulong)(s0) * D + (col));                  \
    bfloat4 _y = *(const device bfloat4*)(BUF + (ulong)(s1) * D + (col));                  \
    dst[0]=_x.x; dst[1]=_x.y; dst[2]=_x.z; dst[3]=_x.w; dst[4]=_y.x; dst[5]=_y.y; dst[6]=_y.z; dst[7]=_y.w; }
"""


# ---------------------------------------------------------------------------------------------
# v7: barrier-free.  A pre-pass rotates the 64 RoPE dims of every key once per chunk into a
# logical-order half scratch KR[kvh][j][64].  Main kernel: TG = 4 simdgroups = 4 GQA heads x 16
# queries, each SG owns a 16 x 256 accumulator, no threadgroup memory, no barriers; K/V fragments
# stream straight from the ring (bf16, or int8 with per-key scales read as one 8-byte load).
# ---------------------------------------------------------------------------------------------
ROTPASS_SRC = r"""
  // one thread per (kvh, logical key j, 4 rotary pairs): grid = (8, length, HKV) threads
  const int keep = params[0], cap = params[1], ring_start = params[2], length = params[3];
  const int win = cap - keep, rs_off = ring_start - keep;
  const int sp = thread_position_in_grid.x;      // 0..7 -> pairs sp*4 .. sp*4+3
  const int j = thread_position_in_grid.y;
  const int kvh = thread_position_in_grid.z;
  if (j >= length) return;
  const int slot = ring_slot(j, keep, rs_off, win);
#ifdef KV_Q8
  const device char* Kq = (const device char*)kq + ((ulong)kvh * cap + slot) * D;
  const float s0 = float(ks[((ulong)kvh * cap + slot) * NGRP]);
  const float4 x = float4(*(const device char4*)(Kq + sp * 4)) * s0;
  const float4 y = float4(*(const device char4*)(Kq + 32 + sp * 4)) * s0;
#else
  const device bfloat* Kb = (const device bfloat*)kq + ((ulong)kvh * cap + slot) * D;
  const float4 x = float4(*(const device bfloat4*)(Kb + sp * 4));
  const float4 y = float4(*(const device bfloat4*)(Kb + 32 + sp * 4));
#endif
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

ROTPASS_SC_SRC = r"""
  // one thread per (kvh, logical key j, 4 rotary pairs): grid = (8, length, HKV) threads
  const int keep = params[0], cap = params[1], ring_start = params[2], length = params[3];
  const int win = cap - keep, rs_off = ring_start - keep;
  const int sp = thread_position_in_grid.x;      // 0..7 -> pairs sp*4 .. sp*4+3
  const int j = thread_position_in_grid.y;
  const int kvh = thread_position_in_grid.z;
  if (j >= length) return;
  const int slot = ring_slot(j, keep, rs_off, win);
#ifdef KV_Q8
  const device char* Kq = (const device char*)kq + ((ulong)kvh * cap + slot) * D;
  const float s0 = float(ks[((ulong)kvh * cap + slot) * NGRP]);
  const float4 x = float4(*(const device char4*)(Kq + sp * 4)) * s0;
  const float4 y = float4(*(const device char4*)(Kq + 32 + sp * 4)) * s0;
#else
  const device bfloat* Kb = (const device bfloat*)kq + ((ulong)kvh * cap + slot) * D;
  const float4 x = float4(*(const device bfloat4*)(Kb + sp * 4));
  const float4 y = float4(*(const device bfloat4*)(Kb + 32 + sp * 4));
#endif
  const device float4* cb = (const device float4*)((const device float2*)rope_cs + (ulong)(j >> 5) * 32 + sp * 4);
  const device float4* co = (const device float4*)((const device float2*)rope_cs + (ulong)(NB_ROWS + (j & 31)) * 32 + sp * 4);
  const float4 b01 = cb[0], b23 = cb[1], o01 = co[0], o23 = co[1];
  const float4 c01 = float4(b01.x * o01.x - b01.y * o01.y, b01.y * o01.x + b01.x * o01.y,
                            b01.z * o01.z - b01.w * o01.w, b01.w * o01.z + b01.z * o01.w);
  const float4 c23 = float4(b23.x * o23.x - b23.y * o23.y, b23.y * o23.x + b23.x * o23.y,
                            b23.z * o23.z - b23.w * o23.w, b23.w * o23.z + b23.z * o23.w);
#ifdef KV_Q8
  sc_out[((ulong)kvh * 8 + sp) * length + j] = (sp < 4) ? float(ks[((ulong)kvh * cap + slot) * NGRP + sp])
                                                        : float(vs[((ulong)kvh * cap + slot) * NGRP + sp - 4]);
#endif
  device half* dst = kr + ((ulong)kvh * length + j) * 64;
  *(device half4*)(dst + sp * 4) = half4(x.x * c01.x - y.x * c01.y, x.y * c01.z - y.y * c01.w,
                                         x.z * c23.x - y.z * c23.y, x.w * c23.z - y.w * c23.w);
  *(device half4*)(dst + 32 + sp * 4) = half4(y.x * c01.x + x.x * c01.y, y.y * c01.z + x.y * c01.w,
                                              y.z * c23.x + x.z * c23.y, y.w * c23.z + x.w * c23.w);
"""


P1_V7_SRC = r"""
  const int keep = params[0], cap = params[1], ring_start = params[2], length = params[3];
  const int L = params[4], chunk = params[5], NS = params[6];
  const int win = cap - keep, rs_off = ring_start - keep;
  const float sc2 = scale_arr[0] * 1.44269504089f;

  const int split = threadgroup_position_in_grid.x;
  const int qt = threadgroup_position_in_grid.y;
  const int kvh = threadgroup_position_in_grid.z;
  const int g = simdgroup_index_in_threadgroup;
  const int h = kvh * 4 + g;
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
  int k_end = min(length, k_begin + chunk);
  k_end = min(k_end, last_pos + 1);

  const device bfloat* Qa = Q + ((ulong)h * L + min(row_a, L - 1)) * D;
  const device bfloat* Qb = Q + ((ulong)h * L + min(row_b, L - 1)) * D;
  const device half* KR = kr + (ulong)kvh * length * 64;
#ifdef KV_Q8
  const device char* Kq = (const device char*)kq + (ulong)kvh * cap * D;
  const device char* Vq = (const device char*)vq + (ulong)kvh * cap * D;
  const device bfloat* Ks = (const device bfloat*)ks + (ulong)kvh * cap * NGRP;
  const device bfloat* Vs = (const device bfloat*)vs + (ulong)kvh * cap * NGRP;
#else
  const device bfloat* Kb = (const device bfloat*)kq + (ulong)kvh * cap * D;
  const device bfloat* Vb = (const device bfloat*)vq + (ulong)kvh * cap * D;
#endif

  float O[16][8];
  #pragma unroll
  for (short i = 0; i < 16; i++)
    #pragma unroll
    for (short e = 0; e < 8; e++) O[i][e] = 0.f;
  float m_a = NEG_BIG, m_b = NEG_BIG, l_a = 0.f, l_b = 0.f;

  for (int kb = k_begin; kb < k_end; kb += 32) {
    // lane's key rows (as B^T fragment rows) and output-column keys
    int sl[4], jr[4];
    #pragma unroll
    for (short r = 0; r < 4; r++) { jr[r] = min(kb + fm + 8 * r, length - 1); sl[r] = ring_slot(jr[r], keep, rs_off, win); }
#ifdef KV_Q8
    // per-key scales for the 8 keys whose S/P columns this lane owns: keys kb + fn + j, kb + 16 + fn + j
    float ksc[2][4][4], vsc[2][4][4];   // [half][j][group]
    #pragma unroll
    for (short hf = 0; hf < 2; hf++)
      #pragma unroll
      for (short j = 0; j < 4; j++) {
        const int slot = ring_slot(min(kb + hf * 16 + fn + j, length - 1), keep, rs_off, win);
        const bfloat4 a = *(const device bfloat4*)(Ks + (ulong)slot * NGRP);
        const bfloat4 b = *(const device bfloat4*)(Vs + (ulong)slot * NGRP);
        ksc[hf][j][0] = a.x; ksc[hf][j][1] = a.y; ksc[hf][j][2] = a.z; ksc[hf][j][3] = a.w;
        vsc[hf][j][0] = b.x; vsc[hf][j][1] = b.y; vsc[hf][j][2] = b.z; vsc[hf][j][3] = b.w;
      }
#endif
    float S0[8], S1[8];
    #pragma unroll
    for (short e = 0; e < 8; e++) { S0[e] = 0.f; S1[e] = 0.f; }
    // ---- rotary group from the pre-rotated scratch (logical order)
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
#ifdef KV_Q8
    #pragma unroll
    for (short gq = 1; gq < 4; gq++) {
      float T0[8], T1[8];
      #pragma unroll
      for (short e = 0; e < 8; e++) { T0[e] = 0.f; T1[e] = 0.f; }
      #pragma unroll
      for (short id = 0; id < 4; id++) {
        const int dc = gq * 64 + id * 16 + fn;
        half qa[8]; int8_t k0[8], k1[8];
        const half4 a4 = half4(*(const device bfloat4*)(Qa + dc)), b4 = half4(*(const device bfloat4*)(Qb + dc));
        qa[0] = a4.x; qa[1] = a4.y; qa[2] = a4.z; qa[3] = a4.w; qa[4] = b4.x; qa[5] = b4.y; qa[6] = b4.z; qa[7] = b4.w;
        I8LOAD(k0, Kq, sl[0], sl[1], dc); I8LOAD(k1, Kq, sl[2], sl[3], dc);
        nax_mma_g<true, half, int8_t>(T0, T1, qa, k0, k1);
      }
      #pragma unroll
      for (short j = 0; j < 4; j++) {
        S0[j] += T0[j] * ksc[0][j][gq]; S0[4 + j] += T0[4 + j] * ksc[0][j][gq];
        S1[j] += T1[j] * ksc[1][j][gq]; S1[4 + j] += T1[4 + j] * ksc[1][j][gq];
      }
    }
#else
    #pragma unroll
    for (short id = 4; id < 16; id++) {
      const int dc = id * 16 + fn;
      bfloat qa[8], k0[8], k1[8];
      const bfloat4 a4 = *(const device bfloat4*)(Qa + dc), b4 = *(const device bfloat4*)(Qb + dc);
      qa[0] = a4.x; qa[1] = a4.y; qa[2] = a4.z; qa[3] = a4.w; qa[4] = b4.x; qa[5] = b4.y; qa[6] = b4.z; qa[7] = b4.w;
      BFLOAD(k0, Kb, sl[0], sl[1], dc); BFLOAD(k1, Kb, sl[2], sl[3], dc);
      nax_mma_g<true, bfloat, bfloat>(S0, S1, qa, k0, k1);
    }
#endif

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
      for (short i = 0; i < 16; i++) {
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

#ifdef KV_Q8
    #pragma unroll
    for (short gv = 0; gv < 4; gv++) {
      half Pg0[8], Pg1[8];
      #pragma unroll
      for (short j = 0; j < 4; j++) {
        Pg0[j] = half(P0[j] * vsc[0][j][gv]); Pg0[4 + j] = half(P0[4 + j] * vsc[0][j][gv]);
        Pg1[j] = half(P1[j] * vsc[1][j][gv]); Pg1[4 + j] = half(P1[4 + j] * vsc[1][j][gv]);
      }
      #pragma unroll
      for (short dq = 0; dq < 2; dq++) {
        const int d0 = gv * 64 + dq * 32 + fn, d1 = d0 + 16;
        int8_t v00[8], v01[8], v10[8], v11[8];
        I8LOAD(v00, Vq, sl[0], sl[1], d0); I8LOAD(v01, Vq, sl[0], sl[1], d1);
        I8LOAD(v10, Vq, sl[2], sl[3], d0); I8LOAD(v11, Vq, sl[2], sl[3], d1);
        const short i0 = gv * 4 + dq * 2;
        nax_mma_g<false, half, int8_t>(O[i0], O[i0 + 1], Pg0, v00, v01);
        nax_mma_g<false, half, int8_t>(O[i0], O[i0 + 1], Pg1, v10, v11);
      }
    }
#else
    half Ph0[8], Ph1[8];
    #pragma unroll
    for (short e = 0; e < 8; e++) { Ph0[e] = half(P0[e]); Ph1[e] = half(P1[e]); }
    #pragma unroll
    for (short dp = 0; dp < 8; dp++) {
      const int d0 = dp * 32 + fn, d1 = d0 + 16;
      bfloat v00[8], v01[8], v10[8], v11[8];
      BFLOAD(v00, Vb, sl[0], sl[1], d0); BFLOAD(v01, Vb, sl[0], sl[1], d1);
      BFLOAD(v10, Vb, sl[2], sl[3], d0); BFLOAD(v11, Vb, sl[2], sl[3], d1);
      nax_mma_g<false, half, bfloat>(O[dp * 2], O[dp * 2 + 1], Ph0, v00, v01);
      nax_mma_g<false, half, bfloat>(O[dp * 2], O[dp * 2 + 1], Ph1, v10, v11);
    }
#endif
  }

  const float ia = l_a > 0.f ? 1.f / l_a : 0.f, ib = l_b > 0.f ? 1.f / l_b : 0.f;
  if (NS == 1) {
    #pragma unroll
    for (short i = 0; i < 16; i++) {
      const int dc = i * 16 + fn;
      if (ra_ok) *(device bfloat4*)(out + ((ulong)row_a * HQ_ + h) * D + dc) = bfloat4(float4(O[i][0], O[i][1], O[i][2], O[i][3]) * ia);
      if (rb_ok) *(device bfloat4*)(out + ((ulong)row_b * HQ_ + h) * D + dc) = bfloat4(float4(O[i][4], O[i][5], O[i][6], O[i][7]) * ib);
    }
  } else {
    #pragma unroll
    for (short i = 0; i < 16; i++) {
      const int dc = i * 16 + fn;
      if (ra_ok) *(device half4*)(part_o + (((ulong)split * L + row_a) * HQ_ + h) * D + dc) = half4(float4(O[i][0], O[i][1], O[i][2], O[i][3]) * ia);
      if (rb_ok) *(device half4*)(part_o + (((ulong)split * L + row_b) * HQ_ + h) * D + dc) = half4(float4(O[i][4], O[i][5], O[i][6], O[i][7]) * ib);
    }
    if (fn == 0) {
      if (ra_ok) { part_ml[(((ulong)split * L + row_a) * HQ_ + h) * 2] = m_a; part_ml[(((ulong)split * L + row_a) * HQ_ + h) * 2 + 1] = l_a; }
      if (rb_ok) { part_ml[(((ulong)split * L + row_b) * HQ_ + h) * 2] = m_b; part_ml[(((ulong)split * L + row_b) * HQ_ + h) * 2 + 1] = l_b; }
    }
  }
"""


@lru_cache(maxsize=8)
def _kernels_v7(kv_mode: str, nb_rows: int):
    defs = f"\n#define D {D}\n#define NGRP {D // 64}\n#define HQ_ {HQ}\n#define NB_ROWS {nb_rows}\n" + (
        "#define KV_Q8 1\n" if kv_mode == "q8" else ""
    )
    rot = mx.fast.metal_kernel(
        name=f"m5_ring_rotpass_{kv_mode}_nb{nb_rows}",
        input_names=["kq", "ks", "rope_cs", "params", "dep"],
        output_names=["kr"],
        source=ROTPASS_SRC,
        header=HEADER + defs,
    )
    p1 = mx.fast.metal_kernel(
        name=f"m5_ring_prefill_nax_v7_{kv_mode}_nb{nb_rows}",
        input_names=["Q", "kr", "kq", "ks", "vq", "vs", "scale_arr", "params"],
        output_names=["part_o", "part_ml", "out"],
        source=P1_V7_SRC,
        header=HEADER + defs + V3_HELPERS + BF16_HELPERS,
    )
    return rot, p1


def ring_prefill_attention_v7(q_rot, kv, *, kv_mode, keep, capacity, ring_start, length, scale, rope_base=1e7,
                              n_splits=None, dep=None):
    L = int(q_rot.shape[2])
    if kv_mode == "q8":
        kq, ks, vq, vs = kv
    else:
        kq, vq = kv
        ks = vs = mx.zeros((1,), dtype=mx.bfloat16)
    ns = n_splits or choose_splits(L, length, target_tgs=320)
    chunk = -(-length // ns)
    chunk = -(-chunk // 32) * 32
    ns = -(-length // chunk)
    nb_rows = -(-capacity // 32) + 1
    rot, p1 = _kernels_v7(kv_mode, nb_rows)
    _, p2 = _kernels("q8", (), 5, 0)
    params = mx.array([keep, capacity, ring_start, length, L, chunk, ns], dtype=mx.int32)
    dep_in = dep if dep is not None else mx.zeros((1,), dtype=mx.int32)
    (kr,) = rot(
        inputs=[kq, ks, rope_cos_sin_blocked(capacity, rope_base), params, dep_in],
        grid=(8, length, HKV),
        threadgroup=(8, 32, 1),
        output_shapes=[(HKV, length, 64)],
        output_dtypes=[mx.float16],
    )
    part_shapes = [(1,), (1,), (1, L, HQ, D)] if ns == 1 else [(ns, L, HQ, D), (ns, L, HQ, 2), (1,)]
    part_o, part_ml, out = p1(
        inputs=[mx.contiguous(q_rot), kr, kq, ks, vq, vs, mx.array([scale], dtype=mx.float32), params],
        grid=(ns * 128, (L + 15) // 16, HKV),
        threadgroup=(128, 1, 1),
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


# ---------------------------------------------------------------------------------------------
# v8 (Q8): two query tiles per threadgroup (16 simdgroups) so each staged rotary K tile serves
# 32 query rows; one-directional pair exchange: SG dh=1 sends its partial S to dh=0, which runs
# the softmax alone and sends back P (half) + (alpha_a, alpha_b, l_a, l_b).  31 KB TG memory.
# ---------------------------------------------------------------------------------------------
P1_V8_SRC = r"""
  const int keep = params[0], cap = params[1], ring_start = params[2], length = params[3];
  const int L = params[4], chunk = params[5], NS = params[6];
  const int win = cap - keep, rs_off = ring_start - keep;
  const float sc2 = scale_arr[0] * 1.44269504089f;

  const int split = threadgroup_position_in_grid.x;
  const int qt2 = threadgroup_position_in_grid.y;
  const int kvh = threadgroup_position_in_grid.z;
  const int g = simdgroup_index_in_threadgroup;      // 0..15
  const int qs = g >> 3, gg = g & 7;
  const int h = kvh * 4 + (gg & 3);
  const int dh = gg >> 2;
  const int pair = qs * 4 + (gg & 3);
  const ushort lane = thread_index_in_simdgroup;
  const ushort tid = g * 32 + lane;
  const short qid = lane >> 2;
  const short fm = ((qid & 4) | ((lane >> 1) & 3));
  const short fn = ((qid & 2) | (lane & 1)) * 4;

  const int q0 = (qt2 * 2 + qs) * 16;
  const int qpos0 = length - L;
  const int row_a = q0 + fm, row_b = q0 + fm + 8;
  const int pos_a = qpos0 + row_a, pos_b = qpos0 + row_b;
  const bool ra_ok = row_a < L, rb_ok = row_b < L;
  const int last_pos_tg = qpos0 + min(qt2 * 32 + 31, L - 1);
  int k_begin = split * chunk;
  int k_end = min(min(length, k_begin + chunk), last_pos_tg + 1);

  const device bfloat* Qa = Q + ((ulong)h * L + min(row_a, L - 1)) * D;
  const device bfloat* Qb = Q + ((ulong)h * L + min(row_b, L - 1)) * D;
  const device char* Kq = (const device char*)kq + (ulong)kvh * cap * D;
  const device char* Vq = (const device char*)vq + (ulong)kvh * cap * D;
  auto Ks = ks + (ulong)kvh * cap * NGRP;
  auto Vs = vs + (ulong)kvh * cap * NGRP;

  threadgroup half smr[32 * RSMS];
  threadgroup float ssc[32 * 8];
  threadgroup float sxS[8 * 16 * 32];
  threadgroup half sxP[8 * 16 * 32];
  threadgroup float2 sxA[8 * 32];
  const short sr = tid >> 4, sp = tid & 15;
  const device float2* co_p = (const device float2*)rope_cs + (ulong)(NB_ROWS + sr) * 32 + sp * 2;
  const float2 o0 = co_p[0], o1 = co_p[1];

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
      const char2 a2 = *(const device char2*)(Kq + (ulong)slot * D + sp * 2);
      const char2 b2 = *(const device char2*)(Kq + (ulong)slot * D + 32 + sp * 2);
      const float s0 = float(Ks[(ulong)slot * NGRP]);
      const device float2* cbp = (const device float2*)rope_cs + (ulong)(kb >> 5) * 32 + sp * 2;
      const float2 b0 = cbp[0], b1 = cbp[1];
      const float2 c0 = float2(b0.x * o0.x - b0.y * o0.y, b0.y * o0.x + b0.x * o0.y);
      const float2 c1 = float2(b1.x * o1.x - b1.y * o1.y, b1.y * o1.x + b1.x * o1.y);
      const float x0 = a2.x * s0, x1 = a2.y * s0, y0 = b2.x * s0, y1 = b2.y * s0;
      threadgroup half* dst = smr + sr * RSMS;
      *(threadgroup half2*)(dst + sp * 2) = half2(x0 * c0.x - y0 * c0.y, x1 * c1.x - y1 * c1.y);
      *(threadgroup half2*)(dst + 32 + sp * 2) = half2(y0 * c0.x + x0 * c0.y, y1 * c1.x + x1 * c1.y);
      if (sp < 8) ssc[sr * 8 + sp] = (sp < 4) ? float(Ks[(ulong)slot * NGRP + sp]) : float(Vs[(ulong)slot * NGRP + sp - 4]);
    }
    int sl[4];
    #pragma unroll
    for (short r = 0; r < 4; r++) sl[r] = ring_slot(min(kb + fm + 8 * r, length - 1), keep, rs_off, win);
    threadgroup_barrier(mem_flags::mem_threadgroup);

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
          const half4 a4 = half4(*(const device bfloat4*)(Qa + dc)), b4 = half4(*(const device bfloat4*)(Qb + dc));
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
          const half4 a4 = half4(*(const device bfloat4*)(Qa + dc)), b4 = half4(*(const device bfloat4*)(Qb + dc));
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
    if (dh == 1) {
      #pragma unroll
      for (short e = 0; e < 8; e++) { sxS[(pair * 16 + e) * 32 + lane] = S0[e]; sxS[(pair * 16 + 8 + e) * 32 + lane] = S1[e]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    half P0[8], P1[8];
    if (dh == 0) {
      #pragma unroll
      for (short e = 0; e < 8; e++) { S0[e] += sxS[(pair * 16 + e) * 32 + lane]; S1[e] += sxS[(pair * 16 + 8 + e) * 32 + lane]; }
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
      float ala = 1.f, alb = 1.f;
      if (simd_any((mxa > m_a + 8.f) || (mxb > m_b + 8.f))) {
        const float mna = max(m_a, mxa), mnb = max(m_b, mxb);
        ala = fast::exp2(m_a - mna); alb = fast::exp2(m_b - mnb);
        m_a = mna; m_b = mnb;
        l_a *= ala; l_b *= alb;
      }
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
      for (short e = 0; e < 8; e++) { sxP[(pair * 16 + e) * 32 + lane] = P0[e]; sxP[(pair * 16 + 8 + e) * 32 + lane] = P1[e]; }
      sxA[pair * 32 + lane] = float2(ala, alb);
      if (ala != 1.f || alb != 1.f) {
        #pragma unroll
        for (short i = 0; i < 8; i++)
          #pragma unroll
          for (short e = 0; e < 4; e++) { O[i][e] *= ala; O[i][4 + e] *= alb; }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (dh == 1) {
      #pragma unroll
      for (short e = 0; e < 8; e++) { P0[e] = sxP[(pair * 16 + e) * 32 + lane]; P1[e] = sxP[(pair * 16 + 8 + e) * 32 + lane]; }
      const float2 A = sxA[pair * 32 + lane];
      if (simd_any(A.x != 1.f || A.y != 1.f)) {
        #pragma unroll
        for (short i = 0; i < 8; i++)
          #pragma unroll
          for (short e = 0; e < 4; e++) { O[i][e] *= A.x; O[i][4 + e] *= A.y; }
      }
    }

    #pragma unroll
    for (short gi = 0; gi < 2; gi++) {
      const short gv = dh * 2 + gi;
      half Pg0[8], Pg1[8];
      #pragma unroll
      for (short j = 0; j < 4; j++) {
        const float s0 = ssc[(fn + j) * 8 + 4 + gv], s1 = ssc[(16 + fn + j) * 8 + 4 + gv];
        Pg0[j] = half(float(P0[j]) * s0); Pg0[4 + j] = half(float(P0[4 + j]) * s0);
        Pg1[j] = half(float(P1[j]) * s1); Pg1[4 + j] = half(float(P1[4 + j]) * s1);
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
  // final row sums live in the dh=0 simdgroup; hand them to its partner once
  if (dh == 0) sxA[pair * 32 + lane] = float2(l_a, l_b);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (dh == 1) { const float2 A = sxA[pair * 32 + lane]; l_a = A.x; l_b = A.y; }
""" + EPILOGUE_V5


def ring_prefill_attention_v8(q_rot, kv, *, keep, capacity, ring_start, length, scale, rope_base=1e7, n_splits=None, dep=None):
    L = int(q_rot.shape[2])
    kq, ks, vq, vs = kv
    qt2 = (L + 31) // 32
    if n_splits is None:
        n_splits = max(1, min(-(-160 // (qt2 * HKV)), max(1, length // 256)))
    ns = n_splits
    chunk = -(-length // ns)
    chunk = -(-chunk // 32) * 32
    ns = -(-length // chunk)
    nb_rows = -(-capacity // 32) + 1
    p1 = _kernels_v8(nb_rows)
    _, p2 = _kernels("q8", (), 5, 0)
    params = mx.array([keep, capacity, ring_start, length, L, chunk, ns], dtype=mx.int32)
    dep_in = dep if dep is not None else mx.zeros((1,), dtype=mx.int32)
    part_shapes = [(1,), (1,), (1, L, HQ, D)] if ns == 1 else [(ns, L, HQ, D), (ns, L, HQ, 2), (1,)]
    part_o, part_ml, out = p1(
        inputs=[mx.contiguous(q_rot), kq, ks, vq, vs, rope_cos_sin_blocked(capacity, rope_base),
                mx.array([scale], dtype=mx.float32), params, dep_in],
        grid=(ns * 512, qt2, HKV), threadgroup=(512, 1, 1),
        output_shapes=part_shapes, output_dtypes=[mx.float16, mx.float32, mx.bfloat16],
    )
    if ns == 1:
        return out
    n_thr = L * HQ * (D // 8)
    (out,) = p2(inputs=[part_o, part_ml, params], grid=(-(-n_thr // 256) * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(1, L, HQ, D)], output_dtypes=[mx.bfloat16])
    return out


@lru_cache(maxsize=4)
def _kernels_v8(nb_rows):
    defs = f"\n#define D {D}\n#define NGRP {D // 64}\n#define HQ_ {HQ}\n#define RSMS 72\n#define NB_ROWS {nb_rows}\n"
    return mx.fast.metal_kernel(
        name=f"m5_ring_prefill_nax_v8_q8_nb{nb_rows}",
        input_names=["Q", "kq", "ks", "vq", "vs", "rope_cs", "scale_arr", "params", "dep"],
        output_names=["part_o", "part_ml", "out"],
        source=P1_V8_SRC, header=HEADER + defs + V3_HELPERS,
    )


# ---------------------------------------------------------------------------------------------
# v9 (bf16 + q8): v5 split-D pairs, but the 64 RoPE dims come pre-rotated from the v7 pre-pass
# scratch (logical order), so there is no in-loop staging.  Q8 key/value scales are read per lane
# (one 8-byte load per key).  The S exchange buffer is double-buffered -> ONE barrier per block.
# ---------------------------------------------------------------------------------------------
P1_V9_SRC = r"""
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
#ifdef KV_Q8
  const device char* Kq = (const device char*)kq + (ulong)kvh * cap * D;
  const device char* Vq = (const device char*)vq + (ulong)kvh * cap * D;
  const device bfloat* Ks = (const device bfloat*)ks + (ulong)kvh * cap * NGRP;
  const device bfloat* Vs = (const device bfloat*)vs + (ulong)kvh * cap * NGRP;
#else
  const device bfloat* Kb = (const device bfloat*)kq + (ulong)kvh * cap * D;
  const device bfloat* Vb = (const device bfloat*)vq + (ulong)kvh * cap * D;
#endif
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
#ifdef KV_Q8
    // scales for the 8 keys whose S/P columns this lane owns (only this SG's two groups are used)
    float ksc[2][4][2], vsc[2][4][2];
    #pragma unroll
    for (short hf = 0; hf < 2; hf++)
      #pragma unroll
      for (short j = 0; j < 4; j++) {
        const int slot = ring_slot(min(kb + hf * 16 + fn + j, length - 1), keep, rs_off, win);
        const bfloat2 a = *(const device bfloat2*)(Ks + (ulong)slot * NGRP + dh * 2);
        const bfloat2 b = *(const device bfloat2*)(Vs + (ulong)slot * NGRP + dh * 2);
        ksc[hf][j][0] = a.x; ksc[hf][j][1] = a.y; vsc[hf][j][0] = b.x; vsc[hf][j][1] = b.y;
      }
#endif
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
#ifdef KV_Q8
    #pragma unroll
    for (short gi = 0; gi < 2; gi++) {
      const short gq = dh * 2 + gi;
      if (gq == 0) continue;
      float T0[8], T1[8];
      #pragma unroll
      for (short e = 0; e < 8; e++) { T0[e] = 0.f; T1[e] = 0.f; }
      #pragma unroll
      for (short id = 0; id < 4; id++) {
        const int dc = gq * 64 + id * 16 + fn;
        half qa[8]; int8_t k0[8], k1[8];
        const half4 a4 = half4(*(const device bfloat4*)(Qa + dc)), b4 = half4(*(const device bfloat4*)(Qb + dc));
        qa[0] = a4.x; qa[1] = a4.y; qa[2] = a4.z; qa[3] = a4.w; qa[4] = b4.x; qa[5] = b4.y; qa[6] = b4.z; qa[7] = b4.w;
        I8LOAD(k0, Kq, sl[0], sl[1], dc); I8LOAD(k1, Kq, sl[2], sl[3], dc);
        nax_mma_g<true, half, int8_t>(T0, T1, qa, k0, k1);
      }
      #pragma unroll
      for (short j = 0; j < 4; j++) {
        S0[j] += T0[j] * ksc[0][j][gi]; S0[4 + j] += T0[4 + j] * ksc[0][j][gi];
        S1[j] += T1[j] * ksc[1][j][gi]; S1[4 + j] += T1[4 + j] * ksc[1][j][gi];
      }
    }
#else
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
#endif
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

#ifdef KV_Q8
    #pragma unroll
    for (short gi = 0; gi < 2; gi++) {
      const short gv = dh * 2 + gi;
      half Pg0[8], Pg1[8];
      #pragma unroll
      for (short j = 0; j < 4; j++) {
        Pg0[j] = half(P0[j] * vsc[0][j][gi]); Pg0[4 + j] = half(P0[4 + j] * vsc[0][j][gi]);
        Pg1[j] = half(P1[j] * vsc[1][j][gi]); Pg1[4 + j] = half(P1[4 + j] * vsc[1][j][gi]);
      }
      #pragma unroll
      for (short dq = 0; dq < 2; dq++) {
        const int d0 = gv * 64 + dq * 32 + fn, d1 = d0 + 16;
        int8_t v00[8], v01[8], v10[8], v11[8];
        I8LOAD(v00, Vq, sl[0], sl[1], d0); I8LOAD(v01, Vq, sl[0], sl[1], d1);
        I8LOAD(v10, Vq, sl[2], sl[3], d0); I8LOAD(v11, Vq, sl[2], sl[3], d1);
        const short i0 = gi * 4 + dq * 2;
        nax_mma_g<false, half, int8_t>(O[i0], O[i0 + 1], Pg0, v00, v01);
        nax_mma_g<false, half, int8_t>(O[i0], O[i0 + 1], Pg1, v10, v11);
      }
    }
#else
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
#endif
  }
""" + EPILOGUE_V5

P1_V9B_SRC = r"""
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
#ifdef KV_Q8
  const device char* Kq = (const device char*)kq + (ulong)kvh * cap * D;
  const device char* Vq = (const device char*)vq + (ulong)kvh * cap * D;
  const device float* SC = sc;
#else
  const device bfloat* Kb = (const device bfloat*)kq + (ulong)kvh * cap * D;
  const device bfloat* Vb = (const device bfloat*)vq + (ulong)kvh * cap * D;
#endif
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
#ifdef KV_Q8
    // scales for the 8 keys whose S/P columns this lane owns (only this SG's two groups are used)
    // logical-order scales from the pre-pass: one float4 per (group, 4 consecutive keys)
    float ksc[2][4][2], vsc[2][4][2];
    #pragma unroll
    for (short hf = 0; hf < 2; hf++)
      #pragma unroll
      for (short gi = 0; gi < 2; gi++) {
        const int k0 = min(kb + hf * 16 + fn, length - 4);
        const float4 a = *(const device packed_float4*)(SC + ((ulong)kvh * 8 + dh * 2 + gi) * length + k0);
        const float4 b = *(const device packed_float4*)(SC + ((ulong)kvh * 8 + 4 + dh * 2 + gi) * length + k0);
        ksc[hf][0][gi] = a.x; ksc[hf][1][gi] = a.y; ksc[hf][2][gi] = a.z; ksc[hf][3][gi] = a.w;
        vsc[hf][0][gi] = b.x; vsc[hf][1][gi] = b.y; vsc[hf][2][gi] = b.z; vsc[hf][3][gi] = b.w;
      }
#endif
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
#ifdef KV_Q8
    #pragma unroll
    for (short gi = 0; gi < 2; gi++) {
      const short gq = dh * 2 + gi;
      if (gq == 0) continue;
      float T0[8], T1[8];
      #pragma unroll
      for (short e = 0; e < 8; e++) { T0[e] = 0.f; T1[e] = 0.f; }
      #pragma unroll
      for (short id = 0; id < 4; id++) {
        const int dc = gq * 64 + id * 16 + fn;
        half qa[8]; int8_t k0[8], k1[8];
        const half4 a4 = half4(*(const device bfloat4*)(Qa + dc)), b4 = half4(*(const device bfloat4*)(Qb + dc));
        qa[0] = a4.x; qa[1] = a4.y; qa[2] = a4.z; qa[3] = a4.w; qa[4] = b4.x; qa[5] = b4.y; qa[6] = b4.z; qa[7] = b4.w;
        I8LOAD(k0, Kq, sl[0], sl[1], dc); I8LOAD(k1, Kq, sl[2], sl[3], dc);
        nax_mma_g<true, half, int8_t>(T0, T1, qa, k0, k1);
      }
      #pragma unroll
      for (short j = 0; j < 4; j++) {
        S0[j] += T0[j] * ksc[0][j][gi]; S0[4 + j] += T0[4 + j] * ksc[0][j][gi];
        S1[j] += T1[j] * ksc[1][j][gi]; S1[4 + j] += T1[4 + j] * ksc[1][j][gi];
      }
    }
#else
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
#endif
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

#ifdef KV_Q8
    #pragma unroll
    for (short gi = 0; gi < 2; gi++) {
      const short gv = dh * 2 + gi;
      half Pg0[8], Pg1[8];
      #pragma unroll
      for (short j = 0; j < 4; j++) {
        Pg0[j] = half(P0[j] * vsc[0][j][gi]); Pg0[4 + j] = half(P0[4 + j] * vsc[0][j][gi]);
        Pg1[j] = half(P1[j] * vsc[1][j][gi]); Pg1[4 + j] = half(P1[4 + j] * vsc[1][j][gi]);
      }
      #pragma unroll
      for (short dq = 0; dq < 2; dq++) {
        const int d0 = gv * 64 + dq * 32 + fn, d1 = d0 + 16;
        int8_t v00[8], v01[8], v10[8], v11[8];
        I8LOAD(v00, Vq, sl[0], sl[1], d0); I8LOAD(v01, Vq, sl[0], sl[1], d1);
        I8LOAD(v10, Vq, sl[2], sl[3], d0); I8LOAD(v11, Vq, sl[2], sl[3], d1);
        const short i0 = gi * 4 + dq * 2;
        nax_mma_g<false, half, int8_t>(O[i0], O[i0 + 1], Pg0, v00, v01);
        nax_mma_g<false, half, int8_t>(O[i0], O[i0 + 1], Pg1, v10, v11);
      }
    }
#else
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
#endif
  }
""" + EPILOGUE_V5



@lru_cache(maxsize=8)
def _kernels_v9(kv_mode: str, nb_rows: int):
    defs = f"\n#define D {D}\n#define NGRP {D // 64}\n#define HQ_ {HQ}\n#define NB_ROWS {nb_rows}\n" + (
        "#define KV_Q8 1\n" if kv_mode == "q8" else ""
    )
    rot, _ = _kernels_v7(kv_mode, nb_rows)
    p1 = mx.fast.metal_kernel(
        name=f"m5_ring_prefill_nax_v9_{kv_mode}_nb{nb_rows}",
        input_names=["Q", "kr", "kq", "ks", "vq", "vs", "scale_arr", "params"],
        output_names=["part_o", "part_ml", "out"],
        source=P1_V9_SRC,
        header=HEADER + defs + V3_HELPERS + BF16_HELPERS,
    )
    return rot, p1


def ring_prefill_attention_v9(q_rot, kv, *, kv_mode, keep, capacity, ring_start, length, scale, rope_base=1e7,
                              n_splits=None, dep=None):
    L = int(q_rot.shape[2])
    if kv_mode == "q8":
        kq, ks, vq, vs = kv
    else:
        kq, vq = kv
        ks = vs = mx.zeros((1,), dtype=mx.bfloat16)
    ns = n_splits or choose_splits(L, length)
    chunk = -(-length // ns)
    chunk = -(-chunk // 32) * 32
    ns = -(-length // chunk)
    nb_rows = -(-capacity // 32) + 1
    rot, p1 = _kernels_v9(kv_mode, nb_rows)
    _, p2 = _kernels("q8", (), 5, 0)
    params = mx.array([keep, capacity, ring_start, length, L, chunk, ns], dtype=mx.int32)
    dep_in = dep if dep is not None else mx.zeros((1,), dtype=mx.int32)
    (kr,) = rot(
        inputs=[kq, ks, rope_cos_sin_blocked(capacity, rope_base), params, dep_in],
        grid=(8, length, HKV), threadgroup=(8, 32, 1),
        output_shapes=[(HKV, length, 64)], output_dtypes=[mx.float16],
    )
    part_shapes = [(1,), (1,), (1, L, HQ, D)] if ns == 1 else [(ns, L, HQ, D), (ns, L, HQ, 2), (1,)]
    part_o, part_ml, out = p1(
        inputs=[mx.contiguous(q_rot), kr, kq, ks, vq, vs, mx.array([scale], dtype=mx.float32), params],
        grid=(ns * 256, (L + 15) // 16, HKV), threadgroup=(256, 1, 1),
        output_shapes=part_shapes, output_dtypes=[mx.float16, mx.float32, mx.bfloat16],
    )
    if ns == 1:
        return out
    n_thr = L * HQ * (D // 8)
    (out,) = p2(inputs=[part_o, part_ml, params], grid=(-(-n_thr // 256) * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(1, L, HQ, D)], output_dtypes=[mx.bfloat16])
    return out



@lru_cache(maxsize=8)
def _kernels_v9b(nb_rows: int):
    defs = f"\n#define D {D}\n#define NGRP {D // 64}\n#define HQ_ {HQ}\n#define NB_ROWS {nb_rows}\n#define KV_Q8 1\n"
    rot = mx.fast.metal_kernel(
        name=f"m5_ring_rotpass_sc_q8_nb{nb_rows}", input_names=["kq", "ks", "vs", "rope_cs", "params", "dep"],
        output_names=["kr", "sc_out"], source=ROTPASS_SC_SRC, header=HEADER + defs)
    p1 = mx.fast.metal_kernel(
        name=f"m5_ring_prefill_nax_v9b_q8_nb{nb_rows}",
        input_names=["Q", "kr", "sc", "kq", "vq", "scale_arr", "params"],
        output_names=["part_o", "part_ml", "out"], source=P1_V9B_SRC,
        header=HEADER + defs + V3_HELPERS + BF16_HELPERS)
    return rot, p1


def ring_prefill_attention_v9b(q_rot, kv, *, keep, capacity, ring_start, length, scale, rope_base=1e7, n_splits=None, dep=None):
    L = int(q_rot.shape[2])
    kq, ks, vq, vs = kv
    ns = n_splits or choose_splits(L, length)
    chunk = -(-length // ns)
    chunk = -(-chunk // 32) * 32
    ns = -(-length // chunk)
    nb_rows = -(-capacity // 32) + 1
    rot, p1 = _kernels_v9b(nb_rows)
    _, p2 = _kernels("q8", (), 5, 0)
    params = mx.array([keep, capacity, ring_start, length, L, chunk, ns], dtype=mx.int32)
    dep_in = dep if dep is not None else mx.zeros((1,), dtype=mx.int32)
    kr, sc = rot(inputs=[kq, ks, vs, rope_cos_sin_blocked(capacity, rope_base), params, dep_in],
                 grid=(8, length, HKV), threadgroup=(8, 32, 1),
                 output_shapes=[(HKV, length, 64), (HKV, 8, length)], output_dtypes=[mx.float16, mx.float32])
    part_shapes = [(1,), (1,), (1, L, HQ, D)] if ns == 1 else [(ns, L, HQ, D), (ns, L, HQ, 2), (1,)]
    part_o, part_ml, out = p1(
        inputs=[mx.contiguous(q_rot), kr, sc, kq, vq, mx.array([scale], dtype=mx.float32), params],
        grid=(ns * 256, (L + 15) // 16, HKV), threadgroup=(256, 1, 1),
        output_shapes=part_shapes, output_dtypes=[mx.float16, mx.float32, mx.bfloat16])
    if ns == 1:
        return out
    n_thr = L * HQ * (D // 8)
    (out,) = p2(inputs=[part_o, part_ml, params], grid=(-(-n_thr // 256) * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(1, L, HQ, D)], output_dtypes=[mx.bfloat16])
    return out



@lru_cache(maxsize=4)
def _kernels_v5h2(nb_rows):
    defs = f"\n#define D {D}\n#define NGRP {D // 64}\n#define HQ_ {HQ}\n#define RSMS 72\n#define NB_ROWS {nb_rows}\n#define ROPE2 1\n"
    return mx.fast.metal_kernel(
        name=f"m5_ring_prefill_nax_v5h2_q8_nb{nb_rows}",
        input_names=["Q", "kq", "ks", "vq", "vs", "rope_cs", "scale_arr", "params", "dep"],
        output_names=["part_o", "part_ml", "out"], source=P1_V5H2_SRC,
        header=HEADER + defs + LOAD_Q8 + LOAD8_Q8 + V3_HELPERS + BF16_HELPERS)


def ring_prefill_attention_v5h2(q_rot, kv, *, keep, capacity, ring_start, length, scale, rope_base=1e7, n_splits=None):
    L = int(q_rot.shape[2])
    kq, ks, vq, vs = kv
    ns = n_splits or choose_splits(L, length, target_tgs=320)
    chunk = -(-length // ns); chunk = -(-chunk // 32) * 32; ns = -(-length // chunk)
    nb_rows = -(-capacity // 32) + 1
    p1 = _kernels_v5h2(nb_rows)
    _, p2 = _kernels("q8", (), 5, 0)
    params = mx.array([keep, capacity, ring_start, length, L, chunk, ns], dtype=mx.int32)
    part_shapes = [(1,), (1,), (1, L, HQ, D)] if ns == 1 else [(ns, L, HQ, D), (ns, L, HQ, 2), (1,)]
    part_o, part_ml, out = p1(
        inputs=[mx.contiguous(q_rot), kq, ks, vq, vs, rope_cos_sin_blocked(capacity, rope_base),
                mx.array([scale], dtype=mx.float32), params, mx.zeros((1,), dtype=mx.int32)],
        grid=(ns * 128, (L + 15) // 16, HKV * 2), threadgroup=(128, 1, 1),
        output_shapes=part_shapes, output_dtypes=[mx.float16, mx.float32, mx.bfloat16])
    if ns == 1:
        return out
    n_thr = L * HQ * (D // 8)
    (out,) = p2(inputs=[part_o, part_ml, params], grid=(-(-n_thr // 256) * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(1, L, HQ, D)], output_dtypes=[mx.bfloat16])
    return out
