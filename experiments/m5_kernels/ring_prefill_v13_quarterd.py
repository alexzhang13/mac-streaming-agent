"""v13: Q8 ring prefill with split-D quarters (16 simdgroups = 4 GQA heads x 4 head-dim quarters, 512 threads).

Motivation (fa_ablate.py / nax_occ.py): v5 is NAX-latency bound; dependent MMA chains need independent
accumulators or more occupancy, and both cost registers that v5's 64-float O accumulator holds. Here each
simdgroup owns 16 queries x 64 output dims (32-float O) and one 64-dim K group (QK over 64 dims, 2 chains);
partial S (16x32) is summed over the 4 quarter partners through threadgroup memory in a fixed order, so all
4 simdgroups of a head compute bit-identical S, m and l.
"""
import sys
import mlx.core as mx
import core.harness.ring_prefill as RP

SRC = r"""
  const int keep = params[0], cap = params[1], ring_start = params[2], length = params[3];
  const int L = params[4], chunk = params[5], NS = params[6];
  const int win = cap - keep, rs_off = ring_start - keep;
  const float sc2 = scale_arr[0] * 1.44269504089f;

  const int split = threadgroup_position_in_grid.x;
  const int qt = threadgroup_position_in_grid.y;
  const int kvh = threadgroup_position_in_grid.z;
  const int g = simdgroup_index_in_threadgroup;      // 0..15
  const int hl = g & 3;
  const int h = kvh * 4 + hl;
  const int gq = g >> 2;                             // head-dim quarter = 64-dim scale group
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
  threadgroup float sx[16 * 8 * 32];   // one 8-float half of partial S per simdgroup per round (16 KB)
  const short sr = tid >> 3, sp = tid & 7;

  // Q fragments for this quarter stay in registers for the whole kernel (4 x 8 halves)
  half qf[4][8];
  #pragma unroll
  for (short id = 0; id < 4; id++) {
    const int dc = gq * 64 + id * 16 + fn;
    const half4 a4 = half4(*(const device bfloat4*)(Qa + dc));
    const half4 b4 = half4(*(const device bfloat4*)(Qb + dc));
    qf[id][0] = a4.x; qf[id][1] = a4.y; qf[id][2] = a4.z; qf[id][3] = a4.w;
    qf[id][4] = b4.x; qf[id][5] = b4.y; qf[id][6] = b4.z; qf[id][7] = b4.w;
  }

  float O[4][8];
  #pragma unroll
  for (short i = 0; i < 4; i++)
    #pragma unroll
    for (short e = 0; e < 8; e++) O[i][e] = 0.f;
  float m_a = NEG_BIG, m_b = NEG_BIG, l_a = 0.f, l_b = 0.f;

  for (int kb = k_begin; kb < k_end; kb += 32) {
    if (tid < 256) {
      const int j = kb + sr;
      const int slot = ring_slot(min(j, length - 1), keep, rs_off, win);
      const char4 a4 = *(const device char4*)(Kq + (ulong)slot * D + sp * 4);
      const char4 b4 = *(const device char4*)(Kq + (ulong)slot * D + 32 + sp * 4);
      const float s0 = float(Ks[(ulong)slot * NGRP]);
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

    // ---- partial S over this quarter (64 dims), two independent chains
    float A0[8], A1[8], B0[8], B1[8];
    #pragma unroll
    for (short e = 0; e < 8; e++) { A0[e] = 0.f; A1[e] = 0.f; B0[e] = 0.f; B1[e] = 0.f; }
    if (gq == 0) {
      #pragma unroll
      for (short id = 0; id < 4; id += 2) {
        half k0[8], k1[8], k2[8], k3[8];
        SMLOADR(k0, fm, id * 16 + fn); SMLOADR(k1, 16 + fm, id * 16 + fn);
        SMLOADR(k2, fm, id * 16 + 16 + fn); SMLOADR(k3, 16 + fm, id * 16 + 16 + fn);
        nax_mma_b<true, half>(A0, A1, qf[id], k0, k1);
        nax_mma_b<true, half>(B0, B1, qf[id + 1], k2, k3);
      }
    } else {
      #pragma unroll
      for (short id = 0; id < 4; id += 2) {
        const int dc = gq * 64 + id * 16 + fn;
        int8_t k0[8], k1[8], k2[8], k3[8];
        I8LOAD(k0, Kq, sl[0], sl[1], dc); I8LOAD(k1, Kq, sl[2], sl[3], dc);
        I8LOAD(k2, Kq, sl[0], sl[1], dc + 16); I8LOAD(k3, Kq, sl[2], sl[3], dc + 16);
        nax_mma_b<true, int8_t>(A0, A1, qf[id], k0, k1);
        nax_mma_b<true, int8_t>(B0, B1, qf[id + 1], k2, k3);
      }
    }
    float S0[8], S1[8];
    if (gq == 0) {
      #pragma unroll
      for (short e = 0; e < 8; e++) { S0[e] = A0[e] + B0[e]; S1[e] = A1[e] + B1[e]; }
    } else {
      #pragma unroll
      for (short j = 0; j < 4; j++) {
        const float s0 = ssc[(fn + j) * 8 + gq], s1 = ssc[(16 + fn + j) * 8 + gq];
        S0[j] = (A0[j] + B0[j]) * s0; S0[4 + j] = (A0[4 + j] + B0[4 + j]) * s0;
        S1[j] = (A1[j] + B1[j]) * s1; S1[4 + j] = (A1[4 + j] + B1[4 + j]) * s1;
      }
    }
    // ---- sum partial S over the 4 quarters in fixed order (two rounds through 16 KB)
    #pragma unroll
    for (short e = 0; e < 8; e++) sx[(g * 8 + e) * 32 + lane] = S0[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (short e = 0; e < 8; e++)
      S0[e] = (sx[((0 * 4 + hl) * 8 + e) * 32 + lane] + sx[((1 * 4 + hl) * 8 + e) * 32 + lane])
            + (sx[((2 * 4 + hl) * 8 + e) * 32 + lane] + sx[((3 * 4 + hl) * 8 + e) * 32 + lane]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (short e = 0; e < 8; e++) sx[(g * 8 + e) * 32 + lane] = S1[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (short e = 0; e < 8; e++)
      S1[e] = (sx[((0 * 4 + hl) * 8 + e) * 32 + lane] + sx[((1 * 4 + hl) * 8 + e) * 32 + lane])
            + (sx[((2 * 4 + hl) * 8 + e) * 32 + lane] + sx[((3 * 4 + hl) * 8 + e) * 32 + lane]);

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
      for (short i = 0; i < 4; i++)
        #pragma unroll
        for (short e = 0; e < 4; e++) { O[i][e] *= ala; O[i][4 + e] *= alb; }
    }
    half Pg0[8], Pg1[8];
    float sa = 0.f, sb = 0.f;
    #pragma unroll
    for (short j = 0; j < 4; j++) {
      const float p0a = (S0[j] == NEG_BIG) ? 0.f : fast::exp2(S0[j] - m_a);
      const float p1a = (S1[j] == NEG_BIG) ? 0.f : fast::exp2(S1[j] - m_a);
      const float p0b = (S0[4 + j] == NEG_BIG) ? 0.f : fast::exp2(S0[4 + j] - m_b);
      const float p1b = (S1[4 + j] == NEG_BIG) ? 0.f : fast::exp2(S1[4 + j] - m_b);
      sa += p0a + p1a; sb += p0b + p1b;
      const float v0 = ssc[(fn + j) * 8 + 4 + gq], v1 = ssc[(16 + fn + j) * 8 + 4 + gq];
      Pg0[j] = half(p0a * v0); Pg0[4 + j] = half(p0b * v0);
      Pg1[j] = half(p1a * v1); Pg1[4 + j] = half(p1b * v1);
    }
    sa += simd_shuffle_xor(sa, 1); sa += simd_shuffle_xor(sa, 8);
    sb += simd_shuffle_xor(sb, 1); sb += simd_shuffle_xor(sb, 8);
    l_a += sa; l_b += sb;

    // ---- O (own 64 dims): key half 0 into both accumulator pairs, then key half 1
    #pragma unroll
    for (short hf = 0; hf < 2; hf++) {
      #pragma unroll
      for (short dq = 0; dq < 2; dq++) {
        const int d0 = gq * 64 + dq * 32 + fn, d1 = d0 + 16;
        int8_t va[8], vb[8];
        I8LOAD(va, Vq, sl[2 * hf], sl[2 * hf + 1], d0); I8LOAD(vb, Vq, sl[2 * hf], sl[2 * hf + 1], d1);
        if (hf == 0) nax_mma_b<false, int8_t>(O[dq * 2], O[dq * 2 + 1], Pg0, va, vb);
        else         nax_mma_b<false, int8_t>(O[dq * 2], O[dq * 2 + 1], Pg1, va, vb);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float ia = l_a > 0.f ? 1.f / l_a : 0.f, ib = l_b > 0.f ? 1.f / l_b : 0.f;
  if (NS == 1) {
    #pragma unroll
    for (short i = 0; i < 4; i++) {
      const int dc = gq * 64 + i * 16 + fn;
      if (ra_ok) *(device bfloat4*)(out + ((ulong)row_a * HQ_ + h) * D + dc) = bfloat4(float4(O[i][0], O[i][1], O[i][2], O[i][3]) * ia);
      if (rb_ok) *(device bfloat4*)(out + ((ulong)row_b * HQ_ + h) * D + dc) = bfloat4(float4(O[i][4], O[i][5], O[i][6], O[i][7]) * ib);
    }
  } else {
    #pragma unroll
    for (short i = 0; i < 4; i++) {
      const int dc = gq * 64 + i * 16 + fn;
      if (ra_ok) *(device half4*)(part_o + (((ulong)split * L + row_a) * HQ_ + h) * D + dc) = half4(float4(O[i][0], O[i][1], O[i][2], O[i][3]) * ia);
      if (rb_ok) *(device half4*)(part_o + (((ulong)split * L + row_b) * HQ_ + h) * D + dc) = half4(float4(O[i][4], O[i][5], O[i][6], O[i][7]) * ib);
    }
    if (fn == 0 && gq == 0) {
      if (ra_ok) { part_ml[(((ulong)split * L + row_a) * HQ_ + h) * 2] = m_a; part_ml[(((ulong)split * L + row_a) * HQ_ + h) * 2 + 1] = l_a; }
      if (rb_ok) { part_ml[(((ulong)split * L + row_b) * HQ_ + h) * 2] = m_b; part_ml[(((ulong)split * L + row_b) * HQ_ + h) * 2 + 1] = l_b; }
    }
  }
"""

if __name__ == "__main__":
    from experiments.m5_kernels.bench_ring_prefill import make_cache, timeit
    Ls = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "16,64,256,512").split(",")]
    tgt = int(sys.argv[2]) if len(sys.argv) > 2 else 160
    cap = 16384
    c, rope = make_cache("q8", cap, 256, cap + 3000)
    defs = f"\n#define D {RP.D}\n#define NGRP {RP.D // 64}\n#define HQ_ {RP.HQ}\n#define RSMS 72\n#define NB_ROWS {-(-cap // 32) + 1}\n"
    hdr = RP.HEADER + defs + RP.V3_HELPERS + RP.BF16_HELPERS + RP.Q4_HELPERS
    k_un, v_log = c.export_logical(); k_rot = rope(k_un, offset=0)
    p2 = RP._kernels("q8", -(-cap // 32) + 1)[1]
    kers = {"v5": (RP.P1_V5_SRC, 256), "v13": (SRC, 512)}
    for L in Ls:
        q = mx.random.normal((1, RP.HQ, L, RP.D)).astype(mx.bfloat16); mx.eval(q)
        ref = mx.fast.scaled_dot_product_attention(q.astype(mx.float32), k_rot.astype(mx.float32), v_log.astype(mx.float32), scale=RP.D ** -0.5, mask="causal").transpose(0, 2, 1, 3)
        length = c.offset
        kv = c._kv_buffers(); sc = mx.array([RP.D ** -0.5], dtype=mx.float32); rcs = RP.rope_cos_sin_blocked(cap)
        row = [f"L={L:3d}"]
        outs = {}
        for name, (src, tpb) in kers.items():
            for t_ in ([160] if name == "v5" else [tgt, tgt // 2, tgt * 2]):
                ns = RP.choose_splits(L, length, target_tgs=t_); ch = -(-length // ns); ch = -(-ch // 32) * 32; ns = -(-length // ch)
                params = mx.array([256, cap, c.ring_start, length, L, ch, ns], dtype=mx.int32)
                shapes = [(1,), (1,), (1, L, RP.HQ, RP.D)] if ns == 1 else [(ns, L, RP.HQ, RP.D), (ns, L, RP.HQ, 2), (1,)]
                p1 = mx.fast.metal_kernel(name=f"v13_{name}", input_names=["Q", "kq", "ks", "vq", "vs", "rope_cs", "scale_arr", "params", "dep"],
                                          output_names=["part_o", "part_ml", "out"], source=src, header=hdr)
                def f(p1=p1, ns=ns, params=params, shapes=shapes, tpb=tpb):
                    po, pm, out = p1(inputs=[q, *kv, rcs, sc, params, RP._dummy_i32()], grid=(ns * tpb, (L + 15) // 16, RP.HKV), threadgroup=(tpb, 1, 1),
                                     output_shapes=shapes, output_dtypes=[mx.float16, mx.float32, mx.bfloat16])
                    if ns == 1: return out
                    return p2(inputs=[po, pm, params], grid=(-(-(L * RP.HQ * (RP.D // 8)) // 256) * 256, 1, 1), threadgroup=(256, 1, 1),
                              output_shapes=[(1, L, RP.HQ, RP.D)], output_dtypes=[mx.bfloat16])[0]
                o = f(); outs.setdefault(name, o)
                err = (mx.abs(o.astype(mx.float32) - ref).max() / mx.abs(ref).max()).item()
                t = timeit(f)[0]
                row.append(f"{name}/ns{ns} {t:.3f} ms err {err:.1e}")
        d = (mx.abs(outs['v13'].astype(mx.float32) - outs['v5'].astype(mx.float32)).max()).item()
        row.append(f"max|v13-v5| {d:.1e}")
        print(" | ".join(row), flush=True)
