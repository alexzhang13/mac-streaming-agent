"""v12: v5 with independent NAX accumulator chains (QK: 4 chains of 2; PV: 4 independent accumulators per half-block)."""
import sys, mlx.core as mx
import core.harness.ring_prefill as RP
from experiments.m5_kernels.bench_ring_prefill import make_cache, timeit

XCHG_OLD = """    #pragma unroll
    for (short e = 0; e < 8; e++) { sx[(g * 16 + e) * 32 + lane] = S0[e]; sx[(g * 16 + 8 + e) * 32 + lane] = S1[e]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (short e = 0; e < 8; e++) { S0[e] += sx[((g ^ 4) * 16 + e) * 32 + lane]; S1[e] += sx[((g ^ 4) * 16 + 8 + e) * 32 + lane]; }"""

def make_xhalf(base):
    """S exchange buffer in half (8 KB instead of 16 KB)."""
    assert XCHG_OLD in base
    s = base.replace("threadgroup float sx[8 * 16 * 32];", "threadgroup half sx[8 * 16 * 32];")
    return s.replace(XCHG_OLD, XCHG_OLD.replace("= S0[e];", "= half(S0[e]);").replace("= S1[e];", "= half(S1[e]);").replace("S0[e] += sx[", "S0[e] += (float)sx[").replace("S1[e] += sx[", "S1[e] += (float)sx["))

def make_x2round(base):
    """S exchange in two rounds of 8 floats through an 8 KB float buffer (one extra barrier)."""
    assert XCHG_OLD in base
    s = base.replace("threadgroup float sx[8 * 16 * 32];", "threadgroup float sx[8 * 8 * 32];")
    new = """    #pragma unroll
    for (short e = 0; e < 8; e++) sx[(g * 8 + e) * 32 + lane] = S0[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (short e = 0; e < 8; e++) S0[e] += sx[((g ^ 4) * 8 + e) * 32 + lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (short e = 0; e < 8; e++) sx[(g * 8 + e) * 32 + lane] = S1[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (short e = 0; e < 8; e++) S1[e] += sx[((g ^ 4) * 8 + e) * 32 + lane];"""
    return s.replace(XCHG_OLD, new)

def make_v12(base, qk=True, pv=True):
    src = base
    if qk:
        a = src.index('    // ---- partial S over this SG'); b = src.index('    // ---- exchange partial S')
        QK = r"""    // ---- partial S over this SG's 128 dims: 4 independent accumulator chains [gi][id & 1]
    float X0[2][2][8], X1[2][2][8];
    #pragma unroll
    for (short gi = 0; gi < 2; gi++)
      #pragma unroll
      for (short p = 0; p < 2; p++)
        #pragma unroll
        for (short e = 0; e < 8; e++) { X0[gi][p][e] = 0.f; X1[gi][p][e] = 0.f; }
    #pragma unroll
    for (short id = 0; id < 4; id++) {
      #pragma unroll
      for (short gi = 0; gi < 2; gi++) {
        const short gq = dh * 2 + gi;
        const int dc = gq * 64 + id * 16 + fn;
        half qa[8];
        const half4 a4 = half4(*(const device bfloat4*)(Qa + dc));
        const half4 b4 = half4(*(const device bfloat4*)(Qb + dc));
        qa[0] = a4.x; qa[1] = a4.y; qa[2] = a4.z; qa[3] = a4.w; qa[4] = b4.x; qa[5] = b4.y; qa[6] = b4.z; qa[7] = b4.w;
        if (gq == 0) {
          half k0[8], k1[8];
          SMLOADR(k0, fm, dc); SMLOADR(k1, 16 + fm, dc);
          nax_mma_b<true, half>(X0[gi][id & 1], X1[gi][id & 1], qa, k0, k1);
        } else {
          int8_t k0[8], k1[8];
          I8LOAD(k0, Kq, sl[0], sl[1], dc); I8LOAD(k1, Kq, sl[2], sl[3], dc);
          nax_mma_b<true, int8_t>(X0[gi][id & 1], X1[gi][id & 1], qa, k0, k1);
        }
      }
    }
    float S0[8], S1[8];
    #pragma unroll
    for (short e = 0; e < 8; e++) { S0[e] = 0.f; S1[e] = 0.f; }
    #pragma unroll
    for (short gi = 0; gi < 2; gi++) {
      const short gq = dh * 2 + gi;
      if (gq == 0) {
        #pragma unroll
        for (short e = 0; e < 8; e++) { S0[e] += X0[gi][0][e] + X0[gi][1][e]; S1[e] += X1[gi][0][e] + X1[gi][1][e]; }
      } else {
        #pragma unroll
        for (short j = 0; j < 4; j++) {
          const float s0 = ssc[(fn + j) * 8 + gq], s1 = ssc[(16 + fn + j) * 8 + gq];
          S0[j] += (X0[gi][0][j] + X0[gi][1][j]) * s0; S0[4 + j] += (X0[gi][0][4 + j] + X0[gi][1][4 + j]) * s0;
          S1[j] += (X1[gi][0][j] + X1[gi][1][j]) * s1; S1[4 + j] += (X1[gi][0][4 + j] + X1[gi][1][4 + j]) * s1;
        }
      }
    }
"""
        src = src[:a] + QK + src[b:]
    if pv:
        c = src.index('    // ---- O (own 128 dims)'); d = src.index('    threadgroup_barrier(mem_flags::mem_threadgroup);\n  }', c)
        PV = r"""    // ---- O (own 128 dims) += (P o s^V_g) . Vq_g; first key half into 4 independent accumulators, then second
    half Pg[2][2][8];  // [gi][key half][e]
    #pragma unroll
    for (short gi = 0; gi < 2; gi++) {
      const short gv = dh * 2 + gi;
      #pragma unroll
      for (short j = 0; j < 4; j++) {
        const float s0 = ssc[(fn + j) * 8 + 4 + gv], s1 = ssc[(16 + fn + j) * 8 + 4 + gv];
        Pg[gi][0][j] = half(P0[j] * s0); Pg[gi][0][4 + j] = half(P0[4 + j] * s0);
        Pg[gi][1][j] = half(P1[j] * s1); Pg[gi][1][4 + j] = half(P1[4 + j] * s1);
      }
    }
    #pragma unroll
    for (short hf = 0; hf < 2; hf++) {
      #pragma unroll
      for (short gi = 0; gi < 2; gi++) {
        const short gv = dh * 2 + gi;
        #pragma unroll
        for (short dq = 0; dq < 2; dq++) {
          const int d0 = gv * 64 + dq * 32 + fn, d1 = d0 + 16;
          int8_t va[8], vb[8];
          I8LOAD(va, Vq, sl[2 * hf], sl[2 * hf + 1], d0); I8LOAD(vb, Vq, sl[2 * hf], sl[2 * hf + 1], d1);
          const short i0 = gi * 4 + dq * 2;
          nax_mma_b<false, int8_t>(O[i0], O[i0 + 1], Pg[gi][hf], va, vb);
        }
      }
    }
"""
        src = src[:c] + PV + src[d:]
    return src

if __name__ == "__main__":
    Ls = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "16,64,256,512").split(",")]
    cap = 16384
    c, rope = make_cache("q8", cap, 256, cap + 3000)
    variants = {"v5": RP.P1_V5_SRC, "xhalf": make_xhalf(RP.P1_V5_SRC), "x2round": make_x2round(RP.P1_V5_SRC)}
    if len(sys.argv) > 2 and sys.argv[2] == "v12":
        variants = {"v5": RP.P1_V5_SRC, "qk": make_v12(RP.P1_V5_SRC, pv=False), "pv": make_v12(RP.P1_V5_SRC, qk=False), "v12": make_v12(RP.P1_V5_SRC)}
    defs = f"\n#define D {RP.D}\n#define NGRP {RP.D // 64}\n#define HQ_ {RP.HQ}\n#define RSMS 72\n#define NB_ROWS {-(-cap // 32) + 1}\n"
    k_un, v_log = c.export_logical(); k_rot = rope(k_un, offset=0)
    for L in Ls:
        q = mx.random.normal((1, RP.HQ, L, RP.D)).astype(mx.bfloat16); mx.eval(q)
        ref = mx.fast.scaled_dot_product_attention(q.astype(mx.float32), k_rot.astype(mx.float32), v_log.astype(mx.float32), scale=RP.D ** -0.5, mask="causal").transpose(0, 2, 1, 3)
        length = c.offset
        ns = RP.choose_splits(L, length); ch = -(-length // ns); ch = -(-ch // 32) * 32; ns = -(-length // ch)
        params = mx.array([256, cap, c.ring_start, length, L, ch, ns], dtype=mx.int32)
        kv = c._kv_buffers(); sc = mx.array([RP.D ** -0.5], dtype=mx.float32); rcs = RP.rope_cos_sin_blocked(cap)
        shapes = [(1,), (1,), (1, L, RP.HQ, RP.D)] if ns == 1 else [(ns, L, RP.HQ, RP.D), (ns, L, RP.HQ, 2), (1,)]
        p2 = RP._kernels("q8", -(-cap // 32) + 1)[1]
        row = [f"L={L:3d} ns={ns}"]
        for name, src in variants.items():
            p1 = mx.fast.metal_kernel(name=f"v12_{name}", input_names=["Q", "kq", "ks", "vq", "vs", "rope_cs", "scale_arr", "params", "dep"],
                                      output_names=["part_o", "part_ml", "out"], source=src, header=RP.HEADER + defs + RP.V3_HELPERS + RP.BF16_HELPERS + RP.Q4_HELPERS)
            def f():
                po, pm, out = p1(inputs=[q, *kv, rcs, sc, params, RP._dummy_i32()], grid=(ns * 256, (L + 15) // 16, RP.HKV), threadgroup=(256, 1, 1),
                                 output_shapes=shapes, output_dtypes=[mx.float16, mx.float32, mx.bfloat16])
                if ns == 1: return out
                return p2(inputs=[po, pm, params], grid=(-(-(L * RP.HQ * (RP.D // 8)) // 256) * 256, 1, 1), threadgroup=(256, 1, 1),
                          output_shapes=[(1, L, RP.HQ, RP.D)], output_dtypes=[mx.bfloat16])[0]
            o = f(); err = (mx.abs(o.astype(mx.float32) - ref).max() / mx.abs(ref).max()).item()
            t = timeit(f)[0]
            row.append(f"{name} {t:.3f} ms err {err:.1e}")
        print(" | ".join(row), flush=True)
