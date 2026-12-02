"""Ablate the production Q8 ring-prefill kernel (v5) at 16K to find its limiter. Outputs are garbage for ablated variants."""
import sys, mlx.core as mx
import core.harness.ring_prefill as RP
from experiments.m5_kernels.bench_ring_prefill import make_cache, timeit

Ls = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "256").split(",")]
cap = 16384
c, rope = make_cache("q8", cap, 256, cap + 3000)
base = RP.P1_V5_SRC
A = {}
A["full"] = base
# no QK MMAs
A["noQK"] = base.replace("nax_mma_b<true, half>(S0, S1, qa, k0, k1);", "").replace("nax_mma_b<true, int8_t>(T0, T1, qa, k0, k1);", "")
# no PV MMAs (keep loads so compiler can't drop? loads get dead-code eliminated too)
A["noPV"] = base.replace("nax_mma_b<false, int8_t>(O[i0], O[i0 + 1], Pg0, v00, v01);", "").replace("nax_mma_b<false, int8_t>(O[i0], O[i0 + 1], Pg1, v10, v11);", "")
# no exps
A["noExp"] = base.replace("fast::exp2(S0[j] - m_a)", "(S0[j] - m_a)").replace("fast::exp2(S1[j] - m_a)", "(S1[j] - m_a)").replace("fast::exp2(S0[4 + j] - m_b)", "(S0[4 + j] - m_b)").replace("fast::exp2(S1[4 + j] - m_b)", "(S1[4 + j] - m_b)")
# no S exchange
A["noXchg"] = base.replace("#pragma unroll\n    for (short e = 0; e < 8; e++) { S0[e] += sx[((g ^ 4) * 16 + e) * 32 + lane]; S1[e] += sx[((g ^ 4) * 16 + 8 + e) * 32 + lane]; }", "")
A["noKld"] = base.replace("I8LOAD(k0, Kq, sl[0], sl[1], dc); I8LOAD(k1, Kq, sl[2], sl[3], dc);", "for (short e = 0; e < 8; e++) { k0[e] = int8_t(lane + e); k1[e] = int8_t(lane - e); }")
A["noVld"] = base.replace("I8LOAD(v00, Vq, sl[0], sl[1], d0); I8LOAD(v01, Vq, sl[0], sl[1], d1);", "for (short e = 0; e < 8; e++) { v00[e] = int8_t(lane + e); v01[e] = int8_t(lane - e); }").replace("I8LOAD(v10, Vq, sl[2], sl[3], d0); I8LOAD(v11, Vq, sl[2], sl[3], d1);", "for (short e = 0; e < 8; e++) { v10[e] = int8_t(lane * e); v11[e] = int8_t(lane ^ e); }")
A["noQld"] = base.replace("half4(*(const device bfloat4*)(Qa + dc))", "half4(half(lane), half(dc), 1.h, 2.h)").replace("half4(*(const device bfloat4*)(Qb + dc))", "half4(half(dc), half(lane), 2.h, 1.h)")
A["_unused"] = base.replace("for (short e = 0; e < 8; e++) { S0[e] += sx[((g ^ 4) * 16 + e) * 32 + lane]; S1[e] += sx[((g ^ 4) * 16 + 8 + e) * 32 + lane]; }", "")
A.pop("_unused")
for k, v in A.items():
    if k != "full": assert v != base, k

def run(src, L):
    defs = f"\n#define D {RP.D}\n#define NGRP {RP.D // 64}\n#define HQ_ {RP.HQ}\n#define RSMS 72\n#define NB_ROWS {-(-cap // 32) + 1}\n"
    p1 = mx.fast.metal_kernel(name=f"abl_{abs(hash(src))}", input_names=["Q", "kq", "ks", "vq", "vs", "rope_cs", "scale_arr", "params", "dep"],
        output_names=["part_o", "part_ml", "out"], source=src, header=RP.HEADER + defs + RP.V3_HELPERS + RP.BF16_HELPERS + RP.Q4_HELPERS)
    q = mx.random.normal((1, RP.HQ, L, RP.D)).astype(mx.bfloat16); mx.eval(q)
    length = c.offset
    ns = RP.choose_splits(L, length); chunk = -(-length // ns); chunk = -(-chunk // 32) * 32; ns = -(-length // chunk)
    params = mx.array([256, cap, c.ring_start, length, L, chunk, ns], dtype=mx.int32)
    kv = c._kv_buffers(); sc = mx.array([RP.D ** -0.5], dtype=mx.float32); rcs = RP.rope_cos_sin_blocked(cap)
    shapes = [(1,), (1,), (1, L, RP.HQ, RP.D)] if ns == 1 else [(ns, L, RP.HQ, RP.D), (ns, L, RP.HQ, 2), (1,)]
    f = lambda: p1(inputs=[q, *kv, rcs, sc, params, RP._dummy_i32()], grid=(ns * 256, (L + 15) // 16, RP.HKV), threadgroup=(256, 1, 1),
                   output_shapes=shapes, output_dtypes=[mx.float16, mx.float32, mx.bfloat16])
    return timeit(f)[0], ns

for L in Ls:
    flops = 4 * L * RP.HQ * c.offset * RP.D
    for k, src in A.items():
        t, ns = run(src, L)
        print(f"L={L} ns={ns} {k:7s} {t:6.3f} ms  {flops / t / 1e9:5.2f} TFLOPS-equiv", flush=True)
