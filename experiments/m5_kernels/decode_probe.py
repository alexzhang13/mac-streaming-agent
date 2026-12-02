"""Decode (L=1) attention over a wrapped 16K ring on M5: harness fused kernel vs MLX SDPA vs DRAM floor."""
import time, statistics, mlx.core as mx, mlx.nn as nn
from experiments.m5_kernels.bench_ring_prefill import make_cache
from core.harness.ring_attention import ring_flash_decode
def t(fn, reps=32, n=9):
    for _ in range(2): mx.eval(*[fn() for _ in range(reps)])
    ts = []
    for _ in range(n):
        s = time.perf_counter(); mx.eval(*[fn() for _ in range(reps)]); ts.append((time.perf_counter() - s) / reps)
    return statistics.median(ts) * 1e3
for kv in ["bf16", "q8"]:
    c, rope = make_cache(kv, 16384, 256, 16384 + 3000)
    q = mx.random.normal((1, 16, 1, 256)).astype(mx.bfloat16); mx.eval(q)
    f = lambda: ring_flash_decode(q, c._kv_buffers(), kv_mode=kv, budget=16384, keep=256, ring_start=c.ring_start, length=c.offset, scale=256**-0.5, rope_base=1e7)
    k_un, v = c.export_logical(); k = rope(k_un, offset=0); mx.eval(k, v)
    g = lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=256**-0.5)
    nbytes = sum(a.nbytes for a in c._kv_buffers())
    a, b = t(f), t(g)
    print(f"{kv}: harness ring decode {a:.3f} ms ({nbytes/a/1e6:.0f} GB/s) | MLX sdpa on materialized bf16 {b:.3f} ms | KV {nbytes/2**20:.1f} MiB, floor@130GB/s {nbytes/130e6:.3f} ms")
