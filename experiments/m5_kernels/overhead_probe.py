import time, statistics, mlx.core as mx
from experiments.m5_kernels.bench_ring_prefill import make_cache, timeit
from experiments.m5_kernels import ring_prefill_nax as R
c, rope = make_cache("q8", 16384, 256, 16384 + 3000)
q = mx.random.normal((1, R.HQ, 16, R.D)).astype(mx.bfloat16)
bufs = c._kv_buffers()
for ns in [1, 4, 16, 40]:
    f = lambda: R.ring_prefill_attention(q, bufs, kv_mode="q8", keep=256, capacity=16384, ring_start=c.ring_start, length=c.offset, scale=R.D**-0.5, version=5, n_splits=ns)
    for layers in [1, 8, 32]:
        print(f"ns={ns:3d} layers/eval={layers:2d}: {timeit(f, iters=9, layers=layers)[0]:.3f} ms/call")
# trivial elementwise op baseline
x = mx.zeros((16,))
g = lambda: x + 1
print("trivial op:", f"{timeit(g, iters=9, layers=32)[0]:.3f} ms/call")
