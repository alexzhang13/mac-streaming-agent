import time, statistics, mlx.core as mx, mlx.nn as nn
def t(fn, n=20):
    for _ in range(3): mx.eval(fn())
    ts = []
    for _ in range(n):
        s = time.perf_counter(); mx.eval(*[fn() for _ in range(4)]); ts.append((time.perf_counter() - s) / 4)
    return statistics.median(ts) * 1e3
V, H = 248320, 2560
x = mx.random.normal((1, 1, H)).astype(mx.bfloat16)
for gs, bits in [(64, 4)]:
    w = (mx.random.normal((V, H)) * 0.02).astype(mx.bfloat16)
    wq, s, b = mx.quantize(w, group_size=gs, bits=bits); del w; mx.eval(wq, s, b)
    mb = (wq.nbytes + s.nbytes + b.nbytes) / 1e6
    f = lambda: mx.quantized_matmul(x, wq, s, b, transpose=True, group_size=gs, bits=bits)
    ms = t(f); print(f"qmm full V: {ms:.3f} ms  {mb/ms:.1f} GB/s ({mb:.0f} MB)")
    for parts in [2, 4, 8]:
        n = V // parts
        fs = lambda: mx.concatenate([mx.quantized_matmul(x, wq[i*n:(i+1)*n], s[i*n:(i+1)*n], b[i*n:(i+1)*n], transpose=True, group_size=gs, bits=bits) for i in range(parts)], axis=-1)
        ms = t(fs); print(f"qmm split {parts}: {ms:.3f} ms  {mb/ms:.1f} GB/s")
    for n in [8192, 32768, 65536, 131072]:
        f2 = lambda: mx.quantized_matmul(x, wq[:n], s[:n], b[:n], transpose=True, group_size=gs, bits=bits)
        ms = t(f2); print(f"qmm N={n}: {ms:.3f} ms {(mb*n/V)/ms:.1f} GB/s")
