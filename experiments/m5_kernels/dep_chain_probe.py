"""Per-kernel cost of dependency serialization in decode-shaped work on M5."""
import time, statistics, mlx.core as mx
def t(fn, n=9):
    for _ in range(2): mx.eval(fn())
    ts = []
    for _ in range(n):
        s = time.perf_counter(); mx.eval(fn()); ts.append(time.perf_counter() - s)
    return statistics.median(ts) * 1e3
K = N = 2560
w = (mx.random.normal((N, K)) * 0.02).astype(mx.bfloat16)
wq, s, b = mx.quantize(w, group_size=64, bits=4); mx.eval(wq, s, b)
x = mx.random.normal((1, K)).astype(mx.bfloat16); mx.eval(x)
mb = (wq.nbytes + s.nbytes + b.nbytes) / 1e6
for n_ops in (64, 256):
    def indep():
        return [mx.quantized_matmul(x, wq, s, b, transpose=True, group_size=64, bits=4) for _ in range(n_ops)]
    def dep():
        h = x
        for _ in range(n_ops):
            h = mx.quantized_matmul(h, wq, s, b, transpose=True, group_size=64, bits=4)
        return h
    def dep_tiny():
        h = x
        for _ in range(n_ops):
            h = h * 1.0001 + 0.0001
        return h
    a, c, d = t(indep), t(dep), t(dep_tiny)
    print(f"{n_ops} qmv ({mb:.1f} MB each): independent {a/n_ops*1e3:.1f} us/op ({mb*n_ops/a:.0f} GB/s) | dependent chain {c/n_ops*1e3:.1f} us/op ({mb*n_ops/c:.0f} GB/s) | dependent tiny elementwise {d/n_ops*1e3:.1f} us/op")
