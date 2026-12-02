import sys, time, statistics, mlx.core as mx
from experiments.m5_kernels.qmv4 import qmv4
def t(fn, reps=64, n=9):
    for _ in range(2): mx.eval(*[fn() for _ in range(reps)])
    ts = []
    for _ in range(n):
        s = time.perf_counter(); mx.eval(*[fn() for _ in range(reps)]); ts.append((time.perf_counter() - s) / reps)
    return statistics.median(ts) * 1e3
shapes = {"mlp_gate/up": (2560, 9216), "mlp_down": (9216, 2560), "gdn_in_qkvz": (2560, 12288), "fa_q": (2560, 8192), "out": (4096, 2560)}
configs = [(int(a), int(b)) for a, b in (c.split("x") for c in (sys.argv[1] if len(sys.argv) > 1 else "4x4,2x8,8x2,4x8").split(","))]
for name, (K, N) in shapes.items():
    w = (mx.random.normal((N, K)) * 0.02).astype(mx.bfloat16)
    wq, s, b = mx.quantize(w, group_size=64, bits=4); mx.eval(wq, s, b)
    x = mx.random.normal((1, K)).astype(mx.bfloat16)
    ref = mx.quantized_matmul(x, wq, s, b, transpose=True, group_size=64, bits=4).reshape(-1)
    mb = (wq.nbytes + s.nbytes + b.nbytes) / 1e6
    t0 = t(lambda: mx.quantized_matmul(x, wq, s, b, transpose=True, group_size=64, bits=4))
    line = f"{name:12s} {mb:5.1f}MB | mlx {t0*1e3:6.1f} us ({mb/t0:5.1f} GB/s)"
    for r, sg in configs:
        y = qmv4(x, wq, s, b, rows=r, sgs=sg)
        e = (mx.abs(y.astype(mx.float32) - ref.astype(mx.float32)).max() / mx.abs(ref.astype(mx.float32)).max()).item()
        t1 = t(lambda: qmv4(x, wq, s, b, rows=r, sgs=sg))
        line += f" | r{r}s{sg} {t1*1e3:6.1f} us ({mb/t1:5.1f} GB/s) err {e:.0e}"
    print(line, flush=True)
