"""Compare GDN recurrence implementations on M5 at Qwen3.5-4B shapes (Hk=16, Hv=32, Dk=Dv=128)."""
import time, statistics, mlx.core as mx
from mlx_lm.models.gated_delta import gated_delta_kernel, gated_delta_ops
def t(fn, reps=4, n=9):
    for _ in range(2): mx.eval(fn())
    ts = []
    for _ in range(n):
        s = time.perf_counter(); mx.eval(*[fn() for _ in range(reps)]); ts.append((time.perf_counter() - s) / reps)
    return statistics.median(ts) * 1e3
Hk, Hv, D = 16, 32, 128
for T in [1, 16, 64, 256, 1024]:
    mx.random.seed(0)
    q = mx.random.normal((1, T, Hk, D)).astype(mx.bfloat16); k = mx.random.normal((1, T, Hk, D)).astype(mx.bfloat16)
    q = q / mx.linalg.norm(q.astype(mx.float32), axis=-1, keepdims=True).astype(mx.bfloat16) * D**-0.5
    k = k / mx.linalg.norm(k.astype(mx.float32), axis=-1, keepdims=True).astype(mx.bfloat16)
    v = mx.random.normal((1, T, Hv, D)).astype(mx.bfloat16)
    g = mx.random.uniform(0.9, 1.0, (1, T, Hv)).astype(mx.float32)
    beta = mx.random.uniform(0.0, 1.0, (1, T, Hv)).astype(mx.bfloat16)
    s0 = (mx.random.normal((1, Hv, D, D)) * 0.1).astype(mx.float32)
    mx.eval(q, k, v, g, beta, s0)
    y1, st1 = gated_delta_kernel(q, k, v, g, beta, s0)
    y2, st2 = mx.fast.gated_delta_update(q, k, v, g, beta, s0)
    e = mx.abs(y1.astype(mx.float32) - y2.astype(mx.float32)).max().item()
    a = t(lambda: gated_delta_kernel(q, k, v, g, beta, s0)[0])
    b = t(lambda: mx.fast.gated_delta_update(q, k, v, g, beta, s0)[0])
    print(f"T={T:5d}  mlx_lm kernel {a:8.3f} ms   mx.fast {b:8.3f} ms   x{a/b:5.2f}   max|dy|={e:.2e}", flush=True)
