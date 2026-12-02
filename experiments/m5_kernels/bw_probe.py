import time, mlx.core as mx
for mb in [8, 32, 128, 512]:
    n = mb * 2**20 // 4
    a = mx.random.normal((n,)); mx.eval(a)
    for _ in range(3): mx.eval(a.sum())
    ts = []
    for _ in range(10):
        t = time.perf_counter(); mx.eval(a.sum()); ts.append(time.perf_counter() - t)
    t = sorted(ts)[len(ts)//2]
    print(f"{mb:4d} MB read: {mb*2**20/t/1e9:6.1f} GB/s ({t*1e3:.3f} ms)")
    del a
