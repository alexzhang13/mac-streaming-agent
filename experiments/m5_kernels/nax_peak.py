import time, mlx.core as mx
for dt in [mx.float16, mx.bfloat16]:
    for n in [2048, 4096]:
        a = mx.random.normal((n, n)).astype(dt); b = mx.random.normal((n, n)).astype(dt); mx.eval(a, b)
        for _ in range(3): mx.eval(a @ b)
        t = time.perf_counter(); 
        for _ in range(10): mx.eval(a @ b)
        dt_ = (time.perf_counter() - t) / 10
        print(dt, n, f"{2*n**3/dt_/1e12:.2f} TFLOPS")
