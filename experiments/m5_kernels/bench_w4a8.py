"""W4A8 NAX GEMM vs MLX quantized_matmul (NAX qmm) at Qwen3.5-4B prefill shapes."""
import sys, time, statistics, json
from pathlib import Path
import mlx.core as mx
from experiments.m5_kernels.w4a8_gemm import w4a8_matmul, quantize_x
from experiments.m5_kernels.w4a8_gemm_v2 import w4a8_matmul_v2
def t(fn, reps=8, n=9):
    for _ in range(2): mx.eval(fn())
    ts = []
    for _ in range(n):
        s = time.perf_counter(); mx.eval(*[fn() for _ in range(reps)]); ts.append((time.perf_counter() - s) / reps)
    return statistics.median(ts) * 1e3
shapes = {"mlp_gate/up": (2560, 9216), "mlp_down": (9216, 2560), "gdn_in_qkv": (2560, 8192), "gdn_out/fa_o": (4096, 2560)}
Ms = [int(v) for v in sys.argv[1].split(",")] if len(sys.argv) > 1 else [16, 64, 256, 512]
nbs = [int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else [2]
rows = []
for name, (K, N) in shapes.items():
    w = (mx.random.normal((N, K)) * 0.02).astype(mx.bfloat16)
    wq, s, b = mx.quantize(w, group_size=64, bits=4); mx.eval(wq, s, b)
    wd = mx.dequantize(wq, s, b, group_size=64, bits=4).astype(mx.float32); mx.eval(wd); del w
    for M in Ms:
        x = mx.random.normal((M, K)).astype(mx.bfloat16); mx.eval(x)
        ref = x.astype(mx.float32) @ wd.T
        y0 = mx.quantized_matmul(x, wq, s, b, transpose=True, group_size=64, bits=4)
        e0 = (mx.abs(y0.astype(mx.float32) - ref).max() / mx.abs(ref).max()).item()
        t0 = t(lambda: mx.quantized_matmul(x, wq, s, b, transpose=True, group_size=64, bits=4))
        r = {"shape": name, "K": K, "N": N, "M": M, "mlx_ms": t0, "mlx_relerr": e0}
        for nb in nbs:
            y1 = w4a8_matmul(x, wq, s, b, nb=nb)
            e1 = (mx.abs(y1.astype(mx.float32) - ref).max() / mx.abs(ref).max()).item()
            t1 = t(lambda: w4a8_matmul(x, wq, s, b, nb=nb))
            r[f"w4a8_nb{nb}_ms"] = t1; r[f"w4a8_nb{nb}_relerr"] = e1
        y2 = w4a8_matmul_v2(x, wq, s, b)
        r["v2_relerr"] = (mx.abs(y2.astype(mx.float32) - ref).max() / mx.abs(ref).max()).item()
        xqs = quantize_x(x)
        r["v2_ms"] = t(lambda: w4a8_matmul_v2(x, wq, s, b))
        r["v2_gemm_only_ms"] = t(lambda: w4a8_matmul_v2(x, wq, s, b, xqs=xqs))
        print(f"   v2: {r['v2_ms']:.3f} ms incl. x-quant ({2*M*K*N/r['v2_ms']/1e9:5.1f} T), gemm-only {r['v2_gemm_only_ms']:.3f} ms, x{t0/r['v2_ms']:.2f} vs MLX, err {r['v2_relerr']:.1e}", flush=True)
        rows.append(r)
        fl = 2 * M * K * N
        print(f"{name:12s} M={M:4d} | mlx {t0:.3f} ms ({fl/t0/1e9:5.1f} TF) err {e0:.1e} | " +
              " | ".join(f"nb{nb} {r[f'w4a8_nb{nb}_ms']:.3f} ms ({fl/r[f'w4a8_nb{nb}_ms']/1e9:5.1f} TF) x{t0/r[f'w4a8_nb{nb}_ms']:.2f} err {r[f'w4a8_nb{nb}_relerr']:.1e}" for nb in nbs), flush=True)
Path(__file__).with_name("results").mkdir(exist_ok=True)
(Path(__file__).with_name("results") / "w4a8_gemm_m5.json").write_text(json.dumps(rows, indent=1))
