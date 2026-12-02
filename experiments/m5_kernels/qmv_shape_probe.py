"""Per-shape 4-bit GEMV bandwidth for the Qwen3.5-4B decode projections (random weights, M5).

Each shape runs as a dependent chain of R calls per sync (like layers in a decode step), so launch
ramp/tail effects count. Reports GB/s of weight+scale+bias bytes. Run: python qmv_shape_probe.py
"""
import statistics, time, json, sys
from pathlib import Path
import mlx.core as mx

SHAPES = {  # name: (K in, N out, calls per token)
    "mlp_gate_up_packed": (2560, 18432, 32), "mlp_gate": (2560, 9216, 64), "mlp_down": (9216, 2560, 32),
    "gdn_in_qkv": (2560, 8192, 24), "gdn_in_z": (2560, 4096, 24), "gdn_out": (4096, 2560, 24),
    "fa_q": (2560, 8192, 8), "fa_o": (4096, 2560, 8), "lm_head": (2560, 248320, 1),
}
res = {}
for name, (K, N, calls) in SHAPES.items():
    w = mx.random.normal((N, K)).astype(mx.bfloat16)
    wq, s, b = mx.quantize(w, group_size=64, bits=4)
    del w
    x = mx.random.normal((1, K)).astype(mx.bfloat16)
    nbytes = wq.nbytes + s.nbytes + b.nbytes
    R = max(4, min(64, calls))
    def chain():
        y = x
        outs = []
        for _ in range(R):
            o = mx.quantized_matmul(y, wq, s, b, transpose=True, group_size=64, bits=4)
            outs.append(o)
            y = x + 0 * o[:, :1]  # dependent chain
        return outs
    for _ in range(3): mx.eval(chain())
    ts = []
    for _ in range(15):
        t = time.perf_counter(); mx.eval(chain()); ts.append((time.perf_counter() - t) / R)
    us = statistics.median(ts) * 1e6
    res[name] = {"K": K, "N": N, "us": us, "MB": nbytes / 1e6, "GBps": nbytes / us / 1e3, "calls": calls}
    print(f"{name:20s} K={K:6d} N={N:6d} {us:8.1f} us  {nbytes/1e6:7.1f} MB  {nbytes/us/1e3:6.1f} GB/s  x{calls}/token -> {us*calls/1e3:.2f} ms", flush=True)
Path(__file__).with_name("results").joinpath("qmv_shape_probe.json").write_text(json.dumps(res, indent=1))
