"""Decode step of one GDN layer (L=1): eager vs mx.compile (fuses the elementwise glue)."""
import time, statistics, mlx.core as mx
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.qwen3_5 import DecoderLayer
from experiments.metal_kernels.profile_ops import qwen35_4b_args, quantize_4bit
args = qwen35_4b_args()
layers = []
for i in range(4):
    l = quantize_4bit(DecoderLayer(args, 0)); l.eval(); layers.append(l)
x = (mx.random.normal((1, 1, 2560)) * 0.5).astype(mx.bfloat16)
caches = [ArraysCache(size=2) for _ in layers]
for l, c in zip(layers, caches): mx.eval(l(x, None, c))
states = [[c[0], c[1]] for c in caches]

def step_eager(h, st):
    out = []
    for l, (cs, ss) in zip(layers, st):
        c = ArraysCache(size=2); c[0] = cs; c[1] = ss
        h = l(h, None, c)
        out.append([c[0], c[1]])
    return h, out

def fn(h, *flat):
    st = [[flat[2 * i], flat[2 * i + 1]] for i in range(len(layers))]
    h, out = step_eager(h, st)
    return [h] + [a for p in out for a in p]
cfn = mx.compile(fn)

def run(f, n=64):
    st = [a for p in states for a in p]
    h = x
    for _ in range(3):
        r = f(h, *st); mx.eval(r)
    ts = []
    for _ in range(9):
        t = time.perf_counter()
        h_ = h; s_ = st
        for _ in range(n):
            r = f(h_, *s_); h_ = r[0]; s_ = r[1:]
        mx.eval(h_, *s_)
        ts.append((time.perf_counter() - t) / n / len(layers) * 1e3)
    return statistics.median(ts)
a = run(fn); b = run(cfn)
print(f"GDN layer decode: eager {a:.3f} ms/layer, mx.compile {b:.3f} ms/layer, x{a/b:.2f}")
