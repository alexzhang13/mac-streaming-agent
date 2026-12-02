import time, statistics, mlx.core as mx, mlx.nn as nn
from mlx_lm.models.qwen3_5 import GatedDeltaNet
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk
from experiments.metal_kernels.profile_ops import qwen35_4b_args, quantize_4bit
def t(fn, reps=4, n=7):
    for _ in range(2): mx.eval(fn())
    ts = []
    for _ in range(n):
        s = time.perf_counter(); mx.eval(*[fn() for _ in range(reps)]); ts.append((time.perf_counter() - s) / reps)
    return statistics.median(ts) * 1e3
args = qwen35_4b_args()
m = quantize_4bit(GatedDeltaNet(args))
L = 256
x = mx.random.normal((1, L, 2560)).astype(mx.bfloat16); mx.eval(x)
def stage(n):
    B, S = 1, L
    qkv = m.in_proj_qkv(x)
    z = m.in_proj_z(x).reshape(B, S, m.num_v_heads, m.head_v_dim)
    b = m.in_proj_b(x); a = m.in_proj_a(x)
    conv_in = mx.concatenate([mx.zeros((B, 3, m.conv_dim), dtype=x.dtype), qkv], axis=1)
    co = nn.silu(m.conv1d(conv_in))
    if n == 0: return co
    q, k, v = [tt.reshape(B, S, h, d) for tt, h, d in zip(mx.split(co, [m.key_dim, 2 * m.key_dim], -1),
               [m.num_k_heads, m.num_k_heads, m.num_v_heads], [m.head_k_dim, m.head_k_dim, m.head_v_dim])]
    q, k = normalize_qk(q, k, inv_scale=m.head_k_dim**-0.5, eps=1e-6)
    if n == 1: return q + k.sum()
    out, st = gated_delta_update(q, k, v, a, b, m.A_log, m.dt_bias, None)
    if n == 2: return out
    out = m.norm(out, z)
    if n == 3: return out
    return m.out_proj(out.reshape(B, S, -1))
for n in range(5):
    print(f"stage {n}: {t(lambda: stage(n)):.3f} ms", flush=True)
print(f"module : {t(lambda: m(x)):.3f} ms")
# graph build cost only
s = time.perf_counter()
for _ in range(20): y = m(x)
print(f"python graph build: {(time.perf_counter() - s) / 20 * 1e3:.3f} ms/call")
