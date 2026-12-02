"""Sub-op breakdown of the mlx_lm Qwen3.5 GatedDeltaNet mixer on M5 (synthetic 4-bit weights)."""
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
print("conv1d weight", m.conv1d.weight.shape, m.conv1d.weight.dtype)
for L in [16, 256]:
    x = mx.random.normal((1, L, 2560)).astype(mx.bfloat16)
    qkv = m.in_proj_qkv(x); mx.eval(qkv)
    conv_in = mx.concatenate([mx.zeros((1, 3, m.conv_dim), dtype=mx.bfloat16), qkv], axis=1); mx.eval(conv_in)
    co = nn.silu(m.conv1d(conv_in)); mx.eval(co)
    # depthwise conv as explicit shifted FMAs (what a fused kernel would do)
    w = m.conv1d.weight  # [C, K, 1]
    def conv_manual():
        acc = conv_in[:, 0:L] * w[:, 0, 0]
        for i in range(1, 4):
            acc = acc + conv_in[:, i:i + L] * w[:, i, 0]
        return nn.silu(acc)
    print(f"L={L}: manual-conv max err {mx.abs(conv_manual() - co).max().item():.3e}")
    r = {
        "in_proj_qkv": t(lambda: m.in_proj_qkv(x)),
        "in_proj_z": t(lambda: m.in_proj_z(x)),
        "in_proj_a+b": t(lambda: (m.in_proj_a(x), m.in_proj_b(x))),
        "conv1d+silu (nn.Conv1d)": t(lambda: nn.silu(m.conv1d(conv_in))),
        "conv1d+silu (manual FMAs)": t(conv_manual),
        "out_proj": t(lambda: m.out_proj(mx.random.normal((1, L, 4096)).astype(mx.bfloat16))),
        "full mixer": t(lambda: m(x)),
    }
    print(f"L={L}: " + ", ".join(f"{k}={v:.3f}ms" for k, v in r.items()), flush=True)

print("---- remaining pieces, inside the real forward ----")
from mlx_lm.models.gated_delta import gated_delta_kernel, compute_g
for L in [16, 256]:
    x = mx.random.normal((1, L, 2560)).astype(mx.bfloat16)
    B, S = 1, L
    qkv = m.in_proj_qkv(x); z = m.in_proj_z(x).reshape(B, S, m.num_v_heads, m.head_v_dim)
    b = m.in_proj_b(x); a = m.in_proj_a(x)
    conv_in = mx.concatenate([mx.zeros((1, 3, m.conv_dim), dtype=mx.bfloat16), qkv], axis=1)
    conv_out = nn.silu(m.conv1d(conv_in))
    q, k, v = [tt.reshape(B, S, h, d) for tt, h, d in zip(mx.split(conv_out, [m.key_dim, 2 * m.key_dim], -1),
               [m.num_k_heads, m.num_k_heads, m.num_v_heads], [m.head_k_dim, m.head_k_dim, m.head_v_dim])]
    mx.eval(q, k, v, z, a, b)
    qn, kn = normalize_qk(q, k, inv_scale=m.head_k_dim**-0.5, eps=1e-6); mx.eval(qn, kn)
    out, st = gated_delta_update(qn, kn, v, a, b, m.A_log, m.dt_bias, None); mx.eval(out)
    g = compute_g(m.A_log, a, m.dt_bias); beta = mx.sigmoid(b); mx.eval(g, beta)
    s0 = mx.zeros((1, 32, 128, 128), dtype=mx.float32)
    r = {
        "normalize_qk": t(lambda: normalize_qk(q, k, inv_scale=m.head_k_dim**-0.5, eps=1e-6)[0]),
        "gdn_update(strided q/k/v)": t(lambda: gated_delta_update(qn, kn, v, a, b, m.A_log, m.dt_bias, None)[0]),
        "gdn_kernel(contig)": t(lambda: gated_delta_kernel(mx.contiguous(qn), mx.contiguous(kn), mx.contiguous(v), g, beta, s0)[0]),
        "norm(out,z)": t(lambda: m.norm(out, z)),
    }
    print(f"L={L}: " + ", ".join(f"{kk}={vv:.3f}ms" for kk, vv in r.items()), flush=True)
    print("  dtypes:", qn.dtype, kn.dtype, v.dtype, g.dtype, beta.dtype, "A_log", m.A_log.dtype, "dt_bias", m.dt_bias.dtype, "a", a.dtype)
