"""Statistically rigorous N=20 randomized interleaved 8-layer kernel benchmark (8K, 16K, 32K).

Evaluates the 4 canonical TinyJarvis KV methods on Apple Silicon (Qwen3.5-4B 8-layer geometry:
H_q=16, H_kv=4, D=256, NeoX partial RoPE dims=64, theta=1e7):
  1. Dynamic Sink (BF16) : Stock MLX full attention block (q_norm, k_norm, RoPE, fast.sdpa, gate)
  2. Ring KV (BF16)      : Pre-allocated fixed-budget ring + Slim-Register Fused Ring-FA v3 (BF16)
  3. Ring KV (Q8)        : Pre-allocated fixed-budget ring + Slim-Register Fused Ring-FA v3 (Q8)
  4. Ring KV (Q4)        : Pre-allocated fixed-budget ring + Slim-Register Fused Ring-FA v3 (Q4)

Shuffles execution order in every trial (N=20) to cancel thermal/background drift and reports
mean ± 95% Student-t CI and paired two-sided t-test p-values vs. Dynamic Sink (BF16).
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.harness.ring_attention import ring_fused_decode

OUT_JSON = ROOT / "experiments" / "metal_kernels" / "results" / "ring_kv_stat_8k_16k_32k.json"

# Student-t two-sided 95% critical values
T_CRIT_95 = {4: 2.7764, 9: 2.2622, 19: 2.0930}

METHOD_LABELS = {
    "dynamic_bf16": "Dynamic Sink (BF16)",
    "ring_bf16": "Ring KV (BF16)",
    "ring_q8": "Ring KV (Q8)",
    "ring_q4": "Ring KV (Q4)",
}


def _two_sided_t_pvalue(t_stat: float, df: int) -> float:
    """Exact two-sided Student-t p-value via regularized incomplete beta (no scipy needed)."""
    x = df / (df + t_stat * t_stat)
    a, b = df / 2.0, 0.5
    # Continued fraction (Lentz) for regularized incomplete beta I_x(a, b)
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lbeta) / a
    # Lentz's algorithm
    f = 1.0
    c = 1.0
    d = 0.0
    for m in range(1, 200):
        for step in (0, 1):
            if step == 0:
                num = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
            else:
                num = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
            d = 1.0 + num * d
            if abs(d) < 1e-30:
                d = 1e-30
            c = 1.0 + num / c
            if abs(c) < 1e-30:
                c = 1e-30
            d = 1.0 / d
            delta = c * d
            f *= delta
            if abs(delta - 1.0) < 1e-12:
                return min(1.0, max(0.0, front * f))
    return min(1.0, max(0.0, front * f))


def _summarize(xs: list[float]) -> dict[str, float]:
    n = len(xs)
    mean = statistics.mean(xs)
    sd = statistics.stdev(xs) if n > 1 else 0.0
    t_crit = T_CRIT_95.get(n - 1, 1.96)
    ci95 = t_crit * sd / math.sqrt(n)
    return {
        "n": n,
        "mean_ms": round(mean, 4),
        "sd_ms": round(sd, 4),
        "ci95_ms": round(ci95, 4),
        "median_ms": round(statistics.median(xs), 4),
        "per_layer_us": round(mean * 125.0, 2),
    }


def _paired_vs_base(base: list[float], cand: list[float]) -> dict[str, float]:
    n = len(base)
    diffs = [b - c for b, c in zip(base, cand)]  # positive => candidate is faster
    mean_d = statistics.mean(diffs)
    sd_d = statistics.stdev(diffs) if n > 1 else 0.0
    se = sd_d / math.sqrt(n) if n > 1 else 0.0
    t_stat = mean_d / se if se > 0 else 0.0
    p_val = _two_sided_t_pvalue(t_stat, n - 1) if n > 1 else 1.0
    t_crit = T_CRIT_95.get(n - 1, 1.96)
    return {
        "diff_ms": round(mean_d, 4),
        "ci95_ms": round(t_crit * se, 4),
        "speedup": round(statistics.mean(base) / statistics.mean(cand), 4),
        "t_stat": round(t_stat, 2),
        "p_value": float(f"{p_val:.3e}"),
    }


def main():
    mx.set_cache_limit(128 << 20)
    n_trials = 20
    rng = random.Random(2026)
    rope = nn.RoPE(dims=64, traditional=False, base=1e7)
    qn, kn = nn.RMSNorm(256, eps=1e-6), nn.RMSNorm(256, eps=1e-6)
    qn.weight = mx.ones((256,), dtype=mx.bfloat16)
    kn.weight = mx.ones((256,), dtype=mx.bfloat16)
    q_proj = mx.random.normal((1, 1, 16 * 512)).astype(mx.bfloat16)
    k_raw = mx.random.normal((1, 1, 4 * 256)).astype(mx.bfloat16)
    v_raw = mx.random.normal((1, 1, 4 * 256)).astype(mx.bfloat16)
    mx.eval(q_proj, k_raw, v_raw, qn.weight, kn.weight)

    results = {"n_trials": n_trials, "methods": METHOD_LABELS, "budgets": {}}
    for budget in (8192, 16384, 32768):
        keep = 1053
        ring_start = keep + int((budget - keep) * 0.63)
        wpos = ring_start - 1
        params = mx.array([keep, ring_start, budget, wpos], dtype=mx.int32)

        k_bf = mx.random.normal((1, 4, budget, 256)).astype(mx.bfloat16)
        v_bf = mx.random.normal((1, 4, budget, 256)).astype(mx.bfloat16)
        kq8 = mx.zeros((1, 4, budget, 256), dtype=mx.int8)
        ks8 = mx.ones((1, 4, budget, 4), dtype=mx.bfloat16)
        vq8 = mx.zeros((1, 4, budget, 256), dtype=mx.int8)
        vs8 = mx.ones((1, 4, budget, 4), dtype=mx.bfloat16)
        kq4 = mx.zeros((1, 4, budget, 32), dtype=mx.uint32)
        ks4 = mx.ones((1, 4, budget, 4), dtype=mx.bfloat16)
        kb4 = mx.zeros((1, 4, budget, 4), dtype=mx.bfloat16)
        vq4 = mx.zeros((1, 4, budget, 32), dtype=mx.uint32)
        vs4 = mx.ones((1, 4, budget, 4), dtype=mx.bfloat16)
        vb4 = mx.zeros((1, 4, budget, 4), dtype=mx.bfloat16)
        mx.eval(params, k_bf, v_bf, kq8, ks8, vq8, vs8, kq4, ks4, kb4, vq4, vs4, vb4)

        def run_dynamic():
            q, g = mx.split(q_proj.reshape(1, 1, 16, -1), 2, axis=-1)
            q = rope(qn(q).transpose(0, 2, 1, 3), offset=budget - 1)
            _ = rope(kn(k_raw.reshape(1, 1, 4, 256)).transpose(0, 2, 1, 3), offset=budget - 1)
            o = mx.fast.scaled_dot_product_attention(q, k_bf, v_bf, scale=256.0**-0.5)
            return o.transpose(0, 2, 1, 3).reshape(1, 1, -1) * mx.sigmoid(g.reshape(1, 1, -1))

        fns = {
            "dynamic_bf16": run_dynamic,
            "ring_bf16": lambda: ring_fused_decode(
                q_proj, k_raw, v_raw, qn.weight, kn.weight, (k_bf, v_bf),
                kv_mode="bf16", budget=budget, keep=keep, ring_start=ring_start,
                length=budget, wpos=wpos, scale=256.0**-0.5, params_arr=params,
            ),
            "ring_q8": lambda: ring_fused_decode(
                q_proj, k_raw, v_raw, qn.weight, kn.weight, (kq8, ks8, vq8, vs8),
                kv_mode="q8", budget=budget, keep=keep, ring_start=ring_start,
                length=budget, wpos=wpos, scale=256.0**-0.5, params_arr=params,
            ),
            "ring_q4": lambda: ring_fused_decode(
                q_proj, k_raw, v_raw, qn.weight, kn.weight, (kq4, ks4, kb4, vq4, vs4, vb4),
                kv_mode="q4", budget=budget, keep=keep, ring_start=ring_start,
                length=budget, wpos=wpos, scale=256.0**-0.5, params_arr=params,
            ),
        }

        # Warmup
        for fn in fns.values():
            for _ in range(4):
                mx.eval([fn() for _ in range(8)])
        mx.synchronize()

        samples = {m: [] for m in fns}
        keys = list(fns.keys())
        for _ in range(n_trials):
            rng.shuffle(keys)
            for m in keys:
                t0 = time.perf_counter()
                mx.eval([fns[m]() for _ in range(8)])
                mx.synchronize()
                samples[m].append((time.perf_counter() - t0) * 1e3)

        b_res = {}
        print(f"\n=== 8-Layer Full Attention Block | Budget = {budget} (N={n_trials} interleaved trials) ===")
        for m in ("dynamic_bf16", "ring_bf16", "ring_q8", "ring_q4"):
            s = _summarize(samples[m])
            paired = _paired_vs_base(samples["dynamic_bf16"], samples[m]) if m != "dynamic_bf16" else None
            b_res[m] = {"stats": s, "vs_dynamic": paired}
            extra = (
                f" | vs Dynamic: {paired['speedup']:.2f}x ({paired['diff_ms']:+.2f} ± {paired['ci95_ms']:.2f} ms, p={paired['p_value']:.1e})"
                if paired
                else ""
            )
            print(f"  {METHOD_LABELS[m]:22s}: {s['mean_ms']:5.2f} ± {s['ci95_ms']:4.2f} ms ({s['per_layer_us']:5.1f} us/lyr){extra}")
        results["budgets"][str(budget)] = b_res
        del k_bf, v_bf, kq8, ks8, vq8, vs8, kq4, ks4, kb4, vq4, vs4, vb4
        mx.clear_cache()

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
