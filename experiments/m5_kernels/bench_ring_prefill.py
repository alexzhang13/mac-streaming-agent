"""Correctness + speed + transient-memory benchmark: ring chunked-prefill attention on M5.

Compares, for one Qwen3.5 full-attention layer (Hq=16, Hkv=4, D=256) at a wrapped ring:
  * harness   : current RingSinkCache.attend path for L>1 (export_logical -> RoPE -> fast.sdpa)
  * ideal_sdpa: mx.fast.scaled_dot_product_attention on an already-rotated contiguous bf16 KV
                (MLX's own M5 NAX attention with zero materialization cost; needs a full bf16
                rotated copy of the cache to exist, so it is a speed lower bound, not a design)
  * nax_ring  : this repo's fused M5 NAX ring prefill kernel (reads the ring in place)

No model is loaded: synthetic K/V with Qwen3.5 shapes, < 200 MB resident.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from core.harness.streaming import RingSinkCache
from experiments.m5_kernels.ring_prefill_nax import HKV, HQ, D, ring_prefill_attention

OUT = Path(__file__).parent / "results"


def make_cache(kv_mode: str, cap: int, keep: int, fill: int, seed: int = 0):
    mx.random.seed(seed)
    rope = nn.RoPE(64, traditional=False, base=1e7)
    c = RingSinkCache(keep, cap, rope, n_kv_heads=HKV, head_dim=D, dtype=mx.bfloat16, kv_mode=kv_mode)
    # fill past capacity so the ring is wrapped (ring_start != keep)
    written = 0
    while written < fill:
        n = min(2048, fill - written)
        c.evict_for_space(n)
        k = (mx.random.normal((1, HKV, n, D)) * 1.0).astype(mx.bfloat16)
        v = (mx.random.normal((1, HKV, n, D)) * 1.0).astype(mx.bfloat16)
        c.append_unrotated(k, v)
        if c.last_write_dep is not None:
            mx.eval(c.last_write_dep)
            c.last_write_dep = None
        written += n
    return c, rope


def timeit(fn, warm=3, iters=15, layers=8):
    for _ in range(warm):
        mx.eval(*[fn() for _ in range(layers)])
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        mx.eval(*[fn() for _ in range(layers)])
        ts.append((time.perf_counter() - t0) / layers * 1e3)
    return statistics.median(ts), ts


def peak_extra(fn):
    mx.eval(fn())
    mx.clear_cache()
    base = mx.get_active_memory()
    mx.reset_peak_memory()
    mx.eval(fn())
    return (mx.get_peak_memory() - base) / 2**20


def run(kv_mode: str, cap: int, L: int, keep: int, check: bool, iters: int):
    fill = cap + 3000  # wrapped
    c, rope = make_cache(kv_mode, cap, keep, fill)
    # append the new chunk (as the harness does before attend)
    c.evict_for_space(L)
    kn = mx.random.normal((1, HKV, L, D)).astype(mx.bfloat16)
    vn = mx.random.normal((1, HKV, L, D)).astype(mx.bfloat16)
    q_unrot = mx.random.normal((1, HQ, L, D)).astype(mx.bfloat16)
    q_off = c.offset
    c.append_unrotated(kn, vn)
    if c.last_write_dep is not None:
        mx.eval(c.last_write_dep)
        c.last_write_dep = None
    q = rope(q_unrot, offset=q_off)
    mx.eval(q)
    scale = D**-0.5
    length, ring_start = c.offset, c.ring_start
    bufs = c._kv_buffers()

    def harness():
        return c.attend(q, scale=scale, mask="causal")  # [1,HQ,L,D]

    k_un, v_log = c.export_logical()
    k_rot = rope(k_un, offset=0)
    mx.eval(k_rot, v_log)

    def ideal():
        return mx.fast.scaled_dot_product_attention(q, k_rot, v_log, scale=scale, mask="causal")

    def nax():
        return ring_prefill_attention(
            q, bufs, kv_mode=kv_mode, keep=keep, capacity=cap, ring_start=ring_start,
            length=length, scale=scale,
        )

    res = {"kv_mode": kv_mode, "cap": cap, "L": L, "keep": keep, "length": length, "ring_start": ring_start}
    if check:
        ref = harness().astype(mx.float32).transpose(0, 2, 1, 3)
        # float32 reference on the dequantized logical KV (ground truth)
        ref32 = mx.fast.scaled_dot_product_attention(
            q.astype(mx.float32), k_rot.astype(mx.float32), v_log.astype(mx.float32), scale=scale, mask="causal"
        ).transpose(0, 2, 1, 3)
        out = nax().astype(mx.float32)
        res["nax_max_err_vs_f32"] = mx.abs(out - ref32).max().item()
        res["nax_mean_err_vs_f32"] = mx.abs(out - ref32).mean().item()
        res["harness_max_err_vs_f32"] = mx.abs(ref - ref32).max().item()
        res["harness_mean_err_vs_f32"] = mx.abs(ref - ref32).mean().item()
    del k_un
    for name, fn in [("harness", harness), ("ideal_sdpa", ideal), ("nax_ring", nax)]:
        med, ts = timeit(fn, iters=iters)
        res[f"{name}_ms"] = med
        res[f"{name}_trials_ms"] = ts
        res[f"{name}_peak_extra_mib"] = peak_extra(fn)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv", default="q8,bf16")
    ap.add_argument("--cap", type=int, default=16384)
    ap.add_argument("--L", default="16,64,128,256,512")
    ap.add_argument("--keep", type=int, default=256)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--out", default="ring_prefill_m5.json")
    a = ap.parse_args()
    mx.set_cache_limit(256 * 2**20)
    rows = []
    for kv in a.kv.split(","):
        for L in [int(x) for x in a.L.split(",")]:
            r = run(kv, a.cap, L, a.keep, not a.no_check, a.iters)
            rows.append(r)
            print(
                f"{kv:5s} cap={a.cap} L={L:4d} | harness {r['harness_ms']:.3f} ms ({r['harness_peak_extra_mib']:.0f} MiB) "
                f"| ideal {r['ideal_sdpa_ms']:.3f} ms | nax {r['nax_ring_ms']:.3f} ms ({r['nax_ring_peak_extra_mib']:.1f} MiB) "
                f"| x{r['harness_ms'] / r['nax_ring_ms']:.2f} | err {r.get('nax_max_err_vs_f32', float('nan')):.4f}/"
                f"{r.get('harness_max_err_vs_f32', float('nan')):.4f}",
                flush=True,
            )
            mx.clear_cache()
    OUT.mkdir(exist_ok=True)
    (OUT / a.out).write_text(json.dumps({"device": mx.device_info(), "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
