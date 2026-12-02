"""Final M5 kernel benchmark suite (synthetic Qwen3.5-4B shapes; no model download or load).

Sections (each writes results/m5_suite_<section>.json):
  attn   : chunk-prefill attention over a wrapped ring, L x {bf16, q8} x method, interleaved randomized
           trials (median, IQR) + transient peak memory per call.
             harness   = current RingSinkCache L>1 path (materialize logical ring, re-RoPE, MLX SDPA)
             mlx_ideal = MLX NAX SDPA on an already-rotated contiguous bf16 K/V (needs a full extra
                         rotated bf16 copy of the cache to exist: a speed reference, not a design)
             nax       = core/harness/ring_prefill.py (M5 neural-accelerator ring kernel, in place)
  ring   : same, L=64, ring capacity sweep 4K..32K
  evo    : kernel evolution v1..v6 (experiments/m5_kernels/ring_prefill_nax.py) at L in {16, 256}, q8
  model  : per-layer timings of the real mlx_lm DecoderLayer (eval mode, 4-bit) and a 32-layer
           projection, harness vs NAX attention path, L in {1, 16, 64, 128, 256, 512}
  peak   : register-resident NAX MMA throughput per operand dtype

Run: PYTHONPATH=. uv run python experiments/m5_kernels/bench_m5_suite.py --sections attn,ring,evo,model,peak
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import statistics
import subprocess
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from core.harness import ring_prefill as RP
from core.harness.streaming import RingSinkCache

OUT = Path(__file__).parent / "results"
HQ, HKV, D = 16, 4, 256


def machine_info() -> dict:
    def sh(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:
            return ""

    return {
        "device": mx.device_info(),
        "hw_model": sh(["sysctl", "-n", "hw.model"]),
        "macos": platform.mac_ver()[0],
        "mlx": mx.__version__,
        "power": sh(["pmset", "-g", "batt"]).splitlines()[0] if sh(["pmset", "-g", "batt"]) else "",
        "lowpowermode": sh(["bash", "-c", "pmset -g | grep -i lowpowermode"]),
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def make_ring(kv_mode: str, cap: int, keep: int = 256, seed: int = 0):
    mx.random.seed(seed)
    rope = nn.RoPE(64, traditional=False, base=1e7)
    c = RingSinkCache(keep, cap, rope, n_kv_heads=HKV, head_dim=D, dtype=mx.bfloat16, kv_mode=kv_mode)
    written, fill = 0, cap + 3000
    while written < fill:
        n = min(2048, fill - written, cap - keep)
        c.evict_for_space(n)
        c.append_unrotated(
            mx.random.normal((1, HKV, n, D)).astype(mx.bfloat16), mx.random.normal((1, HKV, n, D)).astype(mx.bfloat16)
        )
        if c.last_write_dep is not None:
            mx.eval(c.last_write_dep)
            c.last_write_dep = None
        written += n
    return c, rope


def one_trial(fn, layers: int) -> float:
    t0 = time.perf_counter()
    mx.eval(*[fn() for _ in range(layers)])
    return (time.perf_counter() - t0) / layers * 1e3


def peak_extra_mib(fn, reps: int = 3) -> float:
    """Transient memory of one call: peak active memory above the pre-call baseline (max of reps)."""
    vals = []
    for _ in range(reps):
        mx.synchronize()
        mx.clear_cache()
        base = mx.get_active_memory()
        mx.reset_peak_memory()
        y = fn()
        mx.eval(y)
        vals.append((mx.get_peak_memory() - base) / 2**20)
        del y
    return max(vals)


def interleaved(methods: dict, trials: int, layers: int = 8, seed: int = 0) -> dict:
    """Randomized interleaving of methods across trials; returns per-method trial lists."""
    rng = random.Random(seed)
    for fn in methods.values():  # warm up / compile
        for _ in range(2):
            one_trial(fn, layers)
    out = {k: [] for k in methods}
    for _ in range(trials):
        order = list(methods)
        rng.shuffle(order)
        for k in order:
            out[k].append(one_trial(methods[k], layers))
    return out


def summarize(ts: list[float]) -> dict:
    q = statistics.quantiles(ts, n=4)
    return {"median": statistics.median(ts), "q1": q[0], "q3": q[2], "min": min(ts), "trials": ts}


def attn_methods(c: RingSinkCache, rope, L: int):
    c.evict_for_space(L)
    q_off = c.offset
    c.append_unrotated(mx.random.normal((1, HKV, L, D)).astype(mx.bfloat16), mx.random.normal((1, HKV, L, D)).astype(mx.bfloat16))
    if c.last_write_dep is not None:
        mx.eval(c.last_write_dep)
        c.last_write_dep = None
    q = rope(mx.random.normal((1, HQ, L, D)).astype(mx.bfloat16), offset=q_off)
    k_un, v = c.export_logical()
    k = rope(k_un, offset=0)
    mx.eval(q, k, v)
    del k_un
    scale = D**-0.5

    def harness():
        c.use_nax_prefill = False
        return c.attend(q, scale=scale, mask="causal")

    def mlx_ideal():
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")

    def nax():
        return RP.ring_prefill_attention(
            q, c._kv_buffers(), kv_mode=c.kv_mode, keep=c.keep, capacity=c.capacity,
            ring_start=c.ring_start, length=c.offset, scale=scale,
        )

    ref = mx.fast.scaled_dot_product_attention(
        q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32), scale=scale, mask="causal"
    ).transpose(0, 2, 1, 3)
    errs = {
        "harness": mx.abs(harness().astype(mx.float32).transpose(0, 2, 1, 3) - ref).max().item(),
        "mlx_ideal": mx.abs(mlx_ideal().astype(mx.float32).transpose(0, 2, 1, 3) - ref).max().item(),
        "nax": mx.abs(nax().astype(mx.float32) - ref).max().item(),
    }
    return {"harness": harness, "mlx_ideal": mlx_ideal, "nax": nax}, errs, (k, v)


def section_attn(Ls, caps, trials, tag):
    rows = []
    for kv in ("bf16", "q8", "q4"):
        for cap in caps:
            c, rope = make_ring(kv, cap)
            for L in Ls:
                methods, errs, keep_alive = attn_methods(c, rope, L)
                res = interleaved(methods, trials)
                mem = {k: peak_extra_mib(f) for k, f in methods.items()}
                flops = 4.0 * HQ * L * D * (c.offset - L / 2)  # causal QK^T + PV
                row = {"kv": kv, "cap": cap, "L": L, "length": c.offset, "flops": flops}
                for k in methods:
                    row[k] = {**summarize(res[k]), "peak_extra_mib": mem[k], "max_err_vs_f32": errs[k]}
                rows.append(row)
                print(
                    f"[{tag}] {kv:4s} cap={cap:5d} L={L:4d} | harness {row['harness']['median']:.3f} | mlx_ideal "
                    f"{row['mlx_ideal']['median']:.3f} | nax {row['nax']['median']:.3f} ms "
                    f"({flops / row['nax']['median'] / 1e9:.1f} TF) | x{row['harness']['median'] / row['nax']['median']:.2f} "
                    f"vs harness, x{row['mlx_ideal']['median'] / row['nax']['median']:.2f} vs ideal | mem "
                    f"{mem['harness']:.0f}/{mem['mlx_ideal']:.0f}/{mem['nax']:.1f} MiB",
                    flush=True,
                )
                del methods, keep_alive
                mx.clear_cache()
            del c
            mx.clear_cache()
    return rows


def section_evo(trials):
    from experiments.m5_kernels import ring_prefill_nax as X

    c, rope = make_ring("q8", 16384)
    specs = [
        ("v1 register-direct", dict(version=1)),
        ("v2 TG-staged dequant", dict(version=2)),
        ("v3 int8 K/V into NAX", dict(version=3)),
        ("v3 + lazy rescale", dict(version=3, flags=("LAZY",))),
        ("v4 permuted 16B loads", dict(version=4)),
        ("v5 split-D SG pairs", dict(version=5)),
        ("v6 int8 QK^T (Sage)", dict(int8=True)),
        ("v8 2 q-tiles/TG", dict(fn="v8")),
        ("v9 pre-rot, 1 barrier", dict(fn="v9")),
        ("v9b + logical scales", dict(fn="v9b")),
        ("v11 128-thread TG", dict(fn="v11")),
    ]
    rows = []
    for L in (16, 256):
        q = mx.random.normal((1, HQ, L, D)).astype(mx.bfloat16)
        k_un, v = c.export_logical()
        k = rope(k_un, offset=0)
        ref = mx.fast.scaled_dot_product_attention(
            q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32), scale=D**-0.5, mask="causal"
        ).transpose(0, 2, 1, 3)
        mx.eval(ref)
        del k_un, k, v
        methods, errs = {}, {}
        for name, kw in specs:
            if kw.get("fn"):
                fnm = {"v8": X.ring_prefill_attention_v8, "v9b": X.ring_prefill_attention_v9b, "v11": X.ring_prefill_attention_v5h2}.get(kw["fn"])
                if kw["fn"] == "v9":
                    f = (lambda q=q: X.ring_prefill_attention_v9(q, c._kv_buffers(), kv_mode="q8", keep=c.keep, capacity=c.capacity,
                                                                  ring_start=c.ring_start, length=c.offset, scale=D**-0.5))
                else:
                    f = (lambda q=q, fnm=fnm: fnm(q, c._kv_buffers(), keep=c.keep, capacity=c.capacity,
                                                  ring_start=c.ring_start, length=c.offset, scale=D**-0.5))
            elif kw.get("int8"):
                f = (lambda q=q: X.ring_prefill_attention_int8(
                    q, c._kv_buffers(), keep=c.keep, capacity=c.capacity, ring_start=c.ring_start,
                    length=c.offset, scale=D**-0.5))
            else:
                f = (lambda q=q, kw=kw: X.ring_prefill_attention(
                    q, c._kv_buffers(), kv_mode="q8", keep=c.keep, capacity=c.capacity, ring_start=c.ring_start,
                    length=c.offset, scale=D**-0.5, **kw))
            methods[name] = f
            errs[name] = mx.abs(f().astype(mx.float32) - ref).max().item()
        res = interleaved(methods, trials, layers=4)
        for name in methods:
            rows.append({"L": L, "variant": name, **summarize(res[name]), "max_err_vs_f32": errs[name]})
            print(f"[evo] L={L:4d} {name:24s} {statistics.median(res[name]):7.3f} ms  err {errs[name]:.4f}", flush=True)
        mx.clear_cache()
    return rows


def section_model(Ls, trials):
    from mlx_lm.models.cache import ArraysCache
    from mlx_lm.models.qwen3_5 import DecoderLayer

    from core.harness.streaming import install_ring_attention
    from experiments.metal_kernels.profile_ops import qwen35_4b_args, quantize_4bit

    class _H:
        def __init__(self, layers):
            self.layers = layers

    args = qwen35_4b_args()
    gdn = quantize_4bit(DecoderLayer(args, 0))
    gdn.eval()
    fa = quantize_4bit(DecoderLayer(args, 3))
    fa.eval()
    install_ring_attention(_H([fa]))
    w = (mx.random.normal((args.vocab_size, args.hidden_size)) * 0.02).astype(mx.bfloat16)
    hq, hs, hb = mx.quantize(w, group_size=64, bits=4)
    del w
    mx.eval(hq, hs, hb)
    rows = []
    for kv in ("bf16", "q8"):
        ring, _ = make_ring(kv, 16384)
        for L in Ls:
            x = (mx.random.normal((1, L, args.hidden_size)) * 0.5).astype(mx.bfloat16)
            gcache = ArraysCache(size=2)
            mx.eval(gdn(x, None, gcache))
            mask = "causal" if L > 1 else None

            def run_gdn():
                return gdn(x, None, gcache)

            def run_fa_h():
                ring.use_nax_prefill = False
                ring.evict_for_space(L)
                return fa(x, mask, ring)

            def run_fa_n():
                ring.use_nax_prefill = True
                ring.evict_for_space(L)
                return fa(x, mask, ring)

            def run_mlp():
                return gdn.mlp(gdn.post_attention_layernorm(x))

            def run_head():
                return mx.quantized_matmul(x[:, -1:, :], hq, hs, hb, transpose=True, group_size=64, bits=4)

            methods = {"gdn_layer": run_gdn, "fa_layer_harness": run_fa_h, "fa_layer_nax": run_fa_n, "mlp": run_mlp, "head": run_head}
            res = interleaved(methods, trials, layers=4)
            mem = {"fa_layer_harness": peak_extra_mib(run_fa_h), "fa_layer_nax": peak_extra_mib(run_fa_n)}
            r = {"kv": kv, "L": L}
            for k in methods:
                r[k] = summarize(res[k])
            for k in ("fa_layer_harness", "fa_layer_nax"):
                r[k]["peak_extra_mib"] = mem[k]
            for k in ("harness", "nax"):
                tot = 24 * r["gdn_layer"]["median"] + 8 * r[f"fa_layer_{k}"]["median"] + r["head"]["median"]
                r[f"model_{k}_ms"] = tot
                r[f"model_{k}_tok_s"] = L / tot * 1e3
            rows.append(r)
            print(
                f"[model] {kv:4s} L={L:4d} | gdn {r['gdn_layer']['median']:.3f} | fa harness {r['fa_layer_harness']['median']:.3f} "
                f"({mem['fa_layer_harness']:.0f} MiB) | fa nax {r['fa_layer_nax']['median']:.3f} ({mem['fa_layer_nax']:.0f} MiB) | "
                f"model {r['model_harness_tok_s']:.0f} -> {r['model_nax_tok_s']:.0f} tok/s (x{r['model_harness_ms'] / r['model_nax_ms']:.2f})",
                flush=True,
            )
            mx.clear_cache()
        del ring
        mx.clear_cache()
    return rows


def section_peak():
    from experiments.m5_kernels import nax_dtype_peak  # noqa: F401  (prints as it runs)

    return {"note": "see stdout of nax_dtype_peak"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", default="attn,ring,evo,model")
    ap.add_argument("--trials", type=int, default=15)
    a = ap.parse_args()
    mx.set_cache_limit(256 * 2**20)
    OUT.mkdir(exist_ok=True)
    info = machine_info()
    print(json.dumps({k: v for k, v in info.items() if k != "device"}), flush=True)
    for sec in a.sections.split(","):
        t0 = time.time()
        if sec == "attn":
            rows = section_attn([16, 32, 64, 128, 256, 512], [16384], a.trials, "attn")
        elif sec == "ring":
            rows = section_attn([64], [4096, 8192, 16384, 32768], a.trials, "ring")
        elif sec == "evo":
            rows = section_evo(max(7, a.trials // 2))
        elif sec == "model":
            rows = section_model([1, 16, 64, 128, 256, 512], max(7, a.trials // 2))
        elif sec == "peak":
            rows = section_peak()
        else:
            raise SystemExit(f"unknown section {sec}")
        (OUT / f"m5_suite_{sec}.json").write_text(json.dumps({"machine": info, "rows": rows}, indent=1))
        print(f"[{sec}] done in {time.time() - t0:.0f} s, peak process memory {mx.get_peak_memory() / 2**20:.0f} MiB", flush=True)


if __name__ == "__main__":
    main()
