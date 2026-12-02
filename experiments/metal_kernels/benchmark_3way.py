"""Phase 3 Full-Model 3-Way A/B Benchmark & 32-Layer Parity Check on Qwen3.5-4B-MLX-4bit.

Runs each engine strictly sequentially in isolated subprocesses (respecting AGENTS.md D8:
never overlapping two copies of the 4B model in RAM on this 24 GB MacBook Pro).

Measures:
  1. Full 32-layer real-checkpoint greedy text & token parity: Stock mlx_lm vs Native MacMetalLLM
     (bf16/fp32, bf16/fp16, q8/fp16).
  2. Speed, GPU time, eviction latency, load time, and OS physical footprint (`ri_phys_footprint`)
     at both short context (128) and wrapped 8K context (8192) across:
       - Stock MLX (256 MB cache cap, SinkCache)
       - Native Swift+Metal (resident weights: bf16/fp32, bf16/fp16, q8/fp16, q8/fp16 + yield-4)
       - Native Swift+Metal (mmap OS-purgeable weights: q8/fp16)
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MODEL_DIR = "/Users/alzhang/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-MLX-4bit/snapshots/32f3e8ecf65426fc3306969496342d504bfa13f3"
MMETAL_PATH = os.path.expanduser("~/.cache/tinyjarvis/qwen35_4b_q4.mmetal")
NATIVE_BIN = Path("core/runtime/native_metal/.build/release/MacMetalLLM")
RESULTS_DIR = Path("experiments/metal_kernels/results")


def sample_sensors() -> dict:
    from core.monitor.sensors import SensorMonitor
    m = SensorMonitor()
    m.sample()
    time.sleep(0.35)
    s = m.sample()
    return {
        "gpu_active_pct": s.gpu_active_pct,
        "gpu_power_w": s.gpu_power_w,
        "die_temp_c": s.die_temp_c,
        "mem_used_gib": s.mem_used_gib,
        "swap_used_gib": s.swap_used_gib,
        "pressure_level": s.pressure_level,
    }


def run_mlx_subprocess(mode: str, cache_limit_mb: int, ring_len: int, steps: int,
                       prompt_ids: list[int] | None = None, gen_steps: int = 32,
                       dump_logits: str | None = None) -> dict:
    """Run Stock MLX in a completely isolated subprocess so 100% of RAM is freed on exit."""
    script = r"""
import json, sys, time, statistics
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache, KVCache
from core.harness.streaming import SinkCache
from core.monitor import process_bytes

cfg = json.loads(sys.argv[1])
if cfg["cache_limit_mb"] > 0:
    mx.set_cache_limit(cfg["cache_limit_mb"] * 1024 * 1024)

t0 = time.perf_counter()
model, tokenizer = load(cfg["model_dir"])
mx.eval(model.parameters())
load_ms = (time.perf_counter() - t0) * 1000.0
phys_init_mb = process_bytes() / (1024 * 1024)

if cfg["mode"] == "parity":
    cache = make_prompt_cache(model)
    ids = cfg["prompt_ids"]
    # Prefill token-by-token to match single-token decode path
    logits = None
    for tid in ids:
        logits = model(mx.array([[tid]], dtype=mx.int32), cache=cache)
        mx.eval(logits)
    first_logits = np.array(logits[0, 0].astype(mx.float32))
    if cfg.get("dump_logits"):
        first_logits.tofile(cfg["dump_logits"])
    gen = []
    cur = int(np.argmax(first_logits))
    gen.append(cur)
    for _ in range(1, cfg["gen_steps"]):
        logits = model(mx.array([[cur]], dtype=mx.int32), cache=cache)
        mx.eval(logits)
        cur = int(np.argmax(np.array(logits[0, 0].astype(mx.float32))))
        gen.append(cur)
    print(json.dumps({
        "load_ms": load_ms,
        "phys_mb": process_bytes() / (1024 * 1024),
        "generated_tokens": gen,
        "decoded": tokenizer.decode(gen),
    }))
else:
    # Steady-state decode benchmark at ring_len (128 or 8192)
    budget = 8192
    sink = 11
    raw_cache = make_prompt_cache(model)
    cache = []
    for lyr, c in zip(model.layers, raw_cache):
        if isinstance(c, KVCache):
            cache.append(SinkCache(keep=sink, size=budget, rope=lyr.self_attn.rope))
        else:
            cache.append(c)
    ring_len = cfg["ring_len"]

    # Populate KV caches directly to target occupancy without waiting for 8192 prefill tokens
    for c in cache:
        if isinstance(c, SinkCache):
            k = mx.random.normal((1, 4, ring_len, 256), dtype=mx.bfloat16) * 0.1
            v = mx.random.normal((1, 4, ring_len, 256), dtype=mx.bfloat16) * 0.1
            c.keys = k
            c.values = v
            c.offset = ring_len
    mx.eval([c.keys for c in cache if isinstance(c, SinkCache)] +
            [c.values for c in cache if isinstance(c, SinkCache)])

    # Warmup
    tok = 100
    for _ in range(8):
        if ring_len >= budget:
            for c in cache:
                if isinstance(c, SinkCache) and c.offset >= budget:
                    c.evict_for_space(1)
        out = model(mx.array([[tok]], dtype=mx.int32), cache=cache)
        tok = int(mx.argmax(out[0, -1]).item())
    phys_warm_mb = process_bytes() / (1024 * 1024)

    # Measure SinkCache.evict_for_space(256) stall once at 8K
    evict_256_ms = 0.0
    if ring_len >= budget:
        t_ev0 = time.perf_counter()
        for c in cache:
            if isinstance(c, SinkCache):
                c.evict_for_space(256)
                mx.eval(c.keys, c.values)
        evict_256_ms = (time.perf_counter() - t_ev0) * 1000.0
        # Restore to budget - 1
        for c in cache:
            if isinstance(c, SinkCache):
                pad = mx.zeros((1, 4, 255, 256), dtype=mx.bfloat16)
                c.keys = mx.concatenate([c.keys, pad], axis=2)
                c.values = mx.concatenate([c.values, pad], axis=2)
                c.offset = c.keys.shape[2]
                mx.eval(c.keys, c.values)

    times = []
    evict_times = []
    steps = cfg["steps"]
    t_all0 = time.perf_counter()
    for _ in range(steps):
        ts = time.perf_counter()
        if ring_len >= budget:
            for c in cache:
                if isinstance(c, SinkCache) and c.offset >= budget:
                    te0 = time.perf_counter()
                    c.evict_for_space(256)
                    mx.eval(c.keys, c.values)
                    evict_times.append((time.perf_counter() - te0) * 1000.0)
        out = model(mx.array([[tok]], dtype=mx.int32), cache=cache)
        tok = int(mx.argmax(out[0, -1]).item())
        times.append((time.perf_counter() - ts) * 1000.0)
    t_all = time.perf_counter() - t_all0
    phys_end_mb = process_bytes() / (1024 * 1024)
    times_sorted = sorted(times)
    print(json.dumps({
        "engine": f"stock_mlx_cap{cfg['cache_limit_mb']}mb",
        "cache_limit_mb": cfg["cache_limit_mb"],
        "ring_len": ring_len,
        "load_ms": load_ms,
        "phys_init_mb": phys_init_mb,
        "phys_after_warmup_mb": phys_warm_mb,
        "phys_end_mb": phys_end_mb,
        "phys_delta_decode_mb": phys_end_mb - phys_warm_mb,
        "mlx_active_mb": mx.get_active_memory() / (1024 * 1024),
        "mlx_cache_mb": mx.get_cache_memory() / (1024 * 1024),
        "mlx_peak_mb": mx.get_peak_memory() / (1024 * 1024),
        "steps": steps,
        "mean_ms_per_tok": (t_all * 1000.0) / steps,
        "median_ms_per_tok": times_sorted[len(times_sorted) // 2],
        "p95_ms_per_tok": times_sorted[int(len(times_sorted) * 0.95)],
        "tok_per_sec": steps / t_all,
        "median_tok_per_sec": 1000.0 / times_sorted[len(times_sorted) // 2],
        "evict_256_ms": evict_256_ms,
    }))
"""
    payload = {
        "model_dir": MODEL_DIR,
        "mode": mode,
        "cache_limit_mb": cache_limit_mb,
        "ring_len": ring_len,
        "steps": steps,
        "prompt_ids": prompt_ids,
        "gen_steps": gen_steps,
        "dump_logits": dump_logits,
    }
    res = subprocess.run([sys.executable, "-c", script, json.dumps(payload)],
                         capture_output=True, text=True)
    if res.returncode != 0:
        print("MLX SUBPROCESS STDERR:\n", res.stderr)
        print("MLX SUBPROCESS STDOUT:\n", res.stdout)
        raise RuntimeError(f"MLX subprocess exited with {res.returncode}")
    # Last JSON object in stdout (skip any HF warnings)
    txt = res.stdout.strip()
    start = txt.rfind("{")
    return json.loads(txt[start:])


def run_native_bench(load_mode: str, kv_mode: str, gdn: str, ring_len: int,
                     steps: int = 60, yield_layers: int = 0) -> dict:
    cmd = [
        str(NATIVE_BIN), "bench",
        "--weights", MMETAL_PATH,
        "--load-mode", load_mode,
        "--kv-mode", kv_mode,
        "--gdn", gdn,
        "--budget", "8192",
        "--sink", "11",
        "--ring-len", str(ring_len),
        "--steps", str(steps),
        "--warmup", "10",
        "--yield-layers", str(yield_layers),
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(res.stdout)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer
    import numpy as np

    sensors_start = sample_sensors()
    print("=== System State Before A/B ===")
    print(json.dumps(sensors_start, indent=2))

    # ------------------------------------------------------------------
    # PART 1: Full 32-Layer Real-Checkpoint Parity Check (Qwen3.5-4B)
    # ------------------------------------------------------------------
    print("\n=== PART 1: Full 32-Layer Parity Check (Stock MLX vs Native Metal) ===")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    msgs = [{"role": "user", "content": "Explain in two concise sentences why unified memory on Apple Silicon matters for local LLMs."}]
    prompt_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    prompt_ids = tok.encode(prompt_text)

    parity_results = {}
    with tempfile.TemporaryDirectory() as td:
        mlx_lp = Path(td) / "mlx_logits.bin"
        mlx_par = run_mlx_subprocess("parity", cache_limit_mb=256, ring_len=128, steps=1,
                                     prompt_ids=prompt_ids, gen_steps=32, dump_logits=str(mlx_lp))
        mlx_logits = np.fromfile(mlx_lp, dtype=np.float32)
        parity_results["stock_mlx"] = {
            "tokens": mlx_par["generated_tokens"],
            "decoded": mlx_par["decoded"],
            "phys_mb": mlx_par["phys_mb"],
        }
        print(f"  Stock MLX ({mlx_par['phys_mb']:.0f} MiB): {mlx_par['decoded']!r}")

        for kv_mode, gdn in [("bf16", "fp32"), ("bf16", "fp16"), ("q8", "fp16")]:
            nat_lp = Path(td) / f"nat_{kv_mode}_{gdn}.bin"
            res = subprocess.run([
                str(NATIVE_BIN), "run",
                "--weights", MMETAL_PATH,
                "--tokens", ",".join(map(str, prompt_ids)),
                "--gen", "32",
                "--kv-mode", kv_mode,
                "--gdn", gdn,
                "--budget", "8192",
                "--sink", "11",
                "--dump-logits", str(nat_lp),
            ], check=True, capture_output=True, text=True)
            nat = json.loads(res.stdout)
            nat_logits = np.fromfile(nat_lp, dtype=np.float32)
            cos = float(np.dot(mlx_logits, nat_logits) /
                        (np.linalg.norm(mlx_logits) * np.linalg.norm(nat_logits) + 1e-12))
            top1_match = (int(np.argmax(mlx_logits)) == int(np.argmax(nat_logits)))
            n_match = sum(a == b for a, b in zip(mlx_par["generated_tokens"], nat["generated_tokens"]))
            prefix_match = 0
            for a, b in zip(mlx_par["generated_tokens"], nat["generated_tokens"]):
                if a == b: prefix_match += 1
                else: break
            decoded = tok.decode(nat["generated_tokens"])
            key = f"native_{kv_mode}_{gdn}"
            parity_results[key] = {
                "cosine_sim": cos,
                "top1_match": top1_match,
                "exact_prefix_tokens": prefix_match,
                "matching_tokens_of_32": n_match,
                "phys_mb": nat["phys_mb"],
                "decoded": decoded,
            }
            print(f"  Native {kv_mode}/{gdn} ({nat['phys_mb']:.0f} MiB): cos={cos:.6f} top1={top1_match} "
                  f"prefix={prefix_match}/32 match={n_match}/32 | {decoded[:90]!r}")

    # ------------------------------------------------------------------
    # PART 2: Full-Model 3-Way Speed & Memory A/B (Sequential, Isolated)
    # ------------------------------------------------------------------
    print("\n=== PART 2: Full-Model Speed & Memory A/B (Short 128 & 8K Wrapped) ===")
    bench_runs = []

    configs = [
        ("Stock MLX (256 MB cap) @ 128",          lambda: run_mlx_subprocess("bench", 256, 128, 60)),
        ("Native Metal (resident, bf16/fp32) @ 128", lambda: run_native_bench("resident", "bf16", "fp32", 128, 60)),
        ("Native Metal (resident, q8/fp16) @ 128",   lambda: run_native_bench("resident", "q8", "fp16", 128, 60)),
        ("Stock MLX (256 MB cap) @ 8192",         lambda: run_mlx_subprocess("bench", 256, 8192, 60)),
        ("Native Metal (resident, bf16/fp32) @ 8192", lambda: run_native_bench("resident", "bf16", "fp32", 8192, 60)),
        ("Native Metal (resident, bf16/fp16) @ 8192", lambda: run_native_bench("resident", "bf16", "fp16", 8192, 60)),
        ("Native Metal (resident, q8/fp16) @ 8192",   lambda: run_native_bench("resident", "q8", "fp16", 8192, 60)),
        ("Native Metal (resident, q8/fp16, yield4) @ 8192", lambda: run_native_bench("resident", "q8", "fp16", 8192, 60, yield_layers=4)),
        ("Native Metal (mmap, q8/fp16) @ 8192",       lambda: run_native_bench("mmap", "q8", "fp16", 8192, 60)),
    ]

    for label, fn in configs:
        s_pre = sample_sensors()
        r = fn()
        r["label"] = label
        r["pre_gpu_active_pct"] = s_pre["gpu_active_pct"]
        r["pre_die_temp_c"] = s_pre["die_temp_c"]
        bench_runs.append(r)
        med_ms = r["median_ms_per_tok"]
        gpu_ms = r.get("median_gpu_ms", med_ms)
        phys = r["phys_end_mb"]
        delta = r["phys_delta_decode_mb"]
        print(f"  {label:50s} | med={med_ms:6.2f} ms ({1000/med_ms:5.1f} tok/s) "
              f"gpu={gpu_ms:5.2f} ms | phys={phys:6.1f} MiB (d={delta:+.2f}) | pre_gpu={s_pre['gpu_active_pct']}%")

    sensors_end = sample_sensors()
    out_data = {
        "sensors_start": sensors_start,
        "sensors_end": sensors_end,
        "parity_32layer": parity_results,
        "benchmarks": bench_runs,
    }
    out_path = RESULTS_DIR / "phase3_3way_ab.json"
    out_path.write_text(json.dumps(out_data, indent=2))
    print(f"\nSaved full results -> {out_path}")


if __name__ == "__main__":
    main()
