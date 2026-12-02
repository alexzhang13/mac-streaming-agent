"""Statistically rigorous R=5 randomized interleaved end-to-end Qwen3.5-4B + Vision (16K) benchmark.

Evaluates the 4 canonical TinyJarvis KV methods in randomized round-robin order across R independent
rounds (each method runs in a fresh isolated subprocess per round, never >1 model in RAM):
  1. dynamic_bf16 : Dynamic Sink (BF16)
  2. ring_bf16    : Ring KV (BF16)
  3. ring_q8      : Ring KV (Q8)
  4. ring_q4      : Ring KV (Q4)

Separates LLM weights (2,257.5 MiB/tok), 24-layer Gated DeltaNet recurrent state (49.1 MiB ->
98.2 MiB R+W/tok), and 8-layer full-attention KV cache (R+W+Evict). Computes exact Student-t 95% CIs
and paired two-sided t-test p-values against same-round Dynamic Sink (BF16), plus per-token mean/SD
trajectories across all R rounds.

Usage:
    PYTHONPATH=. uv run python experiments/benchmarks/bench_e2e_4b_stat.py --rounds 5
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "experiments" / "benchmarks" / "results" / "e2e_4b_16k_stat"
SAMPLE_IMAGE = ROOT / "experiments" / "benchmarks" / "figures" / "fig_bench5_oolong_256k.png"
SAFETY_PHYS_LIMIT_MB = 6500.0

METHODS = ["dynamic_bf16", "ring_bf16", "ring_q8", "ring_q4"]
METHOD_LABELS = {
    "dynamic_bf16": "Dynamic Sink (BF16)",
    "ring_bf16": "Ring KV (BF16)",
    "ring_q8": "Ring KV (Q8)",
    "ring_q4": "Ring KV (Q4)",
}
T_CRIT_95 = {1: 12.706, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 9: 2.2622, 19: 2.0930}


def _two_sided_t_pvalue(t_stat: float, df: int) -> float:
    if df <= 0:
        return 1.0
    x = df / (df + t_stat * t_stat)
    a, b = df / 2.0, 0.5
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lbeta) / a
    f = c = 1.0
    d = 0.0
    for m in range(1, 200):
        for step in (0, 1):
            num = (
                m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
                if step == 0
                else -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
            )
            d = 1.0 + num * d
            d = 1e-30 if abs(d) < 1e-30 else 1.0 / d
            c = 1.0 + num / c
            c = 1e-30 if abs(c) < 1e-30 else c
            delta = c * d
            f *= delta
            if abs(delta - 1.0) < 1e-12:
                return min(1.0, max(0.0, front * f))
    return min(1.0, max(0.0, front * f))


def _parameter_bytes(module) -> int:
    from mlx.utils import tree_flatten

    seen: set[int] = set()
    total = 0
    for _, arr in tree_flatten(module.parameters()):
        if hasattr(arr, "nbytes"):
            aid = id(arr)
            if aid not in seen:
                seen.add(aid)
                total += int(arr.nbytes)
    return total


def _cache_breakdown_bytes(stream) -> tuple[int, int]:
    """Return exact `(kv_only_bytes, deltanet_state_bytes)`."""
    from core.harness.streaming import SinkCache

    kv_b = 0
    dn_b = 0
    for c in stream.cache:
        nb = int(getattr(c, "nbytes", 0))
        if isinstance(c, SinkCache):
            kv_b += nb
        else:
            dn_b += nb
    return kv_b, dn_b


def _build_activity_chunk(idx: int) -> str:
    return (
        f"[TICK {idx:04d} | 14:{idx % 60:02d}] Active app: Cursor — editing `core/harness/ring_attention.py`.\n"
        f"Terminal output: pytest tests/test_streaming.py passed (18/18); M4 Pro GPU power 0.8 W, "
        f"memory free 53%, swap delta 0.0 MB/s. Notes: Qwen3.5-4B uses 8 full-attention layers "
        f"(H_q=16, H_kv=4, D=256, partial RoPE 64 dims, theta=1e7) and 24 Gated DeltaNet recurrent "
        f"layers. Keeping vision tower resident (+636 MiB) allows multimodal screen understanding "
        f"while pre-allocated Ring KV eliminates eviction copies and transient peak allocations.\n"
    )


def _run_worker(mode: str, round_idx: int, budget: int, decode_steps: int, pre_wrap_gap: int, out_dir: Path) -> dict:
    import mlx.core as mx
    from mlx_lm.sample_utils import make_sampler

    from core.agent.tools import tools_for
    from core.harness.streaming import StreamingLLM
    from core.monitor.memory import process_bytes
    from core.runtime.loading import DEFAULT_MODEL, load_model

    out_dir.mkdir(parents=True, exist_ok=True)
    use_ring = mode != "dynamic_bf16"
    kv_mode = "bf16" if mode in ("dynamic_bf16", "ring_bf16") else mode.split("_", 1)[1]

    t_load0 = time.perf_counter()
    model, tokenizer = load_model(DEFAULT_MODEL, with_vision=True)
    mx.synchronize()
    load_s = time.perf_counter() - t_load0

    weights_read_mb = _parameter_bytes(model.language_model) / (1024**2)
    vision_weights_mb = _parameter_bytes(model.vision_tower) / (1024**2)

    sys_prompt = (
        (ROOT / "core" / "prompts" / "agent.md").read_text().strip()
        + "\n\n"
        + (ROOT / "core" / "prompts" / "memory_layout.md").read_text().strip()
    )
    stream = StreamingLLM(
        model,
        tokenizer,
        system_prompt=sys_prompt,
        budget=budget,
        sampler=make_sampler(temp=0.0),
        tools=tools_for(with_vision=True),
        kv_mode=kv_mode,
        use_ring=use_ring,
    )
    mx.synchronize()

    # 1) Prefill 1 real vision frame + activity chunks up to `budget - pre_wrap_gap`
    t_prefill0 = time.perf_counter()
    mx.reset_peak_memory()
    if SAMPLE_IMAGE.exists():
        stream.feed(
            "Initial desktop capture: reviewing TinyJarvis benchmark figure and kernel latency.",
            images=[str(SAMPLE_IMAGE)],
        )
    else:
        import numpy as np

        stream.feed("Initial desktop capture.", images=[np.full((384, 640, 3), 48, dtype=np.uint8)])
    mx.synchronize()

    target_offset = budget - pre_wrap_gap
    chunk_idx = 0
    prefill_peak_phys_mb = process_bytes() / (1024**2)
    while stream.windows[0].offset < target_offset:
        remaining = target_offset - stream.windows[0].offset
        if remaining > 600:
            batch_text = "\n".join(_build_activity_chunk(chunk_idx + i) for i in range(4))
            chunk_idx += 4
            stream.feed(batch_text)
        else:
            filler = "log " * max(1, remaining // 2)
            toks = (stream.pending + stream._encode(filler))[:remaining]
            if not toks:
                break
            stream.pending = []
            stream._feed(toks)
            break
        cur_phys = process_bytes() / (1024**2)
        if cur_phys > prefill_peak_phys_mb:
            prefill_peak_phys_mb = cur_phys
        if cur_phys > SAFETY_PHYS_LIMIT_MB:
            raise RuntimeError(f"Safety abort during prefill: phys={cur_phys:.1f} MiB")

    prompt_text = (
        "Summarize the architectural design and memory behavior of our fixed-budget streaming "
        "runtime in detailed technical prose (at least 600 words, no tool calls)."
    )
    prompt_toks = (
        stream.pending
        + stream._encode(stream.user_open + prompt_text + stream.user_close)
        + stream.opener
    )
    stream.pending = []
    logits = stream._feed(prompt_toks)
    mx.eval(logits)
    mx.synchronize()
    prefill_s = time.perf_counter() - t_prefill0
    prefill_peak_phys_mb = max(prefill_peak_phys_mb, process_bytes() / (1024**2))

    # Release transient prefill-only buffers from MLX's reuse pool so steady decode RAM is clean & reproducible
    mx.clear_cache()

    kv_bytes, dn_bytes = _cache_breakdown_bytes(stream)
    kv_only_mb = kv_bytes / (1024**2)
    deltanet_state_mb = dn_bytes / (1024**2)
    deltanet_rw_mb = 2.0 * deltanet_state_mb

    # Warm 3 decode tokens (compiles Metal kernels if needed)
    eos_ids = set(tokenizer.eos_token_ids)
    next_tok = int(mx.argmax(logits, axis=-1).item())
    for _ in range(3):
        if next_tok in eos_ids:
            next_tok = int(stream._encode(" ")[0])
        logits = stream._feed([next_tok])
        mx.eval(logits)
        next_tok = int(mx.argmax(logits, axis=-1).item())
    mx.synchronize()

    for w in stream.windows:
        w.total_read_bytes = 0
        w.total_write_bytes = 0
        w.total_evict_bytes = 0
        w.last_read_bytes = 0
        w.last_write_bytes = 0
        w.last_evict_bytes = 0

    rows: list[dict] = []
    generated_ids: list[int] = []
    cum_total_dram_bytes = 0.0
    t_decode0 = time.perf_counter()

    for step in range(decode_steps):
        if next_tok in eos_ids:
            next_tok = int(stream._encode("\n")[0])

        mx.reset_peak_memory()
        t0 = time.perf_counter()
        logits = stream._feed([next_tok])
        nxt = mx.argmax(logits, axis=-1)
        mx.eval(nxt)
        mx.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        next_tok = int(nxt.item())
        generated_ids.append(next_tok)

        phys_mb = process_bytes() / (1024**2)
        if phys_mb > SAFETY_PHYS_LIMIT_MB:
            raise RuntimeError(f"Safety abort at decode step {step}: phys={phys_mb:.1f} MiB")

        mlx_active_mb = mx.get_active_memory() / (1024**2)
        mlx_step_peak_mb = mx.get_peak_memory() / (1024**2)
        mlx_spike_mb = max(0.0, mlx_step_peak_mb - mlx_active_mb)
        dm = stream.data_movement_stats()
        kv_step_mb = dm["last_kv_read_mb"] + dm["last_kv_write_mb"] + dm["last_evict_copy_mb"]
        total_dram_step_mb = weights_read_mb + deltanet_rw_mb + kv_step_mb
        cum_total_dram_bytes += total_dram_step_mb * (1024**2)

        rows.append(
            {
                "step": step,
                "cache_offset": int(stream.windows[0].offset),
                "step_ms": round(dt_ms, 3),
                "tok_per_s": round(1000.0 / max(dt_ms, 1e-6), 2),
                "phys_mb": round(phys_mb, 2),
                "mlx_active_mb": round(mlx_active_mb, 2),
                "mlx_step_peak_mb": round(mlx_step_peak_mb, 2),
                "mlx_spike_mb": round(mlx_spike_mb, 2),
                "kv_evict_mb": round(dm["last_evict_copy_mb"], 3),
                "cum_kv_gb": round(dm["cum_kv_total_gb"], 4),
                "cum_total_dram_gb": round(cum_total_dram_bytes / (1024**3), 4),
            }
        )

    csv_path = out_dir / f"round{round_idx}_{mode}.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    step_ms = [r["step_ms"] for r in rows]
    phys_vals = [r["phys_mb"] for r in rows]
    mlx_act = [r["mlx_active_mb"] for r in rows]
    mlx_pk = [r["mlx_step_peak_mb"] for r in rows]
    mlx_sp = [r["mlx_spike_mb"] for r in rows]
    total_decode_s = sum(step_ms) / 1000.0
    dm_end = stream.data_movement_stats()
    med_ms = statistics.median(step_ms)
    max_ms = max(step_ms)
    phys_med = statistics.median(phys_vals)
    phys_pk = max(phys_vals)

    trial = {
        "round": round_idx,
        "mode": mode,
        "label": METHOD_LABELS[mode],
        "budget": budget,
        "sink_tokens": len(stream.sink),
        "decode_steps": decode_steps,
        "load_s": round(load_s, 2),
        "prefill_s": round(prefill_s, 2),
        "llm_weights_mb": round(weights_read_mb, 2),
        "vision_weights_mb": round(vision_weights_mb, 2),
        "kv_only_mb": round(kv_only_mb, 2),
        "deltanet_state_mb": round(deltanet_state_mb, 2),
        "deltanet_rw_mb_per_tok": round(deltanet_rw_mb, 2),
        "prefill_peak_phys_mb": round(prefill_peak_phys_mb, 1),
        "decode_median_ms": round(med_ms, 3),
        "decode_mean_ms": round(statistics.mean(step_ms), 3),
        "decode_p95_ms": round(sorted(step_ms)[int(0.95 * len(step_ms))], 3),
        "decode_max_ms": round(max_ms, 3),
        "decode_median_tok_s": round(1000.0 / med_ms, 2),
        "decode_avg_tok_s": round(decode_steps / max(total_decode_s, 1e-6), 2),
        "decode_min_tok_s": round(1000.0 / max_ms, 2),
        "decode_phys_median_mb": round(phys_med, 1),
        "decode_phys_peak_mb": round(phys_pk, 1),
        "decode_phys_spike_mb": round(phys_pk - phys_med, 1),
        "decode_mlx_active_mb": round(statistics.median(mlx_act), 1),
        "decode_mlx_peak_mb": round(max(mlx_pk), 1),
        "decode_mlx_max_spike_mb": round(max(mlx_sp), 1),
        "cum_kv_read_gb": round(dm_end["cum_kv_read_gb"], 3),
        "cum_kv_evict_gb": round(dm_end["cum_evict_copy_gb"], 3),
        "cum_kv_total_gb": round(dm_end["cum_kv_total_gb"], 3),
        "cum_total_dram_gb": round(cum_total_dram_bytes / (1024**3), 3),
        "avg_dram_gb_per_s": round((cum_total_dram_bytes / (1024**3)) / max(total_decode_s, 1e-6), 1),
        "sample_text": tokenizer.decode(generated_ids[:100]).replace("\n", " ")[:200],
    }
    (out_dir / f"round{round_idx}_{mode}.json").write_text(json.dumps(trial, indent=2))
    print(
        f"  [R{round_idx} | {METHOD_LABELS[mode]:20s}] "
        f"med={trial['decode_median_ms']:5.2f} ms ({trial['decode_median_tok_s']:4.1f} tok/s) | "
        f"max={trial['decode_max_ms']:5.2f} ms ({trial['decode_min_tok_s']:4.1f} floor) | "
        f"phys={trial['decode_phys_median_mb']:6.1f}/{trial['decode_phys_peak_mb']:6.1f} MiB | "
        f"mlx_spike=+{trial['decode_mlx_max_spike_mb']:5.1f} MiB | "
        f"KV={trial['cum_kv_total_gb']:5.1f} GB | TotDRAM={trial['cum_total_dram_gb']:6.1f} GB ({trial['avg_dram_gb_per_s']:5.1f} GB/s)",
        flush=True,
    )
    del stream, model
    gc.collect()
    mx.clear_cache()
    return trial


def _agg_stat(xs: list[float]) -> dict[str, float]:
    n = len(xs)
    mean = statistics.mean(xs)
    sd = statistics.stdev(xs) if n > 1 else 0.0
    t_crit = T_CRIT_95.get(n - 1, 1.96)
    return {
        "mean": round(mean, 3),
        "sd": round(sd, 3),
        "ci95": round(t_crit * sd / math.sqrt(n), 3),
        "min": round(min(xs), 3),
        "max": round(max(xs), 3),
    }


def _paired_stat(base: list[float], cand: list[float]) -> dict[str, float]:
    n = len(base)
    diffs = [c - b for b, c in zip(base, cand)]
    mean_d = statistics.mean(diffs)
    sd_d = statistics.stdev(diffs) if n > 1 else 0.0
    se = sd_d / math.sqrt(n) if n > 1 else 0.0
    t_stat = mean_d / se if se > 0 else 0.0
    p_val = _two_sided_t_pvalue(t_stat, n - 1) if n > 1 else 1.0
    t_crit = T_CRIT_95.get(n - 1, 1.96)
    return {
        "diff": round(mean_d, 3),
        "ci95": round(t_crit * se, 3),
        "t_stat": round(t_stat, 2),
        "p_value": float(f"{p_val:.3e}"),
    }


def _aggregate(out_dir: Path, rounds: int, budget: int, decode_steps: int) -> dict:
    trials_by_mode: dict[str, list[dict]] = {m: [] for m in METHODS}
    for r in range(rounds):
        for m in METHODS:
            trials_by_mode[m].append(json.loads((out_dir / f"round{r}_{m}.json").read_text()))

    # Build averaged per-step trajectories (mean & SD across all R rounds)
    cols = ["step_ms", "tok_per_s", "phys_mb", "mlx_active_mb", "mlx_spike_mb", "kv_evict_mb", "cum_kv_gb", "cum_total_dram_gb"]
    for m in METHODS:
        per_round_rows = []
        for r in range(rounds):
            with (out_dir / f"round{r}_{m}.csv").open() as f:
                per_round_rows.append(list(csv.DictReader(f)))
        avg_rows = []
        for step in range(decode_steps):
            row = {"step": step}
            for col in cols:
                vals = [float(per_round_rows[r][step][col]) for r in range(rounds)]
                row[f"{col}_mean"] = round(statistics.mean(vals), 4)
                row[f"{col}_sd"] = round(statistics.stdev(vals), 4) if rounds > 1 else 0.0
            avg_rows.append(row)
        with (out_dir / f"avg_trajectory_{m}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(avg_rows[0].keys()))
            writer.writeheader()
            writer.writerows(avg_rows)

    metrics = [
        "decode_median_ms",
        "decode_avg_tok_s",
        "decode_median_tok_s",
        "decode_p95_ms",
        "decode_max_ms",
        "decode_min_tok_s",
        "decode_phys_median_mb",
        "decode_phys_peak_mb",
        "decode_phys_spike_mb",
        "decode_mlx_active_mb",
        "decode_mlx_peak_mb",
        "decode_mlx_max_spike_mb",
        "prefill_peak_phys_mb",
        "kv_only_mb",
        "deltanet_state_mb",
        "cum_kv_evict_gb",
        "cum_kv_total_gb",
        "cum_total_dram_gb",
        "avg_dram_gb_per_s",
    ]
    summary = {
        "model": "mlx-community/Qwen3.5-4B-MLX-4bit",
        "with_vision": True,
        "budget": budget,
        "decode_steps": decode_steps,
        "rounds": rounds,
        "methods": METHOD_LABELS,
        "greedy_parity_vs_dynamic": {},
        "stats": {},
        "paired_vs_dynamic": {},
        "trials": trials_by_mode,
    }
    base_text = trials_by_mode["dynamic_bf16"][0]["sample_text"]
    for m in METHODS:
        summary["greedy_parity_vs_dynamic"][m] = all(t["sample_text"] == base_text for t in trials_by_mode[m])
        summary["stats"][m] = {k: _agg_stat([t[k] for t in trials_by_mode[m]]) for k in metrics}
        if m != "dynamic_bf16":
            summary["paired_vs_dynamic"][m] = {
                k: _paired_stat([t[k] for t in trials_by_mode["dynamic_bf16"]], [t[k] for t in trials_by_mode[m]])
                for k in (
                    "decode_median_ms",
                    "decode_avg_tok_s",
                    "decode_max_ms",
                    "decode_phys_peak_mb",
                    "decode_mlx_max_spike_mb",
                    "cum_kv_total_gb",
                    "cum_total_dram_gb",
                    "avg_dram_gb_per_s",
                )
            }

    (out_dir / "summary_stat.json").write_text(json.dumps(summary, indent=2))
    print("\n================ END-TO-END 4B + VISION (16K) | R=%d RANDOMIZED ROUNDS ================" % rounds)
    for m in METHODS:
        st = summary["stats"][m]
        print(
            f"{METHOD_LABELS[m]:20s} | "
            f"med={st['decode_median_ms']['mean']:5.2f}±{st['decode_median_ms']['ci95']:4.2f} ms "
            f"({st['decode_avg_tok_s']['mean']:4.1f}±{st['decode_avg_tok_s']['ci95']:3.1f} avg tok/s) | "
            f"max={st['decode_max_ms']['mean']:5.2f}±{st['decode_max_ms']['ci95']:4.2f} ms | "
            f"phys_pk={st['decode_phys_peak_mb']['mean']:6.1f}±{st['decode_phys_peak_mb']['ci95']:4.1f} MiB | "
            f"spike=+{st['decode_mlx_max_spike_mb']['mean']:5.1f} MiB | "
            f"KV={st['cum_kv_total_gb']['mean']:5.1f} GB | Tot={st['cum_total_dram_gb']['mean']:6.1f} GB"
        )
    print("\n--- Paired Student-t vs Dynamic Sink (BF16) ---")
    for m in ("ring_bf16", "ring_q8", "ring_q4"):
        p = summary["paired_vs_dynamic"][m]
        print(
            f"{METHOD_LABELS[m]:20s} | "
            f"med_ms: {p['decode_median_ms']['diff']:+5.2f}±{p['decode_median_ms']['ci95']:4.2f} (p={p['decode_median_ms']['p_value']:.1e}) | "
            f"max_ms: {p['decode_max_ms']['diff']:+6.2f}±{p['decode_max_ms']['ci95']:4.2f} (p={p['decode_max_ms']['p_value']:.1e}) | "
            f"phys_pk: {p['decode_phys_peak_mb']['diff']:+6.1f}±{p['decode_phys_peak_mb']['ci95']:4.1f} MiB (p={p['decode_phys_peak_mb']['p_value']:.1e})"
        )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--budget", type=int, default=16384)
    ap.add_argument("--decode-steps", type=int, default=512)
    ap.add_argument("--pre-wrap-gap", type=int, default=192)
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    args = ap.parse_args()
    out_dir = Path(args.out_dir).resolve()

    if args.worker:
        _run_worker(args.worker, args.round, args.budget, args.decode_steps, args.pre_wrap_gap, out_dir)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(2026)
    for r in range(args.rounds):
        order = list(METHODS)
        rng.shuffle(order)
        print(f"\n=== Round {r + 1}/{args.rounds} (randomized order: {[METHOD_LABELS[m] for m in order]}) ===", flush=True)
        for m in order:
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                m,
                "--round",
                str(r),
                "--budget",
                str(args.budget),
                "--decode-steps",
                str(args.decode_steps),
                "--pre-wrap-gap",
                str(args.pre_wrap_gap),
                "--out-dir",
                str(out_dir),
            ]
            env = dict(os.environ)
            env["PYTHONPATH"] = str(ROOT)
            subprocess.run(cmd, check=True, env=env)
            time.sleep(2.0)

    _aggregate(out_dir, args.rounds, args.budget, args.decode_steps)


if __name__ == "__main__":
    main()
