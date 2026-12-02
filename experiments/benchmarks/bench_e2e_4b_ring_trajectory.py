"""End-to-end Qwen3.5-4B-MLX-4bit + Vision Tower continuous decode trajectory benchmark.

Compares Legacy `SinkCache` (BF16, copy + re-RoPE) against our pre-allocated fixed-16K
`RingSinkCache` + compile-time specialized Metal Ring FlashAttention (`ring_bf16`, `ring_q8`,
and optional `ring_q4`) on the full 4B model with `Qwen35VisionTower` kept resident.

Each mode runs in its own fresh subprocess sequentially (never >1 model resident at once),
respecting the 256 MiB MLX buffer-cache cap and a hard 6.5 GiB process-footprint safety guard.

Tracks at every continuous decoded token (crossing the 16K eviction boundary twice):
  - Per-token decode latency (ms/tok) and decode speed (tok/s)
  - Total process RAM (`ri_phys_footprint`, Activity Monitor Memory), MLX active RAM,
    and per-step MLX peak allocation spikes
  - Unified-Memory (`DRAM <-> GPU`) data movement per token and cumulative:
      * 4-bit LLM weights streamed per decode step
      * 24-layer Gated DeltaNet recurrent state (read + write)
      * 8-layer full-attention KV cache (read + write + eviction copy)

Usage:
    PYTHONPATH=. uv run python experiments/benchmarks/bench_e2e_4b_ring_trajectory.py
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "experiments" / "benchmarks" / "results" / "e2e_4b_16k"
SAMPLE_IMAGE = ROOT / "experiments" / "benchmarks" / "figures" / "fig_bench5_oolong_256k.png"
SAFETY_PHYS_LIMIT_MB = 6500.0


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


def _deltanet_state_rw_bytes(cache) -> int:
    """Exact bytes read + written across all non-KV (Gated DeltaNet) recurrent caches per decode step."""
    from core.harness.streaming import SinkCache

    state_bytes = 0
    for c in cache:
        if isinstance(c, SinkCache):
            continue
        st = getattr(c, "state", None)
        if isinstance(st, (list, tuple)):
            for arr in st:
                if arr is not None and hasattr(arr, "nbytes"):
                    state_bytes += int(arr.nbytes)
    # Each decode token reads the recurrent state and writes the updated recurrent state
    return 2 * state_bytes


def _build_activity_chunk(idx: int) -> str:
    return (
        f"[TICK {idx:04d} | 14:{idx % 60:02d}] Active app: Cursor — editing `core/harness/ring_attention.py`.\n"
        f"Terminal output: pytest tests/test_streaming.py passed (15/15); M4 Pro GPU power 0.8 W, "
        f"memory free 51%, swap delta 0.0 MB/s. Notes: Qwen3.5-4B uses 8 full-attention layers "
        f"(H_q=16, H_kv=4, D=256, partial RoPE 64 dims, theta=1e7) and 24 Gated DeltaNet recurrent "
        f"layers. Keeping vision tower resident (+583 MiB) allows multimodal screen understanding "
        f"while pre-allocated RingSinkCache eliminates eviction copies and transient peak allocations.\n"
    )


def _run_worker(mode: str, budget: int, decode_steps: int, pre_wrap_gap: int, out_dir: Path) -> dict:
    import mlx.core as mx
    from mlx_lm.sample_utils import make_sampler

    from core.agent.tools import tools_for
    from core.harness.streaming import StreamingLLM
    from core.monitor.memory import process_bytes
    from core.runtime.loading import DEFAULT_MODEL, load_model

    out_dir.mkdir(parents=True, exist_ok=True)
    use_ring = mode != "legacy_bf16"
    kv_mode = "bf16" if mode in ("legacy_bf16", "ring_bf16") else mode.split("_", 1)[1]

    phys_start_mb = process_bytes() / (1024**2)
    t_load0 = time.perf_counter()
    model, tokenizer = load_model(DEFAULT_MODEL, with_vision=True)
    mx.synchronize()
    load_s = time.perf_counter() - t_load0
    phys_after_load_mb = process_bytes() / (1024**2)

    llm_weight_bytes = _parameter_bytes(model.language_model)
    vision_weight_bytes = _parameter_bytes(model.vision_tower)
    weights_read_mb = llm_weight_bytes / (1024**2)

    # Real compact TinyJarvis system prompt + memory layout + vision-enabled tool schemas
    sys_prompt = (
        (ROOT / "core" / "prompts" / "agent.md").read_text().strip()
        + "\n\n"
        + (ROOT / "core" / "prompts" / "memory_layout.md").read_text().strip()
    )
    tools = tools_for(with_vision=True)

    stream = StreamingLLM(
        model,
        tokenizer,
        system_prompt=sys_prompt,
        budget=budget,
        sampler=make_sampler(temp=0.0),
        tools=tools,
        kv_mode=kv_mode,
        use_ring=use_ring,
    )
    mx.synchronize()
    phys_after_init_mb = process_bytes() / (1024**2)
    sink_tokens = len(stream.sink)

    # 1) Feed 1 real image via the vision tower so vision + multimodal splice is genuinely exercised
    t_prefill0 = time.perf_counter()
    mx.reset_peak_memory()
    if SAMPLE_IMAGE.exists():
        stream.feed(
            "Initial desktop capture: reviewing TinyJarvis benchmark figure and kernel latency.",
            images=[str(SAMPLE_IMAGE)],
        )
    else:
        import numpy as np

        synth = np.full((384, 640, 3), 48, dtype=np.uint8)
        stream.feed(
            "Initial desktop capture: reviewing TinyJarvis benchmark figure and kernel latency.",
            images=[synth],
        )
    mx.synchronize()

    # 2) Fill stream cleanly up to `budget - pre_wrap_gap` (128 tokens shy of wrap)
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
            # Fine-grained exact top-up to land right at `target_offset`
            filler = "log " * max(1, remaining // 2)
            # Feed exact token count directly via stream._run so offset lands at target_offset
            toks = stream.pending + stream._encode(filler)
            toks = toks[:remaining]
            if not toks:
                break
            stream.pending = []
            stream._feed(toks)
            break
        cur_phys = process_bytes() / (1024**2)
        if cur_phys > prefill_peak_phys_mb:
            prefill_peak_phys_mb = cur_phys
        if cur_phys > SAFETY_PHYS_LIMIT_MB:
            raise RuntimeError(f"Safety abort during prefill: phys_footprint={cur_phys:.1f} MiB")

    # Open an assistant turn ready for continuous decode right at `target_offset`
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
    prefill_peak_mlx_mb = mx.get_peak_memory() / (1024**2)
    prefill_peak_phys_mb = max(prefill_peak_phys_mb, process_bytes() / (1024**2))

    # Measure exact DeltaNet state read+write bytes now that recurrent caches are populated
    deltanet_rw_mb = _deltanet_state_rw_bytes(stream.cache) / (1024**2)

    # Reset KV data-movement counters right before continuous decode measurement begins
    for w in stream.windows:
        w.total_read_bytes = 0
        w.total_write_bytes = 0
        w.total_evict_bytes = 0
        w.last_read_bytes = 0
        w.last_write_bytes = 0
        w.last_evict_bytes = 0

    eos_ids = set(tokenizer.eos_token_ids)
    # Warm 3 decode steps (compiles Metal kernels if not already cached)
    next_tok = int(mx.argmax(logits, axis=-1).item())
    for _ in range(3):
        if next_tok in eos_ids:
            next_tok = int(stream._encode(" ")[0])
        logits = stream._feed([next_tok])
        mx.eval(logits)
        next_tok = int(mx.argmax(logits, axis=-1).item())
    mx.synchronize()

    # Re-zero cumulative counters after 3-token Metal warmup
    for w in stream.windows:
        w.total_read_bytes = 0
        w.total_write_bytes = 0
        w.total_evict_bytes = 0

    decode_start_offset = int(stream.windows[0].offset)
    rows: list[dict] = []
    generated_ids: list[int] = []
    cum_total_dram_bytes = 0.0
    t_decode0 = time.perf_counter()

    for step in range(decode_steps):
        if next_tok in eos_ids:
            # Continue seamlessly if the model hits EOS so all modes run identical 512 decode steps
            next_tok = int(stream._encode("\n")[0])

        mx.reset_peak_memory()
        t0 = time.perf_counter()
        logits = stream._feed([next_tok])
        # Greedy argmax included inside step eval (matches real decode loop)
        nxt = mx.argmax(logits, axis=-1)
        mx.eval(nxt)
        mx.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        next_tok = int(nxt.item())
        generated_ids.append(next_tok)

        phys_mb = process_bytes() / (1024**2)
        if phys_mb > SAFETY_PHYS_LIMIT_MB:
            raise RuntimeError(f"Safety abort at decode step {step}: phys_footprint={phys_mb:.1f} MiB")

        mlx_active_mb = mx.get_active_memory() / (1024**2)
        mlx_step_peak_mb = mx.get_peak_memory() / (1024**2)
        dm = stream.data_movement_stats()

        kv_step_mb = dm["last_kv_read_mb"] + dm["last_kv_write_mb"] + dm["last_evict_copy_mb"]
        total_dram_step_mb = weights_read_mb + deltanet_rw_mb + kv_step_mb
        cum_total_dram_bytes += total_dram_step_mb * (1024**2)

        rows.append(
            {
                "step": step,
                "cache_offset": int(stream.windows[0].offset),
                "fed_tokens": int(stream.fed),
                "elapsed_s": round(time.perf_counter() - t_decode0, 4),
                "step_ms": round(dt_ms, 3),
                "tok_per_s": round(1000.0 / max(dt_ms, 1e-6), 2),
                "phys_mb": round(phys_mb, 2),
                "mlx_active_mb": round(mlx_active_mb, 2),
                "mlx_step_peak_mb": round(mlx_step_peak_mb, 2),
                "kv_active_mb": round(dm["kv_cache_mb"], 2),
                "kv_read_mb": round(dm["last_kv_read_mb"], 3),
                "kv_write_mb": round(dm["last_kv_write_mb"], 4),
                "kv_evict_mb": round(dm["last_evict_copy_mb"], 3),
                "weights_read_mb": round(weights_read_mb, 2),
                "deltanet_rw_mb": round(deltanet_rw_mb, 2),
                "total_dram_step_mb": round(total_dram_step_mb, 2),
                "cum_kv_gb": round(dm["cum_kv_total_gb"], 4),
                "cum_total_dram_gb": round(cum_total_dram_bytes / (1024**3), 4),
            }
        )

    csv_path = out_dir / f"trajectory_{mode}.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    step_ms = [r["step_ms"] for r in rows]
    phys_vals = [r["phys_mb"] for r in rows]
    mlx_act_vals = [r["mlx_active_mb"] for r in rows]
    mlx_peak_vals = [r["mlx_step_peak_mb"] for r in rows]
    total_decode_s = sum(step_ms) / 1000.0
    dm_end = stream.data_movement_stats()
    sample_text = tokenizer.decode(generated_ids[:120]).replace("\n", " ")[:240]

    summary = {
        "mode": mode,
        "budget": budget,
        "sink_tokens": sink_tokens,
        "decode_start_offset": decode_start_offset,
        "decode_steps": decode_steps,
        "load_s": round(load_s, 2),
        "prefill_s": round(prefill_s, 2),
        "llm_weights_mb": round(weights_read_mb, 2),
        "vision_weights_mb": round(vision_weight_bytes / (1024**2), 2),
        "deltanet_rw_mb_per_tok": round(deltanet_rw_mb, 2),
        "phys_start_mb": round(phys_start_mb, 1),
        "phys_after_load_mb": round(phys_after_load_mb, 1),
        "phys_after_init_mb": round(phys_after_init_mb, 1),
        "prefill_peak_phys_mb": round(prefill_peak_phys_mb, 1),
        "prefill_peak_mlx_mb": round(prefill_peak_mlx_mb, 1),
        "decode_median_ms": round(statistics.median(step_ms), 2),
        "decode_p95_ms": round(sorted(step_ms)[int(0.95 * len(step_ms))], 2),
        "decode_max_ms": round(max(step_ms), 2),
        "decode_avg_tok_s": round(decode_steps / max(total_decode_s, 1e-6), 2),
        "decode_median_tok_s": round(1000.0 / statistics.median(step_ms), 2),
        "decode_phys_median_mb": round(statistics.median(phys_vals), 1),
        "decode_phys_peak_mb": round(max(phys_vals), 1),
        "decode_mlx_active_median_mb": round(statistics.median(mlx_act_vals), 1),
        "decode_mlx_peak_mb": round(max(mlx_peak_vals), 1),
        "decode_mlx_max_spike_mb": round(max(p - a for p, a in zip(mlx_peak_vals, mlx_act_vals)), 1),
        "kv_active_mb": round(dm_end["kv_cache_mb"], 2),
        "cum_kv_read_gb": round(dm_end["cum_kv_read_gb"], 3),
        "cum_kv_evict_gb": round(dm_end["cum_evict_copy_gb"], 3),
        "cum_kv_total_gb": round(dm_end["cum_kv_total_gb"], 3),
        "cum_total_dram_gb": round(cum_total_dram_bytes / (1024**3), 3),
        "avg_dram_gb_per_s": round((cum_total_dram_bytes / (1024**3)) / max(total_decode_s, 1e-6), 1),
        "sample_text": sample_text,
        "csv": str(csv_path.relative_to(ROOT)),
    }

    (out_dir / f"summary_{mode}.json").write_text(json.dumps(summary, indent=2))
    print(
        f"[{mode:11s}] med={summary['decode_median_ms']:5.2f} ms ({summary['decode_median_tok_s']:4.1f} tok/s) | "
        f"max={summary['decode_max_ms']:6.2f} ms | "
        f"phys med/peak={summary['decode_phys_median_mb']:6.1f}/{summary['decode_phys_peak_mb']:6.1f} MiB | "
        f"mlx spike=+{summary['decode_mlx_max_spike_mb']:5.1f} MiB | "
        f"KV={summary['kv_active_mb']:5.1f} MiB | "
        f"DRAM KV/Total={summary['cum_kv_total_gb']:6.1f}/{summary['cum_total_dram_gb']:7.1f} GB "
        f"({summary['avg_dram_gb_per_s']:5.1f} GB/s)",
        flush=True,
    )
    del stream, model
    gc.collect()
    mx.clear_cache()
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default=None, help="Run a single mode in-process")
    ap.add_argument("--budget", type=int, default=16384)
    ap.add_argument("--decode-steps", type=int, default=512)
    ap.add_argument("--pre-wrap-gap", type=int, default=192)
    ap.add_argument("--modes", nargs="+", default=["legacy_bf16", "ring_bf16", "ring_q8"])
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    args = ap.parse_args()
    out_dir = Path(args.out_dir).resolve()

    if args.worker:
        _run_worker(args.worker, args.budget, args.decode_steps, args.pre_wrap_gap, out_dir)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for mode in args.modes:
        print(f"\n=== Launching isolated subprocess for mode={mode} (budget={args.budget}, steps={args.decode_steps}) ===", flush=True)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            mode,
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
        summaries[mode] = json.loads((out_dir / f"summary_{mode}.json").read_text())
        # Brief pause so macOS reclaims wired/unified GPU memory cleanly before the next process
        time.sleep(2.0)

    out = {
        "model": "mlx-community/Qwen3.5-4B-MLX-4bit",
        "with_vision": True,
        "budget": args.budget,
        "decode_steps": args.decode_steps,
        "results": summaries,
    }
    (out_dir / "summary.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved combined summary to {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
