"""Continuous streaming decode trajectory & Unified-Memory data-movement benchmark (8K, 16K, 32K).

Runs all 8 Qwen3.5-4B full-attention layers (H_q=16, H_kv=4, D=256, NeoX partial RoPE 64)
across a continuous single-token decode stream crossing the fixed KV budget boundary
(starting at BUDGET - 128 and decoding 768 tokens continuously -> 3 full eviction cycles
for Legacy SinkCache vs. continuous O(1) wrapping for pre-allocated RingSinkCache).

Tracks per-token time-series:
  - 8-layer attention + cache update + eviction latency (ms/tok)
  - Live MLX active RAM & per-step peak RAM spikes (MiB) + process physical footprint
  - Exact Unified-Memory KV data movement (reads, writes, eviction copies in MB/tok & cum GB)
  - Hardware Apple Silicon DRAM/DCS memory-controller power (W) via SensorMonitor

Memory-safe: runs each (budget, mode) cleanly and frees arrays before the next configuration
(max ~2.1 GiB momentary peak only during Legacy SinkCache 32K eviction copy spike!).
"""

from __future__ import annotations

import csv
import gc
import json
import os
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlx.core as mx
import mlx.nn as nn

from core.harness.streaming import RingSinkCache, SinkCache
from core.monitor.memory import process_bytes

N_LAYERS = 8
H_Q = 16
H_KV = 4
HEAD_DIM = 256
SCALE = HEAD_DIM**-0.5
KEEP = 1053  # Exact compacted TinyJarvis system prompt + tools sink token count!
PRE_WRAP_HEADROOM = 128
DECODE_STEPS = 768  # Crosses BUDGET at step 128 and triggers 3 legacy 256-tok evictions!


def run_trajectory(budget: int, mode: str, sm=None) -> tuple[list[dict], dict]:
    """Run 8-layer continuous decode trajectory for one `(budget, mode)`."""
    mx.set_cache_limit(64 << 20)
    mx.clear_cache()
    gc.collect()

    rope = nn.RoPE(dims=64, traditional=False, base=1e7)
    start_len = budget - PRE_WRAP_HEADROOM

    # Build 8 full-attention layer caches
    if mode == "legacy_bf16":
        caches = [SinkCache(KEEP, budget, rope) for _ in range(N_LAYERS)]
        # Populate up to start_len cleanly
        k_init = mx.random.normal((1, H_KV, start_len, HEAD_DIM)).astype(mx.bfloat16)
        v_init = mx.random.normal((1, H_KV, start_len, HEAD_DIM)).astype(mx.bfloat16)
        k_init_rot = rope(k_init, offset=0)
        mx.eval(k_init_rot, v_init)
        for c in caches:
            c.keys = mx.zeros((1, H_KV, start_len, HEAD_DIM), dtype=mx.bfloat16)
            c.values = mx.zeros((1, H_KV, start_len, HEAD_DIM), dtype=mx.bfloat16)
            c.keys[...] = k_init_rot
            c.values[...] = v_init
            c.offset = start_len
            mx.eval(c.keys, c.values)
        del k_init, v_init, k_init_rot
    else:
        kv_mode = mode.replace("ring_", "")
        caches = [
            RingSinkCache(
                KEEP,
                budget,
                rope,
                n_kv_heads=H_KV,
                head_dim=HEAD_DIM,
                dtype=mx.bfloat16,
                kv_mode=kv_mode,
                preallocate=True,
            )
            for _ in range(N_LAYERS)
        ]
        # Populate initial start_len tokens in chunks of 512 using zero-copy ring_write
        k_chunk = mx.random.normal((1, H_KV, 512, HEAD_DIM)).astype(mx.bfloat16)
        v_chunk = mx.random.normal((1, H_KV, 512, HEAD_DIM)).astype(mx.bfloat16)
        mx.eval(k_chunk, v_chunk)
        rem = start_len
        while rem > 0:
            n = min(512, rem)
            kc = k_chunk[:, :, :n, :]
            vc = v_chunk[:, :, :n, :]
            for c in caches:
                c.append_unrotated(kc, vc)
            mx.eval([c.last_write_dep for c in caches if c.last_write_dep is not None])
            for c in caches:
                c.last_write_dep = None
            rem -= n
        del k_chunk, v_chunk

    # Reset data-movement counters after initial warmup fill
    for c in caches:
        c.total_read_bytes = c.total_write_bytes = c.total_evict_bytes = 0
        c.last_read_bytes = c.last_write_bytes = c.last_evict_bytes = 0

    q_raw = mx.random.normal((1, H_Q, 1, HEAD_DIM)).astype(mx.bfloat16)
    k_one = mx.random.normal((1, H_KV, 1, HEAD_DIM)).astype(mx.bfloat16)
    v_one = mx.random.normal((1, H_KV, 1, HEAD_DIM)).astype(mx.bfloat16)
    mx.eval(q_raw, k_one, v_one)
    mx.clear_cache()

    # Warmup 4 decode iterations on scratch copy? No — compile Metal kernels once at step 0
    # by running 2 dry-run calls on a dummy state so JIT compile doesn't distort step 0!
    if mode.startswith("ring_"):
        q_w = rope(q_raw, offset=start_len - 1)
        out_w = caches[0].attend(q_w, scale=SCALE)
        mx.eval(out_w)
        caches[0].total_read_bytes = 0
        del q_w, out_w
    else:
        q_w = rope(q_raw, offset=start_len - 1)
        out_w = mx.fast.scaled_dot_product_attention(q_w, caches[0].keys, caches[0].values, scale=SCALE)
        mx.eval(out_w)
        del q_w, out_w

    mx.clear_cache()
    rows: list[dict] = []
    cum_read_b = 0
    cum_write_b = 0
    cum_evict_b = 0
    t_stream0 = time.perf_counter()
    last_dram_w = None

    for step in range(DECODE_STEPS):
        mx.reset_peak_memory()
        if sm is not None and (step % 32 == 0):
            try:
                last_dram_w = sm.sample().mem_bw_power_w
            except Exception:
                pass

        t0 = time.perf_counter()
        outs = []
        evicted_step = False
        for c in caches:
            before_off = c.offset
            c.evict_for_space(1)
            if c.offset < before_off:
                evicted_step = True
            q_rot = rope(q_raw, offset=c.offset)
            if mode == "legacy_bf16":
                k_rot = rope(k_one, offset=c.offset)
                ks, vs = c.update_and_fetch(k_rot, v_one)
                outs.append(mx.fast.scaled_dot_product_attention(q_rot, ks, vs, scale=SCALE))
            else:
                c.append_unrotated(k_one, v_one)
                outs.append(c.attend(q_rot, scale=SCALE))
        mx.eval(outs, [c.state for c in caches])
        step_ms = (time.perf_counter() - t0) * 1000.0

        # Clear last_write_dep references after eval
        for c in caches:
            if isinstance(c, RingSinkCache):
                c.last_write_dep = None

        read_b = sum(c.last_read_bytes for c in caches)
        write_b = sum(c.last_write_bytes for c in caches)
        evict_b = sum(c.last_evict_bytes for c in caches)
        cum_read_b += read_b
        cum_write_b += write_b
        cum_evict_b += evict_b

        active_mb = mx.get_active_memory() / (1024**2)
        peak_mb = mx.get_peak_memory() / (1024**2)
        fp_mb = process_bytes() / (1024**2)
        step_dram_mb = (read_b + write_b + evict_b) / (1024**2)

        rows.append({
            "budget": budget,
            "mode": mode,
            "step": step,
            "elapsed_s": round(time.perf_counter() - t_stream0, 4),
            "context_len": caches[0].offset,
            "is_eviction": int(evicted_step),
            "attn_step_ms": round(step_ms, 3),
            "kv_cache_mb": round(sum(c.nbytes for c in caches) / (1024**2), 2),
            "mlx_active_mb": round(active_mb, 2),
            "mlx_peak_mb": round(peak_mb, 2),
            "proc_footprint_mb": round(fp_mb, 2),
            "kv_read_mb": round(read_b / (1024**2), 3),
            "kv_write_mb": round(write_b / (1024**2), 4),
            "evict_copy_mb": round(evict_b / (1024**2), 3),
            "step_dram_mb": round(step_dram_mb, 3),
            "cum_dram_gb": round((cum_read_b + cum_write_b + cum_evict_b) / (1024**3), 4),
            "mem_bw_power_w": round(last_dram_w, 3) if last_dram_w is not None else "",
        })

    step_times = [r["attn_step_ms"] for r in rows[10:]]
    evict_times = [r["attn_step_ms"] for r in rows if r["is_eviction"]]
    summary = {
        "budget": budget,
        "mode": mode,
        "kv_cache_mb": rows[-1]["kv_cache_mb"],
        "median_step_ms": round(statistics.median(step_times), 3),
        "p99_step_ms": round(sorted(step_times)[int(0.99 * len(step_times))], 3),
        "max_step_ms": round(max(step_times), 3),
        "evict_stall_ms": round(statistics.median(evict_times), 2) if evict_times else 0.0,
        "steady_active_mb": round(statistics.median([r["mlx_active_mb"] for r in rows[10:]]), 1),
        "max_peak_mb": round(max(r["mlx_peak_mb"] for r in rows), 1),
        "peak_spike_mb": round(max(r["mlx_peak_mb"] - r["mlx_active_mb"] for r in rows), 1),
        "cum_kv_read_gb": round(cum_read_b / (1024**3), 3),
        "cum_evict_copy_gb": round(cum_evict_b / (1024**3), 3),
        "cum_total_dram_gb": round((cum_read_b + cum_write_b + cum_evict_b) / (1024**3), 3),
        "avg_dram_mb_per_tok": round((cum_read_b + cum_write_b + cum_evict_b) / DECODE_STEPS / (1024**2), 2),
    }

    del caches, q_raw, k_one, v_one, outs
    mx.clear_cache()
    gc.collect()
    return rows, summary


def make_plot(all_rows: dict[tuple[int, str], list[dict]], summaries: list[dict], out_png: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    budgets = [8192, 16384, 32768]
    modes = [
        ("legacy_bf16", "Legacy SinkCache (BF16, copy+re-RoPE)", "#d62728", "-", 1.4),
        ("ring_bf16", "Ring-FA Fixed-KV (BF16, 0-copy)", "#1f77b4", "-", 1.6),
        ("ring_q8", "Ring-FA Fixed-KV (Q8, 1.94× smaller)", "#2ca02c", "-", 1.8),
        ("ring_q4", "Ring-FA Fixed-KV (Q4, 3.56× smaller)", "#9467bd", "--", 1.6),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(15.5, 10.5), sharex="col")
    fig.suptitle(
        "TinyJarvis Fixed-Budget (8K / 16K / 32K) Ring FlashAttention — Continuous Decode Stream & Unified-Memory Traffic\n"
        "8 Full-Attention Layers (Qwen3.5-4B Geometry: Hq=16, Hkv=4, D=256, Compact Sink=1,053 tok inside Fixed Budget) on Apple M4 Pro",
        fontsize=12,
        fontweight="bold",
        y=0.985,
    )

    for col, budget in enumerate(budgets):
        b_label = f"{budget // 1024}K ({budget:,} tok)"

        # Row 0: Per-token 8-layer attention + eviction latency (ms)
        ax0 = axes[0, col]
        for mode, label, color, ls, lw in modes:
            rows = all_rows[(budget, mode)]
            xs = [r["step"] for r in rows]
            ys = [r["attn_step_ms"] for r in rows]
            ax0.plot(xs, ys, label=label if col == 0 else None, color=color, linestyle=ls, linewidth=lw, alpha=0.9)
        ax0.axvline(PRE_WRAP_HEADROOM, color="#555555", linestyle=":", linewidth=1.0, alpha=0.7)
        ax0.set_title(f"{b_label} — Attention + Eviction Latency")
        if col == 0:
            ax0.set_ylabel("8-Layer Latency (ms / tok)")

        # Row 1: Live Active vs Peak MLX RAM (MiB)
        ax1 = axes[1, col]
        for mode, label, color, ls, lw in modes:
            rows = all_rows[(budget, mode)]
            xs = [r["step"] for r in rows]
            y_act = [r["mlx_active_mb"] for r in rows]
            y_pk = [r["mlx_peak_mb"] for r in rows]
            ax1.plot(xs, y_act, color=color, linestyle=ls, linewidth=lw, alpha=0.95)
            ax1.fill_between(xs, y_act, y_pk, color=color, alpha=0.18)
        ax1.axvline(PRE_WRAP_HEADROOM, color="#555555", linestyle=":", linewidth=1.0, alpha=0.7)
        ax1.set_title(f"{b_label} — Active & Peak KV RAM (Shaded = Spike)")
        if col == 0:
            ax1.set_ylabel("Unified Memory KV RAM (MiB)")

        # Row 2: Cumulative Unified-Memory KV Data Movement (GB)
        ax2 = axes[2, col]
        for mode, label, color, ls, lw in modes:
            rows = all_rows[(budget, mode)]
            xs = [r["step"] for r in rows]
            ys = [r["cum_dram_gb"] for r in rows]
            ax2.plot(xs, ys, color=color, linestyle=ls, linewidth=lw, alpha=0.95)
        ax2.axvline(PRE_WRAP_HEADROOM, color="#555555", linestyle=":", linewidth=1.0, alpha=0.7)
        ax2.set_title(f"{b_label} — Cumulative DRAM ↔ GPU Traffic")
        ax2.set_xlabel("Continuous Decoded Tokens (Wrap Starts at Token 128)")
        if col == 0:
            ax2.set_ylabel("Cumulative KV Traffic (GB)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=2, frameon=True, fontsize=9.5)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main():
    out_dir = Path("experiments/metal_kernels/results")
    out_dir.mkdir(parents=True, exist_ok=True)

    sm = None
    try:
        from core.monitor.sensors import SensorMonitor
        sm = SensorMonitor()
        sm.sample()
    except Exception:
        sm = None

    all_rows: dict[tuple[int, str], list[dict]] = {}
    summaries: list[dict] = []

    for budget in [8192, 16384, 32768]:
        print(f"\n================ STREAMING TRAJECTORY | BUDGET = {budget} ================")
        csv_rows: list[dict] = []
        for mode in ["legacy_bf16", "ring_bf16", "ring_q8", "ring_q4"]:
            rows, s = run_trajectory(budget, mode, sm=sm)
            all_rows[(budget, mode)] = rows
            csv_rows.extend(rows)
            summaries.append(s)
            print(
                f"  [{mode:11s}] med={s['median_step_ms']:5.2f} ms | p99={s['p99_step_ms']:5.2f} ms | "
                f"max={s['max_step_ms']:6.2f} ms | kv={s['kv_cache_mb']:6.1f} MiB | "
                f"peak_spike=+{s['peak_spike_mb']:6.1f} MiB | cum_DRAM={s['cum_total_dram_gb']:6.2f} GB "
                f"(evict_copy={s['cum_evict_copy_gb']:.2f} GB)"
            )
        csv_path = out_dir / f"streaming_trajectory_{budget // 1024}k.csv"
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    if sm is not None:
        sm.close()

    (out_dir / "streaming_trajectory_summary.json").write_text(json.dumps(summaries, indent=2))
    out_png = out_dir / "streaming_trajectory_8k_16k_32k.png"
    make_plot(all_rows, summaries, out_png)
    print(f"\nSaved trajectory CSVs, summary JSON, and plot to {out_png}")


if __name__ == "__main__":
    main()
