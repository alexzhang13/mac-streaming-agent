"""Re-plot polished publication figure from saved 8K/16K/32K streaming trajectory CSVs."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    res_dir = Path("experiments/metal_kernels/results")
    summaries = json.loads((res_dir / "streaming_trajectory_summary.json").read_text())
    s_map = {(s["budget"], s["mode"]): s for s in summaries}

    all_rows: dict[tuple[int, str], list[dict]] = {}
    for budget in [8192, 16384, 32768]:
        with (res_dir / f"streaming_trajectory_{budget // 1024}k.csv").open() as f:
            for row in csv.DictReader(f):
                key = (int(row["budget"]), row["mode"])
                all_rows.setdefault(key, []).append(row)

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
        ("legacy_bf16", "Legacy SinkCache (BF16, copy + re-RoPE)", "#d62728", "-", 1.4),
        ("ring_bf16", "Ring-FA Fixed-KV (BF16, 0-copy pre-alloc)", "#1f77b4", "-", 1.6),
        ("ring_q8", "Ring-FA Fixed-KV (Q8, 1.94× less RAM/DRAM)", "#2ca02c", "-", 1.8),
        ("ring_q4", "Ring-FA Fixed-KV (Q4, 3.56× less RAM/DRAM)", "#9467bd", "--", 1.6),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(15.5, 10.6), sharex="col")
    fig.suptitle(
        "TinyJarvis Fixed-Budget (8K / 16K / 32K) Ring FlashAttention — Continuous Decode & Unified-Memory Traffic\n"
        "8 Full-Attention Layers (Qwen3.5-4B: Hq=16, Hkv=4, D=256, Compact Sink=1,053 tok inside Fixed Budget) on Apple M4 Pro",
        fontsize=12,
        fontweight="bold",
        y=0.985,
    )

    for col, budget in enumerate(budgets):
        b_label = f"{budget // 1024}K ({budget:,} tok)"
        s_leg = s_map[(budget, "legacy_bf16")]
        s_q8 = s_map[(budget, "ring_q8")]
        s_q4 = s_map[(budget, "ring_q4")]

        # Row 0: Per-token 8-layer attention + eviction latency (ms)
        ax0 = axes[0, col]
        for mode, label, color, ls, lw in modes:
            rows = all_rows[(budget, mode)]
            xs = [int(r["step"]) for r in rows]
            ys = [float(r["attn_step_ms"]) for r in rows]
            ax0.plot(xs, ys, label=label if col == 0 else None, color=color, linestyle=ls, linewidth=lw, alpha=0.92)
        ax0.axvline(128, color="#555555", linestyle=":", linewidth=1.0, alpha=0.7)
        ax0.text(
            0.98, 0.94,
            f"Legacy max: {s_leg['max_step_ms']:.1f} ms\n"
            f"Ring Q8 max: {s_q8['max_step_ms']:.1f} ms ({s_leg['max_step_ms']/s_q8['max_step_ms']:.1f}× lower)",
            transform=ax0.transAxes, ha="right", va="top", fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.92),
        )
        ax0.set_title(f"{b_label} — Attention + Eviction Latency")
        if col == 0:
            ax0.set_ylabel("8-Layer Latency (ms / tok)")

        # Row 1: Live Active & Peak Unified-Memory RAM (MiB)
        ax1 = axes[1, col]
        for mode, label, color, ls, lw in modes:
            rows = all_rows[(budget, mode)]
            xs = [int(r["step"]) for r in rows]
            y_act = [float(r["mlx_active_mb"]) for r in rows]
            y_pk = [float(r["mlx_peak_mb"]) for r in rows]
            ax1.plot(xs, y_act, color=color, linestyle=ls, linewidth=lw, alpha=0.95)
            if mode == "legacy_bf16":
                ax1.plot(xs, y_pk, color=color, linestyle="-", linewidth=0.9, alpha=0.55)
            ax1.fill_between(xs, y_act, y_pk, color=color, alpha=0.22)
        ax1.axvline(128, color="#555555", linestyle=":", linewidth=1.0, alpha=0.7)
        ax1.text(
            0.98, 0.94,
            f"Legacy peak: {s_leg['max_peak_mb']:.0f} MiB (+{s_leg['peak_spike_mb']:.0f} spike)\n"
            f"Ring Q8 peak: {s_q8['max_peak_mb']:.0f} MiB (+{s_q8['peak_spike_mb']:.0f})\n"
            f"Ring Q4 peak: {s_q4['max_peak_mb']:.0f} MiB (+{s_q4['peak_spike_mb']:.0f})",
            transform=ax1.transAxes, ha="right", va="top", fontsize=8.1,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.92),
        )
        ax1.set_title(f"{b_label} — Active & Peak KV RAM (Spikes Shown)")
        if col == 0:
            ax1.set_ylabel("Unified Memory KV RAM (MiB)")

        # Row 2: Cumulative Unified-Memory KV Data Movement (GB)
        ax2 = axes[2, col]
        for mode, label, color, ls, lw in modes:
            rows = all_rows[(budget, mode)]
            xs = [int(r["step"]) for r in rows]
            ys = [float(r["cum_dram_gb"]) for r in rows]
            ax2.plot(xs, ys, color=color, linestyle=ls, linewidth=lw, alpha=0.95)
        ax2.axvline(128, color="#555555", linestyle=":", linewidth=1.0, alpha=0.7)
        ax2.text(
            0.03, 0.94,
            f"768-tok DRAM traffic:\n"
            f"Legacy: {s_leg['cum_total_dram_gb']:.1f} GB (evict +{s_leg['cum_evict_copy_gb']:.1f} GB)\n"
            f"Ring Q8: {s_q8['cum_total_dram_gb']:.1f} GB (-{(1 - s_q8['cum_total_dram_gb']/s_leg['cum_total_dram_gb'])*100:.0f}%)\n"
            f"Ring Q4: {s_q4['cum_total_dram_gb']:.1f} GB (-{(1 - s_q4['cum_total_dram_gb']/s_leg['cum_total_dram_gb'])*100:.0f}%)",
            transform=ax2.transAxes, ha="left", va="top", fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.92),
        )
        ax2.set_title(f"{b_label} — Cumulative DRAM ↔ GPU Traffic")
        ax2.set_xlabel("Continuous Decoded Tokens (Wrap Starts at Token 128)")
        if col == 0:
            ax2.set_ylabel("Cumulative KV Traffic (GB)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=2, frameon=True, fontsize=9.5)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])

    out_png = res_dir / "streaming_trajectory_8k_16k_32k.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    fig_dst = Path("wiki/report/figures/fig9_fixed_kv_ring_trajectory.png")
    fig_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_png, fig_dst)
    print(f"Wrote {out_png} and synced {fig_dst}")


if __name__ == "__main__":
    main()
