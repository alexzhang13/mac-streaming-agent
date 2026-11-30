"""Plot end-to-end Qwen3.5-4B + Vision Tower 16K continuous decode trajectories.

Reads saved CSVs from `experiments/benchmarks/results/e2e_4b_16k/` and writes:
  - `experiments/benchmarks/results/e2e_4b_16k/e2e_4b_16k_trajectory.png`
  - `wiki/report/figures/fig10_e2e_4b_vision_16k_trajectory.png`
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
IN_DIR = ROOT / "experiments" / "benchmarks" / "results" / "e2e_4b_16k"
OUT_PNG = IN_DIR / "e2e_4b_16k_trajectory.png"
REPORT_PNG = ROOT / "wiki" / "report" / "figures" / "fig10_e2e_4b_vision_16k_trajectory.png"

MODES = [
    ("legacy_bf16", "Legacy SinkCache (BF16, copy + re-RoPE)", "#d62728", "-", 1.8),
    ("ring_bf16", "Ring-FA Fixed-16K (BF16, 0-copy pre-alloc)", "#1f77b4", "-", 1.7),
    ("ring_q8", "Ring-FA Fixed-16K (Q8, exact greedy match)", "#2ca02c", "-", 2.0),
    ("ring_q4", "Ring-FA Fixed-16K (Q4, min RAM & DRAM)", "#9467bd", "--", 1.5),
]


def load_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def main():
    summary = json.loads((IN_DIR / "summary.json").read_text())
    data = {m: load_csv(IN_DIR / f"trajectory_{m}.csv") for m, *_ in MODES}

    # Find exact eviction token indices from legacy_bf16 (where kv_evict_mb > 0)
    evict_steps = data["legacy_bf16"]["step"][data["legacy_bf16"]["kv_evict_mb"] > 0]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), dpi=180)
    ax_lat, ax_ram = axes[0]
    ax_spike, ax_dram = axes[1]

    # 1) Top-left: Per-Token Decode Latency (ms/tok) + secondary tok/s sense
    for m, label, color, ls, lw in MODES:
        d = data[m]
        ax_lat.plot(d["step"], d["step_ms"], label=label, color=color, linestyle=ls, linewidth=lw, alpha=0.92)
    for es in evict_steps:
        ax_lat.axvline(es, color="#888888", linestyle=":", linewidth=1.0, alpha=0.75)
    ax_lat.set_title("A. Continuous Decode Latency (16K Context, Full 4B + Vision)", fontsize=10.5, fontweight="bold")
    ax_lat.set_xlabel("Continuous Decoded Tokens", fontsize=9.5)
    ax_lat.set_ylabel("Per-Token Latency (ms / tok)", fontsize=9.5)
    ax_lat.set_ylim(10, 56)
    ax_lat.grid(True, alpha=0.25)
    res = summary["results"]
    ax_lat.text(
        0.98,
        0.95,
        f"Legacy: med {res['legacy_bf16']['decode_median_ms']:.1f} ms ({res['legacy_bf16']['decode_median_tok_s']:.0f} tok/s), max {res['legacy_bf16']['decode_max_ms']:.1f} ms\n"
        f"Ring Q8: med {res['ring_q8']['decode_median_ms']:.1f} ms ({res['ring_q8']['decode_median_tok_s']:.0f} tok/s), max {res['ring_q8']['decode_max_ms']:.1f} ms (2.15× lower tail)",
        transform=ax_lat.transAxes,
        ha="right",
        va="top",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.94),
    )

    # 2) Top-right: Total Process RAM (ri_phys_footprint, Activity Monitor Memory)
    for m, label, color, ls, lw in MODES:
        d = data[m]
        ax_ram.plot(d["step"], d["phys_mb"], label=label, color=color, linestyle=ls, linewidth=lw, alpha=0.92)
    for es in evict_steps:
        ax_ram.axvline(es, color="#888888", linestyle=":", linewidth=1.0, alpha=0.75)
    ax_ram.set_title("B. Total Process RAM (macOS ri_phys_footprint, Vision Resident)", fontsize=10.5, fontweight="bold")
    ax_ram.set_xlabel("Continuous Decoded Tokens", fontsize=9.5)
    ax_ram.set_ylabel("Total Process Footprint (MiB)", fontsize=9.5)
    ax_ram.set_ylim(3550, 4750)
    ax_ram.grid(True, alpha=0.25)
    ax_ram.text(
        0.98,
        0.95,
        f"Legacy: {res['legacy_bf16']['decode_phys_median_mb']:.0f} MiB med / {res['legacy_bf16']['decode_phys_peak_mb']:.0f} MiB peak\n"
        f"Ring Q8: {res['ring_q8']['decode_phys_median_mb']:.0f} MiB med / {res['ring_q8']['decode_phys_peak_mb']:.0f} MiB peak (−751 MiB peak)\n"
        f"Ring Q4: {res['ring_q4']['decode_phys_median_mb']:.0f} MiB med / {res['ring_q4']['decode_phys_peak_mb']:.0f} MiB peak (−791 MiB peak)",
        transform=ax_ram.transAxes,
        ha="right",
        va="top",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.94),
    )

    # 3) Bottom-left: Per-Step Transient MLX Allocation Spike (step_peak - active)
    for m, label, color, ls, lw in MODES:
        d = data[m]
        spike = np.maximum(0.0, d["mlx_step_peak_mb"] - d["mlx_active_mb"])
        ax_spike.plot(d["step"], spike, label=label, color=color, linestyle=ls, linewidth=lw, alpha=0.92)
    for es in evict_steps:
        ax_spike.axvline(es, color="#888888", linestyle=":", linewidth=1.0, alpha=0.75)
    ax_spike.set_title("C. Per-Token Transient GPU/Unified-RAM Allocation Spike", fontsize=10.5, fontweight="bold")
    ax_spike.set_xlabel("Continuous Decoded Tokens (Dotted Lines = 16K Eviction Boundaries)", fontsize=9.5)
    ax_spike.set_ylabel("Step Peak − Active MLX RAM (MiB)", fontsize=9.5)
    ax_spike.set_ylim(0, 560)
    ax_spike.grid(True, alpha=0.25)
    ax_spike.text(
        0.98,
        0.95,
        f"Legacy eviction spike: +{res['legacy_bf16']['decode_mlx_max_spike_mb']:.1f} MiB\n"
        f"Ring BF16 max spike: +{res['ring_bf16']['decode_mlx_max_spike_mb']:.1f} MiB (13.7× smaller)\n"
        f"Ring Q8 max spike: +{res['ring_q8']['decode_mlx_max_spike_mb']:.1f} MiB (13.7× smaller)",
        transform=ax_spike.transAxes,
        ha="right",
        va="top",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.94),
    )

    # 4) Bottom-right: Cumulative Unified-Memory Data Movement (Total DRAM & KV Breakdown)
    # Plot KV DRAM traffic on primary axis (solid) and show full Weights+KV totals clearly
    for m, label, color, ls, lw in MODES:
        d = data[m]
        ax_dram.plot(d["step"], d["cum_kv_gb"], label=label, color=color, linestyle=ls, linewidth=lw + 0.3, alpha=0.95)
    for es in evict_steps:
        ax_dram.axvline(es, color="#888888", linestyle=":", linewidth=1.0, alpha=0.75)
    ax_dram.set_title("D. Cumulative KV Cache Unified-Memory Traffic (DRAM ↔ GPU)", fontsize=10.5, fontweight="bold")
    ax_dram.set_xlabel("Continuous Decoded Tokens", fontsize=9.5)
    ax_dram.set_ylabel("Cumulative KV Traffic (GB)", fontsize=9.5)
    ax_dram.set_ylim(0, 295)
    ax_dram.grid(True, alpha=0.25)
    ax_dram.text(
        0.02,
        0.95,
        "512-tok KV DRAM / Total DRAM (incl. 2.20 GiB/tok weights):\n"
        f"Legacy: {res['legacy_bf16']['cum_kv_total_gb']:.1f} GB KV (+{res['legacy_bf16']['cum_kv_evict_gb']:.1f} evict) | {res['legacy_bf16']['cum_total_dram_gb']:.0f} GB total ({res['legacy_bf16']['avg_dram_gb_per_s']:.0f} GB/s)\n"
        f"Ring Q8: {res['ring_q8']['cum_kv_total_gb']:.1f} GB KV (−48.7%, 0 evict) | {res['ring_q8']['cum_total_dram_gb']:.0f} GB total ({res['ring_q8']['avg_dram_gb_per_s']:.0f} GB/s)\n"
        f"Ring Q4: {res['ring_q4']['cum_kv_total_gb']:.1f} GB KV (−72.0%, 0 evict) | {res['ring_q4']['cum_total_dram_gb']:.0f} GB total ({res['ring_q4']['avg_dram_gb_per_s']:.0f} GB/s)",
        transform=ax_dram.transAxes,
        ha="left",
        va="top",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.94),
    )

    handles, labels = ax_lat.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=2,
        frameon=True,
        fontsize=9.2,
    )
    fig.suptitle(
        "End-to-End Qwen3.5-4B (4-bit) + Vision Tower (+636 MiB Resident) — 16K Continuous Decode on Apple M4 Pro\n"
        "Total/Peak RAM, Transient Allocation Spikes, Tail Latency, and Unified-Memory Data Movement Across 2 Wrap Cycles",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.885])
    fig.savefig(OUT_PNG, dpi=180)
    REPORT_PNG.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT_PNG, REPORT_PNG)
    print(f"Wrote {OUT_PNG.relative_to(ROOT)} and synced {REPORT_PNG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
