"""Plot end-to-end Qwen3.5-4B + Vision Tower 16K v3 trajectories & optimization progression.

Combines:
  - `experiments/benchmarks/results/e2e_4b_16k/summary.json` (Ring-FA v2 run)
  - `experiments/benchmarks/results/e2e_4b_16k_v3/summary.json` + CSVs (Slim-Register Fused Ring-FA v3 run)

Writes:
  - `experiments/benchmarks/results/e2e_4b_16k_v3/e2e_4b_16k_v3_progression.png`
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
V2_DIR = ROOT / "experiments" / "benchmarks" / "results" / "e2e_4b_16k"
V3_DIR = ROOT / "experiments" / "benchmarks" / "results" / "e2e_4b_16k_v3"
OUT_PNG = V3_DIR / "e2e_4b_16k_v3_progression.png"
REPORT_PNG = ROOT / "wiki" / "report" / "figures" / "fig10_e2e_4b_vision_16k_trajectory.png"

MODES = [
    ("legacy_bf16", "Legacy SinkCache (BF16, copy + re-RoPE)", "#d62728", "-", 1.7),
    ("ring_bf16", "Ring-FA v3 Fused (BF16, 0-copy pre-alloc)", "#1f77b4", "-", 1.7),
    ("ring_q8", "Ring-FA v3 Fused (Q8, exact greedy match)", "#2ca02c", "-", 2.1),
    ("ring_q4", "Ring-FA v3 Fused (Q4, min RAM & DRAM)", "#9467bd", "--", 1.5),
]


def load_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def main():
    v2 = json.loads((V2_DIR / "summary.json").read_text())["results"]
    v3 = json.loads((V3_DIR / "summary.json").read_text())["results"]
    data = {m: load_csv(V3_DIR / f"trajectory_{m}.csv") for m, *_ in MODES}
    evict_steps = data["legacy_bf16"]["step"][data["legacy_bf16"]["kv_evict_mb"] > 0]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.4), dpi=180)
    ax_lat, ax_prog = axes[0]
    ax_ram, ax_dram = axes[1]

    # A. Per-token continuous decode latency (v3)
    for m, label, color, ls, lw in MODES:
        d = data[m]
        ax_lat.plot(d["step"], d["step_ms"], label=label, color=color, linestyle=ls, linewidth=lw, alpha=0.92)
    for es in evict_steps:
        ax_lat.axvline(es, color="#888888", linestyle=":", linewidth=1.0, alpha=0.75)
    ax_lat.set_title("A. Continuous Decode Latency — Ring-FA v3 (16K, Full 4B + Vision)", fontsize=10.3, fontweight="bold")
    ax_lat.set_xlabel("Continuous Decoded Tokens (Dotted = 16K Wrap Evictions)", fontsize=9.2)
    ax_lat.set_ylabel("Per-Token Latency (ms / tok)", fontsize=9.2)
    ax_lat.set_ylim(13, 36)
    ax_lat.grid(True, alpha=0.25)
    ax_lat.text(
        0.98,
        0.95,
        f"Legacy BF16: med {v3['legacy_bf16']['decode_median_ms']:.2f} ms ({v3['legacy_bf16']['decode_median_tok_s']:.1f} tok/s), max {v3['legacy_bf16']['decode_max_ms']:.1f} ms\n"
        f"Ring-FA v3 Q8: med {v3['ring_q8']['decode_median_ms']:.2f} ms ({v3['ring_q8']['decode_median_tok_s']:.1f} tok/s), max {v3['ring_q8']['decode_max_ms']:.1f} ms (1.78× lower tail)\n"
        f"Ring-FA v3 Q4: med {v3['ring_q4']['decode_median_ms']:.2f} ms ({v3['ring_q4']['decode_median_tok_s']:.1f} tok/s), max {v3['ring_q4']['decode_max_ms']:.1f} ms",
        transform=ax_lat.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.94),
    )

    # B. End-to-End Speed & Tail Progression Over Optimization Iterations (v2 -> v3)
    stages = [
        "Legacy\nBF16",
        "Ring v2\nBF16",
        "Ring v2\nQ8",
        "Ring v3\nBF16",
        "Ring v3\nQ8",
        "Ring v3\nQ4",
    ]
    med_tps = [
        v3["legacy_bf16"]["decode_median_tok_s"],
        v2["ring_bf16"]["decode_median_tok_s"],
        v2["ring_q8"]["decode_median_tok_s"],
        v3["ring_bf16"]["decode_median_tok_s"],
        v3["ring_q8"]["decode_median_tok_s"],
        v3["ring_q4"]["decode_median_tok_s"],
    ]
    min_tps = [
        1000.0 / v3["legacy_bf16"]["decode_max_ms"],
        1000.0 / v2["ring_bf16"]["decode_max_ms"],
        1000.0 / v2["ring_q8"]["decode_max_ms"],
        1000.0 / v3["ring_bf16"]["decode_max_ms"],
        1000.0 / v3["ring_q8"]["decode_max_ms"],
        1000.0 / v3["ring_q4"]["decode_max_ms"],
    ]
    x = np.arange(len(stages))
    w = 0.36
    b1 = ax_prog.bar(x - w / 2, med_tps, width=w, label="Median Decode (tok/s)", color="#2b6cb0", alpha=0.9)
    b2 = ax_prog.bar(x + w / 2, min_tps, width=w, label="Worst-Case Eviction Floor (tok/s)", color="#2ca02c", alpha=0.9)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax_prog.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_prog.set_title("B. End-to-End Speed Progression (v2 -> Slim-Register Fused v3)", fontsize=10.3, fontweight="bold")
    ax_prog.set_xticks(x)
    ax_prog.set_xticklabels(stages, fontsize=8.4)
    ax_prog.set_ylabel("Decode Throughput (tok / s)", fontsize=9.2)
    ax_prog.set_ylim(0, 86)
    ax_prog.grid(True, axis="y", alpha=0.25)
    ax_prog.legend(loc="upper left", fontsize=8.0, frameon=True)

    # C. Total Process RAM (ri_phys_footprint) + MLX Active/Peak Spikes
    for m, label, color, ls, lw in MODES:
        d = data[m]
        ax_ram.plot(d["step"], d["phys_mb"], label=label, color=color, linestyle=ls, linewidth=lw, alpha=0.92)
    for es in evict_steps:
        ax_ram.axvline(es, color="#888888", linestyle=":", linewidth=1.0, alpha=0.75)
    ax_ram.set_title("C. Total Process RAM (ri_phys_footprint, Zero KV Growth/Spikes)", fontsize=10.3, fontweight="bold")
    ax_ram.set_xlabel("Continuous Decoded Tokens", fontsize=9.2)
    ax_ram.set_ylabel("Total Process Footprint (MiB)", fontsize=9.2)
    ax_ram.set_ylim(3800, 4720)
    ax_ram.grid(True, alpha=0.25)
    ax_ram.text(
        0.98,
        0.95,
        f"Legacy: {v3['legacy_bf16']['decode_phys_median_mb']:.0f} MiB med / {v3['legacy_bf16']['decode_phys_peak_mb']:.0f} MiB peak (+486 MiB MLX spike)\n"
        f"Ring v3 BF16: {v3['ring_bf16']['decode_phys_median_mb']:.0f} MiB med / {v3['ring_bf16']['decode_phys_peak_mb']:.0f} MiB peak (+0.1 MiB flat!)\n"
        f"Ring v3 Q8: {v3['ring_q8']['decode_phys_median_mb']:.0f} MiB med / {v3['ring_q8']['decode_phys_peak_mb']:.0f} MiB peak (−537 MiB peak, +35 MiB MLX)\n"
        f"Ring v3 Q4: {v3['ring_q4']['decode_phys_median_mb']:.0f} MiB med / {v3['ring_q4']['decode_phys_peak_mb']:.0f} MiB peak (−635 MiB peak)",
        transform=ax_ram.transAxes,
        ha="right",
        va="top",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.94),
    )

    # D. Cumulative Unified-Memory KV Data Movement (DRAM <-> GPU)
    for m, label, color, ls, lw in MODES:
        d = data[m]
        ax_dram.plot(d["step"], d["cum_kv_gb"], label=label, color=color, linestyle=ls, linewidth=lw + 0.3, alpha=0.95)
    for es in evict_steps:
        ax_dram.axvline(es, color="#888888", linestyle=":", linewidth=1.0, alpha=0.75)
    ax_dram.set_title("D. Cumulative Unified-Memory KV Traffic (DRAM ↔ GPU)", fontsize=10.3, fontweight="bold")
    ax_dram.set_xlabel("Continuous Decoded Tokens", fontsize=9.2)
    ax_dram.set_ylabel("Cumulative KV Traffic (GB)", fontsize=9.2)
    ax_dram.set_ylim(0, 295)
    ax_dram.grid(True, alpha=0.25)
    ax_dram.text(
        0.02,
        0.95,
        "512-tok KV DRAM / Total DRAM (incl. 2.20 GiB/tok 4-bit weights):\n"
        f"Legacy: {v3['legacy_bf16']['cum_kv_total_gb']:.1f} GB KV (+{v3['legacy_bf16']['cum_kv_evict_gb']:.1f} evict) | {v3['legacy_bf16']['cum_total_dram_gb']:.0f} GB ({v3['legacy_bf16']['avg_dram_gb_per_s']:.0f} GB/s)\n"
        f"Ring v3 Q8: {v3['ring_q8']['cum_kv_total_gb']:.1f} GB KV (−48.7%, 0 evict) | {v3['ring_q8']['cum_total_dram_gb']:.0f} GB ({v3['ring_q8']['avg_dram_gb_per_s']:.0f} GB/s)\n"
        f"Ring v3 Q4: {v3['ring_q4']['cum_kv_total_gb']:.1f} GB KV (−72.0%, 0 evict) | {v3['ring_q4']['cum_total_dram_gb']:.0f} GB ({v3['ring_q4']['avg_dram_gb_per_s']:.0f} GB/s)",
        transform=ax_dram.transAxes,
        ha="left",
        va="top",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.94),
    )

    handles, labels = ax_lat.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=2, frameon=True, fontsize=9.0)
    fig.suptitle(
        "End-to-End Qwen3.5-4B (4-bit) + Vision Tower (+636 MiB) — 16K Continuous Decode on Apple M4 Pro\n"
        "Slim-Register Fused Metal Ring-FA v3: Progression (v2 → v3), Zero-Allocation Flat RAM, and Unified-Memory Traffic",
        fontsize=11.4,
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
