"""Generate clean, publication-grade figures (zero in-plot text clutter, unified 4-method legend).

Unified method palette & short names across EVERY figure, wiki section, and paper draft:
  1. Dynamic Sink (BF16) : #d62728, solid
  2. Ring KV (BF16)      : #1f77b4, solid
  3. Ring KV (Q8)        : #2ca02c, solid
  4. Ring KV (Q4)        : #9467bd, dashed

Produces:
  - Fig 9  : `wiki/report/figures/fig9_fixed_kv_ring_trajectory.png`
             (8-layer isolated 8K / 16K / 32K continuous decode trajectories:
              latency, active/peak KV RAM, cumulative KV DRAM traffic)
  - Fig 10 : `wiki/report/figures/fig10_e2e_4b_vision_16k_trajectory.png`
             (End-to-end Qwen3.5-4B + Vision at 16K, R=5 randomized interleaved rounds:
              mean ± 1 SD decode latency, total process RAM, transient GPU spike,
              and cumulative KV Unified-Memory traffic)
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
MK_DIR = ROOT / "experiments" / "metal_kernels" / "results"
STAT_DIR = ROOT / "experiments" / "benchmarks" / "results" / "e2e_4b_16k_stat"
FIG_DIR = ROOT / "wiki" / "report" / "figures"

# Canonical 4-method style (identical across every plot!)
STYLE = [
    ("dynamic_bf16", "legacy_bf16", "Dynamic Sink (BF16)", "#d62728", "-", 1.65),
    ("ring_bf16",    "ring_bf16",   "Ring KV (BF16)",      "#1f77b4", "-", 1.65),
    ("ring_q8",      "ring_q8",     "Ring KV (Q8)",        "#2ca02c", "-", 1.90),
    ("ring_q4",      "ring_q4",     "Ring KV (Q4)",        "#9467bd", "--", 1.50),
]

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.8,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 9.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _read_csv_cols(path: Path) -> dict[str, np.ndarray]:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def plot_fig9_isolated_8k_16k_32k():
    """Clean 3x3 paper figure: 8K / 16K / 32K isolated 8-layer trajectories (zero text boxes)."""
    budgets = [(8192, "8K"), (16384, "16K"), (32768, "32K")]
    fig, axes = plt.subplots(3, 3, figsize=(13.2, 8.6), dpi=220, sharex="col")

    row_ylabels = [
        "8-Layer Latency (ms / tok)",
        "KV RAM + Peak Spike (MiB)",
        "Cumulative KV Traffic (GB)",
    ]
    col_letters = ["a", "b", "c"]

    for c_idx, (budget, tag) in enumerate(budgets):
        csv_path = MK_DIR / f"streaming_trajectory_{tag.lower()}.csv"
        with csv_path.open() as f:
            rows = list(csv.DictReader(f))
        by_mode: dict[str, list[dict]] = {}
        for r in rows:
            by_mode.setdefault(r["mode"], []).append(r)

        ax_lat, ax_ram, ax_dram = axes[0, c_idx], axes[1, c_idx], axes[2, c_idx]
        for _, legacy_key, label, color, ls, lw in STYLE:
            mrows = by_mode[legacy_key]
            steps = np.array([float(r["step"]) for r in mrows])
            lat = np.array([float(r["attn_step_ms"]) for r in mrows])
            act_ram = np.array([float(r["mlx_active_mb"]) for r in mrows])
            pk_ram = np.array([float(r["mlx_peak_mb"]) for r in mrows])
            dram = np.array([float(r["cum_dram_gb"]) for r in mrows])

            ax_lat.plot(steps, lat, label=label, color=color, linestyle=ls, linewidth=lw, alpha=0.92)
            # Plot per-token peak RAM (so transient eviction spikes are visible without clutter)
            ax_ram.plot(steps, pk_ram, label=label, color=color, linestyle=ls, linewidth=lw, alpha=0.92)
            ax_ram.fill_between(steps, act_ram, pk_ram, color=color, alpha=0.14, linewidth=0)
            ax_dram.plot(steps, dram, label=label, color=color, linestyle=ls, linewidth=lw + 0.15, alpha=0.95)

        for ax in (ax_lat, ax_ram, ax_dram):
            ax.axvline(128, color="#777777", linestyle=":", linewidth=0.95, alpha=0.75)
            ax.grid(True, alpha=0.22, linewidth=0.6)

        ax_lat.set_title(f"({col_letters[c_idx]}) {tag} Budget ({budget:,} tokens)", fontweight="bold", pad=6)
        ax_dram.set_xlabel("Decoded Tokens")

    for r_idx, yl in enumerate(row_ylabels):
        axes[r_idx, 0].set_ylabel(yl)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=4,
        frameon=False,
        columnspacing=1.6,
        handlelength=2.2,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.952])
    out_local = MK_DIR / "streaming_trajectory_8k_16k_32k.png"
    out_fig = FIG_DIR / "fig9_fixed_kv_ring_trajectory.png"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_local, dpi=220)
    shutil.copy2(out_local, out_fig)
    plt.close(fig)
    print(f"Wrote {out_local.relative_to(ROOT)} and {out_fig.relative_to(ROOT)}")


def plot_fig10_e2e_4b_stat():
    """Clean 2x2 paper figure: End-to-end 4B + Vision (16K), R=5 randomized interleaved trials."""
    summary = json.loads((STAT_DIR / "summary_stat.json").read_text())
    data = {m: _read_csv_cols(STAT_DIR / f"avg_trajectory_{m}.csv") for m, *_ in STYLE}
    evict_steps = data["dynamic_bf16"]["step"][data["dynamic_bf16"]["kv_evict_mb_mean"] > 0]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.6), dpi=220, sharex=True)
    ax_lat, ax_ram = axes[0]
    ax_spike, ax_dram = axes[1]

    for m, _, label, color, ls, lw in STYLE:
        d = data[m]
        x = d["step"]

        # (a) Per-token Decode Latency (mean ± 1 SD across R=5 rounds)
        mu, sd = d["step_ms_mean"], d["step_ms_sd"]
        ax_lat.plot(x, mu, label=label, color=color, linestyle=ls, linewidth=lw, alpha=0.95)
        ax_lat.fill_between(x, mu - sd, mu + sd, color=color, alpha=0.16, linewidth=0)

        # (b) Total Process RAM (ri_phys_footprint, mean ± 1 SD across R=5 rounds)
        mu_r, sd_r = d["phys_mb_mean"], d["phys_mb_sd"]
        ax_ram.plot(x, mu_r, label=label, color=color, linestyle=ls, linewidth=lw, alpha=0.95)
        ax_ram.fill_between(x, mu_r - sd_r, mu_r + sd_r, color=color, alpha=0.14, linewidth=0)

        # (c) Transient Per-Token GPU/Unified-RAM Allocation Spike (step_peak - active)
        mu_s, sd_s = d["mlx_spike_mb_mean"], d["mlx_spike_mb_sd"]
        ax_spike.plot(x, mu_s, label=label, color=color, linestyle=ls, linewidth=lw, alpha=0.95)
        ax_spike.fill_between(x, np.maximum(0.0, mu_s - sd_s), mu_s + sd_s, color=color, alpha=0.16, linewidth=0)

        # (d) Cumulative KV Unified-Memory Traffic (DRAM <-> GPU)
        ax_dram.plot(x, d["cum_kv_gb_mean"], label=label, color=color, linestyle=ls, linewidth=lw + 0.15, alpha=0.95)

    for ax in (ax_lat, ax_ram, ax_spike, ax_dram):
        for es in evict_steps:
            ax.axvline(es, color="#777777", linestyle=":", linewidth=0.95, alpha=0.75)
        ax.grid(True, alpha=0.22, linewidth=0.6)

    ax_lat.set_title("(a) Decode Latency", fontweight="bold", pad=6)
    ax_lat.set_ylabel("Latency (ms / tok)")
    ax_lat.set_ylim(13, max(42.0, float(np.max(data["dynamic_bf16"]["step_ms_mean"] + data["dynamic_bf16"]["step_ms_sd"])) * 1.08))

    ax_ram.set_title("(b) Total Process RAM", fontweight="bold", pad=6)
    ax_ram.set_ylabel("Physical Footprint (MiB)")
    ymin = min(float(np.min(data[m]["phys_mb_mean"] - data[m]["phys_mb_sd"])) for m, *_ in STYLE)
    ymax = max(float(np.max(data[m]["phys_mb_mean"] + data[m]["phys_mb_sd"])) for m, *_ in STYLE)
    ax_ram.set_ylim(ymin - 120, ymax + 120)

    ax_spike.set_title("(c) Transient GPU Allocation Spike", fontweight="bold", pad=6)
    ax_spike.set_xlabel("Decoded Tokens")
    ax_spike.set_ylabel("Peak − Active MLX RAM (MiB)")
    ax_spike.set_ylim(0, 540)

    ax_dram.set_title("(d) Cumulative KV DRAM Traffic", fontweight="bold", pad=6)
    ax_dram.set_xlabel("Decoded Tokens")
    ax_dram.set_ylabel("KV Data Moved (GB)")
    ax_dram.set_ylim(0, 280)

    handles, labels = ax_lat.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=4,
        frameon=False,
        columnspacing=1.6,
        handlelength=2.2,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    out_local = STAT_DIR / "e2e_4b_16k_stat_trajectory.png"
    out_fig = FIG_DIR / "fig10_e2e_4b_vision_16k_trajectory.png"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_local, dpi=220)
    shutil.copy2(out_local, out_fig)
    plt.close(fig)
    print(f"Wrote {out_local.relative_to(ROOT)} and {out_fig.relative_to(ROOT)}")


def main():
    plot_fig9_isolated_8k_16k_32k()
    if (STAT_DIR / "summary_stat.json").exists():
        plot_fig10_e2e_4b_stat()
    else:
        print("Skipping Fig 10 (summary_stat.json not yet written).")


if __name__ == "__main__":
    main()
