"""Generate publication-quality figure for OOLONG trec_coarse 256K (StreamingLLM vs. Minimal RLM).

Reads `experiments/benchmarks/results/bench_f_oolong/summary.json` and writes:
  - `experiments/benchmarks/figures/fig_bench5_oolong_256k.png`
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
RES_PATH = BENCH_DIR / "results" / "bench_f_oolong" / "summary.json"
FIG_DIR = BENCH_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 220,
})

C_RED = "#d62828"
C_TEAL = "#2a9d8f"
C_NAVY = "#1d3557"


def main() -> None:
    d = json.loads(RES_PATH.read_text(encoding="utf-8"))
    by_task = d["by_task"]
    by_sub = d["by_subset"]
    overall = d["overall"]
    num_err = d["numeric_error_summary"]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.1), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(top=0.76, bottom=0.16, left=0.06, right=0.985, wspace=0.27)
    fig.suptitle(
        f"Real OOLONG `trec_coarse` 256K Benchmark (All 50 Questions, 12,748 Lines) on Qwen3.5-4B-MLX-4bit\n"
        f"Live StreamingLLM Alone (4K) vs. Minimal RLM (Sandboxed Python REPL + Local Qwen3.5-4B sub_lm, {d['end_footprint_mb']/1024:.2f} GB RAM)",
        fontsize=11.2,
        fontweight="bold",
        y=0.96,
    )

    # Panel A: Per-task official OOLONG score
    ax = axes[0]
    items = [
        ("TASK_TYPE.MOST_FREQ", f"Most Freq\n(n={by_task['TASK_TYPE.MOST_FREQ']['n']})"),
        ("TASK_TYPE.LEAST_FREQ", f"Least Freq\n(n={by_task['TASK_TYPE.LEAST_FREQ']['n']})"),
        ("TASK_TYPE.RELATIVE_FREQ", f"Relative Freq\n(n={by_task['TASK_TYPE.RELATIVE_FREQ']['n']})"),
        ("TASK_TYPE.NUMERIC_ONE_CLASS", f"Exact Count\n0.75^|d| (n={by_task['TASK_TYPE.NUMERIC_ONE_CLASS']['n']})"),
        ("__overall__", f"OVERALL\n(n={overall['n']})"),
    ]
    s_vals = [overall["streaming_mean_pct"] if k == "__overall__" else by_task[k]["streaming_mean_pct"] for k, _ in items]
    r_vals = [overall["rlm_mean_pct"] if k == "__overall__" else by_task[k]["rlm_mean_pct"] for k, _ in items]

    x = np.arange(len(items))
    w = 0.35
    b1 = ax.bar(x - w / 2, s_vals, w, color=C_RED, alpha=0.88, label=f"Live StreamingLLM Alone (4K): {overall['streaming_mean_pct']:.1f}%")
    b2 = ax.bar(x + w / 2, r_vals, w, color=C_TEAL, alpha=0.94, label=f"Minimal RLM (REPL + 4B sub_lm): {overall['rlm_mean_pct']:.1f}%")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax.axvline(3.5, color="#888", ls=":", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in items], fontsize=8.3)
    ax.set_ylabel("Official OOLONG Score (%)")
    ax.set_ylim(0, 118)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.0, frameon=True)
    ax.set_title("A. Official OOLONG Score by Aggregation Task (256K Context)", loc="left", pad=26)

    # Panel B: Global vs User-Filtered Subset + Numeric Count Relative Error
    ax = axes[1]
    groups = [
        ("Global 6,374 Lines\n(n=43)", by_sub["global_all_6374_lines"]["streaming_mean_pct"], by_sub["global_all_6374_lines"]["rlm_mean_pct"]),
        ("User-Filtered Subset\n(n=7)", by_sub["user_filtered_subset"]["streaming_mean_pct"], by_sub["user_filtered_subset"]["rlm_mean_pct"]),
        ("Count Accuracy\n(100% − Rel Err)", max(0.0, 100.0 - num_err["streaming_mean_rel_err_pct"]), max(0.0, 100.0 - num_err["rlm_mean_rel_err_pct"])),
    ]
    x2 = np.arange(len(groups))
    w2 = 0.35
    c1 = ax.bar(x2 - w2 / 2, [g[1] for g in groups], w2, color=C_RED, alpha=0.88, label="StreamingLLM (4K)")
    c2 = ax.bar(x2 + w2 / 2, [g[2] for g in groups], w2, color=C_NAVY, alpha=0.92, label="Minimal RLM (REPL + 4B)")

    for bars in (c1, c2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax.set_xticks(x2)
    ax.set_xticklabels([g[0] for g in groups], fontsize=8.2)
    ax.set_ylabel("Score / Count Proximity (%)")
    ax.set_ylim(0, 118)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.0, frameon=True)
    ax.set_title(
        f"B. Global vs. Subset & Numeric Error ({num_err['streaming_mean_rel_err_pct']:.0f}% → {num_err['rlm_mean_rel_err_pct']:.1f}%)",
        loc="left",
        pad=26,
    )

    out = FIG_DIR / "fig_bench5_oolong_256k.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
