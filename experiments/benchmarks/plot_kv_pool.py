"""Plot GlobalKVPool tradeoff results across unbounded / evict_main / cap_parallel / spill_main.

Reads `experiments/benchmarks/results/bench_g_kv_pool/summary.json` and writes:
  - `experiments/benchmarks/figures/fig_bench6_kv_pool_tradeoffs.png`
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
RES_PATH = BENCH_DIR / "results" / "bench_g_kv_pool" / "summary.json"
FIG_DIR = BENCH_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.3,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 220,
})

COLORS = {
    "unbounded": "#6c757d",
    "evict_main": "#f77f00",
    "cap_parallel": "#457b9d",
    "spill_main": "#2a9d8f",
}
LABELS = {
    "unbounded": "Unbounded\n(No Cap)",
    "evict_main": "evict_main\n(Shrink Main)",
    "cap_parallel": "cap_parallel\n(Throttle B)",
    "spill_main": "spill_main\n(SSD Offload)",
}


def main() -> None:
    d = json.loads(RES_PATH.read_text(encoding="utf-8"))
    pols = d["policies"]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.1))
    fig.subplots_adjust(top=0.75, bottom=0.17, left=0.055, right=0.985, wspace=0.28)
    fig.suptitle(
        "Dynamic Global KV-Pool Tradeoff Space (Main 12.1K Window + 16-Batch OOLONG 256K Sub-Agent Burst)\n"
        "Real Qwen3.5-4B-MLX-4bit + macOS Seatbelt `SandboxedRepl` (`CONTEXT_DIR` RO) + `BatchGenerator` (`pool_mb=512 MiB`)",
        fontsize=11.0,
        fontweight="bold",
        y=0.96,
    )

    x = np.arange(len(pols))
    cols = [COLORS[p["policy"]] for p in pols]
    xlabels = [LABELS[p["policy"]] for p in pols]

    # Panel A: Sub-agent Burst Wall Time & Aggregate Throughput
    ax = axes[0]
    times = [p["burst_s"] for p in pols]
    bars = ax.bar(x, times, color=cols, width=0.58, alpha=0.92)
    for bar, p in zip(bars, pols):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2, h + 0.6,
            f"{h:.1f}s\n(B={p['granted_slots']}, {p['agg_gen_tps']:.0f} t/s)",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.0)
    ax.set_ylabel("16-Batch Sub-Agent Burst Time (s) — Lower is Faster")
    ax.set_ylim(0, max(times) * 1.28)
    ax.set_title("A. Sub-Agent Burst Latency & Throughput", loc="left", pad=28)

    # Panel B: Peak RAM Delta Above Solo Main Baseline
    ax = axes[1]
    deltas = [p["peak_ram_mb"] - p["base_ram_mb"] for p in pols]
    bars = ax.bar(x, deltas, color=cols, width=0.58, alpha=0.92)
    ax.axhline(0, color="#333", lw=0.9)
    for bar, p, dv in zip(bars, pols, deltas):
        y_pos = max(dv, 0) + 18
        ax.text(
            bar.get_x() + bar.get_width() / 2, y_pos,
            f"{dv:+.0f} MB\n({p['peak_ram_mb']:.0f} MB)",
            ha="center", va="bottom", fontsize=7.7, fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.0)
    ax.set_ylabel("Peak OS RAM Delta vs. Solo Main (MB)")
    ax.set_ylim(0, max(deltas) + 340)
    ax.set_title("B. Peak Memory Overhead During Burst", loc="left", pad=28)

    # Panel C: Post-Burst Main Recall & Transition Latency
    ax = axes[2]
    direct_scores = [50.0 * (int(p["early_direct_ok"]) + int(p["recent_direct_ok"])) for p in pols]
    rag_scores = [50.0 * (int(p["early_with_rag_ok"]) + int(p["recent_direct_ok"])) for p in pols]
    w = 0.36
    b1 = ax.bar(x - w / 2, direct_scores, w, color=cols, alpha=0.92, label="Direct KV Recall")
    b2 = ax.bar(x + w / 2, rag_scores, w, color="#1d3557", alpha=0.82, label="+ FolderIndex Search")
    for bar, p in zip(b1, pols):
        h = bar.get_height()
        ovh = p["shrink_or_spill_ms"] + p["restore_ms"]
        ax.text(
            bar.get_x() + bar.get_width() / 2 - 0.03, h + 2.2,
            f"{h:.0f}%\n({ovh:.0f}ms)",
            ha="center", va="bottom", fontsize=7.0, fontweight="bold",
        )
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2 + 0.03, h + 2.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.0)
    ax.set_ylabel("Post-Burst Main-Agent Recall (%)")
    ax.set_ylim(0, 126)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, fontsize=7.5, frameon=True)
    ax.set_title("C. Main Recall & Transition Overhead", loc="left", pad=28)

    out = FIG_DIR / "fig_bench6_kv_pool_tradeoffs.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
