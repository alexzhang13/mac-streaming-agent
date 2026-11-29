"""Plot real-dataset evaluation results (BABILong + LongMemEval-S).

Reads `experiments/benchmarks/results/bench_e_real_evals/summary.json` and writes:
  - `experiments/benchmarks/figures/fig_bench4_real_evals.png`
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
RES_PATH = BENCH_DIR / "results" / "bench_e_real_evals" / "summary.json"
FIG_DIR = BENCH_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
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


def main() -> None:
    data = json.loads(RES_PATH.read_text(encoding="utf-8"))
    babi = data["babilong"]
    lme = data["longmemeval_s"]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), gridspec_kw={"width_ratios": [1.05, 1.25]})
    fig.subplots_adjust(top=0.76, bottom=0.17, left=0.06, right=0.985, wspace=0.25)
    fig.suptitle(
        "Real Long-Context Benchmark Evals on Qwen3.5-4B-MLX-4bit (4K StreamingLLM Window, 256 MB MLX Cap)\n"
        "Live StreamingLLM Alone vs. StreamingLLM + SQLite FTS5 Chronological RAG (100% Local, Zero Cloud APIs)",
        fontsize=11.3,
        fontweight="bold",
        y=0.96,
    )

    # Panel A: BABILong accuracy across 4k / 16k / 32k (averaged across qa1, qa2, qa3 + per-task markers)
    ax = axes[0]
    lengths = ["4k", "16k", "32k"]
    tasks = ["qa1", "qa2", "qa3"]
    s_means = [np.mean([babi[t][L]["streaming_only_acc_pct"] for t in tasks]) for L in lengths]
    r_means = [np.mean([babi[t][L]["streaming_rag_acc_pct"] for t in tasks]) for L in lengths]

    x = np.arange(len(lengths))
    w = 0.34
    b1 = ax.bar(x - w / 2, s_means, w, color=C_RED, alpha=0.88, label="Live StreamingLLM Alone (4K)")
    b2 = ax.bar(x + w / 2, r_means, w, color=C_TEAL, alpha=0.94, label="+ SQLite FTS5 Chrono RAG")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 2.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Annotate per-task breakdown cleanly below/inside
    sub_labels = []
    for L in lengths:
        s_str = "/".join(f"{babi[t][L]['streaming_only_acc_pct']:.0f}" for t in tasks)
        r_str = "/".join(f"{babi[t][L]['streaming_rag_acc_pct']:.0f}" for t in tasks)
        sub_labels.append(f"{L.upper()}\n(S:{s_str})\n(R:{r_str})")

    ax.set_xticks(x)
    ax.set_xticklabels(sub_labels, fontsize=8.0)
    ax.set_ylabel("Exact-Match Accuracy (%) — Mean of QA1/QA2/QA3")
    ax.set_ylim(0, 118)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.0, frameon=True)
    ax.set_title("A. BABILong (QA1–QA3 Across 4K, 16K, 32K Streams)", loc="left", pad=26)

    # Panel B: LongMemEval-S across all 6 official categories + Overall
    ax = axes[1]
    cat_order = [
        ("single-session-user", "Single\nUser"),
        ("single-session-assistant", "Single\nAsst"),
        ("single-session-preference", "Pref."),
        ("multi-session", "Multi-\nSession"),
        ("knowledge-update", "Knowl.\nUpdate"),
        ("temporal-reasoning", "Temporal\nReason."),
        ("__overall__", "OVERALL"),
    ]
    s_vals, r_vals = [], []
    for k, _ in cat_order:
        if k == "__overall__":
            s_vals.append(lme["streaming_only_acc_pct"])
            r_vals.append(lme["streaming_rag_acc_pct"])
        else:
            s_vals.append(lme["by_category"][k]["streaming_only_acc_pct"])
            r_vals.append(lme["by_category"][k]["streaming_rag_acc_pct"])

    x2 = np.arange(len(cat_order))
    w2 = 0.36
    c1 = ax.bar(x2 - w2 / 2, s_vals, w2, color=C_RED, alpha=0.88, label=f"Live StreamingLLM Alone ({lme['streaming_only_acc_pct']:.0f}%)")
    c2 = ax.bar(x2 + w2 / 2, r_vals, w2, color=C_TEAL, alpha=0.94, label=f"+ FTS5 Chrono RAG ({lme['streaming_rag_acc_pct']:.0f}%, {lme['mean_rag_ms']:.1f} ms)")

    for bars in (c1, c2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax.axvline(5.5, color="#888", ls=":", lw=1.0)
    ax.set_xticks(x2)
    ax.set_xticklabels([lbl for _, lbl in cat_order], fontsize=8.0)
    ax.set_ylabel("Accuracy (%) — Local Qwen3.5-4B Judge")
    ax.set_ylim(0, 118)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.0, frameon=True)
    ax.set_title(f"B. LongMemEval-S ({lme['n_items']} Items, ~115K Tok/Item Indexed)", loc="left", pad=26)

    out = FIG_DIR / "fig_bench4_real_evals.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
