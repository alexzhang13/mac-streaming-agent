"""Generate publication-quality graded correctness benchmark figure.

Reads `experiments/benchmarks/results/bench_d_correctness/summary.json` and writes:
  - `experiments/benchmarks/figures/fig_bench3_correctness_eval.png`
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
RES_PATH = BENCH_DIR / "results" / "bench_d_correctness" / "summary.json"
FIG_DIR = BENCH_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.framealpha": 0.92,
    "figure.dpi": 220,
})

C_RED = "#d62828"
C_ORANGE = "#f77f00"
C_TEAL = "#2a9d8f"
C_NAVY = "#1d3557"


def main() -> None:
    data = json.loads(RES_PATH.read_text(encoding="utf-8"))
    p1 = data["part1_long_horizon_eval"]
    p2 = data.get("part2_end_to_end_ocr_eval")
    archs = p1["architectures"]

    a1 = archs["A1_streaming_alone"]
    a2 = archs["A2_naive_bm25_rag"]
    a3 = archs["A3_tinyjarvis_chrono_rag"]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.45, 1.05]})
    fig.subplots_adjust(top=0.76, bottom=0.15, left=0.055, right=0.985, wspace=0.28)
    fig.suptitle(
        f"Graded Agent Correctness Benchmark (LongMemEval / RULER 5-Axis Taxonomy on {p1['stream_total_tokens']:,}-Token Stream)\n"
        "Real Qwen3.5-4B-MLX-4bit (4K Window, 256 MB Cache Cap) + Real SQLite FTS5 & Apple Vision OCR",
        fontsize=11.5,
        fontweight="bold",
        y=0.96,
    )

    # Panel A: Per-category accuracy across A1 / A2 / A3
    ax = axes[0]
    cats = [
        ("Single-Fact\n(Evicted)", "single_fact"),
        ("Knowledge\nUpdate", "knowledge_update"),
        ("Multi-Hop\nCross-App", "multi_hop"),
        ("Temporal\nOrdering", "temporal"),
        ("Abstention &\nPrivacy Gate", "abstention"),
        ("OVERALL\n(20 Qs)", "__overall__"),
    ]
    def _val(arch, key):
        return arch["overall_accuracy_pct"] if key == "__overall__" else arch["category_accuracy_pct"].get(key, 0.0)

    v1 = [_val(a1, k) for _, k in cats]
    v2 = [_val(a2, k) for _, k in cats]
    v3 = [_val(a3, k) for _, k in cats]

    x = np.arange(len(cats))
    w = 0.26
    b1 = ax.bar(x - w, v1, w, color=C_RED, alpha=0.88, label=f"A1: StreamingLLM Alone ({a1['overall_accuracy_pct']:.0f}%)")
    b2 = ax.bar(x, v2, w, color=C_ORANGE, alpha=0.92, label=f"A2: + Naive BM25 RAG ({a2['overall_accuracy_pct']:.0f}%)")
    b3 = ax.bar(x + w, v3, w, color=C_TEAL, alpha=0.95, label=f"A3: TinyJarvis Chrono RAG + Timeline ({a3['overall_accuracy_pct']:.0f}%)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax.axvline(4.5, color="#888", ls=":", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cats], fontsize=8.4)
    ax.set_ylabel("Graded Correctness Accuracy (%)")
    ax.set_ylim(0, 118)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=7.6, frameon=True)
    ax.set_title("A. Accuracy Breakdown Across 5 LongMemEval / RULER Axes", loc="left", pad=26)

    # Panel B: Overall Scorecard including Part 2 Real Pixels-to-Answer OCR Eval
    ax = axes[1]
    summary_items = [
        ("A1: StreamingLLM\nAlone (4K)", a1["overall_accuracy_pct"], C_RED, f"{a1['correct']}/{a1['total']} | no RAG"),
        ("A2: + Naive\nBM25 RAG", a2["overall_accuracy_pct"], C_ORANGE, f"{a2['correct']}/{a2['total']} | {a2['mean_rag_ms']:.2f} ms RAG"),
        ("A3: TinyJarvis\n(Chrono+Timeline)", a3["overall_accuracy_pct"], C_TEAL, f"{a3['correct']}/{a3['total']} | {a3['mean_rag_ms']:.2f} ms RAG"),
    ]
    if p2 is not None:
        summary_items.append(
            ("Part 2: Live Pixels\n-> Vision OCR -> QA", p2["accuracy_pct"], C_NAVY, f"{p2['correct']}/{p2['total']} | {p2['secrets_redacted']} secret scrubbed")
        )

    y = np.arange(len(summary_items))
    bars = ax.barh(y, [it[1] for it in summary_items], color=[it[2] for it in summary_items], height=0.55, alpha=0.93)
    ax.set_yticks(y)
    ax.set_yticklabels([it[0] for it in summary_items], fontsize=8.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 162)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Graded Accuracy (%)")
    for bar, it in zip(bars, summary_items):
        v = it[1]
        ax.text(v + 2.2, bar.get_y() + bar.get_height() / 2, f"{v:.0f}% ({it[3]})", va="center", ha="left", fontsize=7.9, fontweight="bold")
    ax.set_title("B. Overall & End-to-End Pixels-to-Answer Scorecard", loc="left", pad=26)

    out = FIG_DIR / "fig_bench3_correctness_eval.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
