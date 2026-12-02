"""Generate publication-quality benchmark comparison & feature-ablation figures.

Reads JSON/CSV outputs from `experiments/benchmarks/results/` and writes:
  - experiments/benchmarks/figures/fig_bench1_adaptive_vs_static.png
  - experiments/benchmarks/figures/fig_bench2_ablation_value.png

Run with: `/Users/alzhang/anaconda3/bin/python experiments/benchmarks/plot_benchmark.py`
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BENCH_DIR = Path(__file__).resolve().parent
RES_DIR = BENCH_DIR / "results"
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

C_NAVY = "#1d3557"
C_TEAL = "#2a9d8f"
C_RED = "#d62828"
C_ORANGE = "#f77f00"
C_PURPLE = "#6a4c93"
C_GRAY = "#6c757d"


def plot_bench1_adaptive_vs_static() -> None:
    comp = json.loads((RES_DIR / "bench_b_comparison.json").read_text())
    df_stat = pd.read_csv(RES_DIR / "bench_b_static" / "samples.csv")
    df_adap = pd.read_csv(RES_DIR / "bench_b_adaptive" / "samples.csv")

    fig = plt.figure(figsize=(12.2, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.36, wspace=0.26)
    fig.suptitle(
        "Benchmark B: Simulated Person (FakeNotion + Heavy Bursts) — Value of AdaptivePolicy (S0–S4)\n"
        "Head-to-Head on Apple M4 Pro (24 GB) with Real Qwen3.5-4B-MLX-4bit + Real Native MacObserver OCR",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )

    solo, stat, adap = comp["solo"], comp["static"], comp["adaptive"]

    # Panel A: User-Visible Foreground Slowdown (% vs Solo baseline)
    ax = fig.add_subplot(gs[0, 0])
    metrics = [
        ("FG-MemBW\nMean", solo["fg_membw_ms"]["mean"], stat["fg_membw_ms"]["mean"], adap["fg_membw_ms"]["mean"]),
        ("FG-MemBW\np99 Tail", solo["fg_membw_ms"]["p99"], stat["fg_membw_ms"]["p99"], adap["fg_membw_ms"]["p99"]),
        ("FG-GPU\nMean", solo["fg_gpu_ms"]["mean"], stat["fg_gpu_ms"]["mean"], adap["fg_gpu_ms"]["mean"]),
        ("FakeNotion\nUI p99", solo["fakenotion_ui_ms"]["p99"], stat["fakenotion_ui_ms"]["p99"], adap["fakenotion_ui_ms"]["p99"]),
    ]
    labels = [m[0] for m in metrics]
    stat_pct = [100.0 * (m[2] - m[1]) / max(1e-6, m[1]) for m in metrics]
    adap_pct = [100.0 * (m[3] - m[1]) / max(1e-6, m[1]) for m in metrics]

    x = np.arange(len(labels))
    w = 0.35
    b1 = ax.bar(x - w / 2, stat_pct, w, color=C_RED, alpha=0.9, label="Static Agent (Unthrottled)")
    b2 = ax.bar(x + w / 2, adap_pct, w, color=C_TEAL, alpha=0.95, label="Adaptive TinyJarvis (S0–S4)")
    ax.axhline(0.0, color="#333", lw=0.9)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        dy = 0.9 if h >= 0 else -0.9
        ax.text(bar.get_x() + bar.get_width() / 2, h + dy, f"{h:+.1f}%", ha="center", va=va, fontsize=8.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Latency Overhead vs. Solo User (%)")
    ymax = max(max(stat_pct + adap_pct, default=10) * 1.28, 12)
    ymin = min(min(stat_pct + adap_pct, default=0) - 5, -5)
    ax.set_ylim(ymin, ymax)
    ax.legend(loc="upper right")
    ax.set_title("A. User-Visible Latency Overhead vs. Solo Baseline", loc="left")

    # Panel B: Power Breakdown (System, CPU, GPU, MemBus) + Peak Temp & Energy
    ax = fig.add_subplot(gs[0, 1])
    arms = [("Solo\n(No Agent)", solo), ("Static\nAgent", stat), ("Adaptive\nTinyJarvis", adap)]
    xa = np.arange(len(arms))
    w2 = 0.20
    sys_w = [a["mean_system_power_w"] for _, a in arms]
    gpu_w = [a["mean_gpu_power_w"] for _, a in arms]
    bus_w = [a["mean_membw_power_w"] for _, a in arms]
    cpu_w = [a["mean_cpu_power_w"] for _, a in arms]

    ax.bar(xa - 1.5 * w2, sys_w, w2, color=C_NAVY, label="System (SMC)")
    ax.bar(xa - 0.5 * w2, gpu_w, w2, color=C_RED, label="GPU")
    ax.bar(xa + 0.5 * w2, bus_w, w2, color=C_ORANGE, label="Mem Bus")
    ax.bar(xa + 1.5 * w2, cpu_w, w2, color=C_TEAL, label="CPU (RAG/OCR)")

    for i, (_, a) in enumerate(arms):
        ax.text(
            xa[i],
            a["mean_system_power_w"] + 2.2,
            f"{a['mean_system_power_w']:.1f} W\n({a['total_energy_j']:.0f} J | {a['peak_die_temp_c']:.0f}°C)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )
    ax.set_xticks(xa)
    ax.set_xticklabels([lbl for lbl, _ in arms])
    ax.set_ylabel("Mean Power (Watts)")
    ax.set_ylim(0, max(sys_w) * 1.50)
    ax.legend(loc="upper right", ncol=2, fontsize=8.0)
    ax.set_title("B. Power Breakdown (System / GPU / Mem Bus / CPU) & Heat", loc="left")

    # Panel C: Full-width Live Timeline (Static vs Adaptive Power + Adaptive Tok/s)
    ax = fig.add_subplot(gs[1, :])
    phases = [
        (0, 10, "#e9ecef", "FakeNotion Notes\n(Idle User)"),
        (10, 22, "#fff3cd", "FakeNotion + Heavy Build\n(FG-MemBW)"),
        (22, 30, "#fde2e2", "FakeNotion + Render\n(FG-GPU)"),
        (30, 36, "#d8f3dc", "Quiet Notes\n(Recovery)"),
    ]
    for s, e, col, lbl in phases:
        ax.axvspan(s, e, color=col, alpha=0.45, zorder=0)
        ax.text((s + e) / 2, 96, lbl, ha="center", va="top", fontsize=8.2, fontweight="bold", color="#333")
        if s > 0:
            ax.axvline(s, color="#888", ls=":", lw=1.0)

    l1 = ax.plot(df_stat["t"], df_stat["system_power_w"], color=C_RED, lw=1.8, alpha=0.85, label=f"Static System Power ({stat['mean_system_power_w']:.1f} W avg)")
    l2 = ax.plot(df_adap["t"], df_adap["system_power_w"], color=C_NAVY, lw=2.2, label=f"Adaptive System Power ({adap['mean_system_power_w']:.1f} W avg)")
    ax.set_ylabel("Total System Power (W)")
    ax.set_xlabel("Elapsed Time (seconds)")
    ax.set_ylim(0, 100)
    ax.set_xlim(0, 36)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l3 = ax2.plot(df_adap["t"], df_adap["agent_tok_s"], color=C_TEAL, lw=2.0, ls="--", label=f"Adaptive Agent Decode ({adap['agent_tokens_generated']} tok)")
    ax2.set_ylabel("Adaptive Decode Rate (tok/s)", color=C_TEAL)
    ax2.set_ylim(-3, 85)

    lns = l1 + l2 + l3
    ax.legend(lns, [l.get_label() for l in lns], loc="lower left", ncol=3, fontsize=8.2)
    ax.set_title("C. Live Session Timeline — Adaptive Controller Yields During Build & Render, Ramps Back in Idle", loc="left")

    out = FIG_DIR / "fig_bench1_adaptive_vs_static.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def plot_bench2_ablation_value() -> None:
    bench_a = json.loads((RES_DIR / "bench_a_sensing_rag_llm" / "summary.json").read_text())
    bench_c = json.loads((RES_DIR / "bench_c_streaming_ablation" / "summary.json").read_text())

    c1 = pd.DataFrame(bench_c["configs"]["naive_unbounded_loose_cache"])
    c2 = pd.DataFrame(bench_c["configs"]["streaming_4k_loose_cache"])
    c3 = pd.DataFrame(bench_c["configs"]["streaming_4k_cap256"])

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.9))
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.06, right=0.98, wspace=0.34)
    fig.suptitle(
        "Feature Value Ablation: StreamingLLM Bounded Cache, MLX Cache Cap, 2-Stage Dedup, & True-History RAG\n"
        "Measured Live on Qwen3.5-4B-MLX-4bit + Native MacObserver + SQLite FTS5 (Apple M4 Pro, 24 GB)",
        fontsize=11.5,
        fontweight="bold",
        y=0.96,
    )

    # Panel A: Memory Footprint over 1K -> 16K tokens
    ax = axes[0]
    ax.plot(c1["tokens_seen"] / 1000, c1["footprint_mb"] / 1024, "o-", color=C_RED, lw=2.0, label="Unbounded KV + Loose Cache")
    ax.plot(c2["tokens_seen"] / 1000, c2["footprint_mb"] / 1024, "s--", color=C_ORANGE, lw=2.0, label="StreamingLLM 4K + Loose Cache")
    ax.plot(c3["tokens_seen"] / 1000, c3["footprint_mb"] / 1024, "^-", color=C_TEAL, lw=2.3, label="StreamingLLM 4K + 256MB Cap")
    ax.set_xlabel("Cumulative Stream Tokens (K)")
    ax.set_ylabel("Process OS Footprint (GB)")
    ax.set_ylim(2.2, max(c1["footprint_mb"].max(), c2["footprint_mb"].max()) / 1024 * 1.18)
    ax.legend(loc="upper left", fontsize=7.8)
    ax.set_title("A. Memory Boundedness (1K -> 16K tok)", loc="left")

    # Panel B: Decode Speed (tok/s) over 1K -> 16K tokens
    ax = axes[1]
    ax.plot(c1["tokens_seen"] / 1000, c1["decode_tok_s"], "o-", color=C_RED, lw=2.0, label="Unbounded KV")
    ax.plot(c2["tokens_seen"] / 1000, c2["decode_tok_s"], "s--", color=C_ORANGE, lw=2.0, label="StreamingLLM 4K (Loose)")
    ax.plot(c3["tokens_seen"] / 1000, c3["decode_tok_s"], "^-", color=C_TEAL, lw=2.3, label="StreamingLLM 4K + 256MB Cap")
    ax.set_xlabel("Cumulative Stream Tokens (K)")
    ax.set_ylabel("Decode Speed (tok/s)")
    ax.set_ylim(40, 82)
    ax.legend(loc="lower left", fontsize=7.8)
    ax.set_title("B. Constant High TPS Over Long Stream", loc="left")

    # Panel C: Sensing Dedup, OCR Recall & Evicted-Fact RAG Recall Scorecard
    ax = axes[2]
    ev = bench_c["evicted_fact_recall"]
    items = [
        ("2-Stage Dedup\nOCR Skip Rate", bench_a["dedup_skip_rate_pct"], C_NAVY),
        ("Token Savings\nvs Naive Poll", bench_a["token_reduction_pct"], C_PURPLE),
        ("FakeNotion OCR\nFact Recall", bench_a["ocr_fact_recall_pct"], C_TEAL),
        ("FTS5 RAG Recall\n(5 Planted Facts)", bench_a["fts5_rag_recall_pct"], C_TEAL),
        ("Evicted Fact @16K\n(Streaming Alone)", 100.0 if ev["streaming_alone_recalled"] else 0.0, C_RED),
        ("Evicted Fact @16K\n(Streaming + RAG)", 100.0 if ev["streaming_plus_rag_recalled"] else 0.0, C_TEAL),
    ]
    y = np.arange(len(items))
    vals = [it[1] for it in items]
    cols = [it[2] for it in items]
    bars = ax.barh(y, vals, color=cols, alpha=0.92, height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels([it[0] for it in items], fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 118)
    ax.set_xlabel("Percentage (%)")
    for bar, v in zip(bars, vals):
        ax.text(v + 2.0, bar.get_y() + bar.get_height() / 2, f"{v:.0f}%", va="center", ha="left", fontsize=8.5, fontweight="bold")
    ax.set_title("C. Sensing Dedup & Evicted-Memory RAG Value", loc="left")

    out = FIG_DIR / "fig_bench2_ablation_value.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    plot_bench1_adaptive_vs_static()
    plot_bench2_ablation_value()
