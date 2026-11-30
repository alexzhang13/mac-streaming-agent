"""Publication-grade 2x2 figure for the 6-way BF16/FP16 ablation + Ollama/llama.cpp comparison at 16K.

Reads experiments/benchmarks/results/bench_6way_bf16_16k/summary_6way_quiet_stat.json
(N=3 clean quiet-GPU replicates per method) and outputs a clutter-free paper figure with
consistent short legend names:
  - Ollama
  - llama.cpp
  - No StreamingLLM
  - Dynamic Sink
  - Ring KV (MLX)
  - Ring KV + Metal
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

RES_DIR = Path("experiments/benchmarks/results/bench_6way_bf16_16k")
OUT_LOCAL = RES_DIR / "fig_6way_bf16_16k.png"
OUT_PAPER = Path("wiki/report/figures/fig11_6way_bf16_16k.png")

METHOD_ORDER = [
    "ollama",
    "llamacpp",
    "no_streaming",
    "dynamic_sink",
    "ring_mlx",
    "ring_metal",
]

MLX_MODES = ["no_streaming", "dynamic_sink", "ring_mlx", "ring_metal"]

METHOD_STYLE = {
    "ollama":       {"label": "Ollama",           "color": "#ff7f0e", "ls": "-.", "lw": 1.6, "z": 3},
    "llamacpp":     {"label": "llama.cpp",        "color": "#8c564b", "ls": ":",  "lw": 1.9, "z": 3},
    "no_streaming": {"label": "No StreamingLLM",  "color": "#7f7f7f", "ls": "--", "lw": 1.6, "z": 3},
    "dynamic_sink": {"label": "Dynamic Sink",     "color": "#d62728", "ls": "-",  "lw": 1.7, "z": 4},
    "ring_mlx":     {"label": "Ring KV (MLX)",    "color": "#9467bd", "ls": "-.", "lw": 1.6, "z": 4},
    "ring_metal":   {"label": "Ring KV + Metal",  "color": "#1f77b4", "ls": "-",  "lw": 2.1, "z": 5},
}


def setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "semibold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linewidth": 0.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 240,
    })


def load_aligned_series(runs: list[dict], key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    min_len = min(len(r["trajectory"][key]) for r in runs)
    mat = np.array([r["trajectory"][key][:min_len] for r in runs], dtype=float)
    x = np.arange(min_len)
    mean = mat.mean(axis=0)
    sd = mat.std(axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros_like(mean)
    return x, mean, sd


def main():
    setup_style()
    summary = json.loads((RES_DIR / "summary_6way_quiet_stat.json").read_text())
    quiet_files = summary["quiet_files"]
    runs_by_mode = {
        m: [json.loads((RES_DIR / fn).read_text()) for fn in quiet_files[m]]
        for m in METHOD_ORDER
    }

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.8))
    ax_lat, ax_phys = axes[0, 0], axes[0, 1]
    ax_spk, ax_bar = axes[1, 0], axes[1, 1]

    # 16K wrap / KVCache-grow boundaries at decoded token 192 (16,384) and 448 (16,640)
    wrap_steps = [192, 448]

    for m in METHOD_ORDER:
        st = METHOD_STYLE[m]
        runs = runs_by_mode[m]

        # (a) Per-token decode latency (ms)
        x, mean, sd = load_aligned_series(runs, "ms")
        ax_lat.plot(x, mean, color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"], zorder=st["z"])
        ax_lat.fill_between(x, np.maximum(0.0, mean - sd), mean + sd, color=st["color"], alpha=0.12, lw=0, zorder=st["z"] - 1)

        # (b) OS Dirty Memory Footprint (ri_phys_footprint, MiB)
        x, mean, sd = load_aligned_series(runs, "phys_mb")
        ax_phys.plot(x, mean, color=st["color"], ls=st["ls"], lw=st["lw"], zorder=st["z"])
        ax_phys.fill_between(x, mean - sd, mean + sd, color=st["color"], alpha=0.12, lw=0, zorder=st["z"] - 1)

    # (c) Per-token transient GPU allocation spike (MLX peak - active) for the 4 MLX ablations
    for m in MLX_MODES:
        st = METHOD_STYLE[m]
        runs = runs_by_mode[m]
        x, mean, sd = load_aligned_series(runs, "mlx_spike_mb")
        ax_spk.plot(x, mean, color=st["color"], ls=st["ls"], lw=st["lw"], zorder=st["z"])
        ax_spk.fill_between(x, np.maximum(0.0, mean - sd), mean + sd, color=st["color"], alpha=0.12, lw=0, zorder=st["z"] - 1)

    for ax in (ax_lat, ax_phys, ax_spk):
        for ws in wrap_steps:
            ax.axvline(ws, color="#666666", ls=":", lw=0.9, alpha=0.65, zorder=1)
        ax.set_xlabel("Decoded Token")

    ax_lat.set_title("(a) Per-Token Decode Latency")
    ax_lat.set_ylabel("Latency (ms / token)")
    ax_lat.set_ylim(0, 105)

    ax_phys.set_title("(b) OS Dirty Memory Footprint")
    ax_phys.set_ylabel("Dirty RAM (MiB)")
    ax_phys.set_ylim(500, 5600)

    ax_spk.set_title("(c) Transient GPU Allocation Spike (MLX)")
    ax_spk.set_ylabel("Peak − Active GPU RAM (MiB)")
    ax_spk.set_ylim(0, 540)

    # (d) Grouped bars: Avg decode throughput vs Worst-case tail floor (95% CI)
    idx = np.arange(len(METHOD_ORDER))
    w = 0.36
    avg_means = [summary["stats"][m]["server_decode_tok_s"]["mean"] for m in METHOD_ORDER]
    avg_cis   = [summary["stats"][m]["server_decode_tok_s"]["ci95"] for m in METHOD_ORDER]
    min_means = [summary["stats"][m]["decode_min_tok_s"]["mean"] for m in METHOD_ORDER]
    min_cis   = [summary["stats"][m]["decode_min_tok_s"]["ci95"] for m in METHOD_ORDER]
    colors    = [METHOD_STYLE[m]["color"] for m in METHOD_ORDER]
    xlabels   = [METHOD_STYLE[m]["label"] for m in METHOD_ORDER]

    ax_bar.bar(
        idx - w / 2, avg_means, width=w, yerr=avg_cis, capsize=3,
        color=colors, alpha=0.88, edgecolor="white", linewidth=0.6,
    )
    ax_bar.bar(
        idx + w / 2, min_means, width=w, yerr=min_cis, capsize=3,
        color=colors, alpha=0.34, edgecolor=colors, linewidth=0.9, hatch="//",
    )
    ax_bar.set_title("(d) Decode Speed vs. Tail Floor")
    ax_bar.set_ylabel("Throughput (tokens / s)")
    ax_bar.set_xticks(idx)
    ax_bar.set_xticklabels(xlabels, rotation=18, ha="right")
    ax_bar.set_ylim(0, 74)
    ax_bar.legend(
        handles=[
            Patch(facecolor="#555555", alpha=0.85, label="Average"),
            Patch(facecolor="#555555", alpha=0.30, edgecolor="#333333", hatch="//", label="Worst-case floor"),
        ],
        frameon=False, loc="upper left", fontsize=8.5,
    )

    handles, labels = ax_lat.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", ncol=6, frameon=False,
        bbox_to_anchor=(0.5, 0.99), columnspacing=1.2, handlelength=2.1,
    )

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    OUT_LOCAL.parent.mkdir(parents=True, exist_ok=True)
    OUT_PAPER.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_LOCAL, bbox_inches="tight")
    fig.savefig(OUT_PAPER, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {OUT_LOCAL}")
    print(f"Saved -> {OUT_PAPER}")


if __name__ == "__main__":
    main()
