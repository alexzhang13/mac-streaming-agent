"""Publication-grade 2x2 figure for the 60,000-decoded-token multi-turn benchmark (BF16/FP16).

Reads experiments/benchmarks/results/bench_60k_multiturn/*.json and renders a clean,
clutter-free paper figure with:
  - Log-scale per-token decode latency (rolling median + spike envelope)
  - Active Unified Memory (GiB) over decoded tokens (no 'dirty memory' jargon)
  - Per-turn decode throughput (tok/s) over decoded tokens
  - Cumulative decoded tokens vs. wall-clock time (minutes)

Consistent 1-row 5-method top legend matching Figures 9-11:
  Ollama | llama.cpp | No StreamingLLM | Dynamic Sink | Ring KV + Metal
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES_DIR = Path("experiments/benchmarks/results/bench_60k_multiturn")
OUT_LOCAL = RES_DIR / "fig_60k_multiturn.png"
OUT_PAPER = Path("wiki/report/figures/fig12_60k_multiturn.png")

METHOD_ORDER = [
    "ollama",
    "llamacpp",
    "no_streaming",
    "dynamic_sink",
    "ring_metal",
]

METHOD_STYLE = {
    "ollama":       {"label": "Ollama",           "color": "#ff7f0e", "ls": "-.", "lw": 1.7, "z": 3},
    "llamacpp":     {"label": "llama.cpp",        "color": "#8c564b", "ls": ":",  "lw": 1.9, "z": 3},
    "no_streaming": {"label": "No StreamingLLM",  "color": "#7f7f7f", "ls": "--", "lw": 1.7, "z": 3},
    "dynamic_sink": {"label": "Dynamic Sink",     "color": "#d62728", "ls": "-",  "lw": 1.6, "z": 4},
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


def bin_series(arr: np.ndarray, bin_size: int = 250) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bin a 60k-length array into (x_k, median, p99, max) without hiding spikes."""
    n_bins = len(arr) // bin_size
    if n_bins == 0:
        x = np.arange(len(arr)) / 1000.0
        return x, arr, arr, arr
    mat = arr[: n_bins * bin_size].reshape(n_bins, bin_size)
    x_k = (np.arange(n_bins) * bin_size + bin_size / 2.0) / 1000.0
    med = np.median(mat, axis=1)
    p99 = np.percentile(mat, 99, axis=1)
    mx = np.max(mat, axis=1)
    return x_k, med, p99, mx


def main():
    setup_style()
    data = {}
    for m in METHOD_ORDER:
        p = RES_DIR / f"{m}.json"
        if p.exists():
            data[m] = json.loads(p.read_text())

    if not data:
        raise FileNotFoundError(f"No result files found in {RES_DIR}")

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.8))
    ax_lat, ax_mem = axes[0, 0], axes[0, 1]
    ax_tps, ax_wall = axes[1, 0], axes[1, 1]

    for m in METHOD_ORDER:
        if m not in data:
            continue
        rec = data[m]
        st = METHOD_STYLE[m]
        ms = np.array(rec["tok_ms"], dtype=float)
        mem = np.array(rec["tok_mem_gib"], dtype=float)
        wall_min = np.array(rec["tok_wall_s"], dtype=float) / 60.0
        turns = rec["turns"]

        # (a) Per-token decode latency (log scale): bold binned median + thin max-spike envelope
        x_k, med, _, mx = bin_series(ms, bin_size=250)
        ax_lat.plot(x_k, med, color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"], zorder=st["z"])
        ax_lat.fill_between(x_k, med, mx, color=st["color"], alpha=0.14, lw=0, zorder=st["z"] - 1)

        # (b) Active Unified Memory (GiB): binned median + max peak band
        xm_k, mem_med, _, mem_mx = bin_series(mem, bin_size=250)
        ax_mem.plot(xm_k, mem_med, color=st["color"], ls=st["ls"], lw=st["lw"], zorder=st["z"])
        ax_mem.fill_between(xm_k, mem_med, mem_mx, color=st["color"], alpha=0.14, lw=0, zorder=st["z"] - 1)

        # (c) Per-turn decode throughput (tok/s) vs decoded tokens (K)
        tx_k = np.array([t["decoded_cum"] / 1000.0 for t in turns], dtype=float)
        # Compute turn decode tok/s cleanly from median ms
        t_tps = np.array([1000.0 / max(t["decode_med_ms"], 1e-3) for t in turns], dtype=float)
        ax_tps.plot(tx_k, t_tps, color=st["color"], ls=st["ls"], lw=st["lw"], zorder=st["z"])

        # (d) Cumulative decoded tokens (K) vs wall-clock time (minutes)
        step = max(1, len(wall_min) // 600)
        cum_k = np.arange(1, len(wall_min) + 1) / 1000.0
        ax_wall.plot(wall_min[::step], cum_k[::step], color=st["color"], ls=st["ls"], lw=st["lw"], zorder=st["z"])

    # Mark 16K streaming wrap onset (~15K decoded tokens once ~1K prompt overhead is included)
    for ax in (ax_lat, ax_mem, ax_tps):
        ax.axvline(15.0, color="#666666", ls=":", lw=0.95, alpha=0.7, zorder=1)
        ax.set_xlabel("Decoded Tokens (K)")
        ax.set_xlim(0, 61)

    ax_lat.set_title("(a) Per-Token Decode Latency (Log Scale)")
    ax_lat.set_ylabel("Latency (ms / token)")
    ax_lat.set_yscale("log")
    ax_lat.set_ylim(10, 300)

    ax_mem.set_title("(b) Active Unified Memory")
    ax_mem.set_ylabel("Active Unified Memory (GiB)")
    ax_mem.set_ylim(bottom=2.5)

    ax_tps.set_title("(c) Per-Turn Decode Throughput")
    ax_tps.set_ylabel("Throughput (tokens / s)")
    ax_tps.set_ylim(bottom=0)

    ax_wall.set_title("(d) Cumulative Output vs. Wall-Clock Time")
    ax_wall.set_xlabel("Elapsed Wall-Clock Time (minutes)")
    ax_wall.set_ylabel("Decoded Tokens (K)")
    ax_wall.set_ylim(0, 62)

    handles, labels = ax_lat.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", ncol=5, frameon=False,
        bbox_to_anchor=(0.5, 0.99), columnspacing=1.4, handlelength=2.2,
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
