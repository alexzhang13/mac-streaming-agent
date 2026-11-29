"""Generate publication-quality 300-DPI figures for the M4 Pro StreamingLLM study.

Run with an environment that has matplotlib + pandas + numpy:
    /Users/alzhang/anaconda3/bin/python experiments/study/make_plots.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
FIGURES = Path(__file__).resolve().parent / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

# Clean academic paper styling
mpl.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 220,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#cccccc",
        "legend.fontsize": 9,
    }
)

C_NAVY = "#1b3a57"
C_TEAL = "#1f9d8b"
C_ORANGE = "#e07a2f"
C_RED = "#c93b3b"
C_PURPLE = "#6f4e9e"
C_GRAY = "#6c757d"
C_GOLD = "#d4a017"


def _phase_spans(df: pd.DataFrame) -> list[tuple[str, float, float]]:
    spans = []
    cur = None
    start = 0.0
    for t, p in zip(df["t"], df["phase"]):
        if p != cur:
            if cur is not None:
                spans.append((cur, start, t))
            cur = p
            start = t
    if cur is not None:
        spans.append((cur, start, float(df["t"].iloc[-1])))
    return spans


def _smooth(s: pd.Series, win: int = 3) -> pd.Series:
    return s.rolling(win, min_periods=1, center=True).mean()


# ==============================================================================
# FIG 1: Exp 1 — Reference Baseline Profile of Real Loaded Qwen3.5-4B
# ==============================================================================
def make_fig1() -> None:
    d = RESULTS / "exp1_llm_baseline"
    df = pd.read_csv(d / "samples.csv")
    meta = json.loads((d / "summary.json").read_text())

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.2), sharex=True)
    fig.suptitle(
        "Fig 1. Reference Profile: Qwen3.5-4B (4-bit MLX, 2K ctx) — Load, Full Decode, Instant Pause, & Unload\n"
        "Apple M4 Pro (24 GB Unified Memory, macOS 26.5.2, AC Power, Zero-Root IOReport + IOHID + AppleSMC)",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )

    spans = _phase_spans(df)
    phase_colors = {
        "idle": ("#e9ecef", "Idle"),
        "load": ("#fff3cd", ""),
        "prefill": ("#fff3cd", "Load"),
        "decode_full": ("#fde2e2", "Full Decode (66.4 tok/s)"),
        "paused_cooldown": ("#d8f3dc", "Instant Pause\n(11.2 ms)"),
        "unloaded": ("#dbeafe", "Unload\n(96 ms)"),
    }
    for ax in axes:
        for ph, x0, x1 in spans:
            col, _ = phase_colors.get(ph, ("#f8f9fa", ""))
            ax.axvspan(x0, x1, color=col, alpha=0.45, zorder=0)
    # Phase labels on top axis
    for ph, x0, x1 in spans:
        _, lbl = phase_colors.get(ph, ("", ""))
        if lbl and (x1 - x0) > 2.5:
            axes[0].text(
                (x0 + x1) / 2,
                63.5,
                lbl,
                ha="center",
                va="top",
                fontsize=8.8,
                fontweight="bold",
                color="#222222",
            )

    # Panel A: Power breakdown
    ax = axes[0]
    mem_sub = df["dram_power_w"].fillna(0) + df["mem_ctrl_power_w"].fillna(0)
    ax.plot(df["t"], _smooth(df["system_power_w"], 3), color=C_NAVY, lw=2.2, label="Total System Power (SMC PSTR)")
    ax.plot(df["t"], _smooth(df["gpu_power_w"], 3), color=C_RED, lw=1.8, label="GPU Power (IOReport)")
    ax.plot(df["t"], _smooth(mem_sub, 3), color=C_ORANGE, lw=1.8, label="DRAM + MemCtrl (AMCC+DCS)")
    ax.plot(df["t"], _smooth(df["cpu_power_w"], 3), color=C_TEAL, lw=1.5, ls="--", label="CPU Power (E+P clusters)")
    ax.set_ylabel("Power (W)")
    ax.set_ylim(0, 68)
    ax.legend(loc="center right", ncol=2)
    ax.set_title("A. Power Breakdown — Decode adds +40 W (14.3 W GPU + 14.0 W DRAM/Fabric); Pause cuts power in 11 ms", loc="left", fontsize=10.5)

    # Panel B: GPU utilization + Die Temp
    ax = axes[1]
    l1 = ax.plot(df["t"], _smooth(df["gpu_active_pct"], 3), color=C_RED, lw=1.8, label="GPU Active (%)")
    l2 = ax.plot(df["t"], _smooth(df["pcpu_active_pct"], 3), color=C_TEAL, lw=1.4, ls="--", label="P-Core Active (%)")
    ax.set_ylabel("Utilization (%)")
    ax.set_ylim(0, 112)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l3 = ax2.plot(df["t"], _smooth(df["die_temp_max_c"], 3), color=C_PURPLE, lw=2.0, label="Peak SoC Die Temp (°C)")
    l4 = ax2.plot(df["t"], _smooth(df["die_temp_mean_c"], 3), color=C_PURPLE, lw=1.3, ls=":", label="Mean SoC Die Temp (°C)")
    ax2.set_ylabel("Die Temp (°C)", color=C_PURPLE)
    ax2.tick_params(axis="y", colors=C_PURPLE)
    ax2.set_ylim(28, 56)
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [l.get_label() for l in lines], loc="lower right", ncol=2)
    ax.set_title("B. Compute Saturation & Die Temp — GPU pinned at 99.97% (P-state 15/15) while P-Cores stay at ~11%", loc="left")

    # Panel C: Memory
    ax = axes[2]
    ax.plot(df["t"], df["agent_footprint_mb"] / 1000.0, color=C_NAVY, lw=2.2, label="Agent OS Footprint (GB)")
    ax.plot(df["t"], df["mlx_active_mb"] / 1000.0, color=C_TEAL, lw=1.7, label="MLX Active Memory (GB)")
    ax.plot(df["t"], df["mlx_cache_mb"] / 1000.0, color=C_ORANGE, lw=1.6, ls="--", label="MLX Buffer Cache (GB)")
    ax.set_ylabel("Agent Memory (GB)")
    ax.set_ylim(0, 3.8)
    ax.set_xlabel("Elapsed Time (seconds)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l_host = ax2.plot(df["t"], df["mem_used_gib"], color=C_GRAY, lw=1.6, ls=":", label="Host Mem Used (GiB)")
    ax2.set_ylabel("Host Mem Used (GiB)", color=C_GRAY)
    ax2.set_ylim(16.5, 22.5)
    lns = ax.get_lines() + l_host
    ax.legend(lns, [l.get_label() for l in lns], loc="lower left", ncol=2)
    ax.set_title("C. Unified Memory — Unload immediately returns 2.95 GB of OS footprint (3.13 -> 0.18 GB) in 96 ms", loc="left")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = FIGURES / "fig1_llm_baseline.png"
    plt.savefig(out_path)
    plt.close(fig)
    print("Wrote", out_path)


# ==============================================================================
# FIG 2: Exp 2 — Foreground Interference Matrix + QoS-on-GPU
# ==============================================================================
def make_fig2() -> None:
    d = RESULTS / "exp2_interference"
    meta = json.loads((d / "summary.json").read_text())
    fg = meta["fg_stats"]
    ph = meta["phases"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    fig.suptitle(
        "Fig 2. Multi-Axis Foreground Interference & Why OS Thread QoS Does Not Throttle MLX GPU Decode\n"
        "Concurrent Unthrottled Qwen3.5-4B Decode vs. Independent Foreground User Workloads (Apple M4 Pro, 24 GB)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )

    # Panel A: Foreground Latency Slowdown (%)
    ax = axes[0]
    wls = [
        ("FG-MemBW\n(NumPy+zlib)", "solo_fg_membw", "both_fg_membw"),
        ("FG-GPU\n(Metal GEMM)", "solo_fg_gpu", "both_fg_gpu"),
        ("FG-CPU-UI\n(6-core + UI)", "solo_fg_cpu_ui", "both_fg_cpu_ui"),
    ]
    mean_inc = [(fg[b]["mean"] / fg[s]["mean"] - 1.0) * 100.0 for _, s, b in wls]
    p99_inc = [(fg[b]["p99"] / fg[s]["p99"] - 1.0) * 100.0 for _, s, b in wls]
    x = np.arange(len(wls))
    w = 0.35
    b1 = ax.bar(x - w / 2, mean_inc, w, color=C_NAVY, label="Mean Latency Increase (%)")
    b2 = ax.bar(x + w / 2, p99_inc, w, color=C_RED, label="p99 Tail Latency Increase (%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"+{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([n for n, _, _ in wls])
    ax.set_ylabel("Foreground Latency Slowdown (%)")
    ax.set_ylim(0, 52)
    ax.legend(loc="upper right")
    ax.set_title("A. Foreground Slowdown (+Background LLM)", loc="left")

    # Panel B: Power & Thermal Surge
    ax = axes[1]
    labels_b = ["FG-GPU", "FG-MemBW", "FG-CPU-UI"]
    solo_p = [ph["solo_fg_gpu"]["system_power_w"], ph["solo_fg_membw"]["system_power_w"], ph["solo_fg_cpu_ui"]["system_power_w"]]
    both_p = [ph["both_fg_gpu"]["system_power_w"], ph["both_fg_membw"]["system_power_w"], ph["both_fg_cpu_ui"]["system_power_w"]]
    solo_t = [ph["solo_fg_gpu"]["die_temp_max_c"], ph["solo_fg_membw"]["die_temp_max_c"], ph["solo_fg_cpu_ui"]["die_temp_max_c"]]
    both_t = [ph["both_fg_gpu"]["die_temp_max_c"], ph["both_fg_membw"]["die_temp_max_c"], ph["both_fg_cpu_ui"]["die_temp_max_c"]]
    x = np.arange(len(labels_b))
    b1 = ax.bar(x - w / 2, solo_p, w, color=C_TEAL, label="Solo User App (W)")
    b2 = ax.bar(x + w / 2, both_p, w, color=C_ORANGE, label="+ Background LLM (W)")
    for i in range(len(labels_b)):
        ax.text(x[i] - w / 2, solo_p[i] + 1.5, f"{solo_p[i]:.0f}W\n({solo_t[i]:.0f}°C)", ha="center", va="bottom", fontsize=7.8)
        ax.text(x[i] + w / 2, both_p[i] + 1.5, f"{both_p[i]:.0f}W\n({both_t[i]:.0f}°C)", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_b)
    ax.set_ylabel("Total System Power (W)")
    ax.set_ylim(0, 105)
    ax.legend(loc="upper right")
    ax.set_title("B. Power & Peak Die Temp Cost", loc="left")

    # Panel C: QoS has NO effect on MLX GPU decode!
    ax = axes[2]
    q_keys = [("Background\n(0x09)", "qos_bg_fg_gpu"), ("Utility\n(0x11)", "qos_util_fg_gpu"), ("Interactive\n(0x21)", "qos_inter_fg_gpu")]
    fg_ms = [fg[k]["mean"] for _, k in q_keys]
    toks = [ph[k]["agent_tok_s"] for _, k in q_keys]
    x = np.arange(len(q_keys))
    b1 = ax.bar(x - w / 2, fg_ms, w, color=C_PURPLE, label="FG-GPU Frame (ms)")
    ax.axhline(fg["solo_fg_gpu"]["mean"], color=C_TEAL, ls="--", lw=1.4, label=f"Solo FG-GPU ({fg['solo_fg_gpu']['mean']:.2f} ms)")
    ax.set_ylabel("FG-GPU Frame Time (ms)")
    ax.set_ylim(0, 16.5)
    ax.set_xticks(x)
    ax.set_xticklabels([n for n, _ in q_keys])
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8.5)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    b2 = ax2.bar(x + w / 2, toks, w, color=C_GRAY, alpha=0.85, label="LLM Speed (tok/s)")
    for bar in b2:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8.5)
    ax2.set_ylabel("Agent Decode (tok/s)", color=C_GRAY)
    ax2.set_ylim(0, 20)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8)
    ax.set_title("C. Thread QoS Fails on MLX GPU", loc="left")

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    out_path = FIGURES / "fig2_interference_and_qos.png"
    plt.savefig(out_path)
    plt.close(fig)
    print("Wrote", out_path)


# ==============================================================================
# FIG 3: Exp 3 — Token Pacing, Superlinear DVFS Power Scaling, & Pareto Frontier
# ==============================================================================
def make_fig3() -> None:
    d = RESULTS / "exp3_pacing_sweep"
    meta = json.loads((d / "summary.json").read_text())
    membw = json.loads((d / "membw_pacing.json").read_text())
    ph = meta["phases"]
    fg = meta["fg_stats"]

    duties = [0, 10, 25, 50, 100]
    solo_sys = [ph[f"solo_dc_{dc}"]["system_power_w"] for dc in duties]
    solo_gpu = [ph[f"solo_dc_{dc}"]["gpu_power_w"] for dc in duties]
    solo_mem = [ph[f"solo_dc_{dc}"]["dram_power_w"] + ph[f"solo_dc_{dc}"]["mem_ctrl_power_w"] for dc in duties]
    solo_ps = [ph[f"solo_dc_{dc}"]["gpu_pstate_weighted"] for dc in duties]
    solo_tok = [ph[f"solo_dc_{dc}"]["agent_tok_s"] for dc in duties]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    fig.suptitle(
        "Fig 3. On-the-Fly Token Pacing: Superlinear Power Savings (GPU DVFS) & Interference Pareto Frontier\n"
        "Qwen3.5-4B (4-bit MLX) across Duty Cycles 0% (Paused Resident) to 100% (Unthrottled)",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Solo Power & GPU P-State vs Duty Cycle
    ax = axes[0, 0]
    ax.plot(duties, solo_sys, "o-", color=C_NAVY, lw=2.2, ms=6, label="Total System Power (W)")
    ax.plot(duties, solo_gpu, "s-", color=C_RED, lw=1.9, ms=5.5, label="GPU Power (W)")
    ax.plot(duties, solo_mem, "^-", color=C_ORANGE, lw=1.9, ms=5.5, label="DRAM + MemCtrl (W)")
    for dc, pw, tk in zip(duties, solo_sys, solo_tok):
        ox, oy = (8, -24) if dc == 10 else ((10, -24) if dc == 25 else (0, 8))
        ax.annotate(f"{pw:.1f}W\n({tk:.1f} t/s)", (dc, pw), textcoords="offset points", xytext=(ox, oy), ha="center", fontsize=7.6)
    ax.set_xlabel("Token Pacing Duty Cycle (%)")
    ax.set_ylabel("Power (W)")
    ax.set_ylim(0, 68)
    ax.set_xlim(-6, 108)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l_ps = ax2.plot(duties, solo_ps, "D--", color=C_PURPLE, lw=1.6, ms=5, label="GPU P-State (0–15)")
    ax2.set_ylabel("Avg Active GPU P-State", color=C_PURPLE)
    ax2.set_ylim(0, 17.5)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8)
    ax.set_title("A. Superlinear Power Scaling via GPU DVFS", loc="left")

    # Panel B: Energy per Token (J/tok) — DVFS Efficiency Win!
    ax = axes[0, 1]
    nz_duties = [10, 25, 50, 100]
    idle_w = solo_sys[0]
    sys_j_tok = [(ph[f"solo_dc_{dc}"]["system_power_w"] - idle_w) / ph[f"solo_dc_{dc}"]["agent_tok_s"] for dc in nz_duties]
    gpu_j_tok = [ph[f"solo_dc_{dc}"]["gpu_power_w"] / ph[f"solo_dc_{dc}"]["agent_tok_s"] for dc in nz_duties]
    x = np.arange(len(nz_duties))
    w = 0.35
    b1 = ax.bar(x - w / 2, sys_j_tok, w, color=C_NAVY, label="Incremental System Energy (J/tok)")
    b2 = ax.bar(x + w / 2, gpu_j_tok, w, color=C_TEAL, label="GPU Energy Only (J/tok)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{dc}%\n({ph[f'solo_dc_{dc}']['agent_tok_s']:.1f} t/s)" for dc in nz_duties])
    ax.set_ylabel("Energy per Generated Token (Joules / tok)")
    ax.set_ylim(0, 1.32)
    ax.legend(loc="upper right")
    ax.set_title("B. DVFS Makes Low-Duty Pacing More GPU-Efficient", loc="left")

    # Panel C: Pareto Frontier vs FG-MemBW Slowdown
    ax = axes[1, 0]
    mb_dcs = [0, 25, 50, 100]
    base_mb = membw["membw_dc_0"]["batch_ms_mean"]
    mb_toks = [membw[f"membw_dc_{dc}"]["agent_tok_s"] for dc in mb_dcs]
    mb_slow = [(membw[f"membw_dc_{dc}"]["batch_ms_mean"] / base_mb - 1.0) * 100.0 for dc in mb_dcs]
    mb_p99 = [(membw[f"membw_dc_{dc}"]["batch_ms_p99"] / membw["membw_dc_0"]["batch_ms_p99"] - 1.0) * 100.0 for dc in mb_dcs]
    ax.plot(mb_toks, mb_slow, "o-", color=C_RED, lw=2.2, ms=7, label="Mean Slowdown (%)")
    ax.plot(mb_toks, mb_p99, "s--", color=C_ORANGE, lw=1.8, ms=6, label="p99 Slowdown (%)")
    for dc, tk, sl in zip(mb_dcs, mb_toks, mb_slow):
        ax.annotate(f"{dc}% duty\n(+{sl:.1f}%)", (tk, sl), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.2)
    ax.set_xlabel("Concurrent Agent Decode Rate (tok/s)")
    ax.set_ylabel("FG-MemBW Latency Slowdown (%)")
    ax.set_ylim(-2, 42)
    ax.set_xlim(-5, 74)
    ax.legend(loc="upper left")
    ax.set_title("C. Pareto Frontier: Agent Speed vs. FG-MemBW Contention", loc="left")

    # Panel D: Pareto Frontier vs FG-GPU Latency
    ax = axes[1, 1]
    gpu_dcs = [0, 10, 25, 50, 100]
    gpu_toks = [ph[f"conc_dc_{dc}"]["agent_tok_s"] for dc in gpu_dcs]
    gpu_mean = [fg[f"conc_dc_{dc}"]["frame_ms_mean"] for dc in gpu_dcs]
    gpu_p99 = [fg[f"conc_dc_{dc}"]["frame_ms_p99"] for dc in gpu_dcs]
    ax.plot(gpu_toks, gpu_mean, "o-", color=C_NAVY, lw=2.2, ms=7, label="FG-GPU Mean Frame (ms)")
    ax.plot(gpu_toks, gpu_p99, "s--", color=C_PURPLE, lw=1.8, ms=6, label="FG-GPU p99 Frame (ms)")
    for dc, tk, ms in zip(gpu_dcs, gpu_toks, gpu_mean):
        off_y = -18 if dc in (10, 25) else 8
        ax.annotate(f"{dc}%", (tk, ms), textcoords="offset points", xytext=(0, off_y), ha="center", fontsize=8.3, fontweight="bold")
    ax.set_xlabel("Concurrent Agent Decode Rate (tok/s)")
    ax.set_ylabel("FG-GPU Frame Latency (ms)")
    ax.set_ylim(9.7, 11.9)
    ax.set_xlim(-1, 15.5)
    ax.legend(loc="upper left")
    ax.set_title("D. Pareto Frontier: Agent Speed vs. FG-GPU Latency", loc="left")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = FIGURES / "fig3_pacing_pareto.png"
    plt.savefig(out_path)
    plt.close(fig)
    print("Wrote", out_path)


# ==============================================================================
# FIG 4: Exp 4 — Live Memory Mitigation Waterfall + 9B/14B Scaling Projection
# ==============================================================================
def make_fig4() -> None:
    d = RESULTS / "exp4_memory_mitigations"
    meta = json.loads((d / "summary.json").read_text())
    steps = {s["step"]: s for s in meta["steps"]}

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.suptitle(
        "Fig 4. Unified Memory Mitigation Waterfall (Measured 4B at 8K Context) & 9B/14B Scaling Projection\n"
        "Clearing MLX's Buffer Cache & Full Unload Move Gigabytes in <70 ms; Shrinking KV Only Moves ~186 MB",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Waterfall stacked bar
    ax = axes[0]
    order = [
        ("2_full_8k_loose_cache", "8K ctx +\n1.5G Cache"),
        ("3_clear_cache_cap64", "clear_cache()\n(28.9 ms)"),
        ("4_shrink_kv_2048", "KV->2048\n(14.8 ms)"),
        ("5_shrink_kv_512", "KV->512\n(2.1 ms)"),
        ("6_model_unloaded", "Unload\n(69.1 ms)"),
        ("7_warm_reloaded", "Warm Reload\n(1.26 s)"),
    ]
    x = np.arange(len(order))
    kv = np.array([steps[k]["kv_mb"] / 1000.0 for k, _ in order])
    weights = np.array([max(0.0, steps[k]["mlx_active_mb"] - steps[k]["kv_mb"]) / 1000.0 for k, _ in order])
    cache = np.array([steps[k]["mlx_cache_mb"] / 1000.0 for k, _ in order])
    tot_fp = np.array([steps[k]["agent_footprint_mb"] / 1000.0 for k, _ in order])
    other = np.maximum(0.0, tot_fp - (weights + kv + cache))

    w = 0.56
    ax.bar(x, weights, w, color=C_NAVY, label="Model Weights (MLX Active − KV)")
    ax.bar(x, kv, w, bottom=weights, color=C_TEAL, label="KV + Recurrent Cache")
    ax.bar(x, cache, w, bottom=weights + kv, color=C_ORANGE, label="MLX Dead Buffer Cache")
    ax.bar(x, other, w, bottom=weights + kv + cache, color=C_GRAY, alpha=0.65, label="Python / Metal Runtime Overhead")

    for i, total in enumerate(tot_fp):
        ax.text(i, total + 0.10, f"{total:.2f} GB", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    # Delta callouts
    ax.annotate("−1.61 GB\n(0 ctx lost!)", xy=(1, 3.15), xytext=(1.3, 4.15),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.3), fontsize=8.5, fontweight="bold", color=C_RED, ha="center")
    ax.annotate("only −0.19 GB\n(8K->512)", xy=(3, 2.95), xytext=(2.85, 3.85),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3), fontsize=8.3, fontweight="bold", color=C_TEAL, ha="center")
    ax.annotate("−2.61 GB\nfreed in 69 ms", xy=(4, 0.45), xytext=(4.0, 2.1),
                arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.3), fontsize=8.5, fontweight="bold", color=C_NAVY, ha="center")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=8.8)
    ax.set_ylabel("Process OS Physical Footprint (GB)")
    ax.set_ylim(0, 5.3)
    ax.legend(loc="upper right", fontsize=8.2)
    ax.set_title("A. Measured Live Memory Waterfall (Qwen3.5-4B)", loc="left")

    # Panel B: 4B Measured vs 9B / 14B Analytical Projection on 24 GB Mac
    ax = axes[1]
    models = ["4B (4-bit)\nMeasured", "9B (4-bit)\nProjected*", "14B (4-bit)\nProjected*"]
    desktop = np.array([17.5, 17.5, 17.5])
    m_weights = np.array([2.37, 5.3, 8.2])
    m_kv8k = np.array([0.32, 0.55, 0.80])
    m_ovh = np.array([0.30, 0.45, 0.55])
    x2 = np.arange(len(models))
    ax.bar(x2, desktop, 0.52, color="#adb5bd", label="Typical Desktop Apps (~17.5 GB)")
    ax.bar(x2, m_weights, 0.52, bottom=desktop, color=C_NAVY, label="Model Weights (4-bit)")
    ax.bar(x2, m_kv8k, 0.52, bottom=desktop + m_weights, color=C_TEAL, label="8K KV Cache")
    ax.bar(x2, m_ovh, 0.52, bottom=desktop + m_weights + m_kv8k, color=C_ORANGE, label="MLX Cap + Runtime")
    ax.axhline(24.0, color=C_RED, ls="--", lw=2.0, label="24 GB Unified RAM Ceiling")
    totals = desktop + m_weights + m_kv8k + m_ovh
    for i, t in enumerate(totals):
        col = C_RED if t > 24.0 else "#222222"
        ax.text(i, t + 0.4, f"{t:.1f} GB", ha="center", va="bottom", fontsize=9, fontweight="bold", color=col)
    ax.set_xticks(x2)
    ax.set_xticklabels(models)
    ax.set_ylabel("Total Memory Demand (GB)")
    ax.set_ylim(0, 35.0)
    ax.legend(loc="upper left", fontsize=7.8)
    ax.set_title("B. 24 GB Budget: Why 9B/14B Require Unload", loc="left")
    ax.text(0.02, 0.02, "*9B/14B weights & KV scaled analytically from 4B measurements.", transform=ax.transAxes, fontsize=7.5, color="#555555")

    plt.tight_layout(rect=[0, 0, 1, 0.91])
    out_path = FIGURES / "fig4_memory_waterfall.png"
    plt.savefig(out_path)
    plt.close(fig)
    print("Wrote", out_path)


# ==============================================================================
# FIG 5: Exp 5 — Sustained Heating & Live Mitigation While User Keeps Running
# ==============================================================================
def make_fig5() -> None:
    d = RESULTS / "exp5_thermal_mitigation"
    df = pd.read_csv(d / "samples.csv")
    meta = json.loads((d / "summary.json").read_text())

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.2), sharex=True)
    fig.suptitle(
        "Fig 5. Sustained Heat-Up & Mitigation Boundary: Pausing LLM Restores Speed, Not Cooling While User Saturates GPU\n"
        "pmset -g therm Reported 'No Thermal Warning' Throughout — Even at 80.7 °C Peak Die Temp & 3,554 RPM Fans",
        fontsize=11.0,
        fontweight="bold",
        y=0.98,
    )

    spans = _phase_spans(df)
    pinfo = {
        "1_idle_cool": ("#e9ecef", "Idle"),
        "2_sustained_heat": ("#fde2e2", "User FG-GPU + FG-CPU + Unthrottled LLM"),
        "3_mitigated_user_active": ("#fff3cd", "LLM Paused\n(User Still Active)"),
        "4_full_cooldown": ("#d8f3dc", "Full\nCooldown"),
    }
    mit_t = None
    for ph, x0, x1 in spans:
        if ph == "3_mitigated_user_active":
            mit_t = x0
        col, _ = pinfo.get(ph, ("#f8f9fa", ""))
        for ax in axes:
            ax.axvspan(x0, x1, color=col, alpha=0.45, zorder=0)
            if mit_t is not None and ph == "3_mitigated_user_active":
                ax.axvline(mit_t, color=C_RED, ls="--", lw=1.6)
    for ph, x0, x1 in spans:
        _, lbl = pinfo.get(ph, ("", ""))
        if lbl:
            axes[0].text((x0 + x1) / 2, 85.5, lbl, ha="center", va="top", fontsize=8.8, fontweight="bold", color="#222")

    # Panel A: Die Temp + Fan RPM
    ax = axes[0]
    l1 = ax.plot(df["t"], _smooth(df["die_temp_max_c"], 3), color=C_RED, lw=2.1, label="Peak Die Temp (°C)")
    l2 = ax.plot(df["t"], _smooth(df["die_temp_mean_c"], 3), color=C_ORANGE, lw=1.6, ls="--", label="Mean Die Temp (°C)")
    ax.set_ylabel("Die Temp (°C)")
    ax.set_ylim(44, 88)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l3 = ax2.plot(df["t"], df["fan0_rpm"], color=C_NAVY, lw=1.8, label="Fan 0 Speed (RPM)")
    ax2.set_ylabel("Fan Speed (RPM)", color=C_NAVY)
    ax2.set_ylim(0, 4200)
    lns = l1 + l2 + l3
    ax.legend(lns, [l.get_label() for l in lns], loc="lower right", ncol=3)
    ax.set_title("A. Die Temperature & Fan Spin-Up (pmset Thermal Warning = NONE the Entire Run)", loc="left")

    # Panel B: Power breakdown
    ax = axes[1]
    mem_sub = df["dram_power_w"].fillna(0) + df["mem_ctrl_power_w"].fillna(0)
    ax.plot(df["t"], _smooth(df["system_power_w"], 3), color=C_NAVY, lw=2.2, label="Total System Power (W)")
    ax.plot(df["t"], _smooth(df["gpu_power_w"], 3), color=C_RED, lw=1.7, label="GPU Power (W)")
    ax.plot(df["t"], _smooth(df["cpu_power_w"], 3), color=C_TEAL, lw=1.5, label="CPU Power (W)")
    ax.plot(df["t"], _smooth(mem_sub, 3), color=C_ORANGE, lw=1.6, ls="--", label="DRAM + MemCtrl (W)")
    ax.set_ylabel("Power (W)")
    ax.set_ylim(0, 108)
    ax.legend(loc="lower right", ncol=2)
    ax.set_title("B. Power — DRAM/MemCtrl Drops −27% on Pause; User's Unbounded FG-GPU Absorbs Freed GPU Power", loc="left", fontsize=10.5)

    # Panel C: FG-GPU Frame Time & Agent tok/s
    ax = axes[2]
    fg_valid = df[df["fg_metric"] > 0]
    l1 = ax.plot(fg_valid["t"], _smooth(fg_valid["fg_metric"], 3), color=C_PURPLE, lw=2.0, label="User FG-GPU Frame Time (ms)")
    l_base = ax.axhline(10.10, color=C_TEAL, ls=":", lw=1.4, label="Solo FG-GPU Baseline (10.10 ms)")
    ax.set_ylabel("FG-GPU Frame (ms)")
    ax.set_ylim(9.6, 11.4)
    ax.set_xlabel("Elapsed Time (seconds)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l2 = ax2.plot(df["t"], df["agent_tok_s"], color=C_GRAY, lw=1.5, ls="--", label="Agent Decode (tok/s)")
    ax2.set_ylabel("Agent (tok/s)", color=C_GRAY)
    ax2.set_ylim(-1, 20)
    if mit_t is not None:
        ax.annotate(
            f"LLM paused ({meta['mitigation_pause_ms']:.0f} ms):\nFG-GPU {meta['fg_gpu_frame_ms_during_heat']:.2f} -> {meta['fg_gpu_frame_ms_after_mitigation']:.2f} ms",
            xy=(mit_t + 1.5, 10.15),
            xytext=(mit_t + 5.0, 10.95),
            arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.3),
            fontsize=8.5,
            fontweight="bold",
            color=C_PURPLE,
        )
    lns = l1 + [l_base] + l2
    ax.legend(lns, [l.get_label() for l in lns], loc="lower left", ncol=2)
    ax.set_title("C. Immediate Foreground Speed Restoration Upon Background LLM Pause", loc="left")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = FIGURES / "fig5_thermal_mitigation.png"
    plt.savefig(out_path)
    plt.close(fig)
    print("Wrote", out_path)


# ==============================================================================
# FIG 6: Exp 6 — Closed-Loop Adaptive Controller vs Static Unthrottled Baseline
# ==============================================================================
def make_fig6() -> None:
    ds = RESULTS / "exp6_closed_loop_static"
    da = RESULTS / "exp6_closed_loop_adaptive"
    dfs = pd.read_csv(ds / "samples.csv")
    dfa = pd.read_csv(da / "samples.csv")
    ms = json.loads((ds / "summary.json").read_text())
    ma = json.loads((da / "summary.json").read_text())

    fig, axes = plt.subplots(4, 1, figsize=(11.0, 9.8), sharex=True)
    fig.suptitle(
        "Fig 6. End-to-End Closed-Loop Evaluation: Static Unthrottled vs. DVFS-Aware Adaptive Controller\n"
        f"Energy −34.4% ({ms['total_energy_j']:.0f} -> {ma['total_energy_j']:.0f} J) | Peak Die −6.6 °C ({ms['peak_die_temp_c']:.1f} -> {ma['peak_die_temp_c']:.1f} °C) | "
        f"FG-GPU {ms['fg_gpu_frame_ms_mean']:.2f} -> {ma['fg_gpu_frame_ms_mean']:.2f} ms | UI p99 {ms['fg_ui_frame_ms_p99']:.2f} -> {ma['fg_ui_frame_ms_p99']:.2f} ms",
        fontsize=10.8,
        fontweight="bold",
        y=0.985,
    )

    scenario = [
        (0, 10, "#e9ecef", "User Idle"),
        (10, 24, "#fde2e2", "FG-GPU App"),
        (24, 36, "#fff3cd", "FG-CPU + 1 GB Mem"),
        (36, 52, "#d8f3dc", "Idle (Controller Recovery)"),
    ]
    for ax in axes:
        for x0, x1, col, _ in scenario:
            ax.axvspan(x0, x1, color=col, alpha=0.42, zorder=0)
            if x0 > 0:
                ax.axvline(x0, color="#666", ls=":", lw=1.0)
    for x0, x1, _, lbl in scenario:
        axes[0].text((x0 + x1) / 2, 82, lbl, ha="center", va="top", fontsize=8.8, fontweight="bold", color="#222")

    # Panel A: Agent throughput
    ax = axes[0]
    ax.plot(dfs["t"], dfs["agent_tok_s"], color=C_RED, lw=1.9, alpha=0.85, label=f"Static Unthrottled ({ms['total_tokens']} tok)")
    ax.plot(dfa["t"], dfa["agent_tok_s"], color=C_TEAL, lw=2.2, label=f"Adaptive Controller ({ma['total_tokens']} tok)")
    ax.annotate("Pause in 29.5 ms\n(t=10.6s)", xy=(10.6, 5), xytext=(13.5, 42),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3), fontsize=8.3, fontweight="bold", color=C_NAVY)
    ax.annotate("Smooth ramp\n35% -> 100%", xy=(40.7, 65), xytext=(31.5, 52),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3), fontsize=8.3, fontweight="bold", color=C_NAVY)
    ax.set_ylabel("Agent (tok/s)")
    ax.set_ylim(-3, 86)
    ax.legend(loc="lower left")
    ax.set_title("A. Background LLM Activity — Immediate Yield on Contention, Hysteresis Ramp-Up When Idle", loc="left")

    # Panel B: System Power
    ax = axes[1]
    ps = _smooth(dfs["system_power_w"], 3)
    pa = _smooth(dfa["system_power_w"], 3)
    ax.plot(dfs["t"], ps, color=C_RED, lw=1.9, label=f"Static (Mean {ms['mean_system_power_w']:.1f} W, {ms['total_energy_j']:.0f} J)")
    ax.plot(dfa["t"], pa, color=C_TEAL, lw=2.2, label=f"Adaptive (Mean {ma['mean_system_power_w']:.1f} W, {ma['total_energy_j']:.0f} J)")
    ax.set_ylabel("System Power (W)")
    ax.set_ylim(0, 96)
    ax.legend(loc="upper right")
    ax.set_title("B. Total System Power (AppleSMC PSTR) — 34.4% Less Energy (−22.2 W Average)", loc="left")

    # Panel C: Peak Die Temp
    ax = axes[2]
    ax.plot(dfs["t"], _smooth(dfs["die_temp_max_c"], 3), color=C_RED, lw=1.9, label=f"Static (Peak {ms['peak_die_temp_c']:.1f} °C)")
    ax.plot(dfa["t"], _smooth(dfa["die_temp_max_c"], 3), color=C_TEAL, lw=2.2, label=f"Adaptive (Peak {ma['peak_die_temp_c']:.1f} °C)")
    ax.set_ylabel("Peak Die Temp (°C)")
    ax.set_ylim(42, 74)
    ax.legend(loc="upper left")
    ax.set_title("C. Peak SoC Die Temperature — −6.6 °C Lower Thermal Envelope", loc="left")

    # Panel D: Foreground App Latencies
    ax = axes[3]
    gs = dfs[(dfs["phase"] == "2_user_gpu_app") & (dfs["fg_metric"] > 0)]
    ga = dfa[(dfa["phase"] == "2_user_gpu_app") & (dfa["fg_metric"] > 0)]
    us = dfs[(dfs["phase"] == "3_user_cpu_mem_app") & (dfs["fg_metric"] > 0)]
    ua = dfa[(dfa["phase"] == "3_user_cpu_mem_app") & (dfa["fg_metric"] > 0)]
    ax.plot(gs["t"], gs["fg_metric"], color=C_RED, lw=1.9, label=f"Static FG-GPU ({ms['fg_gpu_frame_ms_mean']:.2f} ms)")
    ax.plot(ga["t"], ga["fg_metric"], color=C_TEAL, lw=2.2, label=f"Adaptive FG-GPU ({ma['fg_gpu_frame_ms_mean']:.2f} ms)")
    ax.set_ylabel("FG-GPU Frame (ms)")
    ax.set_ylim(9.5, 11.8)
    ax.set_xlabel("Elapsed Time (seconds)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l_us = ax2.plot(us["t"], us["fg_metric"], color=C_ORANGE, lw=1.8, ls="--", label=f"Static UI Frame (p99 {ms['fg_ui_frame_ms_p99']:.2f} ms)")
    l_ua = ax2.plot(ua["t"], ua["fg_metric"], color=C_NAVY, lw=2.0, ls="--", label=f"Adaptive UI Frame (p99 {ma['fg_ui_frame_ms_p99']:.2f} ms)")
    ax2.set_ylabel("FG-UI Frame (ms)", color=C_NAVY)
    ax2.set_ylim(1.2, 2.5)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper right", ncol=2, fontsize=8.2)
    ax.set_title("D. Live Foreground Application Latency — Both GPU & UI Restored to Solo Performance", loc="left")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = FIGURES / "fig6_closed_loop_comparison.png"
    plt.savefig(out_path)
    plt.close(fig)
    print("Wrote", out_path)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
