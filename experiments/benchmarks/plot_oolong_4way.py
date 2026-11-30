"""Plot 4-way isolated OOLONG `trec_coarse` 256K results + hardware telemetry time-series.

Reads `experiments/benchmarks/results/bench_h_oolong_4way/{summary,base_model,agent_no_repl,rlm,agent_full}.json`
and writes:
  - `experiments/benchmarks/figures/fig_bench7_oolong_4way_summary.png`
  - `experiments/benchmarks/figures/fig_bench7_oolong_4way_telemetry.png`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_RES_DIR = BENCH_DIR / "results" / "bench_h_oolong_4way"
FIG_DIR = BENCH_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.4,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 220,
})

COLORS = {
    "base_model": "#6c757d",
    "agent_no_repl": "#e76f51",
    "rlm": "#457b9d",
    "agent_full": "#2a9d8f",
}
LABELS = {
    "base_model": "Base Model\n(16K Stream)",
    "agent_no_repl": "Our Agent\n(No REPL)",
    "rlm": "Pure RLM\n(4K + REPL)",
    "agent_full": "Our Agent\n(Full + AutoPool)",
}
SHORT = {
    "base_model": "Base Model (16K)",
    "agent_no_repl": "Our Agent (No REPL)",
    "rlm": "Pure RLM (4K+REPL)",
    "agent_full": "Our Agent (Full)",
}


def plot_summary(res_dir: Path, out_path: Path) -> None:
    d = json.loads((res_dir / "summary.json").read_text(encoding="utf-8"))
    systems = d["systems"]
    x = np.arange(len(systems))
    cols = [COLORS[s["system"]] for s in systems]
    xlbl = [LABELS[s["system"]] for s in systems]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6))
    fig.subplots_adjust(top=0.86, bottom=0.10, left=0.07, right=0.97, hspace=0.38, wspace=0.26)
    fig.suptitle(
        f"OOLONG trec_coarse 256K — Isolated 4-Way Comparison (Context #{d['context_id']}, {systems[0]['n_questions']} Qs)\n"
        f"{d['model']} on {d['host']['chip']} ({d['host']['total_ram_gib']} GiB RAM, 4 Hz Zero-Root Telemetry)",
        fontsize=11.5,
        fontweight="bold",
        y=0.96,
    )

    # A. Official OOLONG Accuracy Score (%)
    ax = axes[0, 0]
    scores = [s["oolong_score_pct"] for s in systems]
    bars = ax.bar(x, scores, color=cols, width=0.56, alpha=0.92)
    for b, s in zip(bars, systems):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(xlbl, fontsize=8.4)
    ax.set_ylabel("Official OOLONG Score (%)")
    ax.set_ylim(0, max(max(scores) * 1.25, 20.0))
    ax.set_title("A. End-to-End Accuracy (Official OOLONG Metric)", loc="left", pad=10)

    # B. Energy Consumption (Total System vs. SoC Active Energy in kJ / J)
    ax = axes[0, 1]
    soc_e = [(s["telemetry"].get("soc_active_energy_j") or 0.0) / 1000.0 for s in systems]
    gpu_e = [(s["telemetry"].get("gpu_energy_j") or 0.0) / 1000.0 for s in systems]
    sys_e = [(s["telemetry"].get("total_system_energy_j") or 0.0) / 1000.0 for s in systems]
    w = 0.34
    b1 = ax.bar(x - w / 2, soc_e, w, color=cols, alpha=0.94, label="SoC Active (CPU+GPU+MemBW)")
    b2 = ax.bar(x + w / 2, sys_e, w, color="#264653", alpha=0.72, label="Total System (AppleSMC)")
    for b, v, gv in zip(b1, soc_e, gpu_e):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}kJ\n(GPU {gv:.2f})", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    for b, v in zip(b2, sys_e):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}kJ", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(xlbl, fontsize=8.4)
    ax.set_ylabel("Total Energy (kJ) — Lower is Better")
    ax.set_ylim(0, max(max(sys_e), max(soc_e), 0.5) * 1.28)
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax.set_title("B. Integrated Energy Consumption (kJ)", loc="left", pad=10)

    # C. Peak & Mean Process Memory Footprint (MB)
    ax = axes[1, 0]
    mean_ram = [s["telemetry"].get("mean_ram_mb") or 0.0 for s in systems]
    peak_ram = [s["telemetry"].get("peak_ram_mb") or 0.0 for s in systems]
    b1 = ax.bar(x - w / 2, mean_ram, w, color=cols, alpha=0.70, label="Mean Process RAM")
    b2 = ax.bar(x + w / 2, peak_ram, w, color=cols, alpha=0.98, edgecolor="#222", lw=0.7, label="Peak Process RAM")
    for b, v in zip(b1, mean_ram):
        ax.text(b.get_x() + b.get_width() / 2, v + 60, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)
    for b, v in zip(b2, peak_ram):
        ax.text(b.get_x() + b.get_width() / 2, v + 60, f"{v:.0f}\nMB", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(xlbl, fontsize=8.4)
    ax.set_ylabel("Process Physical Footprint (MB)")
    ax.set_ylim(0, max(max(peak_ram), 1000.0) * 1.24)
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax.set_title("C. Memory Usage (Mean & Peak Footprint, incl. Sandbox)", loc="left", pad=10)

    # D. Average Decode Speed (Main vs. Sub-Agent Aggregate tok/s) & Wall Time
    ax = axes[1, 1]
    main_tps = [s["inference"].get("main_decode_tps") or 0.0 for s in systems]
    overall_tps = [s["inference"].get("overall_decode_tps") or 0.0 for s in systems]
    b1 = ax.bar(x - w / 2, main_tps, w, color=cols, alpha=0.65, label="Main Decode (tok/s)")
    b2 = ax.bar(x + w / 2, overall_tps, w, color=cols, alpha=0.98, edgecolor="#222", lw=0.7, label="Effective Overall (tok/s)")
    for b, v in zip(b1, main_tps):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    for b, s, v in zip(b2, systems, overall_tps):
        ax.text(
            b.get_x() + b.get_width() / 2, v + 1.5,
            f"{v:.1f} t/s\n({s['total_wall_s']:.0f}s)",
            ha="center", va="bottom", fontsize=7.4, fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(xlbl, fontsize=8.4)
    ax.set_ylabel("Average Decode Speed (tokens/s)")
    ax.set_ylim(0, max(max(overall_tps), max(main_tps), 20.0) * 1.28)
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax.set_title("D. Decode Throughput (tok/s) & End-to-End Wall Time", loc="left", pad=10)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_telemetry(res_dir: Path, out_path: Path) -> None:
    d = json.loads((res_dir / "summary.json").read_text(encoding="utf-8"))
    sys_names = [s["system"] for s in d["systems"]]
    series = {name: json.loads((res_dir / f"{name}.json").read_text(encoding="utf-8")) for name in sys_names}

    fig, axes = plt.subplots(3, 1, figsize=(13.2, 9.6), sharex=False)
    fig.subplots_adjust(top=0.90, bottom=0.07, left=0.07, right=0.97, hspace=0.36)
    fig.suptitle(
        f"Isolated 4-Way Telemetry Traces on OOLONG trec_coarse 256K (Context #{d['context_id']})\n"
        f"4 Hz Zero-Root Apple Silicon Sensors (Die Temp, SoC Power, Process RAM)",
        fontsize=11.5,
        fontweight="bold",
        y=0.97,
    )

    # Panel 1: SoC Die Temperature (°C)
    ax = axes[0]
    for name in sys_names:
        pts = series[name]["timeseries"]
        ts = [p["t_s"] for p in pts if p.get("die_temp_c") is not None]
        ys = [p["die_temp_c"] for p in pts if p.get("die_temp_c") is not None]
        if ts:
            ax.plot(ts, ys, label=f"{SHORT[name]} (peak {max(ys):.1f}°C)", color=COLORS[name], lw=1.8, alpha=0.92)
    ax.set_ylabel("Peak SoC Die Temp (°C)")
    ax.set_title("A. On-Die PMU Temperature Trajectory (°C)", loc="left", pad=8)
    ax.legend(loc="upper right", ncol=2, fontsize=8.0, frameon=True)

    # Panel 2: SoC Active Power (CPU + GPU + MemBW Watts)
    ax = axes[1]
    for name in sys_names:
        pts = series[name]["timeseries"]
        ts, ys = [], []
        for p in pts:
            g, c, b = p.get("gpu_w"), p.get("cpu_w"), p.get("mem_bw_w")
            if g is not None or c is not None or b is not None:
                ts.append(p["t_s"])
                ys.append((g or 0.0) + (c or 0.0) + (b or 0.0))
        if ts:
            e_kj = (series[name]["telemetry"].get("soc_active_energy_j") or 0.0) / 1000.0
            ax.plot(ts, ys, label=f"{SHORT[name]} ({e_kj:.2f} kJ)", color=COLORS[name], lw=1.6, alpha=0.88)
    ax.set_ylabel("SoC Active Power (W)")
    ax.set_title("B. SoC Active Power (CPU + GPU + Memory Fabric, IOReport)", loc="left", pad=8)
    ax.legend(loc="upper right", ncol=2, fontsize=8.0, frameon=True)

    # Panel 3: Process Physical Memory Footprint (MB, parent + Seatbelt sandbox)
    ax = axes[2]
    for name in sys_names:
        pts = series[name]["timeseries"]
        ts = [p["t_s"] for p in pts]
        ys = [p["total_proc_mb"] for p in pts]
        if ts:
            ax.plot(ts, ys, label=f"{SHORT[name]} (peak {max(ys):.0f} MB)", color=COLORS[name], lw=1.8, alpha=0.92)
    ax.set_xlabel("Elapsed Run Time (s)")
    ax.set_ylabel("Process RAM Footprint (MB)")
    ax.set_title("C. Process Physical RAM Trajectory (MB, incl. Seatbelt Worker & GlobalKVPool Spill)", loc="left", pad=8)
    ax.legend(loc="upper right", ncol=2, fontsize=8.0, frameon=True)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res-dir", default=str(DEFAULT_RES_DIR))
    ap.add_argument("--prefix", default="fig_bench7_oolong_4way")
    args = ap.parse_args()
    res_dir = Path(args.res_dir)
    plot_summary(res_dir, FIG_DIR / f"{args.prefix}_summary.png")
    plot_telemetry(res_dir, FIG_DIR / f"{args.prefix}_telemetry.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
