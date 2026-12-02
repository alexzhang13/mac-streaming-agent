"""Generate publication-ready figures comparing uniform baselines + live memory profiles
across the 3-benchmark long-horizon streaming suite (ProAgentBench, EMemBench-Crafter, Vending-Bench).

Usage:
  uv run --with matplotlib python -m experiments.benchmarks.streaming_suite.plot_suite_results \
      --dirs experiments/benchmarks/results/streaming_suite/uniform/*/* \
      --out wiki/report/figures/fig13_streaming_suite_ablation.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


AXES = ["Single-Hop", "Multi-Hop", "Induction", "Spatial", "Temporal", "Logical", "Adversarial"]
BASELINE_ORDER = ["react_unbounded", "kv_only", "no_repl", "full", "heuristic"]
LABEL_MAP = {
    "react_unbounded": "Basic ReAct (Unbounded KV)",
    "kv_only": "Ring KV Only (16K)",
    "no_repl": "Ring KV + Memory",
    "full": "Full TinyJarvis (+REPL)",
    "heuristic": "Heuristic Oracle",
}
COLOR_MAP = {
    "react_unbounded": "#c0392b",
    "kv_only": "#d95f02",
    "no_repl": "#1f78b4",
    "full": "#2ca02c",
    "heuristic": "#666666",
}


def _order_runs(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rank = {k: i for i, k in enumerate(BASELINE_ORDER)}
    return sorted(runs, key=lambda r: rank.get(r["ablation"], 99))


def _load_runs(dirs: list[Path]) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for d in dirs:
        s_path = d / "summary.json"
        if not s_path.is_file():
            continue
        s = json.loads(s_path.read_text(encoding="utf-8"))
        ab = "heuristic" if s.get("mode") == "mock" else s.get("ablation", d.name)
        rec: dict[str, Any] = {"dir": d, "summary": s, "ablation": ab}
        for k in ("proagent", "emem", "vending"):
            p = d / f"{k}.json"
            if p.is_file():
                rec[k] = json.loads(p.read_text(encoding="utf-8"))
        runs.append(rec)
    return _order_runs(runs)


def _extract_longest_profile(stats_map: dict[str, Any], prefer_key: str | None = None) -> list[dict[str, Any]]:
    if prefer_key and prefer_key in stats_map and stats_map[prefer_key].get("memory_profile"):
        return stats_map[prefer_key]["memory_profile"]
    best: list[dict[str, Any]] = []
    for v in stats_map.values():
        prof = v.get("memory_profile") or []
        if len(prof) > len(best):
            best = prof
    return best


def _has_any_memory_profile(runs: list[dict[str, Any]]) -> bool:
    for r in runs:
        if "emem" in r and any(v.get("memory_profile") for v in r["emem"].get("episode_stats", {}).values()):
            return True
        if "proagent" in r and any(v.get("memory_profile") for v in r["proagent"].get("session_stats", {}).values()):
            return True
        if "vending" in r:
            eps = r["vending"] if isinstance(r["vending"], list) else [r["vending"]]
            if eps and eps[0].get("memory_profile"):
                return True
    return False


def plot_suite(dirs: list[Path], out_path: Path) -> Path:
    runs = _load_runs(dirs)
    if not runs:
        raise SystemExit("No summary.json files found in --dirs.")

    has_mem = _has_any_memory_profile(runs)
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 11.0,
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    if has_mem:
        fig, grid = plt.subplots(2, 3, figsize=(17.5, 9.2), dpi=220)
        q_axes, m_axes = grid[0], grid[1]
    else:
        fig, q_axes = plt.subplots(1, 3, figsize=(17.5, 4.9), dpi=220)
        m_axes = None

    # ---- Row 1: Quality Comparisons (Uniform 4 Baselines) ----

    # Panel (a): EMemBench-Crafter 7-axis breakdown
    ax = q_axes[0]
    emem_runs = [r for r in runs if "emem" in r and r["ablation"] != "heuristic"]
    if emem_runs:
        x = np.arange(len(AXES))
        w = 0.80 / max(1, len(emem_runs))
        for i, r in enumerate(emem_runs):
            ab = r["ablation"]
            by_cat = r["emem"].get("by_category", {})
            vals = [100.0 * float(by_cat.get(c, {}).get("acc", 0.0)) for c in AXES]
            offset = (i - (len(emem_runs) - 1) / 2.0) * w
            bars = ax.bar(
                x + offset,
                vals,
                width=w * 0.90,
                label=f"{LABEL_MAP.get(ab, ab)} ({100*r['emem']['overall_acc']:.1f}%)",
                color=COLOR_MAP.get(ab, f"C{i}"),
                edgecolor="white",
                linewidth=0.5,
            )
            for b, v in zip(bars, vals):
                if v > 4:
                    ax.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.0f}", ha="center", va="bottom", fontsize=6.4)
        ax.set_xticks(x)
        ax.set_xticklabels([a.replace("-", "-\n") for a in AXES], fontsize=8.2)
        ax.set_ylim(0, 132)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("(a) EMemBench-Crafter (7 Axes, N=56, 4 Seeds)")
        ax.legend(frameon=False, fontsize=7.8, loc="upper left", ncol=1)
        ax.grid(axis="y", alpha=0.22)
    else:
        ax.text(0.5, 0.5, "No EMemBench results", ha="center", va="center")
        ax.set_title("(a) EMemBench-Crafter")

    # Panel (b): ProAgentBench When/How to Assist
    ax = q_axes[1]
    pa_runs = [r for r in runs if "proagent" in r and r["ablation"] != "heuristic"]
    if pa_runs:
        metrics = [("F1", "f1"), ("Precision", "precision"), ("Recall", "recall"), ("Specificity", "specificity"), ("ROC-AUC", "roc_auc")]
        x = np.arange(len(metrics))
        w = 0.80 / max(1, len(pa_runs))
        for i, r in enumerate(pa_runs):
            ab = r["ablation"]
            when = r["proagent"].get("when_to_assist", {})
            vals = [100.0 * float(when.get(k) or 0.0) for _, k in metrics]
            offset = (i - (len(pa_runs) - 1) / 2.0) * w
            bars = ax.bar(
                x + offset,
                vals,
                width=w * 0.90,
                label=f"{LABEL_MAP.get(ab, ab)} (FA={100*float(when.get('false_alarm') or 0):.0f}%)",
                color=COLOR_MAP.get(ab, f"C{i}"),
                edgecolor="white",
                linewidth=0.5,
            )
            for b, v in zip(bars, vals):
                if v > 3:
                    ax.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.0f}", ha="center", va="bottom", fontsize=6.6)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for lbl, _ in metrics], fontsize=8.4)
        ax.set_ylim(0, 128)
        ax.set_ylabel("Score (%)")
        ax.set_title("(b) ProAgentBench Real Desktop (N=100, 5 Users)")
        ax.legend(frameon=False, fontsize=7.8, loc="upper right")
        ax.grid(axis="y", alpha=0.22)
    else:
        ax.text(0.5, 0.5, "No ProAgentBench results", ha="center", va="center")
        ax.set_title("(b) ProAgentBench")

    # Panel (c): Vending-Bench Net Worth Trajectory
    ax = q_axes[2]
    vb_runs = [r for r in runs if "vending" in r]
    if vb_runs:
        for i, r in enumerate(vb_runs):
            ab = r["ablation"]
            eps = r["vending"] if isinstance(r["vending"], list) else [r["vending"]]
            ep = eps[0]
            ckpts = ep.get("trajectory_checkpoints") or []
            if ckpts:
                xs = [0] + [c["day"] for c in ckpts]
                ys = [500.0] + [c["net_worth"] for c in ckpts]
                ls = "--" if ab == "heuristic" else "-"
                ax.plot(
                    xs,
                    ys,
                    linestyle=ls,
                    marker="o",
                    linewidth=2.0,
                    markersize=4.5,
                    color=COLOR_MAP.get(ab, f"C{i}"),
                    label=f"{LABEL_MAP.get(ab, ab)} (${ep['final_net_worth']:.0f}, {ep['total_units_sold']}u)",
                )
        ax.axhline(500.0, linestyle=":", color="#999999", linewidth=1.0, label="Initial Capital ($500)")
        ax.set_xlabel("Simulated Day")
        ax.set_ylabel("Net Worth ($)")
        ax.set_title("(c) Vending-Bench 30-Day Coherence")
        ax.legend(frameon=False, fontsize=7.8, loc="upper left")
        ax.grid(alpha=0.22)
    else:
        ax.text(0.5, 0.5, "No Vending-Bench results", ha="center", va="center")
        ax.set_title("(c) Vending-Bench")

    # ---- Row 2: Live Active Unified Memory Profiles (GiB vs Streamed Tokens) ----
    if m_axes is not None:
        # Panel (d): EMemBench Memory Profile (longest seed: seed23 or seed7)
        ax = m_axes[0]
        for i, r in enumerate(emem_runs):
            ab = r["ablation"]
            prof = _extract_longest_profile(r["emem"].get("episode_stats", {}), prefer_key="seed23")
            if prof:
                xs = [p["fed_tokens"] / 1000.0 for p in prof]
                ys = [p["active_unified_mb"] / 1024.0 for p in prof]
                peak = max(ys)
                ax.plot(
                    xs,
                    ys,
                    linewidth=2.0,
                    marker="o",
                    markersize=3.0,
                    color=COLOR_MAP.get(ab, f"C{i}"),
                    label=f"{LABEL_MAP.get(ab, ab)} (peak {peak:.2f} GiB)",
                )
        ax.set_xlabel("Streamed Tokens (K, Seed 23)")
        ax.set_ylabel("Active Unified Memory (GiB)")
        ax.set_title("(d) EMemBench Memory Profile")
        ax.legend(frameon=False, fontsize=7.8, loc="upper left")
        ax.grid(alpha=0.22)

        # Panel (e): ProAgentBench Memory Profile (longest user session: p004)
        ax = m_axes[1]
        for i, r in enumerate(pa_runs):
            ab = r["ablation"]
            prof = _extract_longest_profile(r["proagent"].get("session_stats", {}), prefer_key="p004")
            if prof:
                xs = [p["fed_tokens"] / 1000.0 for p in prof]
                ys = [p["active_unified_mb"] / 1024.0 for p in prof]
                peak = max(ys)
                ax.plot(
                    xs,
                    ys,
                    linewidth=2.0,
                    marker="o",
                    markersize=2.8,
                    color=COLOR_MAP.get(ab, f"C{i}"),
                    label=f"{LABEL_MAP.get(ab, ab)} (peak {peak:.2f} GiB)",
                )
        ax.set_xlabel("Streamed Tokens (K, User p004)")
        ax.set_ylabel("Active Unified Memory (GiB)")
        ax.set_title("(e) ProAgentBench Memory Profile")
        ax.legend(frameon=False, fontsize=7.8, loc="upper left")
        ax.grid(alpha=0.22)

        # Panel (f): Vending-Bench Memory Profile (Day 1 -> 30)
        ax = m_axes[2]
        for i, r in enumerate([r for r in vb_runs if r["ablation"] != "heuristic"]):
            ab = r["ablation"]
            eps = r["vending"] if isinstance(r["vending"], list) else [r["vending"]]
            prof = eps[0].get("memory_profile") or [] if eps else []
            if prof:
                xs = [p["fed_tokens"] / 1000.0 for p in prof]
                ys = [p["active_unified_mb"] / 1024.0 for p in prof]
                peak = max(ys)
                ax.plot(
                    xs,
                    ys,
                    linewidth=2.0,
                    marker="o",
                    markersize=3.2,
                    color=COLOR_MAP.get(ab, f"C{i}"),
                    label=f"{LABEL_MAP.get(ab, ab)} (peak {peak:.2f} GiB)",
                )
        ax.set_xlabel("Streamed Tokens (K, 30 Days)")
        ax.set_ylabel("Active Unified Memory (GiB)")
        ax.set_title("(f) Vending-Bench Memory Profile")
        ax.legend(frameon=False, fontsize=7.8, loc="upper left")
        ax.grid(alpha=0.22)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved suite figure -> {out_path}")
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Plot uniform 3-benchmark streaming suite ablation + memory profile results.")
    p.add_argument("--dirs", nargs="+", required=True, help="Result directories containing summary.json")
    p.add_argument("--out", required=True, help="Output PNG path")
    args = p.parse_args()
    plot_suite([Path(d) for d in args.dirs], Path(args.out))


if __name__ == "__main__":
    main()
