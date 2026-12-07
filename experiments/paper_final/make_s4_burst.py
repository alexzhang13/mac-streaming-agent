"""Burst-pacing comparison (paper §4.4, App E1/E3): harm and work for per-step 20% pacing, 2 s/8 s bursts, and our
policy, from one factorial campaign with its own no-agent blocks (E1 protocol, 5 reps).

Writes tables/tab_s4_burst.tex in the report and out/s4_burst_numbers.json.
Usage: uv run python experiments/paper_final/make_s4_burst.py experiments/paper_systems/results/fact_burst
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "paper_systems"))
from analyze import analyse  # noqa: E402

LABEL = {"duty:0.2": "Fixed pacing, runs 20\\% of the time", "burst:2:8": "Bursts, 2\\,s on / 8\\,s off",
         "adaptive": "Our adaptive policy"}
SEG_S = 40.0  # factorial segment length


def cell(v, fmt="{:+.1f}"):
    if v is None:
        return "--"
    return f"{fmt.format(v['mean'])} \\scriptsize[{fmt.format(v['lo'])}, {fmt.format(v['hi'])}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--report", type=Path, default=Path.home() / "Projects/TinyML-Project-Final-Report")
    a = ap.parse_args()
    s = analyse(a.dir)["summary"]
    rows, nums = [], {}
    for m in ("duty:0.2", "burst:2:8", "adaptive"):
        g = lambda fg, k: (s.get(f"{m}|{fg}") or {}).get(k)  # noqa: E731
        idle = g("idle", "cycles")
        npm = None if idle is None else {k: idle[k] * 60 / SEG_S for k in ("mean", "lo", "hi")}
        nums[m] = dict(frames=g("frames", "harm"), stream=g("stream", "harm"), build=g("build", "harm_pooled"),
                       notes_per_min_idle=npm, d_w_idle=g("idle", "d_w"))
        n = nums[m]
        rows.append(f"{LABEL[m]} & {cell(n['frames'])} & {cell(n['stream'], '{:+.0f}')} & {cell(n['build'], '{:+.0f}')}"
                    f" & {cell(npm, '{:.0f}')} & {cell(n['d_w_idle'], '{:+.0f}')} \\\\")
    reps = (s.get("adaptive|frames") or {}).get("n", 0)
    tab = ("\\begin{table}[H]\n\\centering\n"
           f"\\caption{{\\red{{\\textbf{{Bursts get more work done than per-step pacing, but still make the renderer stutter.}} "
           f"A separate run with the E1 protocol and its own no-agent blocks; mean and 95\\% $t$-interval over {reps} "
           "repetitions. Harm against no agent (build: pooled no-agent baseline); notes per minute and added power with the "
           "user idle.}}\n\\label{tab:s4-burst}\n\\footnotesize\n\\resizebox{\\linewidth}{!}{%\n"
           "\\begin{tabular}{l rrr rr}\n\\toprule\n"
           "Agent & Frames (pp) & BW lost (\\%) & Build (\\%) & Notes/min, idle & Extra W, idle \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    p = a.report / "main_report/tables/tab_s4_burst.tex"
    p.write_text(tab)
    print(tab)
    (HERE / "out/s4_burst_numbers.json").write_text(json.dumps(nums, indent=1, default=str))
    print("wrote", p)


if __name__ == "__main__":
    main()
