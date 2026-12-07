"""E10 (memory-traffic rule) table for paper App E10 and §4.4.

The foreground is the memory-bound app with ONE thread (STREAM_THREADS=1; few busy P-cores, so the CPU rule cannot see
it) in the session idle:30,stream:60,idle:45. Per agent: bandwidth lost vs. the no-agent block of the same rep (paired
95% t-interval over 5 reps), notes per minute and added power with the user idle, seconds until the agent pauses after the
app starts and until it resumes after it stops.

Writes tables/tab_s4_e10bw.tex in the report and out/s4_e10bw_numbers.json.
Usage: uv run python experiments/paper_final/make_s4_e8.py experiments/paper_systems/results/e10bw_v2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from make_s4_session import HERE, ORDER, _cell, analyse, label, tex

COLS = [
    ("harm_stream", "BW lost (\\%)", "{:+.0f}"),
    ("idle_cyc_per_min", "Notes/min, idle", "{:.0f}"),
    ("idle_d_w", "Extra W, idle", "{:+.0f}"),
    ("react_s", "Pause (s)", "{:.1f}"),
    ("recover_s", "Resume (s)", "{:.1f}"),
]


def table(res: dict) -> str:
    out = ["\\begin{tabular}{l" + "r" * len(COLS) + "}", "\\toprule",
           "Agent & " + " & ".join(h for _, h, _ in COLS) + " \\\\", "\\midrule"]
    for m in sorted(res["summary"], key=lambda m: ORDER.index(m) if m in ORDER else 99):
        e = res["summary"][m]
        out.append(tex(label(m)) + " & " + " & ".join(_cell(e, k, f, True) for k, _, f in COLS) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--report", type=Path, default=Path.home() / "Projects/TinyML-Project-Final-Report")
    ap.add_argument("--json", type=Path, default=HERE / "out/s4_e10bw_numbers.json")
    a = ap.parse_args()
    res = analyse(a.dir)
    t = table(res)
    p = a.report / "main_report/tables/tab_s4_e10bw.tex"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(t)
    print(t)
    print("wrote", p)
    a.json.write_text(json.dumps(dict(e10bw=res["summary"], rows=res["rows"]), indent=1, default=str))
    print("wrote", a.json)


if __name__ == "__main__":
    main()
