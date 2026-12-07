"""E8 (real application) table for paper App E6 and §4.4.

The foreground is Safari rendering a WebGL page (fg.py webgl) in the session script idle:30,webgl:60,idle:30; frames are
the page's own requestAnimationFrame intervals, and an interval above 25 ms (1.5 vsyncs at 60 Hz) counts as dropped.
Per agent: extra pp of frames dropped vs. the no-agent block of the same rep, notes per minute and added power while the
user is idle, seconds until the agent pauses after the page starts and until it resumes after it stops. Mean over reps and,
in parentheses, the lowest and highest repetition (n <= 3).

Writes tables/tab_s4_e8.tex in the report and out/s4_e8_numbers.json.
Usage: uv run python experiments/paper_final/make_s4_e8.py experiments/paper_systems/results/e8_v2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from make_s4_session import HERE, ORDER, _cell, analyse, frames_key, label, tex

COLS = [
    (None, "Frames dropped (pp)", "{:+.1f}"),  # None: the session's frames key (harm_webgl here)
    ("idle_cyc_per_min", "Notes/min, idle", "{:.0f}"),
    ("idle_d_w", "Extra W, idle", "{:+.0f}"),
    ("react_s", "Pause (s)", "{:.1f}"),
    ("recover_s", "Resume (s)", "{:.1f}"),
]


def table(res: dict) -> str:
    fk = frames_key(res)
    out = ["\\begin{tabular}{l" + "r" * len(COLS) + "}", "\\toprule",
           "Agent & " + " & ".join(h for _, h, _ in COLS) + " \\\\", "\\midrule"]
    for m in sorted(res["summary"], key=lambda m: ORDER.index(m) if m in ORDER else 99):
        e = res["summary"][m]
        out.append(tex(label(m)) + " & " + " & ".join(_cell(e, k or fk, f, True) for k, _, f in COLS) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--report", type=Path, default=Path.home() / "Projects/TinyML-Project-Final-Report")
    ap.add_argument("--json", type=Path, default=HERE / "out/s4_e8_numbers.json")
    a = ap.parse_args()
    res = analyse(a.dir)
    t = table(res)
    p = a.report / "main_report/tables/tab_s4_e8.tex"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(t)
    print(t)
    print("wrote", p)
    a.json.write_text(json.dumps(dict(e8=res["summary"], rows=res["rows"]), indent=1, default=str))
    print("wrote", a.json)


if __name__ == "__main__":
    main()
