"""E9 (memory pressure) table for paper App E9 and §4.4.

A foreground process allocates and dirties 18 GiB of incompressible memory ("launch"), holds it 15 s, frees it,
and repeats for 90 s, while the agent (about 3.5 GiB) runs beside it on a 32 GB machine. Per agent mode, mean over
reps with a 95% t-interval in the full table:
  launch slower (%)   allocation time vs. the no-agent block of the same rep (paired)
  swap growth (GiB)   growth of swap used during the launch segment
  compression (MB/s)  mean memory-compression rate during the segment
  agent before/lowest agent footprint 5 s before the segment, and its lowest value during it
  unloads             S4 unload events during the segment
  notes/min, idle     agent work while the user is idle

Writes tables/tab_s4_e9.tex in the report and out/s4_e9_numbers.json. Does not touch the ablation tables.
Usage: uv run python experiments/paper_final/make_s4_e9.py experiments/paper_systems/results/e9_v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from make_s4_session import HERE, ORDER, _cell, analyse, label

COLS = [
    ("harm_launch", "Launch slower (\\%)", "{:+.0f}"),
    ("swap_growth_gib", "Swap growth (GiB)", "{:.1f}"),
    ("compress_mbps", "Compression (MB/s)", "{:.0f}"),
    ("fp_before_gib", "Agent before (GiB)", "{:.1f}"),
    ("fp_min_gib", "Agent lowest (GiB)", "{:.1f}"),
    ("unloads", "Unloads", "{:.1f}"),
    ("idle_cyc_per_min", "Notes/min, idle", "{:.0f}"),
]


E9_LABEL = {"adaptive": "Ours, in-process unload", "adaptive_exit": "Ours, unload by restart"}


def swap_caps(d: Path) -> dict:
    """Blocks per mode in which the memory hog was stopped at the per-block swap cap (run.py --block-swap-cap-gib)."""
    caps, mode, hit = {}, None, False  # only completed blocks count (an aborted campaign leaves a bare block_start)
    for line in open(d / "events.jsonl"):
        e = json.loads(line)
        if e.get("kind") == "block_start":
            mode, hit = e["mode"], False
        elif e.get("kind") == "swap_cap" and mode is not None:
            hit = True
        elif e.get("kind") == "block_end" and mode is not None:
            c = caps.setdefault(mode, [0, 0])
            c[0] += hit
            c[1] += 1
            mode = None
    return caps


def table(res: dict, caps: dict) -> str:
    out = ["\\begin{tabular}{l" + "r" * (len(COLS) + 1) + "}", "\\toprule",
           "Agent & " + " & ".join(h for _, h, _ in COLS) + " & Swap cap hit \\\\", "\\midrule"]
    for m in sorted(res["summary"], key=lambda m: ORDER.index(m) if m in ORDER else 99):
        e = res["summary"][m]
        c = caps.get(m, [0, 0])
        out.append(E9_LABEL.get(m, label(m)) + " & " + " & ".join(_cell(e, k, f, True) for k, _, f in COLS)
                   + f" & {c[0]} of {c[1]} \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--report", type=Path, default=Path.home() / "Projects/TinyML-Project-Final-Report")
    ap.add_argument("--json", type=Path, default=HERE / "out/s4_e9_numbers.json")
    a = ap.parse_args()
    res = analyse(a.dir)
    caps = swap_caps(a.dir)
    t = table(res, caps)
    p = a.report / "main_report/tables/tab_s4_e9.tex"
    p.write_text(t)
    print(t)
    print("wrote", p)
    a.json.write_text(json.dumps(dict(e9=res["summary"], swap_caps=caps, rows=res["rows"]), indent=1, default=str))
    print("wrote", a.json)


if __name__ == "__main__":
    main()
