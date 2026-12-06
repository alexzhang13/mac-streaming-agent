"""Run the paper's ablation matrix: every (condition, benchmark) in its own fresh process, sequentially.

Fresh processes keep MLX caches, compiled kernels, and allocator state from leaking between conditions,
so memory and speed numbers are comparable. Runs are resumable: a cell with a summary.json is skipped.

Conditions (additive ladder from the baseline, plus one leave-one-out):
  react_unbounded  full-context ReAct baseline: growing stock bf16 KV cache, no memory, no REPL
  kv_only          + 16K Ring-KV (q8, custom Metal kernels)
  no_repl          + MemoryFolder (search/read/write)
  full             + sandboxed Python REPL  = TinyJarvis
  full_unbounded   TinyJarvis minus Ring-KV (memory + REPL on a growing bf16 cache)

Usage:
  uv run python -m experiments.benchmarks.streaming_suite.paper_matrix --phase pilot
  uv run python -m experiments.benchmarks.streaming_suite.paper_matrix --phase main
  uv run python -m experiments.benchmarks.streaming_suite.paper_matrix --phase sweep
  # external benchmarks; MT-Eval global-inst scoring needs MT-Eval's checker deps in an ephemeral env:
  uv run --with nltk --with emoji --with langdetect python -m experiments.benchmarks.streaming_suite.paper_matrix --phase ext
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS = REPO_ROOT / "experiments" / "benchmarks" / "results" / "streaming_suite" / "paper"
CONDITIONS = ["react_unbounded", "kv_only", "no_repl", "full", "full_unbounded"]
SWEEP = ["stock_bf16", "stock_q8", "ring_bf16", "ring_q8", "ring_q4", "ring_q8_stock"]

PHASES = {
    # tiny plumbing check of every condition x benchmark
    "pilot": {"emem": ["--max-tasks", "7"], "proagent": ["--max-tasks", "4"],
              "vending": ["--vending-days", "3", "--vending-seeds", "42"]},
    "main": {"emem": ["--max-tasks", "200"], "proagent": ["--max-tasks", "200"],
             "vending": ["--vending-days", "30", "--vending-seeds", "42,43,44"]},
    # external multi-turn benchmarks (paper2): OOLONG-synth, MT-Eval recollection, MemoryAgentBench
    "ext": {"oolong": ["--oolong-lengths", "32768,65536", "--q-per-unit", "6"],
            "mteval": ["--mteval-gap", "3000"],
            "mab": ["--q-per-unit", "15"],
            # DetectiveQA re-run with the final-answer fallback + stricter option parsing (2026-12-02);
            # paper_report merges it over the detective_qa rows of `mab`
            "mab_lru": ["--mab-sources", "detective_qa"],
            # τ²-bench airline, 50 base tasks as 5 sessions x 10 customers, 3K tokens of desktop activity between
            "tau2": ["--tau2-per-session", "10", "--tau2-gap", "3000"]},
}
BENCH_ALIAS = {"mab_lru": "mab"}
PHASE_ROOT = {"ext": "paper2"}  # results/streaming_suite/<root>/<phase>/<bench>/<cond>

ENV = {
    "HF_HUB_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    # 32 GiB M5: stop a run before it can push the machine into swap.
    "TINYJARVIS_MAX_PROC_GIB": "12",
    "TINYJARVIS_MAX_HOST_GIB": "28.5",
}


def run(cmd: list[str], log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **ENV}
    t0 = time.time()
    with log.open("w") as fh:
        fh.write(" ".join(cmd) + "\n")
        fh.flush()
        rc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    print(f"  rc={rc} {time.time() - t0:.0f}s -> {log}", flush=True)
    return rc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("pilot", "main", "ext", "sweep"), required=True)
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--benches", default="vending,emem,proagent")
    ap.add_argument("--configs", default=",".join(SWEEP))
    args = ap.parse_args()
    py = [sys.executable, "-m"]

    if args.phase == "sweep":
        out = RESULTS / "context_sweep"
        for cfg in args.configs.split(","):
            if (out / f"{cfg}.json").is_file():
                print(f"skip sweep {cfg}")
                continue
            print(f"[sweep] {cfg}", flush=True)
            run(py + ["experiments.benchmarks.streaming_suite.profile_context", "--config", cfg,
                      "--out-dir", str(out)], out / "logs" / f"{cfg}.log")
        return

    extra = PHASES[args.phase]
    root = RESULTS.parent / PHASE_ROOT.get(args.phase, "paper")
    benches = args.benches if args.phase != "ext" or args.benches != "vending,emem,proagent" else "mteval,mab,oolong"
    for bench in benches.split(","):
        for cond in args.conditions.split(","):
            cell = root / args.phase / bench / cond
            if (cell / "summary.json").is_file():
                print(f"skip {args.phase}/{bench}/{cond}")
                continue
            print(f"[{args.phase}] {bench} / {cond}", flush=True)
            cmd = py + ["experiments.benchmarks.streaming_suite.run_suite", "eval", "--bench", BENCH_ALIAS.get(bench, bench), "--mode", "llm",
                        "--ablation", cond, "--budget", "16384", "--kv-mode", "q8", "--max-mem-gib", "24.5",
                        "--out-dir", str(cell)] + extra[bench]
            run(cmd, cell / "run.log")
    (root / args.phase / "matrix_done.json").write_text(json.dumps({"t": time.time()}))


if __name__ == "__main__":
    main()
