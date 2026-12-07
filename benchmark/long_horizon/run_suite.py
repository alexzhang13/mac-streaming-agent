"""Run one long-horizon benchmark under one agent condition and write <out-dir>/<bench>.json."""

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

from benchmark.long_horizon import DATA_ROOT, check_memory_preflight

CONDITIONS = ("react_unbounded", "full_unbounded", "kv_only", "no_repl", "full")
BENCHES = ("emem", "proagent", "oolong", "mteval", "mab", "tau2")


def evaluate(bench, args, common):
    if bench == "emem":
        from benchmark.long_horizon.emem_crafter import evaluate_emem_crafter
        return evaluate_emem_crafter(DATA_ROOT / "emembench_crafter", max_questions=args.max_tasks, **common)
    if bench == "proagent":
        from benchmark.long_horizon.proagent_adapter import evaluate_proagentbench
        return evaluate_proagentbench(DATA_ROOT / "proagentbench" / "stream_200.json", max_checkpoints=args.max_tasks, **common)
    if bench == "tau2":
        from benchmark.long_horizon.airline_bench import evaluate_tau2
        return evaluate_tau2(per_session=args.tau2_per_session, max_tasks=args.max_tasks, gap_tokens=args.gap, **common)
    from benchmark.long_horizon import multiturn_bench as mt
    if bench == "oolong":
        return mt.evaluate_oolong(lengths=[int(x) for x in args.oolong_lengths.split(",")], q_per_window=args.q_per_unit, **common)
    if bench == "mteval":
        return mt.evaluate_mteval(tasks=("cls", "global-inst"), gap_tokens=args.gap, max_dialogues=None, **common)
    kw = {"sources": tuple(args.mab_sources.split(","))} if args.mab_sources else {}
    return mt.evaluate_mab(q_per_context=args.q_per_unit or 20, **kw, **common)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bench", choices=BENCHES, required=True)
    p.add_argument("--ablation", choices=CONDITIONS, default="full")
    p.add_argument("--mode", choices=("mock", "llm"), default="llm")
    p.add_argument("--model", default="mlx-community/Qwen3.5-4B-MLX-4bit")
    p.add_argument("--budget", type=int, default=16384)
    p.add_argument("--kv-mode", choices=("bf16", "q8", "q4"), default="q8")
    p.add_argument("--max-tasks", type=int, default=None)
    p.add_argument("--q-per-unit", type=int, default=None)
    p.add_argument("--oolong-lengths", default="32768,65536")
    p.add_argument("--mab-sources", default="")
    p.add_argument("--gap", type=int, default=3000)
    p.add_argument("--tau2-per-session", type=int, default=10)
    p.add_argument("--memory-cap-mb", type=float, default=16.0)
    p.add_argument("--max-mem-gib", type=float, default=24.5)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    llm = None
    if args.mode == "llm":
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        gate = check_memory_preflight(max_used_gib=args.max_mem_gib)
        if not gate["ok"]:
            raise SystemExit(f"memory preflight failed: {gate}")
        from tinyjarvis.runtime.loading import load_model
        llm = load_model(args.model)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        common = dict(work_dir=Path(tmp), mode=args.mode, llm=llm, budget=args.budget, kv_mode=args.kv_mode,
                      memory_cap_mb=args.memory_cap_mb,
                      unbounded_kv=args.ablation in ("react_unbounded", "full_unbounded"),
                      with_memory_tools=args.ablation in ("full", "no_repl", "full_unbounded"),
                      with_repl=args.ablation in ("full", "full_unbounded"))
        res = evaluate(args.bench, args, common)
    (out / f"{args.bench}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    (out / "summary.json").write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 1), "args": vars(args)}))
    print(f"[{args.bench}] {args.ablation} done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
