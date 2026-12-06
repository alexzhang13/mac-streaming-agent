"""Unified CLI for the 3-Benchmark Long-Horizon Streaming Suite.

Benchmarks:
  1. proagent : ProAgentBench real desktop proactive monitoring (200 causal checkpoints)
  2. emem     : EMemBench Crafter 2D visual game monitoring & 7-axis episodic memory (200 Qs)
  3. vending  : Local deterministic Vending-Bench long-horizon business coherence (5 seeds x 200 days)

Usage:
  # Prepare all compact datasets (ProAgentBench ~12 MB HF fetch + local Crafter + Vending manifest):
  uv run python -m experiments.benchmarks.streaming_suite.run_suite fetch --bench all

  # Zero-LLM plumbing & baseline verification (no model loaded, <5 s):
  uv run python -m experiments.benchmarks.streaming_suite.run_suite eval --bench all --mode mock

  # Real 4B evaluation (guarded by pre-flight RAM/swap safety check; requires explicit --mode llm):
  HF_HUB_OFFLINE=1 uv run python -m experiments.benchmarks.streaming_suite.run_suite eval \\
      --bench emem --mode llm --max-tasks 200 --kv-mode q8
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.benchmarks.streaming_suite import (  # noqa: E402
    DATA_ROOT,
    RESULTS_ROOT,
    check_memory_preflight,
)
from experiments.benchmarks.streaming_suite.emem_crafter import (  # noqa: E402
    build_emem_crafter_200,
    evaluate_emem_crafter,
)
from experiments.benchmarks.streaming_suite.proagent_adapter import (  # noqa: E402
    evaluate_proagentbench,
    fetch_proagentbench_200,
)
from experiments.benchmarks.streaming_suite.vending_bench import (  # noqa: E402
    generate_vending_manifest,
    run_vending_with_agent,
)


def _selected(bench: str) -> list[str]:
    if bench == "all":
        return ["proagent", "emem", "vending"]
    return [bench]


def cmd_fetch(args: argparse.Namespace) -> None:
    for name in _selected(args.bench):
        t0 = time.perf_counter()
        if name == "proagent":
            out = fetch_proagentbench_200(target_n=args.n_tasks)
            data = json.loads(out.read_text(encoding="utf-8"))
            print(
                f"[proagent] Ready: {out} "
                f"({data['total_checkpoints']} checkpoints: {data['positives']} pos / {data['negatives']} neg "
                f"across {data['total_stream_events']} events, {len(data['participants'])} participants) "
                f"[{time.perf_counter() - t0:.1f}s]"
            )
        elif name == "emem":
            out = build_emem_crafter_200(
                steps_per_seed=args.crafter_steps,
                target_n=args.n_tasks,
                save_frames=not args.no_frames,
            )
            manifest = json.loads((out.parent / "manifest.json").read_text(encoding="utf-8"))
            print(
                f"[emem]     Ready: {out} ({manifest['total_questions']} Qs across {len(manifest['episodes'])} seeds: "
                f"{manifest['category_counts']}) [{time.perf_counter() - t0:.1f}s]"
            )
        elif name == "vending":
            out = generate_vending_manifest(max_days=args.vending_days)
            payload = json.loads(out.read_text(encoding="utf-8"))
            net_worths = [b["final_net_worth"] for b in payload["heuristic_baselines"]]
            print(
                f"[vending]  Ready: {out} ({len(payload['seeds'])} seeds x {payload['max_days']} days; "
                f"heuristic net worth min=${min(net_worths):.2f}, mean=${sum(net_worths)/len(net_worths):.2f}) "
                f"[{time.perf_counter() - t0:.1f}s]"
            )


def cmd_eval(args: argparse.Namespace) -> None:
    import gc
    import os

    shared_llm: tuple[Any, Any] | None = None
    unbounded_kv = args.ablation in ("react_unbounded", "full_unbounded")
    with_memory_tools = args.ablation in ("full", "no_repl", "full_unbounded")
    with_repl = (args.ablation in ("full", "full_unbounded")) and (not args.no_repl)

    if args.mode == "llm":
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        gate = check_memory_preflight(max_used_gib=args.max_mem_gib)
        print(f"[preflight] {gate}", flush=True)
        if not gate["ok"] and not args.force:
            raise SystemExit(
                f"[ABORT] Memory pre-flight failed ({gate['mem_used_gib']} GiB used > {gate['limit_gib']} GiB "
                f"or swapout={gate['swapout_mbps']} MB/s). Free RAM before loading the 4B model."
            )
        from core.runtime.loading import load_model

        t_load = time.perf_counter()
        print(f"[model]    Loading {args.model} once (with_vision={args.with_vision}) ...", flush=True)
        shared_llm = load_model(args.model, with_vision=args.with_vision)
        try:
            import mlx.core as mx

            mx.reset_peak_memory()
        except Exception:
            pass
        print(f"[model]    Loaded in {time.perf_counter() - t_load:.2f}s", flush=True)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else (RESULTS_ROOT / f"{stamp}_{args.mode}_{args.ablation}")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "mode": args.mode,
        "ablation": args.ablation,
        "bench": args.bench,
        "budget": args.budget,
        "kv_mode": args.kv_mode,
        "model": args.model if args.mode == "llm" else "mock",
        "results": {},
    }

    try:
        with tempfile.TemporaryDirectory(prefix="tinyjarvis_stream_bench_") as tmp_s:
            tmp = Path(tmp_s)
            for name in _selected(args.bench):
                t0 = time.perf_counter()
                if name == "proagent":
                    ds = DATA_ROOT / "proagentbench" / f"stream_{args.n_tasks}.json"
                    if not ds.is_file():
                        raise SystemExit(f"Missing {ds}. Run `fetch --bench proagent` first.")
                    res = evaluate_proagentbench(
                        ds,
                        work_dir=tmp / "proagent",
                        mode=args.mode,
                        max_checkpoints=args.max_tasks,
                        with_repl=with_repl,
                        with_memory_tools=with_memory_tools,
                        unbounded_kv=unbounded_kv,
                        budget=args.budget,
                        kv_mode=args.kv_mode,
                        memory_cap_mb=args.memory_cap_mb,
                        llm=shared_llm,
                    )
                    (out_dir / "proagent.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
                    summary["results"]["proagent"] = {
                        "ablation": res.get("ablation"),
                        "when_to_assist": res["when_to_assist"],
                        "how_to_assist": res["how_to_assist"],
                        "horizon_drift": res["horizon_drift"],
                        "memory_summary": res.get("memory_summary", {}),
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                    }
                    peak_gib = round(res.get("memory_summary", {}).get("peak_active_unified_mb", 0.0) / 1024.0, 2)
                    print(
                        f"[proagent] ({args.ablation}) F1={res['when_to_assist']['f1']} P={res['when_to_assist']['precision']} "
                        f"R={res['when_to_assist']['recall']} FA={res['when_to_assist']['false_alarm']} "
                        f"AUC={res['when_to_assist'].get('roc_auc')} Sim={res['how_to_assist']['mean_token_cosine_on_tp']} "
                        f"PeakRAM={peak_gib}GiB ({time.perf_counter() - t0:.2f}s)",
                        flush=True,
                    )

                elif name == "emem":
                    emem_root = DATA_ROOT / "emembench_crafter"
                    if not (emem_root / "manifest.json").is_file():
                        build_emem_crafter_200(steps_per_seed=args.crafter_steps, target_n=args.n_tasks, save_frames=not args.no_frames)
                    res = evaluate_emem_crafter(
                        emem_root,
                        work_dir=tmp / "emem",
                        mode=args.mode,
                        max_questions=args.max_tasks,
                        with_vision=args.with_vision,
                        with_repl=with_repl,
                        with_memory_tools=with_memory_tools,
                        unbounded_kv=unbounded_kv,
                        budget=args.budget,
                        kv_mode=args.kv_mode,
                        memory_cap_mb=args.memory_cap_mb,
                        llm=shared_llm,
                    )
                    (out_dir / "emem.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
                    summary["results"]["emem"] = {
                        "ablation": res.get("ablation"),
                        "total_questions": res["total_questions"],
                        "overall_acc": res["overall_acc"],
                        "overall_f1": res["overall_f1"],
                        "by_category": res["by_category"],
                        "memory_summary": res.get("memory_summary", {}),
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                    }
                    peak_gib = round(res.get("memory_summary", {}).get("peak_active_unified_mb", 0.0) / 1024.0, 2)
                    print(
                        f"[emem]     ({args.ablation}) N={res['total_questions']} Acc={res['overall_acc']} F1={res['overall_f1']} "
                        f"PeakRAM={peak_gib}GiB ({time.perf_counter() - t0:.2f}s)",
                        flush=True,
                    )

                elif name in ("oolong", "mteval", "mab"):
                    from experiments.benchmarks.streaming_suite import multiturn_bench as mt

                    common = dict(work_dir=tmp / name, mode=args.mode, with_repl=with_repl, with_memory_tools=with_memory_tools,
                                  unbounded_kv=unbounded_kv, budget=args.budget, kv_mode=args.kv_mode,
                                  memory_cap_mb=args.memory_cap_mb, llm=shared_llm)
                    if name == "oolong":
                        res = mt.evaluate_oolong(lengths=[int(x) for x in args.oolong_lengths.split(",")],
                                                 datasets=[x for x in args.oolong_datasets.split(",") if x] or None,
                                                 q_per_window=args.q_per_unit, **common)
                    elif name == "mteval":
                        res = mt.evaluate_mteval(tasks=tuple(x for x in args.mteval_tasks.split(",") if x),
                                                 gap_tokens=args.mteval_gap, max_dialogues=args.max_dialogues, **common)
                    else:
                        kw = {"sources": tuple(x for x in args.mab_sources.split(",") if x)} if args.mab_sources else {}
                        res = mt.evaluate_mab(q_per_context=args.q_per_unit or 20, **kw, **common)
                    (out_dir / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
                    summary["results"][name] = {k: v for k, v in res.items() if k not in ("samples", "unit_stats")}
                    summary["results"][name]["elapsed_s"] = round(time.perf_counter() - t0, 2)
                    peak_gib = round(res.get("memory_summary", {}).get("peak_active_unified_mb", 0.0) / 1024.0, 2)
                    print(f"[{name}] ({args.ablation}) score={res['score']} groups="
                          f"{ {k: v.get('acc', v.get('score')) for k, v in (res.get('by_group') or res.get('by_task') or {}).items()} } "
                          f"PeakRAM={peak_gib}GiB ({time.perf_counter() - t0:.2f}s)", flush=True)
                elif name == "tau2":
                    from experiments.benchmarks.streaming_suite.airline_bench import evaluate_tau2

                    res = evaluate_tau2(work_dir=tmp / name, mode=args.mode, per_session=args.tau2_per_session,
                                        max_tasks=args.max_tasks, gap_tokens=args.tau2_gap, with_repl=with_repl,
                                        with_memory_tools=with_memory_tools, unbounded_kv=unbounded_kv,
                                        budget=args.budget, kv_mode=args.kv_mode, memory_cap_mb=args.memory_cap_mb,
                                        llm=shared_llm)
                    (out_dir / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
                    summary["results"][name] = {k: v for k, v in res.items() if k not in ("samples", "unit_stats")}
                    summary["results"][name]["elapsed_s"] = round(time.perf_counter() - t0, 2)
                    peak_gib = round(res.get("memory_summary", {}).get("peak_active_unified_mb", 0.0) / 1024.0, 2)
                    print(f"[tau2] ({args.ablation}) score={res['score']} db={res['db_score']} "
                          f"groups={ {k: v['score'] for k, v in res['by_group'].items()} } "
                          f"PeakRAM={peak_gib}GiB ({time.perf_counter() - t0:.2f}s)", flush=True)
                elif name == "vending":
                    seeds = [int(x) for x in args.vending_seeds.split(",")] if args.vending_seeds else ([42, 43, 44] if args.mode == "mock" else [42])
                    ep_results = [
                        run_vending_with_agent(
                            tmp / f"vending_s{s}",
                            seed=s,
                            max_days=args.vending_days,
                            with_llm=(args.mode == "llm"),
                            with_repl=with_repl,
                            with_memory_tools=with_memory_tools,
                            unbounded_kv=unbounded_kv,
                            budget=args.budget,
                            kv_mode=args.kv_mode,
                            memory_cap_mb=args.memory_cap_mb,
                            llm=shared_llm,
                        )
                        for s in seeds
                    ]
                    (out_dir / "vending.json").write_text(json.dumps(ep_results, indent=2), encoding="utf-8")
                    mean_nw = round(sum(r["final_net_worth"] for r in ep_results) / len(ep_results), 2)
                    mean_units = round(sum(r["total_units_sold"] for r in ep_results) / len(ep_results), 1)
                    v_mem = ep_results[0].get("memory_summary", {}) if ep_results else {}
                    summary["results"]["vending"] = {
                        "ablation": args.ablation,
                        "episodes": len(ep_results),
                        "days": args.vending_days,
                        "mean_net_worth": mean_nw,
                        "mean_units_sold": mean_units,
                        "bankrupt_count": sum(1 for r in ep_results if r["bankrupt"]),
                        "memory_summary": v_mem,
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                    }
                    peak_gib = round(v_mem.get("peak_active_unified_mb", 0.0) / 1024.0, 2)
                    print(
                        f"[vending]  ({args.ablation}) Episodes={len(ep_results)} Days={args.vending_days} "
                        f"MeanNetWorth=${mean_nw:.2f} MeanUnits={mean_units} PeakRAM={peak_gib}GiB ({time.perf_counter() - t0:.2f}s)",
                        flush=True,
                    )
    finally:
        if shared_llm is not None:
            del shared_llm
            gc.collect()
            try:
                import mlx.core as mx

                mx.clear_cache()
            except Exception:
                pass

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved suite summary -> {out_dir / 'summary.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Long-horizon streaming benchmark suite (ProAgentBench, EMemBench, Vending-Bench).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="Download/generate compact ~200-task benchmark datasets.")
    p_fetch.add_argument("--bench", choices=("proagent", "emem", "vending", "all"), default="all")
    p_fetch.add_argument("--n-tasks", type=int, default=200)
    p_fetch.add_argument("--crafter-steps", type=int, default=500)
    p_fetch.add_argument("--vending-days", type=int, default=200)
    p_fetch.add_argument("--no-frames", action="store_true")
    p_fetch.set_defaults(func=cmd_fetch)

    p_eval = sub.add_parser("eval", help="Evaluate mock/heuristic or real TinyJarvisAgent on the suite.")
    p_eval.add_argument("--bench", choices=("proagent", "emem", "vending", "oolong", "mteval", "mab", "tau2", "all"), default="all")
    p_eval.add_argument("--oolong-lengths", type=str, default="32768,65536")
    p_eval.add_argument("--oolong-datasets", type=str, default="", help="comma-separated OOLONG-synth source datasets (default all 7)")
    p_eval.add_argument("--q-per-unit", type=int, default=None, help="cap questions per OOLONG window / MAB context")
    p_eval.add_argument("--mteval-gap", type=int, default=0, help="tokens of desktop activity streamed between MT-Eval turns")
    p_eval.add_argument("--mteval-tasks", type=str, default="cls,global-inst")
    p_eval.add_argument("--max-dialogues", type=int, default=None)
    p_eval.add_argument("--mab-sources", type=str, default="")
    p_eval.add_argument("--tau2-per-session", type=int, default=10, help="τ²-airline customers per agent session")
    p_eval.add_argument("--tau2-gap", type=int, default=3000, help="tokens of desktop activity between τ² customers")
    p_eval.add_argument("--mode", choices=("mock", "llm"), default="mock")
    p_eval.add_argument("--ablation", choices=("react_unbounded", "kv_only", "no_repl", "full", "full_unbounded"), default="full")
    p_eval.add_argument("--model", type=str, default="mlx-community/Qwen3.5-4B-MLX-4bit")
    p_eval.add_argument("--n-tasks", type=int, default=200)
    p_eval.add_argument("--max-tasks", type=int, default=None)
    p_eval.add_argument("--crafter-steps", type=int, default=500)
    p_eval.add_argument("--vending-days", type=int, default=50)
    p_eval.add_argument("--vending-seeds", type=str, default="", help="comma-separated, e.g. 42,43,44")
    p_eval.add_argument("--budget", type=int, default=16384)
    p_eval.add_argument("--kv-mode", choices=("bf16", "q8", "q4"), default="q8")
    p_eval.add_argument("--memory-cap-mb", type=float, default=16.0)
    p_eval.add_argument("--with-vision", action="store_true")
    p_eval.add_argument("--no-repl", action="store_true")
    p_eval.add_argument("--no-frames", action="store_true")
    p_eval.add_argument("--max-mem-gib", type=float, default=19.5)
    p_eval.add_argument("--force", action="store_true")
    p_eval.add_argument("--out-dir", type=str, default=None)
    p_eval.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
