"""Tables, paired-bootstrap statistics, and figures for the paper's long-horizon ablation.

Reads results/streaming_suite/paper/{main,pilot}/<bench>/<condition>/ and paper/context_sweep/, writes
  <out>/tables.md, <out>/tables.tex, <out>/stats.json
  wiki/report/figures/fig23..fig26 (with --figdir), plus paper-format fig23/25/26 as *_paper.png/.pdf (paper_figs.py)

Usage:
  uv run --with matplotlib python -m experiments.benchmarks.streaming_suite.paper_report --phase main
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS = REPO_ROOT / "experiments" / "benchmarks" / "results" / "streaming_suite" / "paper"
CONDS = ["react_unbounded", "kv_only", "no_repl", "full", "full_unbounded"]
LABEL = {
    "react_unbounded": "ReAct full-context (baseline)",
    "kv_only": "+ Ring-KV 16K",
    "no_repl": "+ Ring-KV + Memory",
    "full": "TinyJarvis (Ring-KV + Memory + REPL)",
    "full_unbounded": "TinyJarvis − Ring-KV (full context)",
}
SHORT = {"react_unbounded": "ReAct-FC", "kv_only": "+Ring", "no_repl": "+Ring+Mem", "full": "TinyJarvis",
         "full_unbounded": "TJ−Ring"}
# Validated categorical slots 1-5 (dataviz reference palette, light mode), fixed order by condition.
COLOR = {"react_unbounded": "#257de0", "kv_only": "#f47230", "no_repl": "#00b894", "full": "#f2a600",
         "full_unbounded": "#ee7fac"}
SWEEP = ["stock_bf16", "stock_q8", "ring_bf16", "ring_q8", "ring_q4", "ring_q8_stock"]
SWEEP_LABEL = {"stock_bf16": "stock KV bf16 (growing)", "stock_q8": "stock KV q8 (growing)",
               "ring_bf16": "Ring-KV 16K bf16", "ring_q8": "Ring-KV 16K q8 (ours)", "ring_q4": "Ring-KV 16K q4",
               "ring_q8_stock": "Ring-KV 16K q8, stock attention"}
SWEEP_COLOR = {"stock_bf16": "#257de0", "stock_q8": "#f47230", "ring_bf16": "#00b894", "ring_q8": "#f2a600",
               "ring_q4": "#ee7fac", "ring_q8_stock": "#008a17"}
AXES = ["Single-Hop", "Multi-Hop", "Induction", "Spatial", "Temporal", "Logical", "Adversarial"]
B = 2000  # bootstrap resamples


def _load(phase: str) -> dict[str, dict[str, Any]]:
    runs: dict[str, dict[str, Any]] = defaultdict(dict)
    for bench in ("emem", "proagent", "vending"):
        for c in CONDS:
            d = RESULTS / phase / bench / c
            p = d / f"{bench}.json"
            if p.is_file():
                runs[bench][c] = {"data": json.loads(p.read_text()),
                                  "summary": json.loads((d / "summary.json").read_text()) if (d / "summary.json").is_file() else {}}
    return runs


# ----------------------------------------------------------------------------- per-run extraction

def _episodes(bench: str, data: Any) -> list[dict[str, Any]]:
    """Per-episode/session stats dicts that hold memory_profile + timing."""
    if isinstance(data, dict) and "unit_stats" in data:  # oolong / mteval / mab
        return list(data["unit_stats"].values())
    if bench == "emem":
        return list(data.get("episode_stats", {}).values())
    if bench == "proagent":
        return list(data.get("session_stats", {}).values())
    return [{**ep.get("stream_stats", {}), "memory_profile": ep.get("memory_profile", []),
             "memory_summary": ep.get("memory_summary", {}),
             "agent_stats": {"tool_calls": ep.get("tool_calls", 0)}} for ep in data]


def _episodes_keyed(bench: str, data: Any) -> dict[str, dict[str, Any]]:
    if isinstance(data, dict) and "unit_stats" in data:
        return dict(data["unit_stats"])
    if bench == "emem":
        return dict(data.get("episode_stats", {}))
    if bench == "proagent":
        return dict(data.get("session_stats", {}))
    return {f"seed{ep['seed']}": e for ep, e in zip(data, _episodes(bench, data))}


def efficiency(bench: str, data: Any, summary: dict) -> dict[str, Any]:
    eps = _episodes(bench, data)
    samples = [s for e in eps for s in e.get("memory_profile", [])]
    rows = [r for e in eps for r in e.get("feed_timing", [])]
    dec = [r[3] for r in rows if r[2] == 1]
    pre = [r for r in rows if r[2] > 1]
    out: dict[str, Any] = {}
    if samples:
        out["peak_footprint_mb"] = max(s["phys_footprint_mb"] for s in samples)
        out["peak_mlx_active_mb"] = max(s["mlx_active_mb"] for s in samples)
        out["peak_mlx_transient_mb"] = max(s.get("mlx_interval_peak_mb", 0.0) for s in samples)
        out["peak_kv_mb"] = max(s["kv_cache_mb"] for s in samples)
        out["max_context"] = max(s["context_tokens"] for s in samples)
        out["max_fed"] = max(s["fed_tokens"] for s in samples)
    if dec:
        out["decode_ms_median"] = statistics.median(dec)
        out["decode_tok_s"] = 1000.0 / statistics.median(dec)
        out["decode_tokens"] = len(dec)
        # late-horizon decode: tokens decoded in the last quarter of each episode's stream
        late = []
        for e in eps:
            r = e.get("feed_timing", [])
            if not r:
                continue
            fmax = max(x[4] for x in r)
            late += [x[3] for x in r if x[2] == 1 and x[4] >= 0.75 * fmax]
        if late:
            out["decode_tok_s_late"] = 1000.0 / statistics.median(late)
    if pre:
        out["prefill_tok_s"] = sum(r[2] for r in pre) / (sum(r[3] for r in pre) / 1000.0)
        out["model_time_s"] = (sum(r[3] for r in rows)) / 1000.0
    res = summary.get("results", {}).get(bench, {})
    out["wall_s"] = res.get("elapsed_s")
    tools = [e.get("agent_stats", {}).get("tool_calls", 0) for e in eps]
    out["tool_calls"] = sum(tools)
    out["oom_stopped"] = sum(1 for e in eps if e.get("memory_summary", {}).get("oom_stopped"))
    return out


def quality_units(bench: str, data: Any) -> dict[str, float]:
    """Per-unit scores keyed by id, for paired bootstrap."""
    if bench == "emem":
        return {r["id"]: float(r["score"]) for r in data["samples"]}
    if bench == "proagent":
        return {r["id"]: r for r in data["records"]}  # type: ignore[return-value]
    return {str(ep["seed"]): float(ep["final_net_worth"]) for ep in data}


def _f1(records: list[dict]) -> float:
    tp = sum(1 for r in records if r["ground_truth"] and r["predicted"] is True)
    fp = sum(1 for r in records if (not r["ground_truth"]) and r["predicted"] is True)
    fn = sum(1 for r in records if r["ground_truth"] and r["predicted"] is not True)
    return 2 * tp / max(1, 2 * tp + fp + fn)


def paired_bootstrap(bench: str, a: dict, b: dict, seed: int = 0) -> dict[str, float]:
    """Difference b - a on the shared units, with a 95% percentile CI and a two-sided p-value."""
    ids = sorted(set(a) & set(b))
    if not ids:
        return {}
    rng = random.Random(seed)

    def metric(units: dict, sel: list) -> float:
        if bench == "proagent":
            return _f1([units[i] for i in sel])
        return statistics.fmean(units[i] for i in sel)

    obs = metric(b, ids) - metric(a, ids)
    diffs = []
    for _ in range(B):
        sel = [ids[rng.randrange(len(ids))] for _ in ids]
        diffs.append(metric(b, sel) - metric(a, sel))
    diffs.sort()
    lo, hi = diffs[int(0.025 * B)], diffs[int(0.975 * B) - 1]
    p = 2 * min(sum(d <= 0 for d in diffs), sum(d >= 0 for d in diffs)) / B
    return {"n": len(ids), "diff": obs, "ci_lo": lo, "ci_hi": hi, "p": min(1.0, p)}


def bootstrap_ci(bench: str, units: dict, seed: int = 1) -> tuple[float, float]:
    ids = sorted(units)
    rng = random.Random(seed)
    vals = []
    for _ in range(B):
        sel = [ids[rng.randrange(len(ids))] for _ in ids]
        vals.append(_f1([units[i] for i in sel]) if bench == "proagent" else statistics.fmean(units[i] for i in sel))
    vals.sort()
    return vals[int(0.025 * B)], vals[int(0.975 * B) - 1]


# ----------------------------------------------------------------------------- tables

def build_tables(runs: dict, sweep: dict) -> tuple[str, str, dict]:
    md, tex, stats = [], [], {"quality": {}, "paired_vs_baseline": {}, "paired_vs_full": {}, "efficiency": {}}
    # Quality
    md.append("## Quality\n")
    md.append("| Condition | EMem acc (95% CI) | EMem F1 | Pro F1 (95% CI) | Pro P | Pro R | Pro FA | Pro AUC | Vend. net worth (mean ± sd) | Vend. units | Vend. tool err |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    tex.append("\\begin{tabular}{lrrrrrr}\\toprule")
    tex.append("Condition & EMem Acc & EMem F1 & Pro F1 & Pro FA & Vend. NW (\\$) & Vend. units \\\\ \\midrule")
    for c in CONDS:
        cells, tcells, q = [], [], {}
        e = runs.get("emem", {}).get(c)
        if e:
            d = e["data"]
            lo, hi = bootstrap_ci("emem", quality_units("emem", d))
            q.update(emem_acc=d["overall_acc"], emem_f1=d["overall_f1"], emem_ci=[lo, hi], emem_n=d["total_questions"],
                     emem_axes={k: v["acc"] for k, v in d["by_category"].items()})
            cells += [f"{100 * d['overall_acc']:.1f}% ({100 * lo:.1f}–{100 * hi:.1f}), n={d['total_questions']}", f"{d['overall_f1']:.3f}"]
            tcells += [f"{100 * d['overall_acc']:.1f}\\%", f"{d['overall_f1']:.3f}"]
        else:
            cells += ["—", "—"]
            tcells += ["--", "--"]
        p = runs.get("proagent", {}).get(c)
        if p:
            w = p["data"]["when_to_assist"]
            lo, hi = bootstrap_ci("proagent", quality_units("proagent", p["data"]))
            q.update(pro_f1=_f1(p["data"]["records"]), pro_f1_answered=w["f1"], pro_ci=[lo, hi], pro_p=w["precision"], pro_r=w["recall"], pro_fa=w["false_alarm"],
                     pro_auc=w.get("roc_auc"), pro_n=len(p["data"]["records"]),
                     pro_drift={k: v["f1"] for k, v in p["data"].get("horizon_drift", {}).items()})
            cells += [f"{_n(w['f1'])} ({lo:.3f}–{hi:.3f}), n={len(p['data']['records'])}", _n(w["precision"]),
                      _n(w["recall"]), _n(w["false_alarm"]), _n(w.get("roc_auc"))]
            tcells += [_n(w["f1"]), _n(w["false_alarm"])]
        else:
            cells += ["—"] * 5
            tcells += ["--", "--"]
        v = runs.get("vending", {}).get(c)
        if v:
            nws = [ep["final_net_worth"] for ep in v["data"]]
            units = [ep["total_units_sold"] for ep in v["data"]]
            err = sum(ep["tool_errors"] for ep in v["data"]) / max(1, sum(ep["tool_calls"] for ep in v["data"]))
            sd = statistics.stdev(nws) if len(nws) > 1 else 0.0
            q.update(vend_nw=nws, vend_units=units, vend_err=err, vend_bankrupt=sum(ep["bankrupt"] for ep in v["data"]))
            cells += [f"${statistics.fmean(nws):,.0f} ± {sd:,.0f} (n={len(nws)})", f"{statistics.fmean(units):.0f}", f"{100 * err:.1f}%"]
            tcells += [f"{statistics.fmean(nws):,.0f} $\\pm$ {sd:,.0f}", f"{statistics.fmean(units):.0f}"]
        else:
            cells += ["—"] * 3
            tcells += ["--", "--"]
        stats["quality"][c] = q
        md.append(f"| {LABEL[c]} | " + " | ".join(cells) + " |")
        tex.append(f"{SHORT[c]} & " + " & ".join(tcells) + " \\\\")
    tex.append("\\bottomrule\\end{tabular}\n")

    # Answered-only view: units every condition actually answered (memory-guard stops excluded)
    def _answered(bench: str, data: Any) -> set:
        if bench == "emem":
            return {r["id"] for r in data["samples"] if not r.get("probe_meta", {}).get("oom_stopped")}
        if bench == "proagent":
            return {r["id"] for r in data["records"] if not r.get("probe_meta", {}).get("oom_stopped")}
        return {str(ep["seed"]) for ep in data if not ep.get("memory_summary", {}).get("oom_stopped")}

    for bench in ("emem", "proagent"):
        rs = runs.get(bench, {})
        if not rs:
            continue
        common = set.intersection(*[_answered(bench, r["data"]) for r in rs.values()])
        total = max(len(quality_units(bench, r["data"])) for r in rs.values())
        if len(common) == total:
            continue
        md.append(f"\n## {bench}: units answered by every condition ({len(common)} of {total}; memory-guard stops excluded)\n")
        md.append("| Condition | score on common units |")
        md.append("|---|---:|")
        for c in CONDS:
            if c not in rs:
                continue
            u = quality_units(bench, rs[c]["data"])
            sel = sorted(common)
            val = _f1([u[i] for i in sel]) if bench == "proagent" else statistics.fmean(u[i] for i in sel)
            stats.setdefault("answered_only", {})[f"{bench}:{c}"] = {"n": len(sel), "score": val}
            md.append(f"| {LABEL[c]} | {val:.3f} |")

    # EMem per-axis
    if runs.get("emem"):
        md.append("\n## EMemBench accuracy by memory axis\n")
        md.append("| Condition | " + " | ".join(AXES) + " |")
        md.append("|---|" + "---:|" * len(AXES))
        for c in CONDS:
            e = runs["emem"].get(c)
            if e:
                bc = e["data"]["by_category"]
                md.append(f"| {LABEL[c]} | " + " | ".join(f"{100 * bc[a]['acc']:.0f}% (n={bc[a]['n']})" if a in bc else "—" for a in AXES) + " |")

    # Paired differences
    md.append("\n## Paired differences (paired bootstrap, 2,000 resamples)\n")
    md.append("EMem: accuracy points; ProAgent: F1. Vending has 3 seeds, too few for a bootstrap; see the per-seed table below.\n")
    md.append("| Comparison | Benchmark | n | Δ | 95% CI | p |")
    md.append("|---|---|---:|---:|---|---:|")
    pairs = [("react_unbounded", c) for c in CONDS[1:]] + [("kv_only", "no_repl"), ("no_repl", "full"), ("full_unbounded", "full")]
    for a, b in pairs:
        for bench in ("emem", "proagent"):
            ra, rb = runs.get(bench, {}).get(a), runs.get(bench, {}).get(b)
            if not (ra and rb):
                continue
            r = paired_bootstrap(bench, quality_units(bench, ra["data"]), quality_units(bench, rb["data"]))
            if not r:
                continue
            stats["paired_vs_baseline" if a == "react_unbounded" else "paired_vs_full"][f"{bench}:{b}-{a}"] = r
            scale = 100 if bench == "emem" else 1
            fmt = (lambda x: f"{scale * x:+.1f}") if bench != "proagent" else (lambda x: f"{x:+.3f}")
            md.append(f"| {SHORT[b]} − {SHORT[a]} | {bench} | {r['n']} | {fmt(r['diff'])} | [{fmt(r['ci_lo'])}, {fmt(r['ci_hi'])}] | {r['p']:.3f} |")

    # Vending per seed
    if runs.get("vending"):
        md.append("\n## Vending-Bench per seed (final net worth $, days completed / 30, tool calls)\n")
        seeds = sorted({ep["seed"] for r in runs["vending"].values() for ep in r["data"]})
        md.append("| Condition | " + " | ".join(f"seed {x}" for x in seeds) + " | seeds above baseline |")
        md.append("|---|" + "---:|" * len(seeds) + "---:|")
        base = {ep["seed"]: ep["final_net_worth"] for ep in runs["vending"].get("react_unbounded", {"data": []})["data"]}
        for c in CONDS:
            r = runs["vending"].get(c)
            if not r:
                continue
            by = {ep["seed"]: ep for ep in r["data"]}
            wins = sum(1 for x in seeds if x in by and x in base and by[x]["final_net_worth"] > base[x])
            md.append(f"| {LABEL[c]} | " + " | ".join(
                f"${by[x]['final_net_worth']:,.0f} ({by[x]['days_completed']}d, {by[x]['tool_calls']} calls)" if x in by else "—" for x in seeds)
                + (f" | {wins}/{len(seeds)} |" if c != "react_unbounded" else " | — |"))

    # Efficiency
    md.append("\n## Efficiency during the benchmark runs (same process per cell)\n")
    md.append("Footprint = OS `phys_footprint` of the agent process (weights + KV + MLX cache ≤256 MB); "
              "transient = MLX peak allocation between samples; decode = per-token model step, median, pacing excluded.\n")
    md.append("| Benchmark | Condition | Peak footprint (MB) | Peak MLX live (MB) | Peak MLX transient (MB) | Peak KV (MB) | Max context (tok) | Fed (tok) | Decode tok/s (all / last 25% of stream) | Prefill tok/s | Model time (s) | Wall (s) | Tool calls |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    tex.append("\\begin{tabular}{llrrrrr}\\toprule")
    tex.append("Bench & Condition & Peak RAM (GB) & Peak KV (MB) & Max ctx & Decode tok/s & Prefill tok/s \\\\ \\midrule")
    for bench in ("emem", "proagent", "vending"):
        for c in CONDS:
            r = runs.get(bench, {}).get(c)
            if not r:
                continue
            ef = efficiency(bench, r["data"], r["summary"])
            stats["efficiency"][f"{bench}:{c}"] = ef
            g = lambda k, f="{:,.0f}": (f.format(ef[k]) if ef.get(k) is not None else "—")  # noqa: E731
            md.append(f"| {bench} | {SHORT[c]} | {g('peak_footprint_mb')} | {g('peak_mlx_active_mb')} | {g('peak_mlx_transient_mb')} | "
                      f"{g('peak_kv_mb')} | {g('max_context')} | {g('max_fed')} | {g('decode_tok_s', '{:.1f}')} / {g('decode_tok_s_late', '{:.1f}')} | "
                      f"{g('prefill_tok_s')} | {g('model_time_s')} | {g('wall_s')} | {ef.get('tool_calls', 0)} |")
            tex.append(f"{bench} & {SHORT[c]} & {ef.get('peak_footprint_mb', 0) / 1024:.2f} & {ef.get('peak_kv_mb', 0):,.0f} & "
                       f"{ef.get('max_context', 0):,} & {ef.get('decode_tok_s', 0):.1f} & {ef.get('prefill_tok_s', 0):,.0f} \\\\")
    tex.append("\\bottomrule\\end{tabular}\n")

    # Sweep
    if sweep:
        md.append("\n## Controlled context sweep (same text, same code path, one process per config)\n")
        sel = [4096, 16384, 32768, 65536, 98304, 131072]
        md.append("Cells: cache MB / process footprint MB / decode tok/s, at the checkpoint nearest each context length.\n")
        md.append("| Config | " + " | ".join(f"~{c // 1024}K" for c in sel) + " | stopped |")
        md.append("|---|" + "---:|" * len(sel) + "---|")
        for cfg in SWEEP:
            s = sweep.get(cfg)
            if not s:
                continue
            by = {p["fed_tokens"]: p for p in s["points"]}
            cells = []
            for c in sel:
                p = by[min(by, key=lambda k: abs(k - c))] if by else None
                cells.append(f"{p['kv_cache_mb']:,.0f} / {p['phys_footprint_mb']:,.0f} / {p['decode_tok_s']:.1f}" if p else "—")
            md.append(f"| {SWEEP_LABEL[cfg]} | " + " | ".join(cells) + f" | {s.get('stopped') or ''} |")
        stats["sweep"] = {k: v["points"] for k, v in sweep.items()}
    return "\n".join(md) + "\n", "\n".join(tex), stats


# ----------------------------------------------------------------------------- figures
#
# Theme: soft gradient canvas, white rounded "cards" per panel, and a feature-matrix key in place of a legend.
# Encoding: one fixed colour per condition (CVD-checked; the only sub-8 pair is baseline-slate vs TinyJarvis-violet
# under tritan, 6.6, which is legal with the secondary encoding used here), plus cache type as a second channel:
# hatched bars / dashed lines = full, growing KV cache (the baseline and TJ-Ring); solid = bounded Ring-KV.

INK, INK2, INK3, GRID = "#1d2230", "#5d6474", "#9aa1ae", "#e7e9f0"
COND_STYLE = {
    "react_unbounded": dict(name="Baseline", desc="ReAct agent, full context", color="#5b6472", growing=True,
                            tag="BASELINE", feats=(False, False, False)),
    "kv_only": dict(name="+Ring", desc="baseline + Ring-KV", color="#f2a600", growing=False, feats=(True, False, False)),
    "no_repl": dict(name="+Ring +Mem", desc="+ memory tools", color="#00b894", growing=False, feats=(True, True, False)),
    "full": dict(name="TinyJarvis", desc="all features", color="#6a4ce2", growing=False, tag="OURS",
                 feats=(True, True, True)),
    "full_unbounded": dict(name="TinyJarvis −Ring", desc="TinyJarvis, full context", color="#ec4647", growing=True,
                           feats=(False, True, True)),
}
FEATS = ("Ring-KV", "Memory", "REPL")
HATCH = "////"
SWEEP_STYLE = {
    "stock_bf16": dict(name="Growing, bf16", desc="stock mlx-lm", color="#5b6472", dash=False, tag="BASELINE"),
    "stock_q8": dict(name="Growing, 8-bit", desc="stock mlx-lm, quantized", color="#5b6472", dash=True),
    "ring_q8": dict(name="Ring 16K, 8-bit", desc="our kernels", color="#6a4ce2", dash=False, tag="OURS"),
    "ring_bf16": dict(name="Ring 16K, bf16", desc="our kernels", color="#00b894", dash=False),
    "ring_q4": dict(name="Ring 16K, 4-bit", desc="our kernels", color="#f2a600", dash=False),
    "ring_q8_stock": dict(name="Ring 16K, 8-bit", desc="stock MLX attention", color="#ec4647", dash=False),
}
SWEEP_ORDER = ["stock_bf16", "stock_q8", "ring_q8", "ring_bf16", "ring_q4", "ring_q8_stock"]
BENCH_TITLE = {
    "emem": ("EMemBench-Crafter", "memory QA accuracy (%)"),
    "proagent": ("ProAgentBench", "when-to-assist F1"),
    "vending": ("Vending-Bench", "net worth after 30 days"),
    "oolong": ("OOLONG-synth", "aggregation score"),
    "mteval": ("MT-Eval", "recollection accuracy"),
    "mab": ("MemoryAgentBench", "macro accuracy"),
    "tau2": ("τ²-bench airline", "pass^1 reward"),
}


def _n(x: Any, f: str = "{:.3f}") -> str:
    return "—" if x is None else f.format(x)


def _theme():
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm

    for p in ("/System/Library/Fonts/Avenir Next.ttc", "/System/Library/Fonts/HelveticaNeue.ttc"):
        try:
            fm.fontManager.addfont(p)
        except Exception:
            pass
    plt.rcParams.update({
        "font.family": ["Avenir Next", "Helvetica Neue", "DejaVu Sans"], "font.size": 9.5,
        "axes.facecolor": "none", "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": INK2, "ytick.color": INK3, "xtick.major.size": 0, "ytick.major.size": 0,
        "xtick.major.pad": 6, "ytick.major.pad": 6, "legend.frameon": False, "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round", "lines.dash_capstyle": "round", "hatch.linewidth": 1.1,
        "figure.dpi": 100, "savefig.dpi": 220,
    })
    return plt


def _canvas(plt, w: float, h: float):
    """Figure with a soft diagonal gradient and two blurred colour blobs behind everything."""
    import numpy as np

    fig = plt.figure(figsize=(w, h))
    ny, nx = 300, int(300 * w / h)
    yy, xx = np.mgrid[0:1:ny * 1j, 0:1:nx * 1j]
    c0, c1 = np.array([0.945, 0.953, 0.988]), np.array([0.973, 0.949, 0.984])  # indigo-50 -> lilac-50
    t = (xx * 0.6 + yy * 0.4)[..., None]
    img = c0 * (1 - t) + c1 * t
    for (cx, cy, r, col, a) in ((0.08, 0.05, 0.55, (0.80, 0.78, 0.98), 0.55), (0.95, 0.95, 0.6, (0.78, 0.94, 0.92), 0.45)):
        d = np.sqrt(((xx - cx) * w / h) ** 2 + (yy - cy) ** 2)
        k = (np.exp(-(d / r) ** 2) * a)[..., None]
        img = img * (1 - k) + np.array(col) * k
    bg = fig.add_axes([0, 0, 1, 1], zorder=-100)
    bg.imshow(img, extent=(0, 1, 0, 1), aspect="auto", origin="upper", interpolation="bicubic")
    bg.set_axis_off()
    return fig


def _card(fig, rect, radius: float = 0.14):
    """White rounded card with a soft shadow at figure-fraction rect (x, y, w, h)."""
    from matplotlib.patches import FancyBboxPatch

    W, H = fig.get_size_inches()
    x, y, w, h = rect
    asp = W / H
    for i, a in enumerate((0.035, 0.03, 0.025, 0.02)):
        o = (i + 1) * 0.012
        fig.add_artist(FancyBboxPatch((x, y - o / H), w, h, boxstyle=f"round,pad=0,rounding_size={radius / W}",
                                          mutation_aspect=asp, transform=fig.transFigure, fc="#2a2550", ec="none",
                                          alpha=a, zorder=-50))
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius / W}",
                                      mutation_aspect=asp, transform=fig.transFigure, fc="white", ec="#e4e2f3",
                                      lw=0.8, alpha=0.96, zorder=-40))


def _panel(fig, x_in: float, y_in: float, w_in: float, h_in: float, title: str, subtitle: str = "",
           pad=(0.62, 0.22, 0.55, 0.62)):
    """Card at inches (x, y bottom-left, w, h) with an axes inset by pad=(left, right, bottom, top) and a title."""
    W, H = fig.get_size_inches()
    _card(fig, (x_in / W, y_in / H, w_in / W, h_in / H))
    l, r, b, t = pad
    ax = fig.add_axes([(x_in + l) / W, (y_in + b) / H, (w_in - l - r) / W, (h_in - b - t) / H])
    fig.text((x_in + 0.2) / W, (y_in + h_in - 0.2) / H, title, ha="left", va="top", fontsize=10.5, fontweight=700, color=INK)
    if subtitle:
        fig.text((x_in + 0.2) / W, (y_in + h_in - 0.41) / H, subtitle, ha="left", va="top", fontsize=8.2, color=INK2)
    return ax


def _header(fig, title: str, subtitle: str, top_in: float = 0.28):
    W, H = fig.get_size_inches()
    fig.text(0.3 / W, 1 - top_in / H, title, ha="left", va="top", fontsize=15, fontweight=700, color=INK)
    fig.text(0.3 / W, 1 - (top_in + 0.34) / H, subtitle, ha="left", va="top", fontsize=9.5, color=INK2)


def _pill(fig, x, y, text, fc, tc, fs=6.8, ec="none", weight=600):
    fig.text(x, y, text, ha="left", va="center", fontsize=fs, color=tc, fontweight=weight,
             bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.55", fc=fc, ec=ec, lw=0.7))


def _swatch(fig, x_in, y_in, color, growing=False, dashed=None, size=0.2):
    from matplotlib.patches import FancyBboxPatch
    from matplotlib.lines import Line2D

    W, H = fig.get_size_inches()
    if dashed is None:
        fig.add_artist(FancyBboxPatch((x_in / W, y_in / H), size / W, size / H,
                                          boxstyle=f"round,pad=0,rounding_size={0.05 / W}", mutation_aspect=W / H,
                                          transform=fig.transFigure, fc=color, ec=color if not growing else "white",
                                          hatch=HATCH if growing else None, lw=0, zorder=5))
    else:
        fig.add_artist(Line2D([x_in / W, (x_in + 0.34) / W], [(y_in + size / 2) / H] * 2, transform=fig.transFigure,
                                color=color, lw=2.6, ls=(0, (2.2, 1.6)) if dashed else "-", zorder=5))


def _cond_key(fig, conds: list[str], y_in: float, x0_in: float = 0.3, x1_in: float | None = None, lines=False):
    """Row of condition cards: colour swatch, name, one-line description, and on/off chips for each feature."""
    W, H = fig.get_size_inches()
    x1_in = x1_in if x1_in is not None else W - 0.3
    gap = 0.14
    cw = (x1_in - x0_in - gap * (len(conds) - 1)) / len(conds)
    ch = 0.92
    for i, c in enumerate(conds):
        s = COND_STYLE[c]
        x = x0_in + i * (cw + gap)
        _card(fig, (x / W, y_in / H, cw / W, ch / H), radius=0.1)
        if lines:
            _swatch(fig, x + 0.16, y_in + ch - 0.36, s["color"], dashed=s["growing"])
            tx = x + 0.6
        else:
            _swatch(fig, x + 0.16, y_in + ch - 0.36, s["color"], growing=s["growing"])
            tx = x + 0.46
        fig.text(tx / W, (y_in + ch - 0.26) / H, s["name"], ha="left", va="center", fontsize=9.6, fontweight=700, color=INK)
        if s.get("tag"):
            dark = s["tag"] == "OURS"
            _pill(fig, (x + cw - 0.14) / W, (y_in + ch - 0.26) / H, s["tag"], fc=s["color"] if dark else "#eceef3",
                  tc="white" if dark else INK2, fs=6.2, weight=700)
            fig.texts[-1].set_ha("right")
        fig.text(tx / W, (y_in + ch - 0.47) / H, s["desc"], ha="left", va="center", fontsize=7.6, color=INK2)
        cx = x + 0.18
        for f, on in zip(FEATS, s["feats"]):
            label = ("✓ " if on else "✕ ") + f
            _pill(fig, cx / W, (y_in + 0.2) / H, label, fc="#1d2230" if on else "white",
                  tc="white" if on else INK3, ec="none" if on else "#d9dce4", fs=6.6)
            bb = fig.texts[-1].get_window_extent(renderer=fig.canvas.get_renderer())
            cx += bb.width / fig.dpi + 0.2


def _sweep_key(fig, cfgs: list[str], y_in: float):
    W, H = fig.get_size_inches()
    x0, x1, gap = 0.3, W - 0.3, 0.14
    cw = (x1 - x0 - gap * (len(cfgs) - 1)) / len(cfgs)
    ch = 0.82
    for i, cfg in enumerate(cfgs):
        s = SWEEP_STYLE[cfg]
        x = x0 + i * (cw + gap)
        _card(fig, (x / W, y_in / H, cw / W, ch / H), radius=0.1)
        _swatch(fig, x + 0.14, y_in + ch - 0.33, s["color"], dashed=s["dash"])
        fig.text((x + 0.58) / W, (y_in + ch - 0.23) / H, s["name"], ha="left", va="center", fontsize=8.8, fontweight=700, color=INK)
        fig.text((x + 0.58) / W, (y_in + ch - 0.43) / H, s["desc"], ha="left", va="center", fontsize=7.2, color=INK2)
        if s.get("tag"):
            dark = s["tag"] == "OURS"
            _pill(fig, (x + 0.6) / W, (y_in + 0.17) / H, "OURS · TinyJarvis default" if dark else "BASELINE cache",
                  fc=s["color"] if dark else "#eceef3", tc="white" if dark else INK2, fs=6.0, weight=700)


def _rbar(ax, x, h, w, color, hatch=None, r_frac=0.18, aspect=1.0):
    """Bar with rounded data end; the bottom corners are pushed below y=0 and clipped, so the base stays square."""
    from matplotlib.patches import FancyBboxPatch

    r = w * r_frac
    ax.add_patch(FancyBboxPatch((x - w / 2, -r * aspect * 2), w, h + r * aspect * 2,
                                boxstyle=f"round,pad=0,rounding_size={r}", mutation_aspect=aspect, fc=color,
                                ec="white" if hatch else color, lw=0, hatch=hatch, zorder=2, clip_on=True))


def _data_aspect(ax) -> float:
    """y-units per x-unit at equal pixel length (for round corners that look round)."""
    bb = ax.get_window_extent()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    return ((y1 - y0) / bb.height) / ((x1 - x0) / bb.width)


def _baseline_rule(ax, y, text="baseline"):
    ax.axhline(y, color=COND_STYLE["react_unbounded"]["color"], lw=1.0, ls=(0, (3, 3)), zorder=1.5, alpha=0.8)
    ax.text(ax.get_xlim()[1], y, f" {text}", ha="left", va="center", fontsize=7, color=INK2, clip_on=False)


def fig_quality(runs: dict, stats: dict, path: Path, specs=None,
                title: str = "TinyJarvis vs. the full-context ReAct baseline",
                subtitle: str = "Each bar adds or removes one feature. Qwen3.5-4B (4-bit MLX) on an Apple M5; one fresh process per cell.") -> None:
    plt = _theme()
    specs = specs or [("emem", "emem_acc", 100, "200 questions · 95% bootstrap CI · higher is better", "emem_ci"),
                      ("proagent", "pro_f1", 1, "200 checkpoints · 95% bootstrap CI · higher is better", "pro_ci"),
                      ("vending", "vend_nw", 1, "bar = mean, dots = 3 seeds · higher is better", None)]
    present = [c for c in CONDS if any(c in runs.get(sp[0], {}) for sp in specs)]
    W, H = 13.2 * max(1.0, len(specs) / 3), 6.1
    fig = _canvas(plt, W, H)
    _header(fig, title, subtitle)
    _cond_key(fig, present, y_in=H - 2.0)
    pw, gap, x0 = (W - 0.6 - (len(specs) - 1) * 0.22) / len(specs), 0.22, 0.3
    for k, (bench, key, scale, sub, ci_key) in enumerate(specs):
        ax = _panel(fig, x0 + k * (pw + gap), 0.42, pw, H - 2.67, f"{BENCH_TITLE[bench][0]} · {BENCH_TITLE[bench][1]}", sub,
                    pad=(0.55, 0.62, 0.42, 0.78))
        items = []
        for i, c in enumerate(present):
            q = stats["quality"].get(c, {})
            if key not in q or q[key] is None:
                continue
            if bench == "vending":
                m = statistics.fmean(q[key])
                items.append((i, c, m, None, None, q[key]))
            else:
                lo, hi = q[ci_key]
                items.append((i, c, q[key] * scale, lo * scale, hi * scale, None))
        top = max((it[4] if it[4] is not None else max(it[5])) for it in items)
        ax.set_xlim(-0.6, len(present) - 0.4)
        ax.set_ylim(0, top * 1.22)
        fig.canvas.draw()
        asp = _data_aspect(ax)
        base = next((m for i, c, m, *_ in items if c == "react_unbounded"), None)
        for i, c, m, lo, hi, pts in items:
            s = COND_STYLE[c]
            _rbar(ax, i, m, 0.62, s["color"], hatch=HATCH if s["growing"] else None, aspect=asp)
            if pts is not None:
                ax.scatter([i] * len(pts), pts, s=26, color="white", edgecolor=INK, linewidth=1.1, zorder=4)
                ytxt = max(pts)
            else:
                ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], color=INK, capsize=0, lw=1.2, zorder=4)
                ytxt = hi
            fmt = (lambda v: f"{v:.1f}") if scale == 100 else ((lambda v: f"${v:,.0f}") if bench == "vending" else (lambda v: f"{v:.3f}"))
            ax.text(i, ytxt + top * 0.035, fmt(m), ha="center", va="bottom", fontsize=9, fontweight=700, color=INK, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))
            if base is not None and c != "react_unbounded":
                d = m - base
                dtxt = (f"{d:+.1f}" if scale == 100 else (f"{d:+,.0f}" if bench == "vending" else f"{d:+.3f}"))
                ax.text(i, ytxt + top * 0.035 + top * 0.075, dtxt, ha="center", va="bottom", fontsize=7.2, color=INK2, zorder=5,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))
        if base is not None:
            _baseline_rule(ax, base)
        ax.set_xticks([it[0] for it in items], [COND_STYLE[it[1]]["name"].replace(" ", "\n", 1) for it in items],
                      fontsize=8, linespacing=1.1)
        for lab, it in zip(ax.get_xticklabels(), items):
            if it[1] in ("react_unbounded", "full"):
                lab.set_fontweight(700)
                lab.set_color(INK)
        ax.grid(axis="x", visible=False)
        if bench == "vending":
            ax.yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
    fig.text((W - 0.3) / W, 0.12 / H, "Small grey numbers: difference from the baseline. Hatched = full, growing KV cache.",
             ha="right", va="bottom", fontsize=7.2, color=INK2)
    fig.savefig(path)
    plt.close(fig)


def fig_emem_axes(runs: dict, path: Path) -> None:
    import numpy as np

    plt = _theme()
    present = [c for c in CONDS if c in runs.get("emem", {})]
    if not present:
        return
    W, H = 13.2, 5.6
    fig = _canvas(plt, W, H)
    _header(fig, "Where memory helps: EMemBench-Crafter by question type",
            "Accuracy (%) per memory axis, same 200 questions for every condition. Higher is better.")
    _cond_key(fig, present, y_in=H - 2.0)
    ax = _panel(fig, 0.3, 0.25, W - 0.6, H - 2.5, "Accuracy by memory axis",
                "Hatched = full, growing KV cache. Adversarial questions are near ceiling for every condition.",
                pad=(0.6, 0.3, 0.42, 0.78))
    ax.set_xlim(-0.55, len(AXES) - 0.45)
    ax.set_ylim(0, 108)
    fig.canvas.draw()
    asp = _data_aspect(ax)
    w = 0.8 / len(present)
    for j, c in enumerate(present):
        s = COND_STYLE[c]
        bc = runs["emem"][c]["data"]["by_category"]
        for a_i, a in enumerate(AXES):
            v = 100 * bc.get(a, {}).get("acc", 0)
            _rbar(ax, a_i + (j - (len(present) - 1) / 2) * w, v, w * 0.84, s["color"],
                  hatch=HATCH if s["growing"] else None, aspect=asp, r_frac=0.3)
    for a_i, a in enumerate(AXES):
        n = runs["emem"][present[0]]["data"]["by_category"].get(a, {}).get("n")
        ax.text(a_i, -13, f"n={n}" if n else "", ha="center", va="top", fontsize=7, color=INK3, clip_on=False)
    ax.set_xticks(range(len(AXES)), AXES, fontsize=9, color=INK)
    ax.set_ylabel("accuracy (%)")
    ax.grid(axis="x", visible=False)
    fig.savefig(path)
    plt.close(fig)


def fig_memory_time(runs: dict, path: Path, bench_order=("emem", "proagent", "vending")) -> None:
    """Footprint and decode speed vs tokens streamed, same episode for every condition — the in-run profile."""
    plt = _theme()
    benches = [b for b in bench_order if runs.get(b)]
    if not benches:
        return
    present = [c for c in CONDS if any(c in runs[b] for b in benches)]
    W, H = 13.2, 8.6
    fig = _canvas(plt, W, H)
    _header(fig, "Memory and decode speed while the agent runs",
            "Same episode for every condition (the one where the baseline streamed the most tokens). "
            "Dashed = full, growing KV cache; solid = bounded Ring-KV; ● = where that run ended.")
    _cond_key(fig, present, y_in=H - 2.0, lines=True)
    n = len(benches)
    gap = 0.22
    pw = (W - 0.6 - gap * (n - 1)) / n
    ph = (H - 2.5 - gap) / 2
    for j, bench in enumerate(benches):
        ref = runs[bench].get("react_unbounded") or next(iter(runs[bench].values()))
        ref_eps = _episodes_keyed(bench, ref["data"])
        key = max(ref_eps, key=lambda k: max([s["fed_tokens"] for s in ref_eps[k].get("memory_profile", [])] or [0]))
        x = 0.3 + j * (pw + gap)
        ax_m = _panel(fig, x, 0.25 + ph + gap, pw, ph, f"{BENCH_TITLE[bench][0]} · {key}", "Process footprint (GiB)",
                      pad=(0.5, 0.25, 0.42, 0.72))
        ax_d = _panel(fig, x, 0.25, pw, ph, "Decode speed", "tok/s, median per bin of fed tokens",
                      pad=(0.5, 0.25, 0.55, 0.72))
        ring_fp, ring_tok = [], []
        for c in CONDS:
            r = runs[bench].get(c)
            if not r:
                continue
            ep = _episodes_keyed(bench, r["data"]).get(key)
            if not ep:
                continue
            s = COND_STYLE[c]
            ls = (0, (2.2, 1.6)) if s["growing"] else "-"
            prof = ep.get("memory_profile", [])
            if prof:
                ys = [p["phys_footprint_mb"] / 1024 for p in prof]
                xs_ = [p["fed_tokens"] / 1000 for p in prof]
                ax_m.plot(xs_, ys, color=s["color"], ls=ls, lw=2.2, zorder=3 if c == "full" else 2)
                ax_m.plot(xs_[-1:], ys[-1:], "o", ms=5.5, color=s["color"], mec="white", mew=1.3, zorder=5)
                if not s["growing"]:
                    ring_fp += ys
            rows = [x_ for x_ in ep.get("feed_timing", []) if x_[2] == 1]
            if rows:
                width = 2048 if max(x_[4] for x_ in rows) < 150_000 else 8192
                bins: dict[int, list[float]] = defaultdict(list)
                for x_ in rows:
                    bins[int(x_[4] // width)].append(x_[3])
                ks = sorted(bins)
                ys = [1000.0 / statistics.median(bins[k]) for k in ks]
                xs_ = [(k + 0.5) * width / 1000 for k in ks]
                ax_d.plot(xs_, ys, color=s["color"], ls=ls, lw=2.0, zorder=3 if c == "full" else 2)
                ax_d.plot(xs_[-1:], ys[-1:], "o", ms=5.5, color=s["color"], mec="white", mew=1.3, zorder=5)
                if not s["growing"]:
                    ring_tok += ys
        for ax, vals, unit in ((ax_m, ring_fp, "GiB"), (ax_d, ring_tok, "tok/s")):
            ax.set_ylim(bottom=0)
            if vals:
                med = statistics.median(vals)
                ax.text(0.98, med / ax.get_ylim()[1] + 0.07, f"Ring-KV: flat at ~{med:.1f} {unit}" if unit == "GiB"
                        else f"Ring-KV: flat at ~{med:.0f} {unit}", transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=7.6, color=INK2, fontweight=600)
        ax_d.set_xlabel("tokens fed to the model, incl. tool results (K)")
    fig.savefig(path)
    plt.close(fig)


def fig_sweep(sweep: dict, path: Path) -> None:
    plt = _theme()
    cfgs = [c for c in SWEEP_ORDER if c in sweep]
    W, H = 13.2, 6.1
    fig = _canvas(plt, W, H)
    _header(fig, "Controlled sweep: what eviction, quantization and kernels each buy",
            "The same real desktop text (ProAgentBench) fed to each KV-cache configuration in ~3.2K-token turns; "
            "64 greedy tokens decoded at each checkpoint.")
    _sweep_key(fig, cfgs, y_in=H - 1.85)
    gap = 0.22
    pw = (W - 0.6 - 2 * gap) / 3
    titles = [("Process footprint", "GiB · lower is better"), ("Decode speed", "tok/s, median of last 48 · higher is better"),
              ("Prefill speed", "tok/s per segment · higher is better")]
    axs = [_panel(fig, 0.3 + k * (pw + gap), 0.25, pw, H - 2.35, t, s, pad=(0.55, 0.25, 0.55, 0.72))
           for k, (t, s) in enumerate(titles)]
    for cfg in cfgs:
        s, d = SWEEP_STYLE[cfg], sweep[cfg]
        kw = dict(color=s["color"], ls=(0, (2.2, 1.6)) if s["dash"] else "-", lw=2.6 if cfg == "ring_q8" else 2.0,
                  zorder=3 if cfg == "ring_q8" else 2)
        x = [p["fed_tokens"] / 1000 for p in d["points"]]
        axs[0].plot(x, [p["phys_footprint_mb"] / 1024 for p in d["points"]], **kw)
        axs[1].plot(x, [p["decode_tok_s"] for p in d["points"]], **kw)
        pf = [(p["fed_tokens"] / 1000, p["prefill_tok_s_segment"]) for p in d["points"] if p["prefill_tok_s_segment"]]
        axs[2].plot([a for a, _ in pf], [b for _, b in pf], **kw)
    for ax in axs:
        ax.set_xlabel("context fed (K tokens)")
        ax.set_ylim(bottom=0)
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------- external benchmarks (paper2)

EXT_BENCHES = ("oolong", "mteval", "mab", "tau2")


def _load_ext(phase: str) -> dict[str, dict[str, Any]]:
    runs: dict[str, dict[str, Any]] = defaultdict(dict)
    for bench in EXT_BENCHES:
        for c in CONDS:
            d = RESULTS.parent / "paper2" / phase / bench / c
            p = d / f"{bench}.json"
            if p.is_file():
                runs[bench][c] = {"data": json.loads(p.read_text()),
                                  "summary": json.loads((d / "summary.json").read_text()) if (d / "summary.json").is_file() else {}}
    # DetectiveQA was re-run after the final-answer fix (paper_matrix bench `mab_lru`); its rows replace the old ones
    for c, run in runs.get("mab", {}).items():
        p = RESULTS.parent / "paper2" / phase / "mab_lru" / c / "mab.json"
        if not p.is_file():
            continue
        new = json.loads(p.read_text())
        data = run["data"]
        data["samples"] = [r for r in data["samples"] if r["source"] != "detective_qa"] + new["samples"]
        by: dict[str, list[float]] = defaultdict(list)
        for r in data["samples"]:
            by[r["kind"]].append(r["score"])
            by[r["source"]].append(r["score"])
        data["by_group"] = {k: {"n": len(v), "score": round(sum(v) / len(v), 4)} for k, v in sorted(by.items())}
        kinds = [k for k in ("AR", "CR", "TTL", "LRU") if by.get(k)]
        data["score"] = round(sum(statistics.fmean(by[k]) for k in kinds) / len(kinds), 4)
        data["lru_rerun"] = True
    return runs


def ext_units(bench: str, data: dict) -> dict[str, tuple[str, float]]:
    """Per-question (group, score) keyed by a stable id shared across conditions."""
    out = {}
    for r in data["samples"]:
        if r.get("score") is None and r.get("reward") is None:
            continue
        if bench == "oolong":
            out[f"{r['unit']}|{r['id']}"] = (r["task_group"], float(r["score"]))
        elif bench == "mteval":
            out[f"{r['task']}|{r['dialogue']}|{r['turn']}"] = (r["task"], float(r["score"]))
        elif bench == "tau2":
            out[str(r["task_id"])] = ("trivial" if r.get("trivial") else "non-trivial", float(r["reward"]))
        else:
            out[f"{r['unit']}|{r['q']}"] = (r["kind"], float(r["score"]))
    return out


def _ext_metric(bench: str, vals: list[tuple[str, float]]) -> float:
    if bench == "mab":  # macro over competencies, as MemoryAgentBench reports
        g: dict[str, list[float]] = defaultdict(list)
        for k, v in vals:
            g[k].append(v)
        return statistics.fmean(statistics.fmean(v) for v in g.values())
    return statistics.fmean(v for _, v in vals)


def _ext_boot(bench: str, units: dict, other: dict | None = None, seed: int = 0) -> dict[str, float]:
    ids = sorted(set(units) & set(other)) if other is not None else sorted(units)
    rng = random.Random(seed)
    f = lambda u, sel: _ext_metric(bench, [u[i] for i in sel])  # noqa: E731
    obs = f(units, ids) - (f(other, ids) if other is not None else 0.0)
    vals = []
    for _ in range(B):
        sel = [ids[rng.randrange(len(ids))] for _ in ids]
        vals.append(f(units, sel) - (f(other, sel) if other is not None else 0.0))
    vals.sort()
    out = {"n": len(ids), "value": obs, "ci_lo": vals[int(0.025 * B)], "ci_hi": vals[int(0.975 * B) - 1]}
    if other is not None:
        out["p"] = min(1.0, 2 * min(sum(v <= 0 for v in vals), sum(v >= 0 for v in vals)) / B)
    return out


def build_ext(runs: dict) -> tuple[str, dict]:
    stats: dict[str, Any] = {"quality": defaultdict(dict), "paired": defaultdict(dict), "groups": defaultdict(dict),
                             "efficiency": defaultdict(dict)}
    md = ["## External multi-turn benchmarks (paper2)", "",
          "| Condition | OOLONG-synth (score) | MT-Eval recollection (acc) | MemoryAgentBench (macro acc) | τ²-airline (pass^1) |",
          "|---|---:|---:|---:|---:|"]
    units = {b: {c: ext_units(b, r["data"]) for c, r in runs.get(b, {}).items()} for b in EXT_BENCHES}
    for c in CONDS:
        cells = []
        for b in EXT_BENCHES:
            u = units[b].get(c)
            if not u:
                cells.append("—")
                continue
            ci = _ext_boot(b, u)
            stats["quality"][c][b] = ci["value"]
            stats["quality"][c][f"{b}_ci"] = (ci["ci_lo"], ci["ci_hi"])
            stats["quality"][c][f"{b}_n"] = ci["n"]
            cells.append(f"{ci['value']:.3f} [{ci['ci_lo']:.3f}, {ci['ci_hi']:.3f}] (n={ci['n']})")
        if any(x != "—" for x in cells):
            md.append(f"| {LABEL[c]} | " + " | ".join(cells) + " |")
    md += ["", "Paired differences (bootstrap over shared questions, 2,000 resamples):", "",
           "| Comparison | OOLONG | MT-Eval | MAB | τ²-airline |", "|---|---:|---:|---:|---:|"]
    pairs = [("react_unbounded", c) for c in CONDS[1:]] + [("full_unbounded", "full")]
    for a, b_ in pairs:
        cells = []
        for b in EXT_BENCHES:
            ua, ub = units[b].get(a), units[b].get(b_)
            if not ua or not ub:
                cells.append("—")
                continue
            d = _ext_boot(b, ub, ua)
            stats["paired"][f"{b_}-{a}"][b] = d
            cells.append(f"{d['value']:+.3f} [{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}], p={d['p']:.3f}")
        md.append(f"| {SHORT[b_]} − {SHORT[a]} | " + " | ".join(cells) + " |")
    # breakdowns
    md += ["", "Breakdowns:", ""]
    for b in EXT_BENCHES:
        if not runs.get(b):
            continue
        keys = None
        rows = []
        for c, r in runs[b].items():
            g = r["data"].get("by_group") or r["data"].get("by_task") or {}
            g = {k: v.get("acc", v.get("score")) for k, v in g.items()}
            if b == "mteval":  # early vs late turns: does the turn-1 instruction survive?
                early = [s["score"] for s in r["data"]["samples"] if s.get("score") is not None and s["turn"] <= 4]
                late = [s["score"] for s in r["data"]["samples"] if s.get("score") is not None and s["turn"] >= 5]
                g = {k: v for k, v in g.items() if not k.startswith("turn")}
                if early:
                    g["turns 1-4"] = statistics.fmean(early)
                if late:
                    g["turns 5-9"] = statistics.fmean(late)
            if b == "tau2":  # policy still in a 16K window (customers 1-3) vs later; real vs do-nothing tasks
                sm = r["data"]["samples"]
                g = {"cust. 1-3": statistics.fmean(x["reward"] for x in sm if x["position"] < 3),
                     "cust. 4-10": statistics.fmean(x["reward"] for x in sm if x["position"] >= 3),
                     "non-trivial": statistics.fmean([x["reward"] for x in sm if not x.get("trivial")] or [0.0]),
                     "trivial": statistics.fmean([x["reward"] for x in sm if x.get("trivial")] or [0.0]),
                     "DB only": r["data"].get("db_score"),
                     "domain calls": float(r["data"].get("domain_tool_calls", 0)),
                     "memory calls": float(r["data"].get("memory_tool_calls", 0))}
            stats["groups"][b][c] = g
            keys = keys or list(g)
            rows.append((c, g))
        md.append(f"| {BENCH_TITLE[b][0]} | " + " | ".join(keys) + " |")
        md.append("|---|" + "---:|" * len(keys))
        for c in CONDS:
            g = dict(rows).get(c)
            if g:
                md.append(f"| {SHORT[c]} | " + " | ".join(_n(g.get(k)) for k in keys) + " |")
        md.append("")
    md += ["Cost (all units of the benchmark; footprint = phys_footprint, decode = median per-token ms → tok/s):", "",
           "| Bench | Condition | Peak footprint | Peak MLX transient | Max fed tokens | Decode tok/s (all / late 25%) | Prefill tok/s | Tool calls | Guard stops | Wall |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for b in EXT_BENCHES:
        for c in CONDS:
            r = runs.get(b, {}).get(c)
            if not r:
                continue
            e = efficiency(b, r["data"], r["summary"])
            stats["efficiency"][b][c] = e
            md.append(f"| {b} | {SHORT[c]} | {_n(e.get('peak_footprint_mb', 0) / 1024, '{:.2f}')} GiB | "
                      f"{_n(e.get('peak_mlx_transient_mb', 0) / 1024, '{:.2f}')} GiB | {e.get('max_fed', 0):,} | "
                      f"{_n(e.get('decode_tok_s'), '{:.1f}')} / {_n(e.get('decode_tok_s_late'), '{:.1f}')} | "
                      f"{_n(e.get('prefill_tok_s'), '{:.0f}')} | {e.get('tool_calls', 0)} | {e.get('oom_stopped', 0)} | "
                      f"{_n(e.get('wall_s'), '{:.0f}')} s |")
    return "\n".join(md) + "\n", stats


def fig_ext_groups(runs: dict, stats: dict, path: Path) -> None:
    """Per-group breakdown: OOLONG by task group, MT-Eval early vs late turns, MAB by competency."""
    plt = _theme()
    present = [c for c in CONDS if any(c in runs.get(b, {}) for b in EXT_BENCHES)]
    W, H = 13.2, 6.1
    fig = _canvas(plt, W, H)
    _header(fig, "Where the differences come from",
            "OOLONG by question family, MT-Eval before/after the turn-1 instruction leaves a 16K window, MAB by competency, τ² by customer position.")
    _cond_key(fig, present, y_in=H - 2.0)
    spec = [("oolong", ["counting", "user", "timeline"], "score per question family"),
            ("mteval", ["turns 1-4", "turns 5-9"], "accuracy; turns 5-9 after >16K tokens of activity"),
            ("mab", ["AR", "CR", "TTL", "LRU"], "accuracy per competency"),
            ("tau2", ["cust. 1-3", "cust. 4-10", "non-trivial"], "reward; policy leaves a 16K window after ~3")]
    spec = [sp for sp in spec if runs.get(sp[0])]
    if len(spec) > 3:
        plt.close(fig)
        W = 13.2 * len(spec) / 3
        fig = _canvas(plt, W, H)
        _header(fig, "Where the differences come from",
                "OOLONG by question family, MT-Eval before/after the turn-1 instruction leaves a 16K window, MAB by competency, τ² by customer position.")
        _cond_key(fig, present, y_in=H - 2.0)
    pw, gap, x0 = (W - 0.6 - (len(spec) - 1) * 0.22) / len(spec), 0.22, 0.3
    for k, (b, groups, sub) in enumerate(spec):
        ax = _panel(fig, x0 + k * (pw + gap), 0.42, pw, H - 2.67, BENCH_TITLE[b][0], sub, pad=(0.5, 0.25, 0.42, 0.78))
        gs = [g for g in groups if any(g in stats["groups"].get(b, {}).get(c, {}) for c in present)]
        if not gs:
            continue
        ax.set_xlim(-0.55, len(gs) - 0.45)
        top = max([stats["groups"][b].get(c, {}).get(g) or 0 for c in present for g in gs] + [0.05])
        ax.set_ylim(0, min(1.05, top * 1.15) if top <= 1 else top * 1.15)
        fig.canvas.draw()
        asp = _data_aspect(ax)
        w = 0.8 / len(present)
        for j, c in enumerate(present):
            st = COND_STYLE[c]
            for gi, g in enumerate(gs):
                v = stats["groups"][b].get(c, {}).get(g)
                if v is None:
                    continue
                _rbar(ax, gi + (j - (len(present) - 1) / 2) * w, v, w * 0.84, st["color"],
                      hatch=HATCH if st["growing"] else None, aspect=asp, r_frac=0.3)
        ax.set_xticks(range(len(gs)), gs, fontsize=8.5, color=INK)
        ax.grid(axis="x", visible=False)
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------- machine telemetry (sysmon.py)

def load_telemetry(paths: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for p in paths:
        for ln in p.read_text().splitlines():
            try:
                rows.append(json.loads(ln))
            except json.JSONDecodeError:
                pass
    rows.sort(key=lambda r: r["ts"])
    return rows


def _cell_spans(tele: list[dict]) -> list[tuple[str, int, int]]:
    """(cell, first index, last index) of contiguous samples where a run_suite process ran that cell."""
    spans: list[tuple[str, int, int]] = []
    for i, r in enumerate(tele):
        c = r.get("cell") if r.get("suite_pid") else None
        if c is None:
            continue
        if spans and spans[-1][0] == c and i - spans[-1][2] <= 3:
            spans[-1] = (c, spans[-1][1], i)
        else:
            spans.append((c, i, i))
    return spans


def telemetry_table(tele: list[dict], runs: dict) -> tuple[str, dict]:
    """Per-cell machine state: thermals, fans, power, energy, memory, swap, battery (sysmon.py samples)."""
    def units(cell: str) -> int | None:
        _, bench, cond = cell.split("/")
        r = runs.get({"mab_lru": "mab"}.get(bench, bench), {}).get(cond)
        if not r:
            return None
        if bench == "mab_lru":
            return sum(1 for s in r["data"]["samples"] if s.get("source") == "detective_qa")
        return len(r["data"].get("samples", []))

    out: dict[str, Any] = {}
    md = ["## Machine telemetry per cell (sysmon.py, 5 s samples; whole machine unless noted)", "",
          "System power is AppleSMC PSTR (whole machine incl. display); energy = ∫ system power dt. GPU watts are not "
          "reported: since macOS 27.2.1 the IOReport Energy Model counters no longer advance for this reader.", "",
          "| Cell | Wall | Die °C mean / max | Fan % max | System W mean | GPU active % mean | Energy | Energy / unit | "
          "Mem used max | run_suite footprint max | Swap Δ | On battery |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    spans = _cell_spans(tele)
    for k, (cell, i0, i1) in enumerate(spans):
        seg = tele[i0:i1 + 1]
        superseded = any(c == cell for c, _, _ in spans[k + 1:])  # stopped and rerun later
        if len(seg) < 2:
            continue
        wall = seg[-1]["ts"] - seg[0]["ts"]
        energy_wh = sum((b["ts"] - a["ts"]) * (a.get("system_power_w") or 0.0) for a, b in zip(seg, seg[1:])) / 3600
        f = lambda k: [x.get(k) for x in seg if x.get(k) is not None]  # noqa: E731
        n = units(cell)
        st = {"wall_s": wall, "samples": len(seg),
              "die_mean": statistics.fmean(f("die_temp_c") or [0]), "die_max": max(f("die_temp_c") or [0]),
              "fan_max": max(f("fan_pct") or [0]), "sys_w_mean": statistics.fmean(f("system_power_w") or [0]),
              "gpu_active_mean": statistics.fmean(f("gpu_active_pct") or [0]), "energy_wh": energy_wh,
              "energy_wh_per_unit": energy_wh / n if n else None, "units": n,
              "mem_used_max": max(f("mem_used_gib") or [0]), "footprint_max_gib": max(f("agent_footprint_mb") or [0]) / 1024,
              "swap_delta_gib": (f("swap_used_gib") or [0])[-1] - (f("swap_used_gib") or [0])[0],
              "battery_min": sum(b["ts"] - a["ts"] for a, b in zip(seg, seg[1:]) if a.get("on_battery")) / 60,
              "superseded": superseded}
        out[f"{cell}@{int(seg[0]['ts'])}"] = st
        md.append(f"| {cell}{' (superseded, rerun)' if superseded else ''} | {wall / 60:.0f} min | {st['die_mean']:.0f} / {st['die_max']:.0f} | {st['fan_max']:.0f} | "
                  f"{st['sys_w_mean']:.1f} | {st['gpu_active_mean']:.0f} | {energy_wh:.1f} Wh | "
                  f"{_n(st['energy_wh_per_unit'], '{:.2f}')} Wh | {st['mem_used_max']:.1f} GiB | "
                  f"{st['footprint_max_gib']:.1f} GiB | {st['swap_delta_gib']:+.2f} GiB | {f"{st['battery_min']:.0f} min" if st['battery_min'] >= 1 else 'no'} |")
    return "\n".join(md) + "\n", out


def fig_telemetry(tele: list[dict], path: Path) -> None:
    """Whole-campaign timeline: die temperature + fan, power, memory, with one band per benchmark cell."""
    plt = _theme()
    t0 = tele[0]["ts"]
    hrs = [(r["ts"] - t0) / 3600 for r in tele]
    W, H = 13.2, 9.4
    fig = _canvas(plt, W, H)
    _header(fig, "The Mac during the benchmark campaign",
            "sysmon.py, 5 s samples shown as a 1-minute rolling median (SMC, IOReport residency, IOHID; no root). Bands = benchmark cells, coloured by condition.")
    ph, gap = (H - 1.55 - 2 * 0.2) / 3, 0.2
    panels = [("Thermals", "die temperature (°C, left) and fan speed (% of max, right)"),
              ("Power", "whole-system power (W, AppleSMC PSTR, left) and GPU active residency (%, right)"),
              ("Memory", "memory used by all apps, run_suite process footprint, swap (GiB)")]
    axes = []
    for k, (title, sub) in enumerate(panels):
        y = 0.25 + (2 - k) * (ph + gap)
        axes.append(_panel(fig, 0.3, y, W - 0.6, ph, title, sub, pad=(0.62, 0.62, 0.42, 0.85 if k == 0 else 0.62)))
    spans = _cell_spans(tele)
    for ax in axes:
        ymax = 1.0
        for cell, i0, i1 in spans:
            cond = cell.split("/")[-1]
            ax.axvspan(hrs[i0], hrs[i1], color=COND_STYLE.get(cond, {"color": GRID})["color"], alpha=0.09, lw=0, zorder=0)
        ax.set_xlim(0, max(hrs) if hrs else 1)
        del ymax
    for cell, i0, i1 in spans:
        if hrs[i1] - hrs[i0] > 0.02 * max(hrs):
            b_, c_ = cell.split("/")[1:]
            axes[0].text((hrs[i0] + hrs[i1]) / 2, 1.02, f"{b_.replace('mab_lru', 'DetQA')}\n{SHORT.get(c_, c_)}",
                         transform=axes[0].get_xaxis_transform(), ha="center", va="bottom", fontsize=5.8, color=INK2,
                         linespacing=1.0, clip_on=False)
    def g(k: str, win: int = 12) -> list[float]:  # 1-minute rolling median of the 5 s samples
        raw = [r.get(k) if r.get(k) is not None else float("nan") for r in tele]
        out = []
        for i in range(len(raw)):
            w = [v for v in raw[max(0, i - win // 2): i + win // 2 + 1] if v == v]
            out.append(statistics.median(w) if w else float("nan"))
        return out
    a0 = axes[0]
    a0.plot(hrs, g("die_temp_c"), color="#e8590c", lw=1.0, label="die °C")
    a0.set_ylabel("°C")
    a0b = a0.twinx()
    a0b.plot(hrs, g("fan_pct"), color="#257de0", lw=1.0, alpha=0.8, label="fan %")
    a0b.set_ylim(0, 105)
    a0b.set_ylabel("fan %")
    a0b.grid(False)
    a0.set_ylim(30, 105)
    a0.legend(loc="lower left", fontsize=7.5, ncol=2, handles=a0.get_lines() + a0b.get_lines(), framealpha=0.9, frameon=True)
    a1 = axes[1]
    a1.plot(hrs, g("system_power_w"), color=INK, lw=0.9, label="system W")
    a1.set_ylim(bottom=0)
    a1.set_ylabel("W")
    a1b = a1.twinx()
    a1b.plot(hrs, g("gpu_active_pct"), color="#00b894", lw=0.8, alpha=0.75, label="GPU active %")
    a1b.set_ylim(0, 105)
    a1b.grid(False)
    a1.legend(loc="lower left", fontsize=7.5, ncol=2, handles=a1.get_lines() + a1b.get_lines(), framealpha=0.9, frameon=True)
    a2 = axes[2]
    a2.plot(hrs, g("mem_used_gib"), color=INK, lw=1.0, label="memory used (all apps)")
    a2.plot(hrs, [(r.get("agent_footprint_mb") or 0) / 1024 if r.get("suite_pid") else float("nan") for r in tele],
            color="#f2a600", lw=1.2, label="run_suite footprint")
    a2.plot(hrs, g("swap_used_gib"), color="#ec4647", lw=1.0, label="swap used")
    a2.axhline(tele[0].get("mem_total_gib") or 32, color=INK3, lw=0.8, ls=(0, (3, 3)))
    a2.set_ylim(0, (tele[0].get("mem_total_gib") or 32) * 1.05)
    a2.legend(loc="upper right", fontsize=7.5, ncol=3, framealpha=0.9, frameon=True)
    a2.set_xlabel("hours since the campaign started")
    fig.savefig(path)
    plt.close(fig)


def main_ext(phase: str, figdir: Path, no_figs: bool) -> None:
    runs = _load_ext(phase)
    md, stats = build_ext(runs)
    tele = load_telemetry(sorted((RESULTS.parent / "paper2" / "sysmon").glob("ext_v4*.jsonl")))
    if tele:
        tmd, stats["telemetry"] = telemetry_table(tele, runs)
        md += "\n" + tmd
    out = RESULTS.parent / "paper2" / phase / "report"
    out.mkdir(parents=True, exist_ok=True)
    (out / "tables.md").write_text(md)
    (out / "stats.json").write_text(json.dumps(stats, indent=2, default=str))
    print(md)
    if no_figs:
        return
    import matplotlib

    matplotlib.use("Agg")
    figdir.mkdir(parents=True, exist_ok=True)
    q = stats["quality"]
    n = {b: max((q[c].get(f"{b}_n", 0) for c in q), default=0) for b in EXT_BENCHES}
    specs = [("oolong", "oolong", 1, f"{n['oolong']} questions · 95% bootstrap CI", "oolong_ci"),
             ("mteval", "mteval", 100, f"{n['mteval']} scored turns · 95% CI", "mteval_ci"),
             ("mab", "mab", 100, f"{n['mab']} questions · macro · 95% CI", "mab_ci"),
             ("tau2", "tau2", 1, f"{n['tau2']} tasks · do-nothing floor 0.46 · 95% CI", "tau2_ci")]
    specs = [sp for sp in specs if runs.get(sp[0])]
    fig_quality(runs, {"quality": q}, figdir / "fig30_ext_quality.png", specs=specs,
                title="External long-horizon benchmarks, fed to TinyJarvis in increments",
                subtitle="OOLONG-synth, MT-Eval and τ²-airline (3K tokens of desktop activity between turns/customers), MemoryAgentBench. "
                         "Qwen3.5-4B (4-bit MLX), Apple M5.")
    fig_ext_groups(runs, stats, figdir / "fig31_ext_groups.png")
    fig_memory_time(runs, figdir / "fig32_ext_inrun_memory_decode.png", bench_order=EXT_BENCHES)
    if tele:
        fig_telemetry(tele, figdir / "fig33_ext_telemetry.png")
    print(f"figures -> {figdir}")



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="main")
    ap.add_argument("--figdir", default=str(REPO_ROOT / "wiki" / "report" / "figures"))
    ap.add_argument("--no-figs", action="store_true")
    args = ap.parse_args()
    if args.phase.startswith("ext") or args.phase == "pilot2":
        main_ext("pilot" if args.phase == "pilot2" else args.phase, Path(args.figdir), args.no_figs)
        return
    runs = _load(args.phase)
    sweep = {}
    sd = RESULTS / "context_sweep"
    for cfg in SWEEP:
        if (sd / f"{cfg}.json").is_file():
            sweep[cfg] = json.loads((sd / f"{cfg}.json").read_text())
    md, tex, stats = build_tables(runs, sweep)
    out = RESULTS / args.phase / "report"
    out.mkdir(parents=True, exist_ok=True)
    (out / "tables.md").write_text(md)
    (out / "tables.tex").write_text(tex)
    (out / "stats.json").write_text(json.dumps(stats, indent=2, default=str))
    print(md)
    if not args.no_figs:
        import matplotlib

        matplotlib.use("Agg")
        fd = Path(args.figdir)
        fd.mkdir(parents=True, exist_ok=True)
        fig_quality(runs, stats, fd / "fig23_longhorizon_quality.png")
        fig_emem_axes(runs, fd / "fig24_emem_axes.png")
        fig_memory_time(runs, fd / "fig25_inrun_memory_decode.png")
        if sweep:
            fig_sweep(sweep, fd / "fig26_context_sweep.png")
        from experiments.benchmarks.streaming_suite import paper_figs

        paper_figs.write_all(runs, stats, sweep, fd)  # fig23/25/26 again, in paper format (*_paper.png/.pdf)
        print(f"figures -> {fd}")


if __name__ == "__main__":
    main()
