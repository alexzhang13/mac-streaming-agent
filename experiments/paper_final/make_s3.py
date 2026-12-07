"""Section 3 (bounded-memory agent) table and figure for the final report, built from saved benchmark results.

Inputs (already on disk; nothing is re-run):
  experiments/benchmarks/results/streaming_suite/paper/main/   EMemBench, ProAgentBench, Vending-Bench + context sweep
  experiments/benchmarks/results/streaming_suite/paper2/ext/   OOLONG-synth, MT-Eval, MemoryAgentBench, tau2-airline
Outputs (into the report repo):
  main_report/figures/fig_s3_harness.pdf    (a) memory and (b) decode speed vs tokens streamed (controlled sweep),
                                            (c) quality difference vs ReAct on six benchmarks with 95% CIs
  main_report/tables/tab_s3_harness.tex     quality table with CIs and per-condition cost
  experiments/paper_final/out/s3_numbers.json  every number quoted in the text

ProAgentBench is scored by balanced accuracy, the mean of recall on "help now" and on "stay quiet" checkpoints.
Always answering "help" scores 0.5 on it, whereas it scores 0.667 on F1 (100 of 200 checkpoints are positive).
Comparisons against ReAct use the 175 checkpoints that ReAct reached before its 12 GiB memory guard stopped it.
"""

from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.benchmarks.streaming_suite import paper_report as P  # noqa: E402

REPORT = Path("/Users/az/Projects/TinyML-Project-Final-Report/main_report")
OUT = Path(__file__).parent / "out"
RES = ROOT / "experiments/benchmarks/results/streaming_suite"

CONDS = ["react_unbounded", "kv_only", "no_repl", "full", "full_unbounded"]
sys.path.insert(0, str(Path(__file__).parent))
from style import C as SC, NAME, apply  # noqa: E402
COLOR = {"react_unbounded": "#4d4d4d", "kv_only": "#e69f00", "no_repl": "#009e73", "full": "#5b3fd1",
         "full_unbounded": "#cc79a7"}
B = 4000


def bal(recs):
    pos = [r for r in recs if r["ground_truth"]]
    neg = [r for r in recs if not r["ground_truth"]]
    tpr = sum(r["predicted"] is True for r in pos) / max(1, len(pos))
    tnr = sum(r["predicted"] is not True for r in neg) / max(1, len(neg))
    return (tpr + tnr) / 2


def boot_mean(vals, rng):
    m = statistics.fmean(vals)
    bs = sorted(statistics.fmean(rng.choices(vals, k=len(vals))) for _ in range(B))
    return m, bs[int(0.025 * B)], bs[int(0.975 * B) - 1]


def paired(fn, a, b, ids, rng):
    obs = fn(b, ids) - fn(a, ids)
    d = []
    for _ in range(B):
        sel = [ids[rng.randrange(len(ids))] for _ in ids]
        d.append(fn(b, sel) - fn(a, sel))
    d.sort()
    p = min(1.0, 2 * min(sum(x <= 0 for x in d), sum(x >= 0 for x in d)) / B)
    return dict(diff=obs, lo=d[int(0.025 * B)], hi=d[int(0.975 * B) - 1], p=p, n=len(ids))


def main():
    OUT.mkdir(exist_ok=True)
    rng = random.Random(0)
    runs = P._load("main")
    ext = json.loads((RES / "paper2/ext/report/stats.json").read_text())
    main_stats = json.loads((RES / "paper/main/report/stats.json").read_text())
    nums = {"quality": {}, "paired": {}, "cost": {}}

    # --- per-unit scores for in-house benchmarks -------------------------------------------------------
    em = {c: {r["id"]: float(r["score"]) for r in runs["emem"][c]["data"]["samples"]} for c in CONDS}
    pa = {c: {r["id"]: r for r in runs["proagent"][c]["data"]["records"]} for c in CONDS}
    reached = sorted(i for i in pa["react_unbounded"] if all(pa[c][i]["predicted"] is not None for c in CONDS))
    nums["proagent_n_reached_by_all"] = len(reached)
    for c in CONDS:
        q = {}
        q["emem"] = boot_mean(list(em[c].values()), rng)
        q["proagent_all200"] = bal(list(pa[c].values()))
        recs = [pa[c][i] for i in reached]
        bs = sorted(bal(rng.choices(recs, k=len(recs))) for _ in range(B))
        q["proagent"] = (bal(recs), bs[int(0.025 * B)], bs[int(0.975 * B) - 1])
        eq = ext["quality"][c]
        for b in ("oolong", "mteval", "mab", "tau2"):
            q[b] = (eq[b], *eq[f"{b}_ci"])
        nums["quality"][c] = q
    # --- paired differences vs ReAct -------------------------------------------------------------------
    for c in CONDS[1:]:
        pr = {}
        ids = sorted(set(em[c]) & set(em["react_unbounded"]))
        pr["emem"] = paired(lambda u, s: statistics.fmean(u[i] for i in s), em["react_unbounded"], em[c], ids, rng)
        pr["proagent"] = paired(lambda u, s: bal([u[i] for i in s]), pa["react_unbounded"], pa[c], reached, rng)
        key = f"{c}-react_unbounded"
        for b in ("oolong", "mteval", "mab", "tau2"):
            e = ext["paired"][key][b]
            pr[b] = dict(diff=e["value"], lo=e["ci_lo"], hi=e["ci_hi"], p=e["p"], n=e["n"])
        nums["paired"][c] = pr
    # full vs full_unbounded on EMem (cost of bounding when tools are present)
    ids = sorted(set(em["full"]) & set(em["full_unbounded"]))
    nums["paired"]["full_vs_full_unbounded_emem"] = paired(lambda u, s: statistics.fmean(u[i] for i in s),
                                                          em["full_unbounded"], em["full"], ids, rng)
    # same tools, window vs full context, on every benchmark (the cleanest price of the bound)
    st_ = {"emem": nums["paired"]["full_vs_full_unbounded_emem"]}
    st_["proagent"] = paired(lambda u, s: bal([u[i] for i in s]), pa["full_unbounded"], pa["full"], reached, rng)
    for b in ("oolong", "mteval", "mab", "tau2"):
        e = ext["paired"]["full-full_unbounded"][b]
        st_[b] = dict(diff=e["value"], lo=e["ci_lo"], hi=e["ci_hi"], p=e["p"], n=e["n"])
    nums["paired_same_tools"] = st_
    # --- cost: worst case over all six benchmarks -------------------------------------------------------
    eff = dict(main_stats["efficiency"])
    for b, d in ext["efficiency"].items():
        for c, v in d.items():
            eff[f"{b}:{c}"] = v
    for c in CONDS:
        rows = [v for k, v in eff.items() if k.endswith(":" + c) and not k.startswith("vending")]
        nums["cost"][c] = dict(peak_gib=max(r["peak_footprint_mb"] for r in rows) / 1024,
                               slowest_late_tok_s=min(r.get("decode_tok_s_late") or r["decode_tok_s"] for r in rows),
                               guard_stops=sum(r.get("oom_stopped", 0) for r in rows))
    nums["sweep"] = main_stats["sweep"]
    (OUT / "s3_numbers.json").write_text(json.dumps(nums, indent=1, default=str))

    # --- table -----------------------------------------------------------------------------------------
    BEN = [("emem", "EMem", 100), ("proagent", "ProAgent", 100), ("oolong", "OOLONG", 100), ("mteval", "MT-Eval", 100),
           ("mab", "MAB", 100), ("tau2", "$\\tau^2$", 100)]
    ROWS = ["react_unbounded", "full_unbounded", "full"]
    lines = [r"\begin{tabular}{@{}l cc cccc rr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{\textbf{Recent context or a prompted lookup suffices}} & \multicolumn{4}{c}{\textbf{Must recall an old fact unprompted}} & \multicolumn{2}{c}{\textbf{Cost} (worst case)} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-7}\cmidrule(l){8-9}",
             r"\textbf{Agent} & " + " & ".join(b[1] for b in BEN) + r" & GiB & tok/s \\", r"\midrule"]
    for c in ROWS:
        cells = [f"{nums['quality'][c][b][0] * sc:.1f}" for b, _, sc in BEN]
        co = nums["cost"][c]
        name = NAME[c].replace(" (ours)", "") + (r" \textbf{(ours)}" if c == "full" else "")
        lines.append(f"{name} & " + " & ".join(cells) + f" & {co['peak_gib']:.1f} & {co['slowest_late_tok_s']:.0f} \\\\")
    st_ = nums["paired_same_tools"]
    diff = []
    for b, _, sc in BEN:
        d = st_[b]
        t = f"{d['diff'] * sc:+.1f}".replace("-", "$-$")
        diff.append(r"\textbf{" + t + "}" if d["p"] < 0.05 else t)
    cf, cw = nums["cost"]["full_unbounded"], nums["cost"]["full"]
    lines += [r"\midrule",
              r"\textit{Price of the window} & " + " & ".join(diff)
              + f" & $\\div${cf['peak_gib'] / cw['peak_gib']:.1f} & $\\times${cw['slowest_late_tok_s'] / cf['slowest_late_tok_s']:.1f} \\\\"]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (REPORT / "tables").mkdir(exist_ok=True)
    (REPORT / "tables" / "tab_s3_harness.tex").write_text("\n".join(lines) + "\n")

    # --- figure ----------------------------------------------------------------------------------------
    apply()
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.25), gridspec_kw=dict(width_ratios=[1, 1, 1.35], wspace=0.5))
    sw = nums["sweep"]
    FULL, WIN = SC["ref"], SC["ours"]
    LONG_K = 232  # longest benchmark session (ProAgentBench), where both full-context agents hit the 12 GiB guard
    series = [("stock_bf16", "full context", FULL, "-"), ("ring_q8", "16K window", WIN, "-")]
    for key, lab, col, ls in series:
        pts = sw[key]
        x = [p["fed_tokens"] / 1000 for p in pts]
        axs[0].plot(x, [p["phys_footprint_mb"] / 1024 for p in pts], ls, color=col, lw=1.5)
        axs[1].plot(x, [p["decode_tok_s"] for p in pts], ls, color=col, lw=1.5)
    pts = sw["ring_q8_stock"]
    axs[1].plot([p["fed_tokens"] / 1000 for p in pts], [p["decode_tok_s"] for p in pts], "--", color=WIN, lw=1.0, alpha=0.6)
    co = nums["cost"]["react_unbounded"]
    last = sw["stock_bf16"][-1]
    axs[0].plot([last["fed_tokens"] / 1000, LONG_K], [last["phys_footprint_mb"] / 1024, co["peak_gib"]], ":o", color=FULL, lw=1.0, ms=3.2, markevery=[1])
    axs[1].plot([last["fed_tokens"] / 1000, LONG_K], [last["decode_tok_s"], co["slowest_late_tok_s"]], ":o", color=FULL, lw=1.0, ms=3.2, markevery=[1])
    axs[0].axhline(12, color="#c0392b", lw=0.7, ls=":")
    axs[0].text(5, 12.3, "memory guard (12 GiB)", color="#c0392b", fontsize=6.3)
    axs[0].text(LONG_K - 8, co["peak_gib"] + 0.9, "longest benchmark session", fontsize=6.3, color=FULL, ha="right", va="center")
    axs[0].text(92, 5.3, "full context", color=FULL, fontsize=6.8)
    axs[0].text(60, 2.3, "16K window", color=WIN, fontsize=6.8)
    axs[1].text(60, 30, "full context", color=FULL, fontsize=6.8)
    axs[1].text(60, 43, "16K window", color=WIN, fontsize=6.8)
    axs[1].text(120, 7.5, "16K window,\nstock attention", color=WIN, fontsize=6.3, alpha=0.8)
    for ax in axs[:2]:
        ax.set_xlim(0, 250)
        ax.set_xlabel("tokens streamed (K)")
    axs[0].set(ylabel="process memory (GiB)", ylim=(0, 14))
    axs[1].set(ylabel="generation speed (tokens/s)", ylim=(0, 48))
    axs[0].set_title("(a) Memory")
    axs[1].set_title("(b) Speed")
    # (c) price of the bound, same tools: 16K window minus full context
    ax = axs[2]
    st_ = nums["paired_same_tools"]
    ys = [0, 1, 2.6, 3.6, 4.6, 5.6]
    for y, (b, lab, sc) in zip(ys, BEN):
        pr = st_[b]
        ax.errorbar(pr["diff"] * 100, y, xerr=[[(pr["diff"] - pr["lo"]) * 100], [(pr["hi"] - pr["diff"]) * 100]],
                    fmt="o", ms=3.8, color=WIN, elinewidth=1.0, capsize=0, mfc=WIN if pr["p"] < 0.05 else "white")
    ax.axvline(0, color="#888", lw=0.7)
    ax.set_yticks(ys, [b[1].replace("$\\tau^2$", "τ²-airline") for b in BEN])
    ax.set_ylim(6.2, -1.2)
    ax.text(-34, -0.75, "agent is prompted to look things up", fontsize=6.5, style="italic", color=SC["muted"])
    ax.text(-34, 1.85, "agent must remember unprompted", fontsize=6.5, style="italic", color=SC["muted"])
    ax.set_xlim(-35, 12)
    ax.set_xlabel("window minus full context, same tools (points)")
    ax.set_title("(c) Accuracy cost of the window")
    fig.savefig(REPORT / "figures" / "fig_s3_harness.pdf", bbox_inches="tight")
    print(json.dumps({b: {k: round(v, 3) for k, v in d.items()} for b, d in nums["paired_same_tools"].items()}, indent=0))
    print(json.dumps(nums["cost"], indent=0))


if __name__ == "__main__":
    main()
