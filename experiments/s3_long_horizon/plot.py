"""Table 1 (tab_s3_harness.tex) and the Section 3 numbers from results/."""

import json
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROWS = [("react_unbounded", "Full context (ReAct)"), ("full_unbounded", r"\quad + search + code"),
        ("kv_only", "StreamingLLM(16K)"), ("no_repl", r"\quad + search"), ("full", r"\quad + search + code \textbf{(ours)}")]
BENCHES = ["emem", "proagent", "oolong", "mteval", "mab", "tau2"]


def balanced_accuracy(recs):
    pos = [p for gt, p in recs if gt]
    neg = [p for gt, p in recs if not gt]
    return (sum(p is True for p in pos) / len(pos) + sum(p is not True for p in neg) / len(neg)) / 2


def score(bench, units, ids=None):
    vals = [units[i] for i in (ids or units)]
    if bench == "proagent":
        return balanced_accuracy(vals)
    if bench == "mab":
        groups = defaultdict(list)
        for k, v in vals:
            groups[k].append(v)
        return statistics.fmean(statistics.fmean(v) for v in groups.values())
    return statistics.fmean(v for _, v in vals)


def main():
    res = {b: json.loads((HERE / "results" / f"{b}.json").read_text()) for b in BENCHES}
    pa = res["proagent"]
    reached = [i for i in pa["react_unbounded"]["units"] if all(pa[c]["units"][i][1] is not None for c, _ in ROWS)]
    table, nums = [], {}
    for c, name in ROWS:
        q = [100 * score(b, res[b][c]["units"], reached if b == "proagent" else None) for b in BENCHES]
        gib = max(res[b][c]["cost"]["peak_gib"] for b in BENCHES)
        tok = min(res[b][c]["cost"]["late_tok_s"] for b in BENCHES)
        nums[c] = dict(zip(BENCHES, q), peak_gib=gib, late_tok_s=tok)
        table.append(f"{name} & " + " & ".join(f"{x:.1f}" for x in q) + f" & {gib:.1f} & {tok:.0f} \\\\")
    table.insert(2, r"\midrule")
    induction = {c: 100 * statistics.fmean(s for k, s in res["emem"][c]["units"].values() if k == "Induction")
                 for c in ("no_repl", "full")}
    nums["text"] = dict(
        react_proagent_max_context_tokens=res["proagent"]["react_unbounded"]["cost"]["max_context_tokens"],
        mteval_tool_calls_full=res["mteval"]["full"]["cost"]["tool_calls"],
        mteval_turns=len(res["mteval"]["full"]["units"]),
        emem_counting_search=induction["no_repl"], emem_counting_code=induction["full"],
        proagent_interrupt_rate_full=statistics.fmean(p is True for _, p in pa["full"]["units"].values()))
    tex = (r"\begin{tabular}{@{}l cc cccc rr@{}}" "\n\\toprule\n"
           r" & \multicolumn{2}{c}{\textbf{Prompted to look up}} & \multicolumn{4}{c}{\textbf{Must remember unprompted}} & \multicolumn{2}{c}{\textbf{Cost}} \\" "\n"
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-7}\cmidrule(l){8-9}" "\n"
           r"\textbf{Agent} & EMem & ProAgent & OOLONG & MT-Eval & MAB & $\tau^2$ & GiB & tok/s \\" "\n\\midrule\n"
           + "\n".join(table) + "\n\\bottomrule\n\\end{tabular}\n")
    (HERE / "tab_s3_harness.tex").write_text(tex)
    (HERE / "numbers.json").write_text(json.dumps(nums, indent=1))
    print(tex)
    print(json.dumps(nums["text"], indent=1))


if __name__ == "__main__":
    main()
