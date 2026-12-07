"""Reduce raw/<bench>/<condition>/<bench>.json to results/<bench>.json: per-question scores and cost."""

import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "raw"
CONDITIONS = ["react_unbounded", "full_unbounded", "kv_only", "no_repl", "full"]


def units(bench, d):
    if bench == "emem":
        return {r["id"]: [r["category"], r["score"]] for r in d["samples"]}
    if bench == "proagent":
        return {r["id"]: [r["ground_truth"], r["predicted"]] for r in d["records"]}
    out = {}
    for r in d["samples"]:
        if bench == "tau2":
            out[str(r["task_id"])] = ["", r["reward"]]
        elif r.get("score") is None:
            continue
        elif bench == "oolong":
            out[f"{r['unit']}|{r['id']}"] = [r["task_group"], r["score"]]
        elif bench == "mteval":
            out[f"{r['task']}|{r['dialogue']}|{r['turn']}"] = [r["task"], r["score"]]
        else:
            out[f"{r['unit']}|{r['q']}"] = [r["kind"], r["score"]]
    return out


def cost(bench, d):
    eps = list((d.get("unit_stats") or d.get("episode_stats") or d.get("session_stats")).values())
    mem = [s for e in eps for s in e.get("memory_profile", [])]
    late = []
    for e in eps:
        rows = e.get("feed_timing", [])
        if rows:
            fmax = max(r[4] for r in rows)
            late += [r[3] for r in rows if r[2] == 1 and r[4] >= 0.75 * fmax]
    return dict(peak_gib=max(s["phys_footprint_mb"] for s in mem) / 1024,
                late_tok_s=1000 / statistics.median(late),
                max_context_tokens=max(s["context_tokens"] for s in mem),
                tool_calls=sum(e.get("agent_stats", {}).get("tool_calls", 0) for e in eps))


def main():
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    for bench in ["emem", "proagent", "oolong", "mteval", "mab", "tau2"]:
        res = {}
        for c in CONDITIONS:
            d = json.loads((RAW / bench / c / f"{bench}.json").read_text())
            fix = RAW / "mab_lru" / c / "mab.json"
            if bench == "mab" and fix.exists():
                d["samples"] = [r for r in d["samples"] if r["source"] != "detective_qa"] + json.loads(fix.read_text())["samples"]
            res[c] = dict(units=units(bench, d), cost=cost(bench, d))
        (out / f"{bench}.json").write_text(json.dumps(res, separators=(",", ":")))
        print("wrote", out / f"{bench}.json")


if __name__ == "__main__":
    main()
