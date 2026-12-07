"""Score paper E10: benchmark accuracy and answer latency per agent mode, from one session run directory.

Reads every agent_r<rep>_<mode>.jsonl that bgagent.py --workload wrote under experiments/paper_systems/results/<name>/
(harm to the user is analysed from the same directory by analyze.py). For each mode, over all reps:

  planned    questions in the stream (from the "workload_plan" record)
  answered   questions answered before "stop"; coverage = answered / planned
  acc        accuracy over the answered questions; acc_all counts an unanswered question as wrong
  latency    answer wall time - arrival wall time of the question (median, p90); wait = start - arrival (time
             spent behind the stream or paused), service = answer - start (ingest of the turn + generation,
             including any unload/reload inside it)

Replies are rescored here from the logged text and gold label (cls: the gold category appears in the reply, as
multiturn_bench._cls_score; global-inst: MT-Eval's checker, which needs
`uv run --with nltk --with emoji --with langdetect`; without it those rows count as unscored).

Paired differences (B - A) use the question ids answered by both modes (scores and latencies averaged over reps
first), with a paired bootstrap 95% CI (fixed seed). For accuracy it also gives the discordant pairs (A right
and B wrong, and the reverse).

  uv run python experiments/paper_systems/score_e10.py experiments/paper_systems/results/e10
  uv run python experiments/paper_systems/score_e10.py <dir> --pairs react:full,full:adaptive --json out.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.paper_systems.workload import DATA_ROOT, cls_score  # noqa: E402  (stdlib-only module)

MODE_ORDER = ["react", "full", "unthrottled", "adaptive"]


def read_jsonl(path: Path) -> list[dict]:
    """JSON lines; a truncated last line (a killed agent) is skipped."""
    out = []
    for ln in path.read_text(errors="ignore").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return out


def parse_agent_log(path: Path) -> dict | None:
    """One agent run: its mode, rep, plan and answered questions. None if it is not a workload run."""
    recs = read_jsonl(path)
    plan = next((r for r in recs if r.get("kind") == "workload_plan"), None)
    if plan is None:
        return None
    m = re.match(r"agent_r(\d+)_(.+)\.jsonl$", path.name)
    rep = int(m.group(1)) if m else 0
    mode = plan.get("agent_mode") or (m.group(2) if m else path.stem)
    questions = {r["id"]: r for r in recs if r.get("kind") == "question"}
    summary = next((r for r in recs if r.get("kind") == "summary"), {})
    return {"path": str(path), "rep": rep, "mode": mode, "plan": plan, "questions": questions, "summary": summary,
            "unloads": sum(1 for r in recs if r.get("kind") == "unloaded")}


_checkers: dict = {}


def global_inst_checker(dialogue_id):
    """MT-Eval's checker for one global-inst dialogue, or None when its deps are missing."""
    if dialogue_id in _checkers:
        return _checkers[dialogue_id]
    chk = None
    try:
        import importlib.util

        path = DATA_ROOT / "mt_eval" / "recollection_multi_global-inst.jsonl"
        dial = next(d for d in (json.loads(x) for x in path.read_text().splitlines() if x.strip()) if d["id"] == dialogue_id)
        spec = importlib.util.spec_from_file_location("mteval_global_inst", DATA_ROOT / "mt_eval" / "global_inst.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        args = {k: v for k, v in dial["inst_args"].items() if v}
        chk = mod.INSTRUCTIONS[dial["inst_name"]](**args).check_following
    except Exception:
        chk = None
    _checkers[dialogue_id] = chk
    return chk


def rescore(q: dict) -> float | None:
    if q.get("task") == "cls":
        return float(cls_score(q.get("gold", ""), q.get("resp", "")))
    if q.get("task") == "global-inst":
        chk = global_inst_checker(q.get("dialogue"))
        if chk is not None:
            try:
                return float(bool(chk(q.get("resp", ""))))
            except Exception:
                return 0.0
    s = q.get("score")
    return None if s is None else float(s)


def pct(xs: list[float], p: float) -> float | None:
    """Linear-interpolated percentile (numpy's default)."""
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def bootstrap_ci(diffs: list[float], stat=mean, n: int = 2000, seed: int = 0) -> tuple[float | None, float | None]:
    if len(diffs) < 2:
        return None, None
    rng = random.Random(seed)
    k = len(diffs)
    vals = sorted(stat([diffs[rng.randrange(k)] for _ in range(k)]) for _ in range(n))
    return vals[int(0.025 * (n - 1))], vals[int(0.975 * (n - 1))]


def _r(x, nd=3):
    return None if x is None else round(x, nd)


def score_runs(runs: list[dict]) -> dict:
    """Per-mode metrics and per-question means (over reps) for pairing."""
    by_mode: dict[str, list[dict]] = defaultdict(list)
    for run in runs:
        by_mode[run["mode"]].append(run)
    modes = sorted(by_mode, key=lambda m: (MODE_ORDER.index(m) if m in MODE_ORDER else len(MODE_ORDER), m))
    table, perq = {}, {}
    for mode in modes:
        planned = answered = unscored = 0
        scores, lat, wait, service = [], [], [], []
        qs: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"score": [], "latency": [], "answered": []})
        retries = 0
        for run in by_mode[mode]:
            plan_ids = [q["id"] for q in run["plan"]["questions"]]
            planned += len(plan_ids)
            for qid in plan_ids:
                q = run["questions"].get(qid)
                qs[qid]["answered"].append(1.0 if q else 0.0)
                if q is None:
                    continue
                answered += 1
                retries += int(q.get("retries") or 0)
                s = rescore(q)
                if s is None:
                    unscored += 1
                else:
                    scores.append(s)
                    qs[qid]["score"].append(s)
                lat.append(float(q["latency_s"]))
                wait.append(float(q.get("wait_s", 0.0)))
                service.append(float(q.get("service_s", 0.0)))
                qs[qid]["latency"].append(float(q["latency_s"]))
        scorable = planned - unscored
        table[mode] = {
            "reps": len(by_mode[mode]), "planned": planned, "answered": answered,
            "coverage": _r(answered / planned if planned else None), "unscored": unscored,
            "acc": _r(mean(scores)), "acc_all": _r(sum(scores) / scorable if scorable else None),
            "latency_median_s": _r(pct(lat, 50)), "latency_p90_s": _r(pct(lat, 90)),
            "wait_median_s": _r(pct(wait, 50)), "service_median_s": _r(pct(service, 50)),
            "unloads": sum(r["unloads"] for r in by_mode[mode]), "question_retries": retries,
        }
        perq[mode] = {qid: {k: mean(v) for k, v in d.items()} for qid, d in qs.items()}
    return {"modes": modes, "table": table, "per_question": perq}


def paired(perq: dict, a: str, b: str) -> dict:
    """B - A on the questions both modes answered (and scored, for accuracy)."""
    qa, qb = perq.get(a, {}), perq.get(b, {})
    common_acc = [q for q in qa if q in qb and qa[q]["score"] is not None and qb[q]["score"] is not None]
    common_lat = [q for q in qa if q in qb and qa[q]["latency"] is not None and qb[q]["latency"] is not None]
    d_acc = [qb[q]["score"] - qa[q]["score"] for q in common_acc]
    d_lat = [qb[q]["latency"] - qa[q]["latency"] for q in common_lat]
    lo, hi = bootstrap_ci(d_acc)
    llo, lhi = bootstrap_ci(d_lat, stat=lambda xs: pct(xs, 50))
    return {
        "a": a, "b": b, "n_acc": len(common_acc), "n_lat": len(common_lat),
        "d_acc": _r(mean(d_acc)), "d_acc_ci95": [_r(lo), _r(hi)],
        "a_right_b_wrong": sum(1 for q in common_acc if qa[q]["score"] > qb[q]["score"]),
        "b_right_a_wrong": sum(1 for q in common_acc if qb[q]["score"] > qa[q]["score"]),
        "d_latency_median_s": _r(pct(d_lat, 50)), "d_latency_median_ci95": [_r(llo), _r(lhi)],
        "d_latency_mean_s": _r(mean(d_lat)),
        "only_a_answered": sum(1 for q in qa if (qa[q]["answered"] or 0) > 0 and (qb.get(q, {}).get("answered") or 0) == 0),
        "only_b_answered": sum(1 for q in qb if (qb[q]["answered"] or 0) > 0 and (qa.get(q, {}).get("answered") or 0) == 0),
    }


def report(run_dir: Path, pairs: list[tuple[str, str]] | None = None) -> dict:
    runs = [r for p in sorted(run_dir.glob("agent_*.jsonl")) if (r := parse_agent_log(p)) is not None]
    if not runs:
        raise SystemExit(f"no workload agent logs in {run_dir}")
    res = score_runs(runs)
    modes = res["modes"]
    if pairs is None:
        pairs = [(modes[i], modes[j]) for i in range(len(modes)) for j in range(i + 1, len(modes))]
    res["pairs"] = [paired(res["per_question"], a, b) for a, b in pairs]
    res["run_dir"] = str(run_dir)
    return res


def print_report(res: dict) -> None:
    cols = ["reps", "planned", "answered", "coverage", "acc", "acc_all", "latency_median_s", "latency_p90_s",
            "wait_median_s", "service_median_s", "unloads", "question_retries", "unscored"]
    print(f"E10 {res['run_dir']}")
    print("mode".ljust(12) + "".join(c[:12].rjust(13) for c in cols))
    for m in res["modes"]:
        row = res["table"][m]
        print(m.ljust(12) + "".join(str(row[c]).rjust(13) for c in cols))
    print("\npaired (B - A) on questions answered by both:")
    for p in res["pairs"]:
        print(f"  {p['b']} - {p['a']}: d_acc={p['d_acc']} CI95={p['d_acc_ci95']} (n={p['n_acc']}, "
              f"{p['a']} right/{p['b']} wrong={p['a_right_b_wrong']}, reverse={p['b_right_a_wrong']}); "
              f"d_latency median={p['d_latency_median_s']} s CI95={p['d_latency_median_ci95']} mean={p['d_latency_mean_s']} s "
              f"(n={p['n_lat']}); answered only by {p['a']}={p['only_a_answered']}, only by {p['b']}={p['only_b_answered']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--pairs", default="", help="comma list of A:B (reports B - A); default all pairs")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    pairs = [tuple(x.split(":")) for x in a.pairs.split(",") if x] or None
    res = report(Path(a.run_dir), pairs)  # type: ignore[arg-type]
    print_report(res)
    if a.json:
        out = {k: v for k, v in res.items() if k != "per_question"}
        Path(a.json).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
