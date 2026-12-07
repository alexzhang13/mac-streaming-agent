"""Reduce the raw factorial and session campaigns to results/*.json."""

import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from benchmark.systems import analyze, session  # noqa: E402

RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "raw"
TIMELINE_REP, TIMELINE_MODES = 1, ["adaptive", "unthrottled", "react"]


def jl(path):
    return analyze.load_jsonl(Path(path))


def block(d, rep, mode):
    ev = jl(d / "events.jsonl")
    start = next(e for e in ev if e["kind"] == "block_start" and e["rep"] == rep and e["mode"] == mode)
    i = ev.index(start)
    end = next(e for e in ev[i:] if e["kind"] == "block_end")
    go = next((e for e in ev[i:] if e["kind"] == "agent_go"), None)
    t0 = go["wall"] if go else start["wall"]
    body = ev[i:ev.index(end)]
    starts = [(e["fg"], e["wall"] - t0) for e in body if e["kind"] == "seg_start"]
    ends = [e["wall"] - t0 for e in body if e["kind"] == "seg_end"]
    return t0, [(fg, s, e) for (fg, s), e in zip(starts, ends)]


def per_second(records, t0, key, how="sum"):
    b = defaultdict(list)
    for r in records:
        b[int(r["wall"] - t0)].append(r[key] if key else 1)
    xs = sorted(b)
    if how == "sum":
        xs = list(range(min(xs), max(xs) + 1)) if xs else []
        return xs, [sum(b.get(x, [0])) for x in xs]
    return xs, [sum(b[x]) / len(b[x]) for x in xs]


def timeline(d, rep=TIMELINE_REP, modes=TIMELINE_MODES):
    out, ref = {"modes": {}}, None
    for mode in modes:
        t0, segs = block(d, rep, mode)
        tag = f"r{rep}_{mode}"
        first = next(s for fg, s, _ in segs if fg != "idle")
        if ref is None:
            ref, ref_first = segs, first
            out["phases"] = segs
        shift = ref_first - first
        t0 -= shift
        segs = [(fg, s + shift, e + shift) for fg, s, e in segs]
        m = {"experience": []}
        for k, (fg, s, _) in enumerate(segs):
            path = d / f"fg_{tag}_{k}_{fg}.jsonl"
            if fg not in ("frames", "stream") or not path.exists():
                continue
            recs = [dict(r, wall=r["wall"] + ref[k][1] - s) for r in jl(path) if "event" not in r]
            if fg == "frames":
                xs, n = per_second(recs, t0, None)
                _, miss = per_second([dict(r, m=int(r["missed"]) + r.get("skipped", 0)) for r in recs], t0, "m")
                _, skip = per_second([dict(r, k=r.get("skipped", 0)) for r in recs], t0, "k")
                y = [100 * a / (c + b) if c + b else 0 for a, c, b in zip(miss, n, skip)]
            else:
                base = [r["gb_s"] for r in jl(d / f"fg_r{rep}_none_{k}_{fg}.jsonl") if "gb_s" in r]
                xs, bw = per_second(recs, t0, "gb_s", "mean")
                y = [max(0.0, 100 * (1 - v / (sum(base) / len(base)))) for v in bw]
            m["experience"].append([xs, y])
        ag = jl(d / f"agent_{tag}.jsonl")
        xs, ys = per_second([r for r in ag if r["kind"] == "step" and r["wall"] >= t0], t0, "tokens")
        by = dict(zip(xs, ys))
        tok = [by.get(x, 0) for x in range(int(ref[-1][2]) + 1)]
        m["tokens_per_s"] = [sum(tok[max(0, i - 4):i + 1]) / len(tok[max(0, i - 4):i + 1]) for i in range(len(tok))]
        ticks = [r for r in ag if r["kind"] == "tick" and r["wall"] >= t0]
        if mode.startswith("adaptive"):
            m["policy"] = [[r["wall"] - t0, r["strategy"], r.get("gpu_other") or 0] for r in ticks]
        out["modes"][mode] = m
    return out


def main():
    res = HERE / "results"
    res.mkdir(exist_ok=True)
    rows = analyze.analyse(RAW / "factorial")["rows"]
    (res / "factorial.json").write_text(json.dumps(rows, separators=(",", ":"), default=str))
    s = session.analyse(RAW / "session")
    (res / "session.json").write_text(json.dumps({k: s[k] for k in ("modes", "summary", "build_baseline")},
                                                 separators=(",", ":"), default=str))
    (res / "timeline.json").write_text(json.dumps(timeline(RAW / "session"), separators=(",", ":")))
    print("wrote", *sorted(p.name for p in res.iterdir()))


if __name__ == "__main__":
    main()
