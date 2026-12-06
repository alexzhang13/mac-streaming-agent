"""Objective, checkable usefulness criteria for delivered notifications.

Not a quality opinion. Each criterion is decided from the record itself, so the same
notification scores the same however it is read.
"""
import json, os, re, sys

FICTION = re.compile(r"opening night|loading dock|load-in|key-?holder|av (?:quote|estimate)|screening", re.I)
ASKS = re.compile(r"\?")
ACTION = re.compile(r"\b(should|do you|are you|will you|which|what|when|have you|does|is there|can you)\b", re.I)
NARRATES = re.compile(r"^\W*(?:you(?:'re| are)\s+(?:in|on|at|viewing|looking|browsing|reading|watching)\b"
                      r"|the\s+(?:screen|window|page|terminal)\b)", re.I)

def score(path, since=None):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    if since: rows = [r for r in rows if r["ts"] >= since]
    out = []
    for r in rows:
        src = r.get("source_evidence") or {}
        foc = r.get("focus_evidence") or {}
        body = r.get("body") or ""
        out.append(dict(
            title=r.get("title"),
            grounded=bool(src),                                   # cited a real captured window
            foreground=src.get("role") == "foreground",           # about the screen they were on
            fresh=(r["ts"] - src.get("captured_at", 0)) <= 60 if src else False,
            on_focus=src.get("title") == foc.get("title"),        # cited window == highlighted one
            asks=bool(ASKS.search(body)),                         # poses a question
            actionable=bool(ACTION.search(body)),
            narrates=bool(NARRATES.search(body.strip())),
            fiction=bool(FICTION.search(body)),                   # the demo fixture, not real work
        ))
    return out

if __name__ == "__main__":
    rows = score(os.path.expanduser("~/.tinyjarvis/notifications.jsonl"), float(sys.argv[1]) if len(sys.argv)>1 else None)
    n = len(rows) or 1
    print(f"delivered: {len(rows)}")
    for k in ("grounded","foreground","fresh","on_focus","asks","actionable","narrates","fiction"):
        c = sum(r[k] for r in rows)
        print(f"  {k:<12} {c:3d}/{len(rows)}  {100*c/n:3.0f}%")
    useful = [r for r in rows if r["grounded"] and r["actionable"] and not r["narrates"] and not r["fiction"]]
    print(f"\ngrounded + actionable + not narration + not fixture: {len(useful)}/{len(rows)} ({100*len(useful)/n:.0f}%)")
