"""Turn a run's trace.jsonl into a video of the simulated desktop.

  1. frames.json: one or two frames per agent step (the action being taken, then its result), plus a
     title card and an end card with the run's totals and the experiments Jarvis logged.
  2. make_video.swift: renders each frame in an offscreen WKWebView (desktop.html) and encodes an H.264
     MP4 with AVFoundation. No ffmpeg or browser needed. Runs after the agent, so rendering memory never
     overlaps the agent run.

Usage:
  uv run python -m experiments.cu_demo.render experiments/cu_demo/runs/demo
"""

from __future__ import annotations

import argparse
import datetime
import html
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET_APP = {"notion_open": "Notion", "notion_list": "Notion", "notion_create": "Notion", "notion_append": "Notion",
              "notion_check": "Notion", "search": "Browser", "open_url": "Browser", "run_python": "Terminal"}


def _args_text(action: str, args: dict) -> str:
    if action == "run_python":
        code = str(args.get("code", "")).strip().splitlines()
        first = next((l for l in code if l.strip() and not l.startswith(("import", "from"))), code[0] if code else "")
        return f"{len(code)} lines · {first[:90]}"
    if action == "next_phase":
        return " ".join(f"{k}: {v}" for k, v in args.items())[:160]
    if action in ("notion_append", "notion_create"):
        text = str(args.get("text", "")).strip().splitlines()
        return f"→ {args.get('page') or args.get('title', '')} · {text[0][:80] if text else ''}"
    return ", ".join(f"{v}" for v in args.values())[:160]


def build_frames(run: Path, model: str) -> list[dict]:
    recs = [json.loads(l) for l in (run / "trace.jsonl").open()]
    summary = json.loads((run / "summary.json").read_text())
    t0 = recs[0]["t"]
    start = datetime.datetime(2026, 11, 30, 9, 0)
    frames: list[dict] = []
    prev_screen = None
    spark: list[float] = []
    toast, toast_left = "", 0

    logged = re.findall(r"^## (E\d+ · .+)$", (run / "notes" / "Experiment_log.md").read_text(), flags=re.M)
    new_entries = [e for e in logged if not e.startswith(("E0 ", "E1 "))]
    title = (
        '<h1>Jarvis · computer-use research agent</h1>'
        '<h2>A simulated Mac: Notion, an offline browser, a sandboxed terminal. '
        'Jarvis plans → searches → runs an experiment → writes it up, on repeat.</h2>'
        '<ul><li><b>Inference:</b> Prime Inference (' + html.escape(model) + '), one small stateless call per step</li>'
        '<li><b>Memory:</b> its Notion notes, so the prompt stays a few KB however long it runs</li>'
        '<li><b>Honesty checks:</b> numbers fact-checked against code output; one reviewer pass per entry</li>'
        '<li><b>Footprint:</b> agent process + sandbox worker, measured every step</li></ul>'
    )
    frames.append({"state": {"card": f'<div class="card">{title}</div>'}, "dur": 5.0})

    for r in recs:
        m = r["metrics"]
        spark.append(m["footprint_mb"])
        clock = (start + datetime.timedelta(seconds=r["t"] - t0)).strftime("Mon %-I:%M:%S")
        base = {
            "model": model.split("/")[-1], "phase": r["phase"], "cycle": r["cycle"], "eid": r["eid"], "step": r["step"],
            "thought": r["thought"], "action": r["action"], "args": _args_text(r["action"], r["args"]),
            "ram": m["footprint_mb"], "net": m["cum_bytes"] / 1024, "cost": m.get("cum_cost", 0.0),
            "spark": spark[-60:], "clock": clock, "pressure": m.get("pressure_level", 1),
        }
        if r.get("notifications"):
            toast, toast_left = r["notifications"][0]["text"], 4
        # Frame A: the decision, on the previous screen with the target app focused.
        if prev_screen is not None and r["action"] in TARGET_APP:
            a_screen = json.loads(json.dumps(prev_screen))
            a_screen["focus"] = TARGET_APP[r["action"]]
            frames.append({"state": {**base, "screen": a_screen, "toast": toast if toast_left > 0 else ""}, "dur": 0.8})
        # Frame B: the result.
        gate = ok = ""
        res = r["result"]
        if r.get("blocked"):
            label = "🔎 Reviewer" if res.startswith("Reviewer") else ("⛔ Fact-check" if "fact-check" in res else "⛔ Blocked")
            gate = f"{label}: {res[:170]}"
        elif r["action"] in ("notion_append", "notion_create") and re.search(r"(Appended|Replaced|Created).*Experiment log", res):
            ok = f"✓ {r['eid']} logged · fact-check + review passed"
        elif r["action"] == "run_python":
            ok = "✓ ran in sandbox" if "Traceback" not in res and not res.startswith("stopped") else ""
            gate = "" if ok else f"⚠ {res.strip().splitlines()[-1][:150]}"
        elif r["action"] == "next_phase":
            ok = f"✓ {r['phase']} phase done"
        b_screen = r["screen"]
        extra = {}
        if r["action"] in TARGET_APP:
            b_screen = json.loads(json.dumps(b_screen))
            b_screen["focus"] = TARGET_APP[r["action"]]
        if r.get("blocked") and r["action"] in ("notion_append", "notion_create"):
            draft = str(r["args"].get("text", "")).strip()
            page = str(r["args"].get("page") or r["args"].get("title") or "Experiment log")
            n = b_screen["notion"]
            if "experiment log" in page.lower():
                n["current"] = "Experiment log"
                n["body"] = n.get("log_body", n["body"])
            n["body"] = n["body"].rstrip() + "\n\n" + draft
            who = "🔎 Reviewer" if res.startswith("Reviewer") else ("⛔ Fact-check" if "fact-check" in res else "⛔ Jarvis harness")
            extra = {"draft": draft, "review": res[:420], "review_who": who}
        long_read = r["action"] in ("notion_append", "notion_create", "run_python") and not r.get("blocked")
        frames.append({
            "state": {**base, "screen": b_screen, "gate": gate, "ok": ok, "highlight": not r.get("blocked"),
                      "toast": toast if toast_left > 0 else "", **extra},
            "dur": 4.0 if extra else (3.2 if (long_read and r["action"] != "run_python") else (2.4 if long_read else 1.5)),
        })
        toast_left -= 1
        prev_screen = r["screen"]

    s = summary
    items = "".join(f"<li>📝 <b>{html.escape(e.split(' · ')[0])}</b> · {html.escape(e.split(' · ', 1)[-1][:80])}</li>" for e in new_entries)
    end = (
        f'<h1>{len(new_entries)} experiments written up</h1><h2>{s["steps"]} steps · {s["wall_s"]/60:.1f} min · '
        f'{s.get("review_calls", 0)} reviewer passes</h2><ul>{items}</ul>'
        f'<div class="stats"><div>Peak RAM<b>{s["peak_footprint_mb"]:.0f} MB</b></div>'
        f'<div>Traffic<b>{(s["bytes_up"] + s["bytes_down"]) / 2**20:.2f} MB</b></div>'
        f'<div>Tokens<b>{(s["prompt_tokens"] + s["completion_tokens"]) / 1000:.0f}K</b></div>'
        f'<div>Cost<b>${s["cost"]:.2f}</b></div></div>'
    )
    frames.append({"state": {"card": f'<div class="card">{end}</div>'}, "dur": 7.0})
    for f in frames:
        f["state"].setdefault("ndocs", 61)
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--speed", type=float, default=1.0, help="divide frame durations by this")
    ap.add_argument("--max-steps", type=int, default=0, help="only the first N steps (preview)")
    ap.add_argument("--pngs", action="store_true", help="also save every frame as PNG")
    args = ap.parse_args()
    summary = json.loads((args.run / "summary.json").read_text())
    frames = build_frames(args.run, summary["model"])
    if args.max_steps:
        frames = frames[: 1 + 2 * args.max_steps] + frames[-1:]
    for f in frames:
        f["dur"] = round(f["dur"] / args.speed, 3)
    (args.run / "frames.json").write_text(json.dumps(frames, ensure_ascii=False))
    total = sum(f["dur"] for f in frames)
    print(f"{len(frames)} frames, {total/60:.1f} min of video")
    binary = HERE / ".build" / "make_video"
    src = HERE / "make_video.swift"
    if not binary.exists() or binary.stat().st_mtime < src.stat().st_mtime:
        binary.parent.mkdir(exist_ok=True)
        subprocess.run(["swiftc", "-O", str(src), "-o", str(binary)], check=True)
    cmd = [str(binary), str(HERE / "desktop.html"), str(args.run / "frames.json"), str(args.run / "demo.mp4")]
    if args.pngs:
        cmd.append(str(args.run / "frames"))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
