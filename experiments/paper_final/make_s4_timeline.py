"""Section 4 timeline figure: what the policy sees and does during one user session, against the alternatives.

Reads one session (or factorial) result directory and draws, on a shared time axis (seconds since the agent got "go"):
  (a) what the user is doing (foreground phase),
  (b) the user's experience: renderer frames missed per second, and memory bandwidth of the memory-bound app,
  (c) the agent's work: tokens generated per second,
  (d) the adaptive policy's mode (S0-S4) and the signal that drove it (other processes' GPU time, die temperature).

Usage:
  uv run --with matplotlib python experiments/paper_final/make_s4_timeline.py RESULT_DIR --rep 0 \
      --modes none,unthrottled,adaptive [--out fig_s4_timeline.pdf]
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from style import C, apply  # noqa: E402

REPORT = Path.home() / "Projects/TinyML-Project-Final-Report/main_report/figures"
MODE_STYLE = {
    "none": ("no agent", C["ref"], ":"),
    "unthrottled": ("unthrottled agent", C["bad"], "-"),
    "react": ("ReAct, unthrottled", C["alt2"], "-"),
    "adaptive_v1": ("adaptive, no GPU accounting", C["alt1"], "-"),
    "adaptive": ("TinyJarvis (ours)", C["ours"], "-"),
}
PHASE = {"idle": ("idle", "#ffffff"), "frames": ("GPU renderer", "#f3e5f5"), "stream": ("memory-bound app", "#e3f2fd"),
         "build": ("compile", "#fff3e0"), "ui": ("UI thread", "#e8f5e9"), "webgl": ("browser (WebGL)", "#f3e5f5"),
         "launch": ("memory hog", "#ffebee")}


def jl(path):
    out = []
    for line in open(path):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def block(d: Path, rep: int, mode: str):
    ev = jl(d / "events.jsonl")
    start = next(e for e in ev if e["kind"] == "block_start" and e["rep"] == rep and e["mode"] == mode)
    i = ev.index(start)
    end = next(e for e in ev[i:] if e["kind"] == "block_end")
    go = next((e for e in ev[i:] if e["kind"] == "agent_go"), None)
    t0 = go["wall"] if go else start["wall"]
    segs = [(e["fg"], e["wall"] - t0) for e in ev[i:ev.index(end)] if e["kind"] == "seg_start"]
    ends = [e["wall"] - t0 for e in ev[i:ev.index(end)] if e["kind"] == "seg_end"]
    return t0, end["wall"] - t0, list(zip([s[0] for s in segs], [s[1] for s in segs], ends))


def per_second(records, t0, key, how="sum"):
    b = defaultdict(list)
    for r in records:
        b[int(r["wall"] - t0)].append(r[key] if key else 1)
    xs = sorted(b)
    if how == "sum":  # count series: seconds with no record are zero, not missing
        xs = list(range(min(xs), max(xs) + 1)) if xs else []
        return xs, [sum(b.get(x, [0])) for x in xs]
    return xs, [sum(b[x]) / len(b[x]) for x in xs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--modes", default="none,unthrottled,adaptive")
    ap.add_argument("--out", default="fig_s4_timeline.pdf")
    ap.add_argument("--report", type=Path, default=REPORT)
    a = ap.parse_args()
    apply()
    import matplotlib.pyplot as plt

    modes = a.modes.split(",")
    mon = []
    for f in sorted(glob.glob(str(a.dir / "mon_*.jsonl"))):
        mon += jl(f)
    fig, ax = plt.subplots(4, 1, figsize=(7.0, 2.45), sharex=True,
                           gridspec_kw=dict(height_ratios=[0.22, 1.0, 0.7, 0.95], hspace=0.62))
    phases_drawn = False
    # shade the phases from the adaptive block (each block's segments are timed from its own agent start)
    if "adaptive" in modes:
        modes = ["adaptive"] + [m for m in modes if m != "adaptive"]
    for mode in modes:
        lab, col, ls = MODE_STYLE.get(mode, (mode, C["muted"], "-"))
        try:
            t0, dur, segs = block(a.dir, a.rep, mode)
        except StopIteration:
            print("missing", mode)
            continue
        tag = f"r{a.rep}_{mode.replace(':', '')}"
        if not phases_drawn:
            ref_first = next((s for fg, s, e in segs if fg != "idle"), 0.0)
        shift = ref_first - next((s for fg, s, e in segs if fg != "idle"), 0.0)
        t0 -= shift
        segs = [(fg, s + shift, e + shift) for fg, s, e in segs]
        if not phases_drawn:
            ref_segs = list(segs)
            for fg, s, e in segs:
                name, shade = PHASE.get(fg, (fg, "#eeeeee"))
                for k in range(4):
                    ax[k].axvspan(s, e, color=shade, lw=0, zorder=0)
                if fg != "idle":
                    ax[0].text((s + e) / 2, 0.5, name, ha="center", va="center", fontsize=6.8)
            phases_drawn = True
        # (b) user's experience
        for k, (fg, s, e) in enumerate(segs):
            pat = sorted(glob.glob(str(a.dir / f"fg_{tag}_{fg}.jsonl"))) or sorted(glob.glob(str(a.dir / f"fg_{tag}_{k}_{fg}.jsonl")))
            if not pat:
                continue
            recs = [r for r in jl(pat[0]) if "event" not in r]
            if k < len(ref_segs):  # align this phase to the reference block's phase (start-up drifts by seconds)
                d_k = ref_segs[k][1] - s
                recs = [dict(r, wall=r["wall"] + d_k) for r in recs]
            if fg in ("frames", "webgl"):
                if fg == "frames":
                    xs, n = per_second(recs, t0, None)
                    _, miss = per_second([dict(r, m=int(r["missed"]) + r.get("skipped", 0)) for r in recs], t0, "m")
                    _, skip = per_second([dict(r, k=r.get("skipped", 0)) for r in recs], t0, "k")
                    y = [100 * m / (c + k) if (c + k) else 0 for m, c, k in zip(miss, n, skip)]
                else:
                    xs, y = per_second([dict(r, f=100 * r["missed"] / max(1, r["n"])) for r in recs], t0, "f", "mean")
                ax[1].plot(xs, y, ls, color=col, lw=1.0)
            elif fg == "stream":
                # bandwidth lost (%) against the same phase with no agent in the same repetition: one "% worse" axis
                ref = sorted(glob.glob(str(a.dir / f"fg_r{a.rep}_none_{k}_{fg}.jsonl")))
                ref_bw = [r["gb_s"] for r in jl(ref[0]) if "gb_s" in r] if ref else []
                if not ref_bw:
                    continue
                base = sum(ref_bw) / len(ref_bw)
                xs, y = per_second(recs, t0, "gb_s", "mean")
                ax[1].plot(xs, [max(0.0, 100 * (1 - v / base)) for v in y], ls, color=col, lw=1.0)
        # (c) agent work
        if mode != "none":
            ag = jl(a.dir / f"agent_{tag}.jsonl")
            steps = [r for r in ag if r["kind"] == "step" and r["wall"] >= t0]
            xs0, y0 = per_second(steps, t0, "tokens")
            by = dict(zip(xs0, y0))
            xs = list(range(0, int(ref_segs[-1][2]) + 1))  # whole session: seconds without a step are 0 (paused)
            y = [by.get(x, 0) for x in xs]
            k = 5  # 5-s moving average, so the line shows the rate rather than individual notes
            ys = [sum(y[max(0, i - k + 1):i + 1]) / len(y[max(0, i - k + 1):i + 1]) for i in range(len(y))]
            ax[2].plot(xs, ys, ls, color=col, lw=1.0, label=lab)
            # (d) policy state
            ticks = [r for r in ag if r["kind"] == "tick" and r["wall"] >= t0]
            if mode.startswith("adaptive") and ticks:
                ax[3].step([r["wall"] - t0 for r in ticks], [r["strategy"] for r in ticks], where="post", color=col, lw=1.2)
        else:
            ax[2].plot([], [], ls, color=col, label=lab)
    # sensor overlay for the adaptive run: other processes' GPU time
    if "adaptive" in modes:
        t0, dur, _ = block(a.dir, a.rep, "adaptive")
        ag = jl(a.dir / f"agent_r{a.rep}_adaptive.jsonl")
        ticks = [r for r in ag if r["kind"] == "tick" and r["wall"] >= t0]
        tw = ax[3].twinx()
        tw.plot([r["wall"] - t0 for r in ticks], [r.get("gpu_other") or 0 for r in ticks], color=C["muted"], lw=0.7)
        tw.set_ylabel("other apps' GPU (%)", fontsize=6.8, color=C["muted"])
        tw.spines["right"].set_visible(True)
        tw.set_ylim(0, 100)
    ax[0].set_yticks([])
    ax[0].spines["left"].set_visible(False)
    ax[0].set_title("What the user is doing", fontsize=7.5)
    ax[1].set_ylabel("worse than\nalone (%)")
    ax[1].set_ylim(-5, 105)
    ax[1].set_title("The user's experience: renderer frames missed, memory-bound app's bandwidth lost", fontsize=7.5)
    ax[2].set_ylabel("tokens / s\n(5-s average)")
    ax[2].set_title("The agent's work", fontsize=7.5)
    fig.legend(*ax[2].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(0.995, 0.995), ncol=3,
               fontsize=6.5, frameon=False)
    ax[3].set_yticks(range(5), ["S0 full", "S1 20%", "S2 pause", "S3 free", "S4 unload"])
    ax[3].set_ylim(4.5, -0.5)
    if "build" in [fg for fg, _, _ in ref_segs]:  # why it stays paused: the user's own load keeps the fan fast
        bs = next(s0 for fg, s0, _ in ref_segs if fg == "build")
        ax[3].text(bs + 4, 3.55, "paused: CPU rule (busy P-cores), then fan rule (fan stays fast)", fontsize=6.3, color=C["ours"], va="center")
    ax[3].set_title("Adaptive policy: mode, and other apps' GPU time (grey)", fontsize=7.5)
    ax[3].set_xlabel("seconds since the agent started")
    out = a.report / a.out
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    print("wrote", out)


if __name__ == "__main__":
    main()
