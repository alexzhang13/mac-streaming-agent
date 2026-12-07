"""Section 4 policy experiments from a `run.py session` campaign: the ablation table, the E10 table and every number.

Usage:
  uv run --with matplotlib python experiments/paper_final/make_s4_session.py experiments/paper_systems/results/sess_v1 \
      [--e10 experiments/paper_systems/results/e10_v1] [--report DIR] [--json PATH] [--build-baseline rep|pooled]

Inputs (one session directory, see experiments/paper_systems/run.py:_session):
  events.jsonl                 block_start/agent_go/seg_start/seg_end/block_end, segments indexed by k
  agent_r<rep>_<mode>.jsonl    bgagent.py: step, cycle, tick, switch, unloaded, reloaded, summary
  fg_r<rep>_<mode>_<k>_<fg>.jsonl   fg.py records for busy segment k
  mon_*.jsonl                  mon.py whole-machine samples (0.5 s)

Per (mode, rep, segment k) it computes, against the "none" block of the same rep and the same k:
  harm      frames: extra pp of missed frames ((missed + skipped) / (records + skipped)); webgl / ui: extra pp of
            intervals over 25 ms / late wake-ups; stream: % bandwidth lost; build and launch: % slower. Build is
            also compared with the "none" mean pooled over reps (same k), since one baseline per rep is noisy.
  work      tokens and cycles per minute, separately for idle and busy segments.
  energy    idle segments: mean system W minus the "none" block's.
  reaction  busy segments: s from the segment start to the first tick at strategy >= 2 (only when the agent was
            working, strategy <= 1, at the start); and from the segment's end to the first tick back at <= 1
            (only when the next segment is idle and the agent was paused at the end).
  memory    launch segments: agent footprint (mon fp_agent_gib) median over the 5 s before, min and mean during;
            swap growth = max swap during the segment minus the last sample before it.
Per block (agent_go to the last seg_end): max die °C, max fan rpm, policy mode switches per minute.
Per mode: mean over reps, with a 95% t-interval over reps (analyze.t_ci; paired because harm is a per-rep
difference) where n > 1.

Writes:
  <report>/main_report/tables/tab_s4_ablation.tex       one number per cell
  <report>/main_report/tables/tab_s4_ablation_full.tex  appendix: mean and 95% interval
  <report>/main_report/tables/tab_s4_e10.tex            (with --e10) accuracy, coverage, latency per mode
  experiments/paper_final/out/s4_session_numbers.json   every number (or --json)
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "paper_systems"))
from analyze import load_jsonl, t_ci  # noqa: E402

LABEL = {
    "none": "No agent",
    "unthrottled": "Unthrottled",
    "adaptive": "TinyJarvis (ours)",
    "adaptive_v1": "No per-app GPU time",
    "adaptive_no_thermal": "No heat rule",
    "adaptive_no_hysteresis": "No slow recovery",
    "adaptive_no_memory": "No memory rule",
    "adaptive_exit": "Ours, unload by restart",
    "adaptive_bw": "Ours + memory-traffic rule",
    "monitor_only": "Sensors only, no model",
    "oracle": "Oracle pause",
    "react": "Full context (ReAct), unthrottled",
    "react_adaptive": "Full context (ReAct), our policy",
}
ORDER = ["none", "monitor_only", "unthrottled", "oracle", "adaptive", "adaptive_v1", "adaptive_no_thermal",
         "adaptive_no_hysteresis", "adaptive_no_memory", "adaptive_exit", "adaptive_bw", "react", "react_adaptive"]
MAIN = ["none", "unthrottled", "oracle", "adaptive", "adaptive_v1", "adaptive_no_thermal", "adaptive_no_hysteresis",
        "adaptive_no_memory"]  # rows of the main-text ablation table
E10_LABEL = {
    "react": "Full context (ReAct), unthrottled",
    "full": "Window + search + code, unthrottled",
    "unthrottled": "Window + search + code, unthrottled",
    "adaptive": "Window + search + code, adaptive (ours)",
}
FRAME_MS = 25.0  # webgl: an interval above 1.5 vsyncs at 60 Hz is a dropped frame (fg.py)
PRE_S = 5.0  # memory "before" window
IDLE = "idle"


def tex(s: str) -> str:
    return s.replace("\\", "\\textbackslash{}").replace("%", "\\%").replace("_", "\\_").replace("&", "\\&")


def label(m: str) -> str:
    return LABEL.get(m, m)


def tag_of(rep: int, mode: str) -> str:
    return f"r{rep}_{mode.replace(':', '')}"


# ----------------------------------------------------------------------------- parsing
def blocks(events: list[dict]) -> list[dict]:
    """One dict per (rep, mode) block with its segments (k, fg, t0, t1) in order."""
    out, cur = [], None
    for e in events:
        kd = e.get("kind")
        if kd == "block_start":
            cur = dict(rep=e["rep"], mode=e["mode"], t_start=e["wall"], t_go=None, t_end=None, segs=[], open={})
        elif cur is None:
            continue
        elif kd == "agent_go":
            cur["t_go"] = e["wall"]
        elif kd == "seg_start":
            cur["open"][e.get("k")] = (e["fg"], e["wall"])
        elif kd == "seg_end" and e.get("k") in cur["open"]:
            fg, t0 = cur["open"].pop(e.get("k"))
            cur["segs"].append(dict(k=e.get("k"), fg=fg, t0=t0, t1=e["wall"]))
        elif kd == "block_end":
            cur["t_end"] = e["wall"]
            cur.pop("open")
            if cur["segs"]:
                cur["t_go"] = cur["t_go"] or cur["segs"][0]["t0"]
                out.append(cur)
            cur = None
    return out


def fg_metrics(fg: str, recs: list[dict]) -> dict:
    r = [x for x in recs if "event" not in x]
    if not r:
        return {}
    if fg == "frames":
        sk = sum(int(x.get("skipped", 0)) for x in r)
        missed = sum(bool(x["missed"]) for x in r) + sk
        return dict(miss_pct=100 * missed / (len(r) + sk), n_frames=len(r) + sk)
    if fg == "webgl":
        n = sum(x.get("n", len(x.get("dt", []))) for x in r)
        miss = sum(x.get("missed", sum(d > FRAME_MS for d in x.get("dt", []))) for x in r)
        return dict(miss_pct=100 * miss / n, n_frames=n) if n else {}
    if fg == "stream":
        return dict(gb_s=st.fmean(x["gb_s"] for x in (r[1:] or r)))  # the first interval includes start-up
    if fg == "build":
        return dict(build_s=st.fmean(x["build_s"] for x in r), builds=len(r))
    if fg == "launch":
        return dict(alloc_s=st.fmean(x["alloc_s"] for x in r), launches=len(r))
    if fg == "ui":
        if all("lats" in x for x in r):
            lat = [v for x in r for v in x["lats"]]
            return dict(ui_over_pct=100 * sum(v > 1000 / 120 for v in lat) / len(lat)) if lat else {}
        return dict(ui_over_pct=100 * st.fmean(x["over_frame"] for x in r))
    return {}


# fg -> (metric, how): abs = difference in pp, loss = % lower, gain = % higher
PRIMARY = {"frames": ("miss_pct", "abs"), "webgl": ("miss_pct", "abs"), "ui": ("ui_over_pct", "abs"),
           "stream": ("gb_s", "loss"), "build": ("build_s", "gain"), "launch": ("alloc_s", "gain")}


def harm_of(how: str, x: float, ref: float) -> float | None:
    if x is None or ref is None:
        return None
    if how == "abs":
        return x - ref
    if not ref:
        return None
    return 100 * (1 - x / ref) if how == "loss" else 100 * (x / ref - 1)


def _in(recs, t0, t1, key="wall"):
    return [x for x in recs if t0 <= x[key] < t1]


def _fp_gib(m: dict) -> float | None:  # mon.py logs the agent's phys_footprint as agent_footprint_mb
    if m.get("fp_agent_gib") is not None:
        return m["fp_agent_gib"]
    return m["agent_footprint_mb"] / 1024 if m.get("agent_footprint_mb") is not None else None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return st.fmean(xs) if xs else None


def _max(xs):
    xs = [x for x in xs if x is not None]
    return max(xs) if xs else None


# ----------------------------------------------------------------------------- analysis
def analyse(d: Path, build_baseline: str = "rep") -> dict:
    events = load_jsonl(d / "events.jsonl")
    mon = []
    for p in sorted(d.glob("mon_*.jsonl")):
        mon += [m for m in load_jsonl(p) if "ts" in m]
    mon.sort(key=lambda m: m["ts"])
    bl = blocks(events)
    rows, brows = [], []
    for b in bl:
        tag = tag_of(b["rep"], b["mode"])
        al = load_jsonl(d / f"agent_{tag}.jsonl") if b["mode"] != "none" else []
        al = [x for x in al if "wall" in x]
        steps = [x for x in al if x.get("kind") == "step"]
        cycles = [x for x in al if x.get("kind") == "cycle"]
        ticks = sorted((x for x in al if x.get("kind") == "tick"), key=lambda x: x["wall"])
        switches = [x for x in al if x.get("kind") == "switch"]
        t_go, t_last = b["t_go"], b["segs"][-1]["t1"]
        segs = b["segs"]
        for i, s in enumerate(segs):
            t0, t1 = s["t0"], s["t1"]
            dur = t1 - t0
            row = dict(rep=b["rep"], mode=b["mode"], k=s["k"], fg=s["fg"], t0=t0, t1=t1, dur=dur)
            if s["fg"] != IDLE:
                row.update(fg_metrics(s["fg"], load_jsonl(d / f"fg_{tag}_{s['k']}_{s['fg']}.jsonl")))
            if b["mode"] != "none":
                row["tokens"] = sum(x.get("tokens", 0) for x in _in(steps, t0, t1))
                row["cycles"] = len(_in(cycles, t0, t1))
                row["tok_per_min"] = row["tokens"] / dur * 60
                row["cyc_per_min"] = row["cycles"] / dur * 60
            # policy reaction (only for modes that tick)
            if ticks:
                before = [x for x in ticks if x["wall"] < t0]
                st0 = before[-1]["strategy"] if before else 0
                inseg = _in(ticks, t0, t1)
                row["dwell_paused"] = (sum(x["strategy"] >= 2 for x in inseg) / len(inseg)) if inseg else None
                if s["fg"] != IDLE:
                    row["working_at_start"] = st0 <= 1
                    if st0 <= 1:
                        fp = next((x["wall"] for x in inseg if x["strategy"] >= 2), None)
                        row["react_s"] = fp - t0 if fp is not None else None
                        row["never_paused"] = fp is None
                    nxt = segs[i + 1] if i + 1 < len(segs) else None
                    last_in = inseg[-1]["strategy"] if inseg else st0
                    if nxt is not None and nxt["fg"] == IDLE and last_in >= 2:
                        back = next((x["wall"] for x in _in(ticks, t1, nxt["t1"]) if x["strategy"] <= 1), None)
                        row["recover_s"] = back - t1 if back is not None else None
                        row["never_recovered"] = back is None
            # machine
            ms = _in(mon, t0, t1, "ts")
            row["sys_w"] = _mean(m.get("system_power_w") for m in ms)
            row["die_max"] = _max(m.get("die_temp_c") for m in ms)
            row["fan_max"] = _max(m.get("fan_rpm") for m in ms)
            if s["fg"] == "launch":
                pre = _in(mon, t0 - PRE_S, t0, "ts")
                fpb = [g for g in map(_fp_gib, pre) if g is not None]
                fpd = [g for g in map(_fp_gib, ms) if g is not None]
                row["fp_before_gib"] = st.median(fpb) if fpb else None
                row["fp_min_gib"] = min(fpd) if fpd else None
                row["fp_mean_gib"] = st.fmean(fpd) if fpd else None
                sw0 = [m.get("swap_used_gib") for m in mon if m["ts"] < t0 and m.get("swap_used_gib") is not None]
                swd = [m.get("swap_used_gib") for m in ms if m.get("swap_used_gib") is not None]
                row["swap_growth_gib"] = (max(swd) - sw0[-1]) if swd and sw0 else None
                row["compress_mbps"] = _mean(m.get("compress_mbps") for m in ms)
                row["swapout_mbps"] = _mean(m.get("swapout_mbps") for m in ms)
                row["unloads"] = len(_in([x for x in al if x.get("kind") == "unloaded"], t0, t1))
            rows.append(row)
        mb = _in(mon, t_go, t_last, "ts")
        minutes = (t_last - t_go) / 60
        brow = dict(rep=b["rep"], mode=b["mode"], minutes=minutes,
                    die_max=_max(m.get("die_temp_c") for m in mb), fan_max=_max(m.get("fan_rpm") for m in mb))
        if ticks:
            if switches:
                n_sw = len(_in(switches, t_go, t_last))
            else:  # older logs: count strategy changes between consecutive ticks
                tt = _in(ticks, t_go, t_last)
                n_sw = sum(tt[j]["strategy"] != tt[j - 1]["strategy"] for j in range(1, len(tt)))
            brow["switches_per_min"] = n_sw / minutes if minutes else None
            brow["switches"] = n_sw
        brows.append(brow)

    # paired harm against the none block of the same rep and segment k
    ref = {(r["rep"], r["k"]): r for r in rows if r["mode"] == "none"}
    pooled = defaultdict(list)
    for r in rows:
        if r["mode"] == "none" and r.get("build_s") is not None:
            pooled[r["k"]].append(r["build_s"])
    for r in rows:
        b = ref.get((r["rep"], r["k"]))
        if r["fg"] in PRIMARY:
            key, how = PRIMARY[r["fg"]]
            if b is not None and b["fg"] == r["fg"]:
                r["harm"] = harm_of(how, r.get(key), b.get(key))
            if r["fg"] == "build" and pooled.get(r["k"]):
                r["harm_pooled"] = harm_of(how, r.get(key), st.fmean(pooled[r["k"]]))
        if r["fg"] == IDLE and b is not None and r.get("sys_w") is not None and b.get("sys_w") is not None:
            r["d_w"] = r["sys_w"] - b["sys_w"]

    # per (mode, rep) aggregates, then per mode across reps
    per_rep = defaultdict(dict)
    for (mode, rep) in {(r["mode"], r["rep"]) for r in rows}:
        rs = [r for r in rows if r["mode"] == mode and r["rep"] == rep]
        e = per_rep[(mode, rep)]
        for fg in PRIMARY:
            v = [r["harm"] for r in rs if r["fg"] == fg and r.get("harm") is not None]
            if v:
                e[f"harm_{fg}"] = st.fmean(v)
        v = [r["harm_pooled"] for r in rs if r["fg"] == "build" and r.get("harm_pooled") is not None]
        if v:
            e["harm_build_pooled"] = st.fmean(v)
        for kind, sel in (("idle", lambda r: r["fg"] == IDLE), ("busy", lambda r: r["fg"] != IDLE)):
            ss = [r for r in rs if sel(r)]
            dur = sum(r["dur"] for r in ss)
            if ss and dur and "cycles" in ss[0]:
                e[f"{kind}_cyc_per_min"] = sum(r["cycles"] for r in ss) / dur * 60
                e[f"{kind}_tok_per_min"] = sum(r["tokens"] for r in ss) / dur * 60
            if mode == "none" and ss:
                e[f"{kind}_cyc_per_min"] = e[f"{kind}_tok_per_min"] = 0.0
        idle = [r for r in rs if r["fg"] == IDLE and r.get("d_w") is not None]
        if idle:  # duration-weighted
            e["idle_d_w"] = sum(r["d_w"] * r["dur"] for r in idle) / sum(r["dur"] for r in idle)
        e["idle_sys_w"] = _mean(r.get("sys_w") for r in rs if r["fg"] == IDLE)
        e["idle_die_max"] = _mean(r.get("die_max") for r in rs if r["fg"] == IDLE)
        e["idle_fan_max"] = _mean(r.get("fan_max") for r in rs if r["fg"] == IDLE)
        for k in ("react_s", "recover_s"):
            v = [r[k] for r in rs if r.get(k) is not None]
            if v:
                e[k] = st.fmean(v)
        e["n_react"] = sum(r.get("react_s") is not None for r in rs)
        e["never_paused"] = sum(bool(r.get("never_paused")) for r in rs)
        e["never_recovered"] = sum(bool(r.get("never_recovered")) for r in rs)
        e["already_paused"] = sum(r.get("working_at_start") is False for r in rs)
        for k in ("fp_before_gib", "fp_min_gib", "fp_mean_gib", "swap_growth_gib", "unloads", "compress_mbps", "swapout_mbps"):
            v = [r[k] for r in rs if r.get(k) is not None]
            if v:
                e[k] = st.fmean(v)
        br = next((x for x in brows if x["mode"] == mode and x["rep"] == rep), {})
        for k in ("die_max", "fan_max", "switches_per_min", "switches"):
            if br.get(k) is not None:
                e[k] = br[k]
    if any(m == "none" for m, _ in per_rep):  # the reference has zero harm and zero added power by definition
        for (m, _), e in per_rep.items():
            if m == "none":
                for fg in PRIMARY:
                    if any(r["fg"] == fg for r in rows):
                        e[f"harm_{fg}"] = 0.0
                if "harm_build" in e:
                    e["harm_build_pooled"] = e.get("harm_build_pooled", 0.0)
                e["idle_d_w"] = 0.0

    modes = sorted({m for m, _ in per_rep}, key=lambda m: (ORDER.index(m) if m in ORDER else len(ORDER), m))
    summary = {}
    for m in modes:
        reps = sorted(r for mm, r in per_rep if mm == m)
        keys = sorted({k for r in reps for k in per_rep[(m, r)]})
        e = {"reps": len(reps)}
        for k in keys:
            v = [per_rep[(m, r)][k] for r in reps if per_rep[(m, r)].get(k) is not None]
            if v:
                mu, lo, hi = t_ci(v)
                e[k] = dict(mean=mu, lo=lo, hi=hi, n=len(v), all=v)
        summary[m] = e
    return dict(dir=str(d), build_baseline=build_baseline, modes=modes, rows=rows, blocks=brows,
                per_rep={f"{m}|{r}": v for (m, r), v in sorted(per_rep.items())}, summary=summary)


# ----------------------------------------------------------------------------- tables
COLS = [  # (key, header, format)
    ("harm_frames", "Frames (pp)", "{:+.1f}"),
    ("harm_stream", "BW lost (\\%)", "{:+.0f}"),
    ("harm_build", "Build (\\%)", "{:+.0f}"),
    ("idle_cyc_per_min", "Notes/min, idle", "{:.0f}"),
    ("idle_d_w", "Extra W, idle", "{:+.0f}"),
    ("idle_die_max", "Die $^\\circ$C, idle", "{:.0f}"),
    ("switches_per_min", "Switches/min", "{:.1f}"),
    ("react_s", "Pause (s)", "{:.1f}"),
]


def _fmt(x, fmt):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    s = fmt.format(x)
    return s.replace("+0", "0").replace("-0", "0") if s.lstrip("+-") in ("0", "0.0") else s


def _cell(e: dict, key: str, fmt: str, full: bool) -> str:
    v = e.get(key)
    if v is None:
        return "--"
    s = _fmt(v["mean"], fmt)
    if full and v["n"] > 3:
        s += f" \\scriptsize[{_fmt(v['lo'], fmt)}, {_fmt(v['hi'], fmt)}]"
    elif full and v["n"] > 1:  # 2-3 repetitions: a t-interval is uninformative; give the range of the repetitions
        s += f" \\scriptsize({_fmt(min(v['all']), fmt)} to {_fmt(max(v['all']), fmt)})"
    return s


def frames_key(res: dict) -> str:
    """frames if the session has the synthetic renderer, else the WebGL page (same column, pp of frames missed)."""
    has = lambda k: any(k in e for e in res["summary"].values())  # noqa: E731
    return "harm_frames" if has("harm_frames") or not has("harm_webgl") else "harm_webgl"


def ablation_tables(res: dict) -> tuple[str, str]:
    s, fk = res["summary"], frames_key(res)
    build_key = "harm_build_pooled" if res["build_baseline"] == "pooled" else "harm_build"
    cols = [(fk if k == "harm_frames" else build_key if k == "harm_build" else k, h, f) for k, h, f in COLS]
    head = " & ".join(h for _, h, _ in cols)
    main, full = [], []
    for m in res["modes"]:
        e = s[m]
        if m in MAIN:
            main.append(f"{tex(label(m))} & " + " & ".join(_cell(e, k, f, False) for k, f in ((k, f) for k, _, f in cols)) + " \\\\")
        extra = [("harm_build_pooled" if build_key == "harm_build" else "harm_build", "{:+.0f}"),
                 ("recover_s", "{:.1f}"), ("idle_fan_max", "{:.0f}")]
        full.append(f"{tex(label(m))} & " + " & ".join(_cell(e, k, f, True) for k, _, f in cols)
                    + " & " + " & ".join(_cell(e, k, f, True) for k, f in extra) + " \\\\")
    tab = ("\\begin{tabular}{l" + " r" * len(cols) + "}\n\\toprule\n"
           f"Agent & {head} \\\\\n\\midrule\n" + "\n".join(main) + "\n\\bottomrule\n\\end{tabular}\n")
    n_rep = max((e["reps"] for e in s.values()), default=0)
    other = "pooled over repetitions" if build_key == "harm_build" else "of the same repetition"
    tab_full = ("\\begin{table}[H]\n\\centering\n"
                f"\\caption{{\\red{{Policy ablation over one scripted user session: mean over {n_rep} repetitions and, in "
                f"parentheses, the lowest and highest repetition (paired against the no-agent block of the same repetition for harm and power). "
                f"Build (alt.) compares with the no-agent build time {other}. Recovery: seconds from the end of a busy "
                "phase until the agent works again. Extra W: system power while the user is idle, minus no agent. Die and fan: peak per idle phase, averaged.}}\n"
                "\\label{tab:s4-ablation-full}\n\\scriptsize\n\\resizebox{\\linewidth}{!}{%\n"
                "\\begin{tabular}{l" + " r" * (len(cols) + 3) + "}\n\\toprule\n"
                f"Agent & {head} & Build (alt.) (\\%) & Recovery (s) & Fan rpm, idle \\\\\n\\midrule\n"
                + "\n".join(full) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    return tab, tab_full


def e10_table(e10_dir: Path) -> tuple[str, dict]:
    """tab_s4_e10.tex from experiments/paper_systems/score_e10.py (used as a library)."""
    sys.path.insert(0, str(ROOT))
    from experiments.paper_systems import score_e10

    res = score_e10.report(Path(e10_dir))
    lines = []
    for m in res["modes"]:
        t = res["table"][m]
        pct = lambda x: "--" if x is None else f"{100 * x:.0f}"  # noqa: E731
        sec = lambda x: "--" if x is None else f"{x:.1f}"  # noqa: E731
        lines.append(f"{tex(E10_LABEL.get(m, m))} & {pct(t['acc'])} & {pct(t['coverage'])} & "
                     f"{sec(t['latency_median_s'])} & {sec(t['latency_p90_s'])} \\\\")
    tab = ("\\begin{tabular}{l rr rr}\n\\toprule\n"
           " & & & \\multicolumn{2}{c}{Answer latency (s)} \\\\\n\\cmidrule(lr){4-5}\n"
           "Agent & Accuracy (\\%) & Coverage (\\%) & median & p90 \\\\\n\\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    return tab, {k: v for k, v in res.items() if k != "per_question"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--e10", type=Path)
    ap.add_argument("--report", type=Path, default=Path.home() / "Projects/TinyML-Project-Final-Report")
    ap.add_argument("--json", type=Path, default=HERE / "out/s4_session_numbers.json")
    ap.add_argument("--build-baseline", choices=["rep", "pooled"], default="rep",
                    help="main table's build column: none of the same rep (default) or none pooled over reps")
    a = ap.parse_args()
    res = analyse(a.dir, a.build_baseline)
    tabdir = a.report / "main_report/tables"
    tabdir.mkdir(parents=True, exist_ok=True)
    tab, tab_full = ablation_tables(res)
    (tabdir / "tab_s4_ablation.tex").write_text(tab)
    (tabdir / "tab_s4_ablation_full.tex").write_text(tab_full)
    print(tab)
    print("wrote", tabdir / "tab_s4_ablation.tex", "and", tabdir / "tab_s4_ablation_full.tex")
    nums = dict(session=res)
    if a.e10:
        t10, n10 = e10_table(a.e10)
        (tabdir / "tab_s4_e10.tex").write_text(t10)
        print(t10)
        print("wrote", tabdir / "tab_s4_e10.tex")
        nums["e10"] = n10
    a.json.parent.mkdir(parents=True, exist_ok=True)
    a.json.write_text(json.dumps(nums, indent=1, default=str))
    print("wrote", a.json)


if __name__ == "__main__":
    main()
