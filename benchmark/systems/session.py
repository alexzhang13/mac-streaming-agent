"""Section 4 policy experiments from a `run.py session` campaign: the ablation table, the E10 table and every number."""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

from benchmark.systems.analyze import load_jsonl, t_ci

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
        "adaptive_no_memory"]
E10_LABEL = {
    "react": "Full context (ReAct), unthrottled",
    "full": "Window + search + code, unthrottled",
    "unthrottled": "Window + search + code, unthrottled",
    "adaptive": "Window + search + code, adaptive (ours)",
}
FRAME_MS = 25.0
PRE_S = 5.0
IDLE = "idle"


def tex(s: str) -> str:
    return s.replace("\\", "\\textbackslash{}").replace("%", "\\%").replace("_", "\\_").replace("&", "\\&")


def label(m: str) -> str:
    return LABEL.get(m, m)


def tag_of(rep: int, mode: str) -> str:
    return f"r{rep}_{mode.replace(':', '')}"


def blocks(events: list[dict]) -> list[dict]:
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
        return dict(gb_s=st.fmean(x["gb_s"] for x in (r[1:] or r)))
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


def _fp_gib(m: dict) -> float | None:
    if m.get("fp_agent_gib") is not None:
        return m["fp_agent_gib"]
    return m["agent_footprint_mb"] / 1024 if m.get("agent_footprint_mb") is not None else None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return st.fmean(xs) if xs else None


def _max(xs):
    xs = [x for x in xs if x is not None]
    return max(xs) if xs else None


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
            else:
                tt = _in(ticks, t_go, t_last)
                n_sw = sum(tt[j]["strategy"] != tt[j - 1]["strategy"] for j in range(1, len(tt)))
            brow["switches_per_min"] = n_sw / minutes if minutes else None
            brow["switches"] = n_sw
        brows.append(brow)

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
        if idle:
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
    if any(m == "none" for m, _ in per_rep):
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


