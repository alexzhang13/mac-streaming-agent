"""Analyse a paper_systems campaign directory into per-segment rows and per-(mode, fg) summaries with bootstrap CIs.

Usage: uv run python experiments/paper_systems/analyze.py results/<name> [--sweep]

Per segment (rep, mode, fg) it computes:
  fg metric     frames: missed-deadline share and p99 frame ms; stream: mean GB/s; build: mean s/build;
                ui: mean of the per-0.5 s p99 wake latency (ms) and the share of wakes over one 120 Hz frame.
  agent work    tokens the model processed (prefill + decode) inside the segment, and tokens/s.
  energy        mean system W (SMC PSTR) and the battery controller's SystemLoad W, x segment seconds.
  machine       mean memory-controller GB/s, GPU active %, max die °C, max fan RPM, mean P-state.
  policy        (adaptive/naive) share of the segment at each strategy, time from segment start to first
                pause (S2+), and for idle segments the share of time throttled (S1+).
Paired comparisons use the 'none' block of the same rep as the reference.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics as st
from collections import defaultdict
from pathlib import Path


def load_jsonl(p: Path) -> list[dict]:
    out = []
    if not p.is_file():
        return out
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def boot_ci(xs: list[float], n: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    xs = [x for x in xs if x is not None]
    if not xs:
        return (float("nan"),) * 3
    if len(xs) == 1:
        return xs[0], xs[0], xs[0]
    rng = random.Random(seed)
    ms = sorted(st.fmean(rng.choices(xs, k=len(xs))) for _ in range(n))
    return st.fmean(xs), ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


def segments(events: list[dict]) -> list[dict]:
    segs, open_ = [], {}
    for e in events:
        if e["kind"] == "seg_start":
            open_[(e["rep"], e["mode"], e["fg"])] = e["wall"]
        elif e["kind"] == "seg_end":
            k = (e["rep"], e["mode"], e["fg"])
            if k in open_:
                segs.append(dict(rep=e["rep"], mode=e["mode"], fg=e["fg"], t0=open_.pop(k), t1=e["wall"]))
    return segs


def fg_metrics(fg: str, recs: list[dict]) -> dict:
    r = [x for x in recs if "event" not in x]
    if fg == "frames" and r:
        ft = sorted(x["frame_ms"] for x in r)
        frames = len(r) + sum(x.get("skipped", 0) for x in r)
        missed = sum(x["missed"] for x in r) + sum(x.get("skipped", 0) for x in r)
        return dict(miss_pct=100 * missed / frames, p99_frame_ms=ft[int(0.99 * len(ft)) - 1], med_frame_ms=st.median(ft))
    if fg == "stream" and r:
        return dict(gb_s=st.fmean(x["gb_s"] for x in r[1:] or r))
    if fg == "build" and r:
        return dict(build_s=st.fmean(x["build_s"] for x in r), builds=len(r))
    if fg == "ui" and r:
        if all("lats" in x for x in r):  # pool every wake in the segment
            lat = sorted(v for x in r for v in x["lats"])
            return dict(ui_p99_ms=lat[int(0.99 * len(lat)) - 1], ui_max_ms=lat[-1],
                        ui_over_pct=100 * sum(v > 1000 / 120 for v in lat) / len(lat))
        return dict(ui_p99_ms=st.fmean(x["p99_ms"] for x in r), ui_over_pct=100 * st.fmean(x["over_frame"] for x in r))
    return {}


PRIMARY = {"frames": ("miss_pct", "abs"), "stream": ("gb_s", "loss"), "build": ("build_s", "gain"),
           "ui": ("ui_over_pct", "abs")}

# two-sided 95% t quantiles by degrees of freedom
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        12: 2.179, 15: 2.131, 20: 2.086, 30: 2.042}


def t_ci(xs: list[float]) -> tuple[float, float, float]:
    """Mean and 95% t-interval (paired differences are passed in, so this is a paired t-interval)."""
    xs = [x for x in xs if x is not None]
    if not xs:
        return (float("nan"),) * 3
    m = st.fmean(xs)
    if len(xs) < 2:
        return m, m, m
    df = len(xs) - 1
    t = _T95.get(df) or _T95[max(k for k in _T95 if k <= df)]
    h = t * st.stdev(xs) / len(xs) ** 0.5
    return m, m - h, m + h


def analyse(d: Path) -> dict:
    events = load_jsonl(d / "events.jsonl")
    mon = []
    for p in sorted(d.glob("mon_*.jsonl")):
        mon += load_jsonl(p)
    mon.sort(key=lambda r: r["ts"])
    agent_logs = {p.stem[len("agent_"):]: load_jsonl(p) for p in d.glob("agent_*.jsonl")}
    rows = []
    for s in segments(events):
        tag = f"r{s['rep']}_{s['mode'].replace(':', '')}"
        if s["mode"] not in ("none",) and tag not in agent_logs:
            tag = f"sw_r{s['rep']}_{s['mode'].replace(':', '_')}"
        dur = s["t1"] - s["t0"]
        row = dict(s, dur=dur)
        # foreground
        if s["fg"] != "idle":
            row.update(fg_metrics(s["fg"], load_jsonl(d / f"fg_{tag}_{s['fg']}.jsonl")))
        # agent
        al = agent_logs.get(tag, [])
        steps = [x for x in al if x.get("kind") == "step" and s["t0"] <= x["wall"] < s["t1"]]
        row["tokens"] = sum(x["tokens"] for x in steps)
        row["cycles"] = sum(1 for x in al if x.get("kind") == "cycle" and s["t0"] <= x["wall"] < s["t1"])
        row["tok_s"] = row["tokens"] / dur
        dec = [x["step_ms"] for x in steps if x["tokens"] == 1]
        row["decode_ms_med"] = st.median(dec) if dec else None
        ticks = [x for x in al if x.get("kind") == "tick" and s["t0"] <= x["wall"] < s["t1"]]
        if ticks:
            n = len(ticks)
            for k in range(5):
                row[f"dwell_S{k}"] = sum(t["strategy"] == k for t in ticks) / n
            first_pause = next((t["wall"] for t in ticks if t["strategy"] >= 2), None)
            row["react_s"] = (first_pause - s["t0"]) if first_pause else None
            row["throttled_share"] = sum(t["strategy"] >= 1 for t in ticks) / n
        # machine
        ms = [m for m in mon if s["t0"] <= m["ts"] < s["t1"]]
        if ms:
            def mean(k):
                v = [m[k] for m in ms if m.get(k) is not None]
                return st.fmean(v) if v else None
            def mx(k):
                v = [m[k] for m in ms if m.get(k) is not None]
                return max(v) if v else None
            row["sys_w"] = mean("system_power_w")
            sl = [m["ptd_SystemLoad"] / 1000 for m in ms if m.get("ptd_SystemLoad") is not None]
            row["load_w"] = st.fmean(sl) if sl else None
            row["energy_j"] = row["sys_w"] * dur if row["sys_w"] is not None else None
            row["mem_bw"] = mean("mem_bw_gbps")
            row["gpu_bw"] = mean("gpu_bw_gbps")
            row["cpu_bw"] = mean("cpu_bw_gbps")
            row["gpu_act"] = mean("gpu_active_pct")
            row["pstate"] = mean("gpu_pstate")
            row["gpu_w"] = mean("gpu_power_w")
            row["die_max"] = mx("die_temp_c")
            row["die_mean"] = mean("die_temp_c")
            row["fan_max"] = mx("fan_rpm")
            row["compress"] = mean("compress_mbps")
            row["swapout"] = mean("swapout_mbps")
            row["die_start"] = ms[0].get("die_temp_c")
            row["fan_start"] = ms[0].get("fan_rpm")
            amp = [m["bat_InstantAmperage"] for m in ms if m.get("bat_InstantAmperage") is not None]
            row["bat_ma"] = st.fmean(amp) if amp else None
            row["os_therm_max"] = mx("os_thermal_pressure")
            row["on_ac"] = all(m.get("bat_ExternalConnected", True) for m in ms if "bat_ExternalConnected" in m)
        rows.append(row)
    # previous segment in the same block (a build right after a memory-heavy segment starts hot; checked in the paper)
    for i, r in enumerate(rows):
        p = rows[i - 1] if i else None
        r["prev_fg"] = p["fg"] if p is not None and p["rep"] == r["rep"] and p["mode"] == r["mode"] else None
    # pooled no-agent baseline per foreground (mean over all reps), used for build time whose per-rep baseline
    # depends on which segment ran before it
    pooled = {}
    for fg in PRIMARY:
        k = PRIMARY[fg][0]
        v = [r[k] for r in rows if r["mode"] == "none" and r["fg"] == fg and r.get(k) is not None]
        if v:
            pooled[fg] = st.fmean(v)
    # paired comparisons vs. the none block of the same rep
    ref = {(r["rep"], r["fg"]): r for r in rows if r["mode"] == "none"}
    for r in rows:
        b = ref.get((r["rep"], r["fg"]))
        if b is None:
            continue
        # Energy attributable to the agent: only with an idle foreground. With a busy foreground, the agent
        # slows it, so the foreground's own energy changes and the difference no longer isolates the agent.
        if r["fg"] == "idle" and r.get("energy_j") is not None and b.get("energy_j") is not None:
            r["d_energy_j"] = r["energy_j"] - b["energy_j"] * r["dur"] / b["dur"]
            r["d_w"] = r["d_energy_j"] / r["dur"]
            r["j_per_tok"] = r["d_energy_j"] / r["tokens"] if r["tokens"] > 0 else None
            r["j_per_cycle"] = r["d_energy_j"] / r["cycles"] if r["cycles"] > 0 else None
        if r["fg"] in PRIMARY:
            k, how = PRIMARY[r["fg"]]
            if r.get(k) is not None and b.get(k) is not None and (b[k] or how == "abs"):
                r["harm"] = (r[k] - b[k]) if how == "abs" else (100 * (1 - r[k] / b[k]) if how == "loss" else 100 * (r[k] / b[k] - 1))
                if pooled.get(r["fg"]):
                    pb = pooled[r["fg"]]
                    r["harm_pooled"] = (r[k] - pb) if how == "abs" else (100 * (1 - r[k] / pb) if how == "loss" else 100 * (r[k] / pb - 1))
    # summaries
    groups = defaultdict(list)
    for r in rows:
        groups[(r["mode"], r["fg"])].append(r)
    summ = {}
    keys = ["harm", "harm_pooled", "cycles", "j_per_cycle", "d_w", "die_start", "fan_start", "bat_ma", "os_therm_max", "ui_max_ms",
            "tokens", "tok_s", "sys_w", "load_w", "d_energy_j", "j_per_tok", "mem_bw", "gpu_bw", "cpu_bw", "gpu_act",
            "pstate", "gpu_w", "die_max", "die_mean", "fan_max", "react_s", "throttled_share", "decode_ms_med",
            "miss_pct", "p99_frame_ms", "gb_s", "build_s", "ui_p99_ms", "ui_over_pct", "dwell_S0", "dwell_S1",
            "dwell_S2", "dwell_S3", "dwell_S4", "compress", "swapout"]
    for (mode, fg), rs in groups.items():
        e = {"n": len(rs)}
        for k in keys:
            v = [r[k] for r in rs if r.get(k) is not None]
            if v:
                m, lo, hi = t_ci(v)
                e[k] = dict(mean=m, lo=lo, hi=hi, n=len(v))
        summ[f"{mode}|{fg}"] = e
    # Whole-block energy cross-check: integrated SMC PSTR vs. the battery controller's accumulated-energy counter
    # (which only updates every ~20 s, so it is compared over whole blocks, between its first and last update).
    blocks, bs = [], {}
    for e in events:
        if e["kind"] == "block_start":
            bs[(e["rep"], e["mode"])] = e["wall"]
        elif e["kind"] == "block_end" and (e["rep"], e["mode"]) in bs:
            t0, t1 = bs.pop((e["rep"], e["mode"])), e["wall"]
            ms = [m for m in mon if t0 <= m["ts"] < t1]
            acc = [(m["ts"], m["ptd_AccumulatedSystemEnergyConsumed"]) for m in ms
                   if m.get("ptd_AccumulatedSystemEnergyConsumed") is not None]
            ch = [acc[0]] + [acc[i] for i in range(1, len(acc)) if acc[i][1] != acc[i - 1][1]] if acc else []
            if len(ch) >= 3:
                a0, a1 = ch[1], ch[-1]  # first and last observed updates
                pw = [m["system_power_w"] for m in ms if a0[0] <= m["ts"] < a1[0] and m.get("system_power_w") is not None]
                blocks.append(dict(rep=e["rep"], mode=e["mode"], span_s=a1[0] - a0[0], acc_delta=a1[1] - a0[1],
                                   pstr_j=st.fmean(pw) * (a1[0] - a0[0]) if pw else None))
    return dict(rows=rows, summary=summ, blocks=blocks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    a = ap.parse_args()
    res = analyse(a.dir)
    (a.dir / "analysis.json").write_text(json.dumps(res, indent=1, default=str))
    s = res["summary"]
    print(f"{'mode|fg':28s} {'n':>2s} {'harm':>16s} {'tok/s':>12s} {'sysW':>7s} {'dJ/tok':>14s} {'memBW':>6s} {'die':>5s} {'react':>6s}")
    for k in sorted(s):
        e = s[k]
        f = lambda x, fmt="{:.2f}": (fmt.format(e[x]["mean"]) + (f"[{e[x]['lo']:.1f},{e[x]['hi']:.1f}]" if x in ("harm",) else "")) if x in e else "-"
        print(f"{k:28s} {e['n']:2d} {f('harm'):>16s} {f('tok_s', '{:.0f}'):>12s} {f('sys_w', '{:.1f}'):>7s} "
              f"{f('j_per_tok', '{:.3f}'):>14s} {f('mem_bw', '{:.0f}'):>6s} {f('die_max', '{:.0f}'):>5s} {f('react_s'):>6s}")


if __name__ == "__main__":
    main()
