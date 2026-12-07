"""Synthetic `run.py session` and E10 result directories with known, injected effects (tests make_s4_session.py).

Writes the same files and record kinds that run.py, bgagent.py, fg.py and mon.py write, on a simulated clock. No
model, GPU or foreground work is involved.

  uv run python experiments/paper_final/fake_session.py OUT_DIR            # session dir at OUT_DIR/sess
  uv run python experiments/paper_final/fake_session.py OUT_DIR --e10      # also OUT_DIR/e10

The injected effects are in EFFECTS (per mode, per rep). The adaptive modes follow a scripted policy: in a busy
segment that starts while the agent works it switches to S2 after `react` s (S4 in launch segments); after a busy
segment followed by idle it stays paused for `recover` s, then S1 for 2 s, then S0. Work (one 100-token step every
0.5 s, one cycle every 60/cpm s) happens only at S0/S1.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

T_BASE = 1.9e9
SCRIPT = [("idle", 20), ("frames", 20), ("idle", 20), ("build", 20), ("stream", 20), ("launch", 20), ("idle", 20)]
MODES = ["none", "unthrottled", "adaptive", "adaptive_v1", "adaptive_no_hysteresis"]
N_FRAMES = 1200  # per 20 s frames segment (60 Hz)

# baseline (mode "none") per rep
BASE = dict(miss_pct=[1.0, 2.0], gb_s=[100.0, 110.0], build_s=[10.0, 12.0], alloc_s=[2.0, 2.4], sys_w=[5.0, 6.0])
# injected effect per mode, per rep: harm (pp / %), and agent behaviour
EFFECTS = {
    "none": dict(frames=[0, 0], stream=[0, 0], build=[0, 0], launch=[0, 0], d_w=[0, 0], die=50, fan=0,
                 cpm=0, policy=False, swap=0.0),
    "unthrottled": dict(frames=[88, 92], stream=[38, 42], build=[45, 55], launch=[40, 60], d_w=[14, 16], die=95,
                        fan=6000, cpm=30, policy=False, swap=0.8),
    "adaptive": dict(frames=[0.5, 1.5], stream=[0, 2], build=[1, 3], launch=[5, 5], d_w=[9, 11], die=70, fan=2000,
                     cpm=24, policy=True, react=1.5, recover=10.0, swap=0.05),
    "adaptive_v1": dict(frames=[28, 32], stream=[18, 22], build=[9, 11], launch=[5, 5], d_w=[9, 11], die=75,
                        fan=2500, cpm=24, policy=True, react=6.0, recover=10.0, swap=0.05),
    "adaptive_no_hysteresis": dict(frames=[2, 4], stream=[1, 3], build=[2, 4], launch=[5, 5], d_w=[9, 11], die=72,
                                   fan=2200, cpm=24, policy=True, react=1.5, recover=0.5, swap=0.05),
}
FP_LOADED, FP_UNLOADED = 2.5, 0.2


def wj(path: Path, recs: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))


def schedule(segs: list[dict], eff: dict) -> list[tuple[float, float, int]]:
    """Piecewise-constant strategy (t_from, t_to, strategy) for an adaptive agent over the segments."""
    out, state = [], 0
    for i, s in enumerate(segs):
        t0, t1 = s["t0"], s["t1"]
        if s["fg"] == "idle":
            prev_busy = i > 0 and segs[i - 1]["fg"] != "idle"
            if prev_busy and state >= 2:
                r = eff["recover"]
                out += [(t0, min(t1, t0 + r), state), (min(t1, t0 + r), min(t1, t0 + r + 2), 1),
                        (min(t1, t0 + r + 2), t1, 0)]
            else:
                out.append((t0, t1, 0))
            state = 0 if out[-1][1] == t1 and out[-1][2] == 0 else out[-1][2]
        else:
            target = 4 if s["fg"] == "launch" else 2
            if state <= 1:
                out += [(t0, t0 + eff["react"], state), (t0 + eff["react"], t1, target)]
            else:
                out += [(t0, t0 + eff["react"], state), (t0 + eff["react"], t1, max(state, target))]
            state = out[-1][2]
    return [x for x in out if x[1] > x[0]]


def strat_at(sched, t: float) -> int:
    for a, b, s in sched:
        if a <= t < b:
            return s
    return sched[-1][2] if sched and t >= sched[-1][1] else 0


def generate(out: Path, reps: int = 2, modes: list[str] | None = None, script=None, seed: int = 0) -> Path:
    modes = modes or MODES
    script = script or SCRIPT
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    events, mon_spans = [], []  # mon_spans: (t0, t1, sample-fn)
    t = T_BASE
    events.append(dict(kind="campaign_start", wall=t, args=dict(campaign="session")))
    swap = [0.1]  # cumulative swap (GiB), grows only in launch segments
    swap_state: dict = {}  # launch segment -> swap at its start

    for rep in range(reps):
        order = modes[:]
        rng.shuffle(order)
        for mode in order:
            eff = EFFECTS[mode]
            tag = f"r{rep}_{mode.replace(':', '')}"
            events.append(dict(kind="block_start", rep=rep, mode=mode, fg_order=[f for f, _ in script],
                               script=",".join(f"{f}:{d}" for f, d in script), wall=t))
            # cooldown: a hot sample outside the measured window, which must not count as the block's max
            mon_spans.append((t, t + 10, lambda ts, m=mode: dict(die_temp_c=99.0, fan_rpm=7000.0, system_power_w=30.0)))
            events.append(dict(kind="cooled", waited_s=10, timed_out=False, wall=t + 10))
            go = t + 10
            events.append(dict(kind="agent_go", rep=rep, mode=mode, wall=go))
            segs, tc = [], go
            for k, (fg, dur) in enumerate(script):
                segs.append(dict(k=k, fg=fg, t0=tc, t1=tc + dur))
                events.append(dict(kind="seg_start", rep=rep, mode=mode, fg=fg, k=k, wall=tc))
                events.append(dict(kind="seg_end", rep=rep, mode=mode, fg=fg, k=k, wall=tc + dur))
                tc += dur
            t_last = tc
            events.append(dict(kind="block_end", rep=rep, mode=mode, wall=t_last))
            sched = schedule(segs, eff) if eff["policy"] else [(go, t_last, 0)]
            agent = mode != "none"

            # --- foreground records
            for s in segs:
                fg, k, t0, t1 = s["fg"], s["k"], s["t0"], s["t1"]
                if fg == "idle":
                    continue
                recs = [dict(workload=fg, event="start", pid=1, wall=t0)]
                if fg == "frames":
                    pct = BASE["miss_pct"][rep] + eff["frames"][rep]
                    n_miss = round(pct * N_FRAMES / 100)
                    sk = min(100, n_miss // 2) if mode == "unthrottled" else 0
                    n_rec = N_FRAMES - sk
                    miss_recs = n_miss - sk
                    for j in range(n_rec):
                        m = j < miss_recs
                        recs.append(dict(workload="frames", frame_ms=30.0 if m else 8.0, missed=m,
                                         skipped=1 if j < sk else 0, wall=t0 + (j + 0.5) * (t1 - t0) / n_rec))
                elif fg == "stream":
                    gb = BASE["gb_s"][rep] * (1 - eff["stream"][rep] / 100)
                    recs.append(dict(workload="stream", gb_s=5.0, wall=t0 + 0.5))  # start-up interval, dropped
                    for j in range(1, int((t1 - t0) / 0.5)):
                        recs.append(dict(workload="stream", gb_s=gb, wall=t0 + 0.5 * (j + 1)))
                elif fg == "build":
                    b = BASE["build_s"][rep] * (1 + eff["build"][rep] / 100)
                    recs += [dict(workload="build", build_s=b, jobs=4, wall=t0 + 9), dict(workload="build", build_s=b, jobs=4, wall=t0 + 18)]
                elif fg == "launch":
                    a = BASE["alloc_s"][rep] * (1 + eff["launch"][rep] / 100)
                    recs += [dict(workload="launch", alloc_s=a, mb=4096, wall=t0 + 3), dict(workload="launch", alloc_s=a, mb=4096, wall=t0 + 12)]
                recs.append(dict(workload=fg, event="end", wall=t1))
                wj(out / f"fg_{tag}_{k}_{fg}.jsonl", recs)

            # --- agent log
            if agent:
                al = [dict(kind="ready", load_s=1.0, kv="restored", context=16384, wall=go - 5),
                      dict(kind="go", wall=go)]
                # steps on a 0.5 s grid, cycles on a 60/cpm grid offset by half a period, both only at S0/S1
                for j in range(int((t_last - go) / 0.5)):
                    ts = go + 0.5 * j + 0.25
                    if strat_at(sched, ts) <= 1:
                        al.append(dict(kind="step", tokens=100, step_ms=30.0, strategy=strat_at(sched, ts), wall=ts))
                for s in segs:
                    per = 60.0 / eff["cpm"]
                    tt = s["t0"] + per / 2
                    while tt < s["t1"]:
                        if strat_at(sched, tt) <= 1:
                            al.append(dict(kind="cycle", n=0, wall=tt))
                        tt += per
                if eff["policy"]:
                    prev = 0
                    for j in range(int((t_last - go) / 0.5) + 1):
                        ts = go + 0.5 * j
                        sv = strat_at(sched, ts)
                        if sv != prev:
                            al.append(dict(kind="switch", frm=prev, to=sv, wall=ts))
                            if sv == 4:
                                al.append(dict(kind="unloaded", wall=ts))
                            if prev == 4:
                                al.append(dict(kind="reloaded", load_s=1.0, kv="restored", wall=ts))
                        al.append(dict(kind="tick", strategy=sv, reason="fake", gpu_other=50.0 if sv >= 2 else 0.0,
                                       die=60.0, fp_mb=1000 * (FP_UNLOADED if sv == 4 else FP_LOADED), wall=ts))
                        prev = sv
                al.sort(key=lambda r: r["wall"])
                al.append(dict(kind="summary", mode=mode, wall=t_last + 1))
                wj(out / f"agent_{tag}.jsonl", al)

            # --- machine telemetry
            def sample(ts, segs=segs, sched=sched, eff=eff, rep=rep, agent=agent, go=go, t_last=t_last):
                seg = next((s for s in segs if s["t0"] <= ts < s["t1"]), None)
                row = dict(system_power_w=BASE["sys_w"][rep] + (eff["d_w"][rep] if seg and seg["fg"] == "idle" else 20.0),
                           die_temp_c=45.0, fan_rpm=0.0, gpu_other_pct=0.0, compress_mbps=0.0, swapout_mbps=0.0)
                if seg is not None and seg["k"] == 1 and abs(ts - (seg["t0"] + 10)) < 0.26:  # one peak sample
                    row.update(die_temp_c=float(eff["die"]), fan_rpm=float(eff["fan"]))
                if agent:
                    row["fp_agent_gib"] = FP_UNLOADED if strat_at(sched, ts) == 4 else FP_LOADED
                if seg is not None and seg["fg"] == "launch":
                    frac = min(1.0, (ts - seg["t0"]) / 10.0)  # swap grows over the first 10 s
                    row["swap_extra"] = eff["swap"] * frac
                    row["seg_id"] = (rep, seg["k"], go)
                return row

            mon_spans.append((go, t_last, sample))
            t = t_last + 20

    # mon samples every 0.5 s over the whole campaign
    mon = []
    t_end = t
    ts = T_BASE
    while ts < t_end:
        row = dict(ts=ts, mem_used_gib=15.0)
        fn = next((f for a, b, f in mon_spans if a <= ts < b), None)
        r = fn(ts) if fn else dict(system_power_w=4.0, die_temp_c=45.0, fan_rpm=0.0)
        extra = r.pop("swap_extra", None)
        sid = r.pop("seg_id", None)
        if extra is not None:
            base = swap_state.setdefault(sid, swap[0])
            swap[0] = base + extra
        row.update(r)
        row["swap_used_gib"] = round(swap[0], 6)
        mon.append(row)
        ts += 0.5
    events.append(dict(kind="campaign_end", wall=t_end))
    wj(out / "events.jsonl", events)
    wj(out / f"mon_{int(T_BASE)}.jsonl", mon)
    return out


# --------------------------------------------------------------------------- E10
E10_EFFECTS = {  # mode -> (correct of answered, answered of planned, latency median s)
    "react": dict(correct=[1, 1, 0, 0], answered=4, lat=[5, 10, 20, 40]),
    "full": dict(correct=[1, 1, 1, 0], answered=4, lat=[2, 3, 4, 5]),
    "adaptive": dict(correct=[1, 1, 1], answered=3, lat=[6, 7, 8]),
}


def generate_e10(out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    for mode, e in E10_EFFECTS.items():
        qids = [f"q{i}" for i in range(4)]
        recs = [dict(kind="workload_plan", workload="mteval", agent_mode=mode, condition="full", tasks=["cls"],
                     questions=[dict(id=q, task="cls", dialogue="d0", turn=i, arrival_offset_s=10.0 * i)
                                for i, q in enumerate(qids)], wall=T_BASE)]
        for i in range(e["answered"]):
            ok = e["correct"][i]
            recs.append(dict(kind="question", id=qids[i], task="cls", dialogue="d0", turn=i, gold="music",
                             resp="Music." if ok else "science", latency_s=float(e["lat"][i]), wait_s=0.0,
                             service_s=float(e["lat"][i]), score=ok, retries=0, wall=T_BASE + 100 + i))
        recs.append(dict(kind="summary", mode=mode, wall=T_BASE + 500))
        wj(out / f"agent_r0_{mode}.jsonl", recs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--e10", action="store_true")
    a = ap.parse_args()
    print("wrote", generate(a.out / "sess", reps=a.reps))
    if a.e10:
        print("wrote", generate_e10(a.out / "e10"))


if __name__ == "__main__":
    main()
