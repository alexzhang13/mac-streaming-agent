"""Orchestrates the paper's laptop-systems experiments on this Mac (Apple M5, 32 GB in the paper).

Campaigns (each writes to experiments/paper_systems/results/<name>/):

  factorial  Every agent mode crossed with every foreground workload, repeated --reps times.
             One block is one (rep, mode) pair. It starts the background agent (or no agent, for "none"), waits
             until the agent is warm (16K window full), then runs each foreground segment for --seg seconds, in a
             random order with --gap seconds between them. The modes run in a random order within each rep.
             Before each block it waits for the machine to cool (die < --cool-c °C and fans off, at most
             --cool-max s). This campaign answers:
               - E1: how much does an unthrottled agent slow each kind of foreground work?
               - E2: do the OS's own background controls (thread QoS, darwin background) prevent it?
               - E5: how do backoff policies (static 20%, naive pause, TinyJarvis adaptive) trade
                     agent work against foreground harm?

  sweep      Duty-cycle and race-to-idle sweep with an idle foreground. Agent energy per token vs. pacing (E3).
             Each level is a fresh agent process: warm up, then measure --seg seconds. Levels are shuffled
             within each rep.

A single mon.py process samples the whole machine (0.5 s) for the entire campaign. events.jsonl records every
segment boundary (wall clock), so the analysis can slice the telemetry, agent steps and foreground records by
segment.

Safety: the campaign aborts if memory used exceeds --max-mem-gib or swap grows by more than --max-swap-gib (1 GiB).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PY = sys.executable

MODES = ["none", "loaded_idle", "unthrottled", "qos_thread_bg", "darwin_bg", "duty:0.05", "duty:0.2", "naive", "adaptive_v1", "adaptive"]
FGS = ["idle", "frames", "stream", "build", "ui"]


class Campaign:
    def __init__(self, a):
        self.a = a
        self.dir = HERE / "results" / a.name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.events = open(self.dir / "events.jsonl", "a", buffering=1)
        self.pidfile = self.dir / "pids.txt"
        self.pidfile.write_text("")
        self.mon = subprocess.Popen([PY, str(HERE / "mon.py"), "--out", str(self.dir / f"mon_{int(time.time())}.jsonl"),
                                     "--pidfile", str(self.pidfile)], cwd=ROOT)
        self.mon_path = None
        time.sleep(2.0)
        self.mon_path = max(self.dir.glob("mon_*.jsonl"), key=lambda p: p.stat().st_mtime)
        self.swap0 = self.last_sample().get("swap_used_gib", 0.0) or 0.0
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        diff = subprocess.run(["git", "diff", "HEAD", "--", "core", "experiments/paper_systems"], cwd=ROOT,
                              capture_output=True, text=True).stdout
        import hashlib

        (self.dir / "code.diff").write_text(diff)
        self.event("campaign_start", args=vars(a), git_sha=sha, diff_sha1=hashlib.sha1(diff.encode()).hexdigest())

    def event(self, kind, **kw):
        kw.update(kind=kind, wall=time.time())
        self.events.write(json.dumps(kw, default=str) + "\n")

    def last_sample(self) -> dict:
        try:
            with open(self.mon_path, "rb") as fh:
                fh.seek(0, 2)
                size = fh.tell()
                fh.seek(max(0, size - 4096))
                lines = fh.read().decode(errors="ignore").strip().splitlines()
            return json.loads(lines[-1]) if lines else {}
        except Exception:
            return {}

    def check_agent(self):
        p = getattr(self, "agent", None)
        if p is not None and p.poll() is not None and p.returncode != 0:
            self.event("agent_crash", rc=p.returncode)
            raise SystemExit(f"agent crashed rc={p.returncode}")

    def check_safety(self):
        self.check_agent()
        s = self.last_sample()
        used, swap = s.get("mem_used_gib") or 0, s.get("swap_used_gib") or 0
        fg = getattr(self, "fg_proc", None)
        base = getattr(self, "block_swap0", self.swap0)
        if (fg is not None and fg.poll() is None and getattr(self, "fg_kind", "") == "launch"
                and swap - base > self.a.block_swap_cap_gib):
            # E9: the memory hog has pushed the machine into swap past the per-block cap: stop the hog (not the
            # campaign) and record it; the outcome "forced the user's app into swap" is itself the measurement.
            fg.terminate()
            self.event("swap_cap", swap_used_gib=swap, swap_growth_gib=swap - base, mem_used_gib=used)
            return
        if used > self.a.max_mem_gib or swap - base > self.a.max_swap_gib:
            self.event("abort", mem_used_gib=used, swap_used_gib=swap)
            raise SystemExit(f"safety abort: mem_used={used} swap={swap}")

    def sleep(self, s: float):
        end = time.time() + s
        while time.time() < end:
            self.check_safety()
            time.sleep(min(0.5, max(0.0, end - time.time())))

    def cooldown(self):
        """Wait until the die has stayed below --cool-c (and, if given, the fan below --cool-fan-pct of its range) for
        --cool-hold seconds (at most --cool-max s). The fan gate was added after review (2026-12-07): E1 blocks could start
        with the fan above the policy's own pause threshold."""
        t0, below_since, timed_out = time.time(), None, True
        while time.time() - t0 < self.a.cool_max:
            self.check_safety()
            s = self.last_sample()
            die = s.get("die_temp_c") or 99
            fan_ok = self.a.cool_fan_pct is None or (s.get("fan_pct") is not None and s["fan_pct"] < self.a.cool_fan_pct)
            if die < self.a.cool_c and fan_ok:
                below_since = below_since or time.time()
                if time.time() - below_since >= self.a.cool_hold and time.time() - t0 >= self.a.cool_min:
                    timed_out = False
                    break
            else:
                below_since = None
            time.sleep(0.5)
        s = self.last_sample()
        self.event("cooled", waited_s=time.time() - t0, timed_out=timed_out, die=s.get("die_temp_c"), fan=s.get("fan_rpm"),
                   fan_pct=s.get("fan_pct"))

    def set_pids(self, **pids):
        self.pidfile.write_text("".join(f"{k} {v}\n" for k, v in pids.items() if v))

    def start_agent(self, mode: str, duration: float, tag: str):
        out = self.dir / f"agent_{tag}.jsonl"
        if mode == "monitor_only":  # sensor sampling at the policy's rate, no model: the cost of watching
            p = subprocess.Popen([PY, str(HERE / "mononly.py"), "--duration", str(duration)], cwd=ROOT,
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
            while not (p.stdout.readline() or "READY").startswith("READY"):
                pass
            return p
        extra = self.a.agent_args.split() if getattr(self.a, "agent_args", "") else []
        env = dict(os.environ, PAPER_BUSY_FLAG=str(self.dir / "busy.flag"))
        p = subprocess.Popen([PY, str(HERE / "bgagent.py"), "--mode", mode, "--duration", str(duration), "--out", str(out),
                              *extra], env=env,
                             cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        while True:
            line = p.stdout.readline()
            if not line:
                raise SystemExit(f"agent {tag} exited before READY (rc={p.poll()})")
            if line.startswith("READY"):
                break
        return p

    def go_agent(self, p):
        p.stdin.write("go\n")
        p.stdin.flush()

    def stop_agent(self, p):
        if p is None:
            return
        try:
            p.stdin.write("stop\n")
            p.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.send_signal(signal.SIGTERM)
            p.wait(timeout=10)

    def launch_mb(self) -> int:
        """--launch-mb N, or auto:<margin GiB>: size the allocation so that it fits in the memory free *without the
        agent* minus the margin, i.e. it fits alone but not next to a resident agent (E9)."""
        v = str(self.a.launch_mb)
        if not v.startswith("auto"):
            return int(v)
        margin = float(v.split(":")[1]) if ":" in v else 1.5
        s = self.last_sample()
        total, used = s.get("mem_total_gib") or 32.0, s.get("mem_used_gib") or 32.0
        agent = (s.get("agent_footprint_mb") or 0.0) / 1024 if getattr(self, "agent", None) is not None else 0.0
        mb = int(max(0.0, total - used + agent - margin) * 1024) // 256 * 256
        self.event("launch_size", mb=mb, total=total, used=used, agent_gib=agent, margin=margin)
        return mb

    def run_fg(self, fg: str, tag: str, seg: float):
        out = self.dir / f"fg_{tag}.jsonl"
        args = [PY, str(HERE / "fg.py"), fg, "--duration", str(seg)]
        if fg == "build":
            args += ["--src", self.a.sqlite_src, "--jobs", "4"]
        if fg == "launch":
            args += ["--mb", str(self.launch_mb()), "--hold", str(self.a.launch_hold)]
        with out.open("w") as fh:
            p = subprocess.Popen(args, cwd=ROOT, stdout=fh)
            self.fg_proc, self.fg_kind = p, fg
            return p

    # ---------------------------------------------------------------------------------------
    def factorial(self):
        a = self.a
        modes = a.modes.split(",") if a.modes else MODES
        fgs = a.fgs.split(",") if a.fgs else FGS
        rng = random.Random(a.seed)
        for rep in range(a.reps):
            order = modes[:]
            rng.shuffle(order)
            for mode in order:
                fg_order = fgs[:]
                rng.shuffle(fg_order)
                tag = f"r{rep}_{mode.replace(':', '')}"
                self.event("block_start", rep=rep, mode=mode, fg_order=fg_order)
                total = len(fg_order) * (a.seg + a.gap) + a.gap + 120  # safety limit; the block sends "stop"
                agent = None if mode == "none" else self.start_agent(mode, total, tag)
                self.agent = agent
                self.set_pids(agent=agent.pid if agent else None)
                self.cooldown()  # after the agent is loaded and warm, so every block starts equally cool
                if agent:
                    self.go_agent(agent)
                self.event("agent_go", rep=rep, mode=mode)
                self.sleep(a.gap)
                for fg in fg_order:
                    self.event("seg_start", rep=rep, mode=mode, fg=fg)
                    if fg == "idle":
                        self.sleep(a.seg)
                    else:
                        p = self.run_fg(fg, f"{tag}_{fg}", a.seg)
                        self.set_pids(agent=agent.pid if agent else None, fg=p.pid)
                        while p.poll() is None:
                            self.check_safety()
                            time.sleep(0.5)
                    self.event("seg_end", rep=rep, mode=mode, fg=fg)
                    self.sleep(a.gap)
                self.agent = None
                self.stop_agent(agent)
                if agent is not None and agent.returncode not in (0, None):
                    self.event("agent_crash", rc=agent.returncode)
                    raise SystemExit(f"agent {tag} exited rc={agent.returncode}")
                self.event("block_end", rep=rep, mode=mode)
                print(f"[{time.strftime('%H:%M:%S')}] done rep={rep} mode={mode}", flush=True)

    def sweep(self):
        a = self.a
        levels = a.levels.split(",")
        rng = random.Random(a.seed)
        for rep in range(a.reps):
            order = levels[:]
            rng.shuffle(order)
            for lvl in order:
                tag = f"sw_r{rep}_{lvl.replace(':', '_')}"
                self.event("block_start", rep=rep, mode=lvl, fg_order=["idle"])
                agent = None if lvl == "none" else self.start_agent(lvl, a.seg + 120, tag)
                self.agent = agent
                self.set_pids(agent=agent.pid if agent else None)
                self.cooldown()
                if agent:
                    self.go_agent(agent)
                self.event("seg_start", rep=rep, mode=lvl, fg="idle")
                self.sleep(a.seg)
                self.event("seg_end", rep=rep, mode=lvl, fg="idle")
                self.agent = None
                self.stop_agent(agent)
                self.event("block_end", rep=rep, mode=lvl)
                print(f"[{time.strftime('%H:%M:%S')}] done rep={rep} level={lvl}", flush=True)

    def close(self):
        # never leave a foreground program (e.g. an 18 GiB memory hog) or an agent running after an abort
        for p in (getattr(self, "fg_proc", None), getattr(self, "agent", None)):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
        self.event("campaign_end")
        self.mon.send_signal(signal.SIGTERM)
        self.mon.wait(timeout=10)


def _session(self):
    """One scripted user session per (rep, agent mode): foreground phases back to back, no gaps (E6 timeline, E7
    ablation, E8 real apps, E9 memory pressure). --script is a comma list of fg:seconds."""
    a = self.a
    modes = a.modes.split(",")
    script = [(x.split(":")[0], float(x.split(":")[1])) for x in a.script.split(",")]
    total = sum(d for _, d in script)
    rng = random.Random(a.seed)
    for rep in range(a.reps):
        order = modes[:]
        rng.shuffle(order)
        for mode in order:
            tag = f"r{rep}_{mode.replace(':', '')}"
            self.event("block_start", rep=rep, mode=mode, fg_order=[f for f, _ in script], script=a.script)
            self.block_swap0 = self.last_sample().get("swap_used_gib", 0.0) or 0.0
            agent = None if mode == "none" else self.start_agent(mode, total + 180, tag)
            self.agent = agent
            self.set_pids(agent=agent.pid if agent else None)
            self.cooldown()
            if agent:
                self.go_agent(agent)
            self.event("agent_go", rep=rep, mode=mode)
            for k, (fg, dur) in enumerate(script):
                self.event("seg_start", rep=rep, mode=mode, fg=fg, k=k)
                if fg == "idle":
                    self.set_pids(agent=agent.pid if agent else None)
                    self.sleep(dur)
                else:
                    (self.dir / "busy.flag").touch()
                    p = self.run_fg(fg, f"{tag}_{k}_{fg}", dur)
                    self.set_pids(agent=agent.pid if agent else None, fg=p.pid)
                    while p.poll() is None:
                        self.check_safety()
                        time.sleep(0.5)
                    (self.dir / "busy.flag").unlink(missing_ok=True)
                self.event("seg_end", rep=rep, mode=mode, fg=fg, k=k)
            self.agent = None
            self.stop_agent(agent)
            if agent is not None and agent.returncode not in (0, None):
                self.event("agent_crash", rc=agent.returncode)
                print(f"agent {tag} exited rc={agent.returncode}; continuing", flush=True)
            self.event("block_end", rep=rep, mode=mode)
            print(f"[{time.strftime('%H:%M:%S')}] done rep={rep} mode={mode}", flush=True)


Campaign.session = _session


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("campaign", choices=["factorial", "sweep", "session"])
    ap.add_argument("--script", default="idle:45,frames:60,idle:30,build:60,stream:45,idle:45")
    ap.add_argument("--agent-args", default="")
    ap.add_argument("--launch-mb", default="4096", help="MiB, or auto:<margin GiB> (see Campaign.launch_mb)")
    ap.add_argument("--launch-hold", type=float, default=20.0)
    ap.add_argument("--name", required=True)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seg", type=float, default=40.0)
    ap.add_argument("--gap", type=float, default=8.0)
    ap.add_argument("--modes", default="")
    ap.add_argument("--fgs", default="")
    ap.add_argument("--levels", default="none,duty:0.05,duty:0.1,duty:0.2,duty:0.3,duty:0.5,duty:0.75,unthrottled,burst:2:8,burst:5:20")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cool-c", type=float, default=50.0)
    ap.add_argument("--cool-hold", type=float, default=10.0)
    ap.add_argument("--cool-min", type=float, default=10.0)
    ap.add_argument("--cool-max", type=float, default=300.0)
    ap.add_argument("--max-mem-gib", type=float, default=29.0)
    ap.add_argument("--cool-fan-pct", type=float, default=None, help="cool-down also waits for the fan below this %% of its range")
    ap.add_argument("--max-swap-gib", type=float, default=1.0, help="abort if swap grows (within a session block) by more than this")
    ap.add_argument("--block-swap-cap-gib", type=float, default=99.0,
                    help="E9: stop the memory hog (not the campaign) if swap grows by more than this within a block")
    ap.add_argument("--sqlite-src", default=os.environ.get("SQLITE_SRC", ""))
    a = ap.parse_args()
    c = Campaign(a)
    try:
        getattr(c, a.campaign)()
    finally:
        c.close()


if __name__ == "__main__":
    main()
