"""Run the agent with the 4B for a short while and measure end-to-end update latency.

Guarded, because this Mac has 24 GB and was already swapping: a watchdog samples the agent's
RSS and the system's free swap every second and kills the run if either crosses a limit.
AGENTS.md: "If a process climbs past a few gigabytes, stop it."

    uv run python experiments/env/guarded_live_run.py [seconds] [rss_limit_gib]
"""

from __future__ import annotations

import json
import os
import re
import signal
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RSS_LIMIT_GIB = 6.0
MIN_FREE_SWAP_MB = 150.0
# NOT "Pages free": macOS drives that to near zero by design, because inactive, speculative and
# purgeable pages are all reclaimable. Guarding on it killed two runs during `import transformers`
# and during the model load, with the system reporting 42% free throughout. `memory_pressure` is
# the number macOS actually means by free memory, so that is what the guard reads.
MIN_FREE_PCT = 10.0


def swap_free_mb() -> float:
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"free\s*=\s*([\d.]+)M", out)
    return float(m.group(1)) if m else float("inf")


def free_pct() -> float:
    """What macOS calls free memory: reclaimable pages included."""
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    m = re.search(r"System-wide memory free percentage:\s*(\d+)", out)
    return float(m.group(1)) if m else float("inf")


def tree_rss_gib(pid: int) -> float:
    out = subprocess.run(["ps", "-eo", "pid=,ppid=,rss="], capture_output=True, text=True).stdout
    rows = [tuple(int(x) for x in line.split()) for line in out.splitlines() if line.split()]
    kids, total, frontier = {}, 0, {pid}
    for p, pp, _ in rows:
        kids.setdefault(pp, []).append(p)
    seen = set()
    while frontier:
        cur = frontier.pop()
        if cur in seen:
            continue
        seen.add(cur)
        frontier.update(kids.get(cur, []))
    for p, _, rss in rows:
        if p in seen:
            total += rss
    return total / 1048576


def main() -> int:
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 180.0
    rss_limit = float(sys.argv[2]) if len(sys.argv) > 2 else RSS_LIMIT_GIB
    extra = sys.argv[3:]  # passed through to the agent, e.g. --full-blast
    # Isolate quality runs so earlier evidence is never overwritten.
    state = Path(os.environ.get("TINYJARVIS_TEST_STATE", str(ROOT / "experiments" / "env" / "results" / "live_run_state"))).resolve()
    processes = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    if any(" -m core.agent " in line for line in processes.splitlines()):
        print("Refusing overlapping test: another core.agent process is running.")
        return 2
    state.mkdir(parents=True, exist_ok=True)
    trace = state / "trace.jsonl"
    if trace.exists():
        trace.unlink()

    # --debug is what makes the agent append to trace.jsonl; without it there is nothing to measure.
    cmd = [str(ROOT / ".venv" / "bin" / "python"), "-m", "core.agent", "--with-llm", "--debug",
           "--duration", str(seconds), "--state-dir", str(state),
           "--hud-state", str(state / "hud_state.json"), "--memory", str(state / "memory"), *extra]
    print("start:", " ".join(cmd), flush=True)
    print(f"guard: kill if agent RSS > {rss_limit:.1f} GiB, free swap < {MIN_FREE_SWAP_MB:.0f} MB, "
          f"or system free < {MIN_FREE_PCT:.0f}%", flush=True)

    proc = subprocess.Popen(cmd, cwd=str(ROOT))
    peak, killed, t0 = 0.0, None, time.monotonic()
    hud_ids = set()
    hud_log = (state / "hud_observed.jsonl").open("a", encoding="utf-8")
    try:
        while proc.poll() is None:
            time.sleep(1.0)
            try:
                snapshot = json.loads((state / "hud_state.json").read_text())
                note = snapshot.get("notification")
                if note and note["id"] not in hud_ids:
                    hud_ids.add(note["id"])
                    hud_log.write(json.dumps({"observed_at": time.time(), **note}) + "\n")
                    hud_log.flush()
            except (OSError, ValueError):
                pass
            rss, swap, pct = tree_rss_gib(proc.pid), swap_free_mb(), free_pct()
            peak = max(peak, rss)
            if rss > rss_limit:
                killed = f"agent RSS {rss:.2f} GiB > {rss_limit:.1f} GiB"
            elif swap < MIN_FREE_SWAP_MB:
                killed = f"free swap {swap:.0f} MB < {MIN_FREE_SWAP_MB:.0f} MB"
            elif pct < MIN_FREE_PCT:
                killed = f"system free {pct:.0f}% < {MIN_FREE_PCT:.0f}%"
            if killed:
                print(f"\n!! STOPPING: {killed}", flush=True)
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                break
            if int(time.monotonic() - t0) % 15 == 0:
                print(f"  t={time.monotonic()-t0:5.0f}s  agent={rss:5.2f} GiB  "
                      f"free_swap={swap:6.0f} MB  system_free={pct:3.0f}%", flush=True)
    except KeyboardInterrupt:
        proc.send_signal(signal.SIGINT)
        proc.wait(timeout=15)
    proc.wait()
    hud_log.close()
    print(f"HUD-file distinct notifications observed: {len(hud_ids)} (not proof of UI display)")
    print(f"\nagent exited rc={proc.returncode}  peak RSS {peak:.2f} GiB"
          + (f"  (stopped: {killed})" if killed else ""), flush=True)

    if not trace.exists():
        print("no trace written")
        return 1
    rows = sorted((json.loads(l) for l in trace.open() if l.strip()), key=lambda r: r["t"])
    print(f"\ntrace rows={len(rows)}")
    for kind in sorted({r["kind"] for r in rows}):
        print(f"  {sum(1 for r in rows if r['kind'] == kind):4d}  {kind}")

    # End-to-end: each observation, to the first notification that follows it.
    lat, pending = [], None
    for r in rows:
        if r["kind"] == "obs":
            pending = r["t"] if pending is None else pending
        elif r["kind"] == "notify" and pending is not None:
            lat.append(r["t"] - pending)
            pending = None
    if lat:
        print(f"\nobservation -> notification  n={len(lat)}  median={st.median(lat):.2f}s  "
              f"min={min(lat):.2f}  max={max(lat):.2f}")
    ticks = [(a, b) for a, b in zip(rows, rows[1:]) if a["kind"] == "tick"]
    gen = [b["t"] - a["t"] for a, b in ticks if b["kind"] in ("says", "notify")]
    if gen:
        print(f"tick -> first model output  n={len(gen)}  median={st.median(gen):.2f}s  "
              f"min={min(gen):.2f}  max={max(gen):.2f}")
    obs = [r["t"] for r in rows if r["kind"] == "obs"]
    if len(obs) > 1:
        gaps = [b - a for a, b in zip(obs, obs[1:])]
        print(f"observation gap            n={len(gaps)}  median={st.median(gaps):.2f}s  "
              f"max={max(gaps):.2f}")
    errs = [r for r in rows if r["kind"] == "sensing_failed"]
    print(f"sensing_failed={len(errs)}" + (f"  e.g. {errs[0]['error'][:70]}" if errs else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
