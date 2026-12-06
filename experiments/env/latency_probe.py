"""Where the agent's sensing latency actually goes, with no model loaded.

Two parts, both on the agent's real code path:

  1. `observer`  -- each native MacObserver call on its own, so a slow daemon can be told
                    apart from a slow loop.
  2. `tick`      -- the agent's own `tick()`, which is what the loop can afford to spend
                    before the next observation is late.

Written after a trace showed the loop losing 25 s at a time to a blocking `ocr_window`
(see wiki/experiments/env-sensing-benchmarks.md). Run it with no model:

    uv run python experiments/env/latency_probe.py [seconds]
"""

from __future__ import annotations

import statistics as st
import sys
import time
from pathlib import Path

T_PROC = time.perf_counter()
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def pct(xs: list[float], q: float) -> float:
    return sorted(xs)[min(len(xs) - 1, int(q * len(xs)))]


def probe_observer() -> None:
    from core.env.observer import MacObserverClient, MacObserverError

    client = MacObserverClient()
    client.start()
    perms = client.permissions()
    print(f"screen_recording={perms.screen_recording}  accessibility={perms.accessibility}  "
          f"frontmost={perms.frontmost_app}")

    def timed(label: str, fn, n: int = 10):
        xs, errors, last = [], 0, None
        for _ in range(n):
            t = time.perf_counter()
            try:
                last = fn()
            except MacObserverError:
                errors += 1
            xs.append((time.perf_counter() - t) * 1000)
        note = f"  errors={errors}" if errors else ""
        print(f"  {label:20s} n={n:3d}  median={st.median(xs):7.1f} ms  "
              f"p90={pct(xs, 0.9):7.1f}  max={max(xs):8.1f}{note}")
        return last

    snap = timed("snapshot", client.snapshot)
    front = snap["frontmost"]
    timed("ax_extract", lambda: client.ax_extract(front.pid, max_nodes=250), n=5)
    ocr = timed("ocr_window fast", lambda: client.ocr_window(front.window_id, level="fast",
                                                             max_width=1280), n=5)
    if ocr is not None:
        print(f"  -> chars={len(ocr.get('text') or '')}  error={ocr.get('error')!r}")
    client.close()


def probe_tick(seconds: float) -> None:
    from core.agent.environment import AgentEnvironment
    from core.agent.loop import TinyJarvisAgent
    from core.memory import MemoryFolder

    t_import = time.perf_counter()
    state = Path(__file__).resolve().parent / "results" / "latency_probe_state"
    state.mkdir(parents=True, exist_ok=True)
    env = AgentEnvironment(memory=MemoryFolder(state / "memory"), enable_screen=True)
    agent = TinyJarvisAgent(env, with_llm=False, hud_state_path=state / "hud_state.json",
                            state_dir=state, sensor_interval_s=0.5)
    print(f"  imports+build        {(time.perf_counter() - t_import) * 1000:7.0f} ms")

    ticks: list[float] = []
    seen: list[tuple[float, int, str]] = []
    first = None
    deadline = time.perf_counter() + seconds
    n = 0
    while time.perf_counter() < deadline:
        t0 = time.perf_counter()
        snap = agent.tick(force_screen=(n == 0))
        ticks.append((time.perf_counter() - t0) * 1000)
        obs = snap.observation
        if obs is not None and not obs.is_deduped:
            if first is None:
                first = time.perf_counter()
                print(f"  first observation    {(first - T_PROC) * 1000:7.0f} ms after process start")
            seen.append((time.perf_counter(), len(obs.text), obs.extraction_method))
        n += 1
        time.sleep(max(0.0, 0.5 - (time.perf_counter() - t0)))

    print(f"  tick                 n={len(ticks):3d}  median={st.median(ticks):7.1f} ms  "
          f"p90={pct(ticks, 0.9):7.1f}  max={max(ticks):8.1f}")
    print(f"  observations         {len(seen)} in {seconds:.0f} s", end="")
    if len(seen) > 1:
        gaps = [b[0] - a[0] for a, b in zip(seen, seen[1:])]
        print(f"  gap median={st.median(gaps):.2f} s  max={max(gaps):.2f} s")
    else:
        print()
    status = env.capture_status
    if status is not None:
        print(f"  capture worker       asynchronous={status.get('asynchronous')} "
              f"dropped={status.get('dropped')} discarded={status.get('discarded')} "
              f"capture_failures={status.get('capture_failures')} last_error={status.get('last_error')!r}")
    agent.close()


if __name__ == "__main__":
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 45.0
    print("== native observer calls ==")
    probe_observer()
    print("\n== agent tick (no model) ==")
    probe_tick(seconds)
