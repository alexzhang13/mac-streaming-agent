"""Monitor-only control: the policy's sensor sampling (SensorMonitor.sample every 0.5 s), with no model loaded.

Same stdin protocol as bgagent.py: prints READY, waits for "go", runs until "stop" (or --duration)."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=600.0)
    a = ap.parse_args()
    from core.monitor import SensorMonitor

    mon = SensorMonitor()
    mon.sample(agent_pid=os.getpid())
    print("READY", flush=True)
    sys.stdin.readline()
    end = [time.monotonic() + a.duration]

    def watch():
        for line in sys.stdin:
            if line.strip() == "stop":
                break
        end[0] = time.monotonic()

    threading.Thread(target=watch, daemon=True).start()
    while time.monotonic() < end[0]:
        mon.sample(agent_pid=os.getpid())
        time.sleep(0.5)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
