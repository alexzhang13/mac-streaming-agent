"""Log the Mac's state over a benchmark campaign: thermals, fans, power, memory, swap, GPU, and the running cell."""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import subprocess
import time
from pathlib import Path

from tinyjarvis.monitor import SensorMonitor


def _suite_pid() -> int | None:
    out = subprocess.run(["pgrep", "-f", "streaming_suite.run_suite"], capture_output=True, text=True).stdout.split()
    return int(out[-1]) if out else None


def _cell(log: Path | None) -> str | None:
    if log is None or not log.is_file():
        return None
    cells = re.findall(r"^\[(\w+)\] (\S+) / (\S+)$", log.read_text(errors="replace"), flags=re.M)
    return "/".join(cells[-1]) if cells else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--matrix-log", type=Path, default=None)
    ap.add_argument("--interval", type=float, default=5.0)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mon = SensorMonitor()
    with args.out.open("a") as fh:
        while True:
            pid = _suite_pid()
            m = mon.sample(agent_pid=pid)
            row = {k: v for k, v in dataclasses.asdict(m).items()}
            row.update(suite_pid=pid, cell=_cell(args.matrix_log))
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
