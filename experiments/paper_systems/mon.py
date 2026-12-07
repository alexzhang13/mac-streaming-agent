"""Whole-machine telemetry for the paper's systems experiments. It runs as its own process and writes one JSON line
per sample.

Every 0.5 s it samples `core.monitor.SensorMonitor`, the same zero-root sensors the policy reads. Every 1 s it also
reads the battery/power controller's own telemetry (`ioreg AppleSmartBattery` → `PowerTelemetryData`): SystemLoad
(mW), SystemPowerIn (mW), and the accumulated system-energy counter. Battery voltage and current are read too.
These are an independent power measurement, used to validate SMC `PSTR` (system_power_w), which is the policy's
only working power signal on macOS 27.2.1. The IOReport per-rail energy counters read 0 on that version.

Usage: uv run python experiments/paper_systems/mon.py --out FILE [--interval 0.5] [--pidfile FILE]
Runs until SIGTERM.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import signal
import subprocess
import time
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core.monitor import SensorMonitor  # noqa: E402
from core.monitor.memory import process_bytes  # noqa: E402

_STOP = False


def _sig(*_):
    global _STOP
    _STOP = True


signal.signal(signal.SIGTERM, _sig)
signal.signal(signal.SIGINT, _sig)

import ctypes

_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_libc.notify_register_check.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
_libc.notify_get_state.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)]
_THERM_TOKEN = ctypes.c_int(0)
_libc.notify_register_check(b"com.apple.system.thermalpressurelevel", ctypes.byref(_THERM_TOKEN))


def thermal_pressure() -> int:
    """The OS's own thermal-pressure level (0 nominal, 1 moderate, 2 heavy, 3 trapping, 4 sleeping)."""
    v = ctypes.c_uint64(0)
    _libc.notify_get_state(_THERM_TOKEN.value, ctypes.byref(v))
    return int(v.value)


_KEYS = ("SystemLoad", "SystemPowerIn", "AccumulatedSystemEnergyConsumed", "SystemEnergyConsumed",
         "AccumulatedSystemLoad", "SystemLoadAccumulatorCount", "SystemVoltageIn", "SystemCurrentIn")


def battery() -> dict:
    out = subprocess.run(["ioreg", "-rn", "AppleSmartBattery"], capture_output=True, text=True).stdout
    row: dict = {}
    m = re.search(r'"PowerTelemetryData" = \{([^}]*)\}', out)
    if m:
        for k in _KEYS:
            mm = re.search(rf'"{k}"=(-?\d+)', m.group(1))
            if mm:
                row["ptd_" + k] = int(mm.group(1))
    for k in ("InstantAmperage", "Voltage", "ExternalConnected", "CurrentCapacity"):
        mm = re.search(rf'^\s*\|?\s*"{k}" = (\S+)', out, flags=re.M)
        if mm:
            v = mm.group(1)
            row["bat_" + k] = (v == "Yes") if v in ("Yes", "No") else int(v) if v.lstrip("-").isdigit() else v
    a = row.get("bat_InstantAmperage")
    if isinstance(a, int) and a > 2**62:  # unsigned wrap for negative (discharging) currents
        row["bat_InstantAmperage"] = a - 2**64
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--pidfile", type=Path, default=None, help="file holding 'name pid' lines to track footprints")
    a = ap.parse_args()
    mon = SensorMonitor()
    last_bat = 0.0
    bat: dict = {}
    with a.out.open("w", buffering=1) as fh:
        nxt = time.monotonic()
        while not _STOP:
            t0 = time.perf_counter()
            pids = {}
            if a.pidfile is not None and a.pidfile.is_file():
                for line in a.pidfile.read_text().splitlines():
                    parts = line.split()
                    if len(parts) == 2 and parts[1].isdigit():
                        pids[parts[0]] = int(parts[1])
            m = mon.sample(agent_pid=pids.get("agent", -1))
            row = dataclasses.asdict(m)
            # per-process GPU share (the reader's last two snapshots): agent and foreground separately
            g = mon._gpuc._prev
            if g is not None and getattr(mon, "_gprev", None) is not None:
                dt = max(1e6, (g[0] - mon._gprev[0]) * 1e9)
                for name, pid in pids.items():
                    if pid in g[1] and pid in mon._gprev[1]:
                        row[f"gpu_{name}_pct"] = round(100 * (g[1][pid] - mon._gprev[1][pid]) / dt, 1)
            mon._gprev = g
            row["os_thermal_pressure"] = thermal_pressure()
            row["sample_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
            if time.monotonic() - last_bat >= 1.0:
                bat = battery()
                bat["bat_ts"] = time.time()
                last_bat = time.monotonic()
                row.update(bat)
            for name, pid in pids.items():
                try:
                    row[f"fp_{name}_gib"] = round(process_bytes(pid) / 2**30, 4)
                except Exception:
                    pass
            fh.write(json.dumps(row) + "\n")
            nxt += a.interval
            time.sleep(max(0.0, nxt - time.monotonic()))


if __name__ == "__main__":
    main()
