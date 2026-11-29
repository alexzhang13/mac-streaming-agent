"""Short bottleneck probes with a hard stop.

The loads are a stand-in for the agent's knobs, sized so they cannot fill this
Mac's memory. A memory-traffic phase is a copy that the guard can cut off.
A RAM phase is a few tens of megabytes that are released the moment compression
or swap moves. The 4B model is not loaded: the machine is already using most of
its 24 GB, and a previous load of that model reached 14 GB.

Run from the repo root:

    uv run python experiments/bottlenecks/run.py
"""

from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot import write_plots
from watch import (
    CANARY_ABORT,
    COMPRESS_ABORT,
    COMPRESS_SUSTAINED,
    FOOTPRINT_ABORT,
    PRESSURE_ABORT,
    SWAPOUT_ABORT,
    Sample,
    Sampler,
    abort_reason,
    check_sampler,
    thermal_text,
)

_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_libc.memcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
_libc.pthread_set_qos_class_self_np.argtypes = [ctypes.c_uint32, ctypes.c_int]
_libc.pthread_set_qos_class_self_np.restype = ctypes.c_int
_libc.malloc_zone_pressure_relief.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.malloc_zone_pressure_relief.restype = ctypes.c_size_t

QOS_UTILITY = 0x11
WALL_BUDGET_S = 45
CHUNK = 64 * 1024


def cpu_canary(blob: bytes) -> float:
    # Many hashes, so the sample is a few milliseconds. One hash is shorter
    # than a scheduling hiccup and a 3x tripwire fires on noise.
    started = time.perf_counter()
    for _ in range(40):
        hashlib.sha256(blob).digest()
    return time.perf_counter() - started


def mem_canary(src: bytearray, dst: bytearray) -> float:
    src_view = (ctypes.c_char * len(src)).from_buffer(src)
    dst_view = (ctypes.c_char * len(dst)).from_buffer(dst)
    started = time.perf_counter()
    for _ in range(12):
        _libc.memcpy(dst_view, src_view, len(src))
    return time.perf_counter() - started


def _addr(buf: bytearray) -> int:
    return ctypes.addressof(ctypes.c_char.from_buffer(buf))


class Load:
    def __init__(self) -> None:
        self.stop = threading.Event()
        self.threads: list[threading.Thread] = []
        self.buffers: list[bytearray] = []

    def start_cpu(self, threads: int) -> None:
        blob = b"x" * CHUNK

        def run() -> None:
            _libc.pthread_set_qos_class_self_np(QOS_UTILITY, 0)
            while not self.stop.is_set():
                hashlib.sha256(blob).digest()

        self._spawn(run, threads)

    def start_copy(self, megabytes: int) -> None:
        size = megabytes * 1024 * 1024
        src = bytearray(size)
        dst = bytearray(size)
        self.buffers.extend((src, dst))
        src_addr, dst_addr = _addr(src), _addr(dst)

        def run() -> None:
            _libc.pthread_set_qos_class_self_np(QOS_UTILITY, 0)
            while not self.stop.is_set():
                _libc.memcpy(dst_addr, src_addr, size)

        self._spawn(run, 1)

    def start_hold(self, megabytes: int) -> None:
        size = megabytes * 1024 * 1024
        held = bytearray(size)
        # Touch every page so the allocation is dirty, which is what makes
        # macOS compress or swap it.
        for offset in range(0, size, 16 * 1024):
            held[offset] = 1
        self.buffers.append(held)

        def run() -> None:
            _libc.pthread_set_qos_class_self_np(QOS_UTILITY, 0)
            self.stop.wait()

        self._spawn(run, 1)

    def release(self) -> None:
        self.stop.set()
        for thread in self.threads:
            thread.join(timeout=1)
        self.threads.clear()
        self.buffers.clear()
        gc.collect()
        # free() leaves the pages in the malloc cache, so the footprint stays.
        # Pressure relief is what actually hands them back.
        _libc.malloc_zone_pressure_relief(None, 0)

    def _spawn(self, target, count: int) -> None:
        for _ in range(count):
            thread = threading.Thread(target=target, daemon=True)
            thread.start()
            self.threads.append(thread)


def main() -> int:
    out = Path(__file__).resolve().parent / "results" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    problem = check_sampler()
    if problem:
        (out / "summary.json").write_text(json.dumps({"error": problem}))
        print(problem)
        return 1

    sampler = Sampler()
    canary_blob = b"canary" * 4096
    canary_src = bytearray(8 * 1024 * 1024)
    canary_dst = bytearray(8 * 1024 * 1024)
    samples: list[Sample] = []
    events: list[dict] = []
    cpu_base = mem_base = None
    started = time.perf_counter()
    load = Load()

    def take(phase: str, *, ratios: bool) -> Sample:
        sample = sampler.read(phase, cpu_canary(canary_blob), mem_canary(canary_src, canary_dst))
        if cpu_base:
            sample.cpu_ratio = sample.cpu_canary_s / cpu_base
        if mem_base:
            sample.mem_ratio = sample.mem_canary_s / mem_base
        samples.append(sample)
        reason = abort_reason(sample, ratios=ratios)
        if reason:
            sample.note = reason
        return sample

    def run_phase(name: str, seconds: float, begin=None, *, ratios: bool) -> str | None:
        if time.perf_counter() - started > WALL_BUDGET_S:
            return "wall budget"
        deadline = time.perf_counter() + seconds
        reason = None
        canary_streak = 0
        try:
            if begin:
                begin()
            while time.perf_counter() < deadline:
                sample = take(name, ratios=ratios)
                reason = sample.note or None
                soft = (
                    sample.compress_bps is not None
                    and COMPRESS_SUSTAINED < sample.compress_bps <= COMPRESS_ABORT
                )
                if reason and "canary" in reason or soft:
                    canary_streak += 1
                    if canary_streak < 2:
                        sample.note = ""
                        reason = None
                    elif soft and not reason:
                        reason = f"compressing {sample.compress_bps / 1e6:.0f} MB/s, sustained"
                        sample.note = reason
                else:
                    canary_streak = 0
                if reason:
                    break
                time.sleep(0.2)
        finally:
            load.release()
        if reason:
            events.append({"phase": name, "stopped": reason})
            # Keep sampling after the release so the plot shows the recovery.
            recover_until = time.perf_counter() + 1.5
            while time.perf_counter() < recover_until:
                take("recover", ratios=ratios)
                time.sleep(0.2)
        return reason

    therm_before = thermal_text()
    # Two throws so the first rates exist, then a quiet window for the median.
    take("baseline", ratios=False)
    time.sleep(0.3)
    quiet_cpu: list[float] = []
    quiet_mem: list[float] = []
    deadline = time.perf_counter() + 2.5
    while time.perf_counter() < deadline:
        sample = take("baseline", ratios=False)
        quiet_cpu.append(sample.cpu_canary_s)
        quiet_mem.append(sample.mem_canary_s)
        time.sleep(0.2)
    cpu_base = _median(quiet_cpu)
    mem_base = _median(quiet_mem)
    for sample in samples:
        sample.cpu_ratio = sample.cpu_canary_s / cpu_base
        sample.mem_ratio = sample.mem_canary_s / mem_base

    opening = samples[-1]
    # Dirty pages on top of a nearly full swap file are how this Mac starts
    # compressing. Skip that phase rather than find the edge by falling off it.
    swap_fraction = opening.swap_used / opening.swap_total if opening.swap_total else 1
    allow_hold = opening.used_bytes < 21.5 * 1024**3 and swap_fraction < 0.90

    phases: list[tuple] = [
        ("cpu-1", 1.4, lambda: load.start_cpu(1)),
        ("recover", 1.0, None),
        ("cpu-2", 1.4, lambda: load.start_cpu(2)),
        ("recover", 1.0, None),
        ("cpu-4", 1.4, lambda: load.start_cpu(4)),
        ("recover", 1.0, None),
        ("copy-32mb", 0.8, lambda: load.start_copy(32)),
        ("recover", 1.0, None),
        ("copy-64mb", 0.8, lambda: load.start_copy(64)),
        ("recover", 1.2, None),
    ]
    if allow_hold:
        phases.append(("hold-32mb", 1.2, lambda: load.start_hold(32)))
        phases.append(("recover", 1.5, None))
    else:
        events.append(
            {
                "phase": "hold-32mb",
                "stopped": (
                    f"not started: used {opening.used_bytes / 1024**3:.1f} GB, "
                    f"swap {swap_fraction:.0%}"
                ),
            }
        )

    stopped_at = None
    for name, seconds, begin in phases:
        reason = run_phase(name, seconds, begin, ratios=True)
        if reason:
            stopped_at = {"phase": name, "reason": reason}
            break

    therm_after = thermal_text()
    _write_csv(out / "samples.csv", samples)
    write_plots(samples, out)
    summary = _summarize(
        samples,
        events,
        stopped_at,
        cpu_base,
        mem_base,
        therm_before,
        therm_after,
        allow_hold,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "summary.md").write_text(_markdown(summary, out))
    print(_markdown(summary, out))
    return 0


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[len(ordered) // 2] or 1e-9


def _write_csv(path: Path, samples: list[Sample]) -> None:
    t0 = samples[0].t
    keys = [
        "t",
        "phase",
        "cpu",
        "load1",
        "used_gb",
        "pressure",
        "compress_mb_s",
        "swapout_mb_s",
        "footprint_mb",
        "cpu_canary_ms",
        "mem_canary_ms",
        "cpu_ratio",
        "mem_ratio",
        "note",
    ]
    lines = [",".join(keys)]
    for sample in samples:
        row = {
            "t": f"{sample.t - t0:.3f}",
            "phase": sample.phase,
            "cpu": "" if sample.cpu is None else f"{sample.cpu:.4f}",
            "load1": f"{sample.load1:.3f}",
            "used_gb": f"{sample.used_bytes / 1024**3:.3f}",
            "pressure": str(sample.pressure),
            "compress_mb_s": "" if sample.compress_bps is None else f"{sample.compress_bps / 1e6:.2f}",
            "swapout_mb_s": "" if sample.swapout_bps is None else f"{sample.swapout_bps / 1e6:.2f}",
            "footprint_mb": f"{sample.footprint / 1e6:.1f}",
            "cpu_canary_ms": f"{sample.cpu_canary_s * 1e3:.3f}",
            "mem_canary_ms": f"{sample.mem_canary_s * 1e3:.3f}",
            "cpu_ratio": "" if sample.cpu_ratio is None else f"{sample.cpu_ratio:.3f}",
            "mem_ratio": "" if sample.mem_ratio is None else f"{sample.mem_ratio:.3f}",
            "note": sample.note.replace(",", " "),
        }
        lines.append(",".join(row[key] for key in keys))
    path.write_text("\n".join(lines) + "\n")


def _phase_means(samples: list[Sample]) -> list[dict]:
    segments: list[tuple[str, list[Sample]]] = []
    for sample in samples:
        if not segments or segments[-1][0] != sample.phase:
            segments.append((sample.phase, []))
        segments[-1][1].append(sample)
    rows = []
    seen: dict[str, int] = {}
    for phase, group in segments:
        seen[phase] = seen.get(phase, 0) + 1
        if seen[phase] > 1:
            phase = f"{phase} {seen[phase]}"
        def mean(pick):
            values = [pick(s) for s in group if pick(s) is not None]
            return sum(values) / len(values) if values else None

        def median(pick):
            values = sorted(v for v in (pick(s) for s in group) if v is not None)
            if not values:
                return None
            return values[len(values) // 2]

        rows.append(
            {
                "phase": phase,
                "samples": len(group),
                "cpu": mean(lambda s: s.cpu),
                "self_cpu": mean(lambda s: s.self_cpu),
                "mem_ratio": median(lambda s: s.mem_ratio),
                "mem_ratio_max": max((s.mem_ratio for s in group if s.mem_ratio is not None), default=None),
                "cpu_ratio": median(lambda s: s.cpu_ratio),
                "compress_mb_s": mean(lambda s: None if s.compress_bps is None else s.compress_bps / 1e6),
                "used_gb": mean(lambda s: s.used_bytes / 1024**3),
                "footprint_mb": mean(lambda s: s.footprint / 1e6),
            }
        )
    return rows


def _summarize(samples, events, stopped_at, cpu_base, mem_base, therm_before, therm_after, allow_hold) -> dict:
    first, last = samples[0], samples[-1]
    return {
        "machine_note": "Apple M4 Pro, 24 GB, the development machine",
        "started_used_gb": round(first.used_bytes / 1024**3, 2),
        "ended_used_gb": round(last.used_bytes / 1024**3, 2),
        "swap_used_gb": round(first.swap_used / 1024**3, 2),
        "swap_total_gb": round(first.swap_total / 1024**3, 2),
        "pressure": first.pressure,
        "cpu_canary_s": cpu_base,
        "mem_canary_s": mem_base,
        "allow_hold": allow_hold,
        "stopped": stopped_at,
        "events": events,
        "thermal_before": therm_before,
        "thermal_after": therm_after,
        "tripwires": {
            "pressure_at_least": PRESSURE_ABORT,
            "compress_bytes_per_s": COMPRESS_ABORT,
            "swapout_bytes_per_s": SWAPOUT_ABORT,
            "footprint_bytes": FOOTPRINT_ABORT,
            "canary_multiple": CANARY_ABORT,
            "wall_s": WALL_BUDGET_S,
        },
        "phases": _phase_means(samples),
        "model_loaded": False,
    }


def _markdown(summary: dict, out: Path) -> str:
    lines = [
        f"Results in {out}",
        f"Memory used at start {summary['started_used_gb']} GB, swap {summary['swap_used_gb']} of {summary['swap_total_gb']} GB, pressure {summary['pressure']}.",
        f"Quiet canaries: CPU {summary['cpu_canary_s'] * 1e3:.2f} ms, memory copy {summary['mem_canary_s'] * 1e3:.2f} ms.",
        f"Hold phase: {'ran' if summary['allow_hold'] else 'skipped'}.",
        f"Thermal before: {summary['thermal_before']}",
        f"Thermal after: {summary['thermal_after']}",
        "",
        "phase | host cpu | our cpu | mem canary median (max) | cpu canary | footprint MB",
    ]
    for row in summary["phases"]:
        def n(value, digits=2):
            return "—" if value is None else f"{value:.{digits}f}"

        lines.append(
            " | ".join(
                [
                    row["phase"],
                    n(None if row["cpu"] is None else row["cpu"] * 100, 1) + "%",
                    n(None if row["self_cpu"] is None else row["self_cpu"] * 100, 0) + "%",
                    n(row["mem_ratio"]) + "x (" + n(row["mem_ratio_max"]) + "x)",
                    n(row["cpu_ratio"]) + "x",
                    n(row["footprint_mb"], 0),
                ]
            )
        )
    if summary["stopped"]:
        lines.append("")
        lines.append(f"Stopped during {summary['stopped']['phase']}: {summary['stopped']['reason']}")
    for event in summary["events"]:
        lines.append(f"Event {event['phase']}: {event['stopped']}")
    return "\n".join(lines)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("interrupted")
        raise SystemExit(130)
