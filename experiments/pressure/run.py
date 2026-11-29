"""Sensors and immediate responses, without loading a model.

The case under study is a StreamingLLM agent that is already resident at 9B
or 14B. This run does not load one. Swap on this machine is already near full.
What it does measure is the four axes we can actually read, and the actions
that do not allocate more than 8 MB: stop a copy, free a buffer three ways,
and change QoS.

    uv run python experiments/pressure/run.py
"""

from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import statistics
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bottlenecks"))

from watch import Sample, Sampler, check_sampler, thermal_text

_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_libc.memcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
_libc.pthread_set_qos_class_self_np.argtypes = [ctypes.c_uint32, ctypes.c_int]
_libc.pthread_set_qos_class_self_np.restype = ctypes.c_int
_libc.malloc_zone_pressure_relief.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.malloc_zone_pressure_relief.restype = ctypes.c_size_t
_libc.mmap.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int64,
]
_libc.mmap.restype = ctypes.c_void_p
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.munmap.restype = ctypes.c_int

# macOS: MAP_ANON is 0x1000, MAP_PRIVATE is 0x0002. PROT_READ|PROT_WRITE is 3.
_MAP_ANON_PRIVATE = 0x1002
_PROT_RW = 3

QOS_BACKGROUND = 0x09
QOS_UTILITY = 0x11
QOS_USER_INTERACTIVE = 0x21

# 8 MB is one allocation. The earlier 64 MB copy is what produced a 509 MB/s
# compression sample, and this machine's swap file is still about 90% full.
BLOCK = 8 * 1024 * 1024
PAGE = 16 * 1024

# Stop the whole run. These are tighter than the bottleneck probe because the
# point here is the quiet sensors and a single brief response, not a soak.
COMPRESS_ABORT = 200 * 1024 * 1024
SWAP_GROWTH_ABORT = 64 * 1024 * 1024
FOOTPRINT_ABORT = 400 * 1024 * 1024
PRESSURE_ABORT = 2
WALL_S = 40


def cpu_canary(blob: bytes) -> float:
    started = time.perf_counter()
    for _ in range(40):
        hashlib.sha256(blob).digest()
    return time.perf_counter() - started


def mem_canary(src: bytearray, dst: bytearray) -> float:
    src_view = (ctypes.c_char * len(src)).from_buffer(src)
    dst_view = (ctypes.c_char * len(dst)).from_buffer(dst)
    started = time.perf_counter()
    for _ in range(4):
        _libc.memcpy(dst_view, src_view, len(src))
    return time.perf_counter() - started


class Run:
    def __init__(self) -> None:
        self.sampler = Sampler()
        self.samples: list[Sample] = []
        self.blob = b"canary" * 4096
        self.src = bytearray(1024 * 1024)
        self.dst = bytearray(1024 * 1024)
        self.cpu_quiet: list[float] = []
        self.mem_quiet: list[float] = []
        self.stopped = ""
        self.t0 = time.perf_counter()
        self.swap0 = 0
        self.swap_ready = False
        self.notes: list[str] = []

    def sample(self, phase: str, *, canary: bool, note: str = "") -> Sample | None:
        cpu_s = cpu_canary(self.blob) if canary else 0.0
        mem_s = mem_canary(self.src, self.dst) if canary else 0.0
        item = self.sampler.read(phase, cpu_s, mem_s)
        if self.cpu_quiet and cpu_s:
            item.cpu_ratio = cpu_s / statistics.median(self.cpu_quiet)
        if self.mem_quiet and mem_s:
            item.mem_ratio = mem_s / statistics.median(self.mem_quiet)
        item.note = note
        item.t = time.perf_counter() - self.t0
        self.samples.append(item)
        reason = self._abort(item)
        if reason:
            self.stopped = reason
            item.note = (note + " " + reason).strip()
            return None
        return item

    def _abort(self, item: Sample) -> str:
        if item.pressure >= PRESSURE_ABORT:
            return f"pressure {item.pressure}"
        if item.compress_bps is not None and item.compress_bps > COMPRESS_ABORT:
            return f"compressing {item.compress_bps / 1e6:.0f} MB/s"
        if not self.swap_ready:
            self.swap0 = item.swap_used
            self.swap_ready = True
        elif item.swap_used - self.swap0 > SWAP_GROWTH_ABORT:
            return f"swap grew {(item.swap_used - self.swap0) / 1e6:.0f} MB"
        if item.footprint > FOOTPRINT_ABORT:
            return f"footprint {item.footprint / 1e6:.0f} MB"
        if item.t > WALL_S:
            return "wall clock"
        return ""

    def quiet(self, seconds: float, phase: str, *, canary: bool) -> None:
        deadline = time.perf_counter() + seconds
        while time.perf_counter() < deadline and not self.stopped:
            item = self.sample(phase, canary=canary)
            if item is None:
                return
            if canary and item.cpu_canary_s:
                self.cpu_quiet.append(item.cpu_canary_s)
            if canary and item.mem_canary_s:
                self.mem_quiet.append(item.mem_canary_s)
            time.sleep(0.2)

    def footprint_now(self) -> int:
        item = self.sample("footprint", canary=False)
        return 0 if item is None else item.footprint


def _touch(address: int, size: int) -> None:
    buf = (ctypes.c_char * size).from_address(address)
    for offset in range(0, size, PAGE):
        buf[offset] = 1


def _mmap(size: int) -> int:
    address = _libc.mmap(None, size, _PROT_RW, _MAP_ANON_PRIVATE, -1, 0)
    failed = {None, 0, -1, 2**64 - 1}
    if address in failed:
        raise OSError(f"mmap failed: {address!r}")
    return int(address)


def release_bytearray(run: Run, *, relief: bool) -> None:
    name = "release-relief" if relief else "release-free"
    buf = bytearray(BLOCK)
    for offset in range(0, BLOCK, PAGE):
        buf[offset] = 1
    run.sample(name, canary=False, note="held")
    del buf
    gc.collect()
    if relief:
        _libc.malloc_zone_pressure_relief(None, 0)
    for delay in (0.0, 0.4, 1.2):
        if delay:
            time.sleep(delay)
        if run.sample(name, canary=False, note="after") is None:
            return


def release_mmap(run: Run) -> None:
    address = _mmap(BLOCK)
    _touch(address, BLOCK)
    run.sample("release-munmap", canary=False, note="held")
    if _libc.munmap(address, BLOCK) != 0:
        run.stopped = "munmap failed"
        return
    for delay in (0.0, 0.4, 1.2):
        if delay:
            time.sleep(delay)
        if run.sample("release-munmap", canary=False, note="after") is None:
            return


def qos_trial(run: Run, qos: int, name: str) -> None:
    stop = threading.Event()
    blob = b"x" * (64 * 1024)

    def work() -> None:
        _libc.pthread_set_qos_class_self_np(qos, 0)
        while not stop.is_set():
            hashlib.sha256(blob).digest()

    threads = [threading.Thread(target=work, daemon=True) for _ in range(2)]
    for thread in threads:
        thread.start()
    deadline = time.perf_counter() + 1.0
    while time.perf_counter() < deadline and not run.stopped:
        if run.sample(name, canary=True) is None:
            break
        time.sleep(0.15)
    stop.set()
    for thread in threads:
        thread.join(timeout=1)
    run.sample(name + "-off", canary=False, note="stopped")


def copy_trial(run: Run) -> None:
    src = bytearray(BLOCK)
    dst = bytearray(BLOCK)
    src_addr = ctypes.addressof(ctypes.c_char.from_buffer(src))
    dst_addr = ctypes.addressof(ctypes.c_char.from_buffer(dst))
    stop = threading.Event()
    copies = 0

    def work() -> None:
        nonlocal copies
        _libc.pthread_set_qos_class_self_np(QOS_UTILITY, 0)
        while not stop.is_set():
            _libc.memcpy(dst_addr, src_addr, BLOCK)
            copies += 1

    thread = threading.Thread(target=work, daemon=True)
    started = time.perf_counter()
    thread.start()
    # One third of a second, then cut it off. The flag is checked between copies.
    while time.perf_counter() - started < 0.35 and not run.stopped:
        if run.sample("copy", canary=False) is None:
            break
        time.sleep(0.1)
    mark = time.perf_counter()
    stop.set()
    thread.join(timeout=1)
    lag_ms = (time.perf_counter() - mark) * 1e3
    run.notes.append(f"copy stop waited {lag_ms:.1f} ms, {copies} copies of 8 MB")
    del src, dst
    gc.collect()
    _libc.malloc_zone_pressure_relief(None, 0)
    for _ in range(4):
        time.sleep(0.25)
        if run.sample("copy-off", canary=False, note="stopped") is None:
            return


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * p)))
    return ordered[index]


def _phase_rows(samples: list[Sample]) -> list[tuple[str, list[Sample]]]:
    rows: list[tuple[str, list[Sample]]] = []
    for item in samples:
        if rows and rows[-1][0] == item.phase:
            rows[-1][1].append(item)
        else:
            rows.append((item.phase, [item]))
    return rows


def _fmt(value: float | None, scale: float = 1.0, digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{value / scale:.{digits}f}"


def write_summary(run: Run, path: Path, thermal_before: str, thermal_after: str) -> None:
    lines = [
        "# Pressure-axis run",
        "",
        f"Stopped: {run.stopped or 'completed'}",
        "",
        "Thermal before: " + thermal_before,
        "",
        "Thermal after: " + thermal_after,
        "",
    ]
    if run.cpu_quiet:
        lines.append(
            f"Quiet CPU canary median {_pct(run.cpu_quiet, 0.5) * 1e3:.2f} ms, "
            f"p95 {_pct(run.cpu_quiet, 0.95) * 1e3:.2f} ms."
        )
    if run.mem_quiet:
        lines.append(
            f"Quiet memory canary median {_pct(run.mem_quiet, 0.5) * 1e3:.2f} ms, "
            f"p95 {_pct(run.mem_quiet, 0.95) * 1e3:.2f} ms, "
            f"max {max(run.mem_quiet) * 1e3:.2f} ms."
        )
    lines.append("")
    for note in run.notes:
        lines.append(note)
    lines += [
        "",
        "| Phase | Host CPU | Our CPU | Compress MB/s max | Footprint MB | Pressure |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, group in _phase_rows(run.samples):
        cpus = [s.cpu for s in group if s.cpu is not None]
        ours = [s.self_cpu for s in group if s.self_cpu is not None]
        comps = [s.compress_bps for s in group if s.compress_bps is not None]
        lines.append(
            "| {name} | {cpu} | {own} | {comp} | {fp} | {pressure} |".format(
                name=name,
                cpu=_fmt(statistics.fmean(cpus) if cpus else None, digits=2),
                own=_fmt(statistics.fmean(ours) if ours else None, digits=2),
                comp=_fmt(max(comps) if comps else None, 1e6, 1),
                fp=f"{max(s.footprint for s in group) / 1e6:.0f}",
                pressure=max(s.pressure for s in group),
            )
        )
    lines.append("")
    path.write_text("\n".join(lines) + "\n")


def write_csv(samples: list[Sample], path: Path) -> None:
    keys = list(asdict(samples[0]).keys()) if samples else []
    rows = [",".join(keys)]
    for item in samples:
        raw = asdict(item)
        rows.append(",".join("" if raw[key] is None else str(raw[key]) for key in keys))
    path.write_text("\n".join(rows) + "\n")


def write_plot(samples: list[Sample], path: Path) -> None:
    if len(samples) < 2:
        path.write_text("<svg xmlns='http://www.w3.org/2000/svg'/>")
        return
    width, height = 960, 320
    left, right, top, bottom = 52, 16, 28, 40
    plot_w = width - left - right
    plot_h = height - top - bottom
    xs = [s.t for s in samples]
    x_max = max(xs) or 1
    series = [
        ("Host CPU", [(s.cpu or 0) for s in samples], "#d49a66", 1.0),
        ("Our CPU (cores)", [(s.self_cpu or 0) for s in samples], "#c47a7a", 2.0),
        ("Compress / 200 MB/s", [(s.compress_bps or 0) / 2e8 for s in samples], "#e0b35a", 1.0),
        ("Footprint / 200 MB", [s.footprint / 2e8 for s in samples], "#7aa2c4", 1.0),
    ]
    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}'>",
        "<rect width='100%' height='100%' fill='#161616'/>",
    ]
    for index, (name, values, color, _scale) in enumerate(series):
        coords = []
        for x, y in zip(xs, values):
            px = left + plot_w * x / x_max
            py = top + plot_h * (1 - min(y, 1.4) / 1.4)
            coords.append(f"{px:.1f},{py:.1f}")
        parts.append(
            f"<polyline fill='none' stroke='{color}' stroke-width='1.6' points='{' '.join(coords)}'/>"
        )
        parts.append(
            f"<text x='{left + index * 220}' y='16' fill='{color}' font-size='11' "
            f"font-family='ui-sans-serif'>{name}</text>"
        )
    # Phase ticks along the bottom, first sample of each phase.
    seen: set[str] = set()
    for item in samples:
        if item.phase in seen:
            continue
        seen.add(item.phase)
        px = left + plot_w * item.t / x_max
        parts.append(f"<line x1='{px:.1f}' y1='{top}' x2='{px:.1f}' y2='{top + plot_h}' stroke='#333'/>")
        parts.append(
            f"<text x='{px + 2:.1f}' y='{height - 8}' fill='#aaa' font-size='9' "
            f"font-family='ui-sans-serif'>{item.phase}</text>"
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts))


def main() -> int:
    out = Path(__file__).resolve().parent / "results" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    problem = check_sampler()
    if problem:
        (out / "summary.md").write_text(problem + "\n")
        print(problem)
        return 1
    thermal_before = thermal_text()
    run = Run()
    first = run.sample("counters", canary=False)
    if first is None:
        run.stopped = run.stopped or "no baseline"
    else:
        run.swap0 = first.swap_used
        # Counters alone, then the same window with the canary, so we can see
        # whether the canary itself is the traffic.
        run.quiet(4.0, "counters", canary=False)
        run.quiet(4.0, "canary", canary=True)
    try:
        if not run.stopped:
            release_bytearray(run, relief=False)
        if not run.stopped:
            release_bytearray(run, relief=True)
        if not run.stopped:
            release_mmap(run)
        if not run.stopped:
            qos_trial(run, QOS_BACKGROUND, "qos-background")
            qos_trial(run, QOS_UTILITY, "qos-utility")
            qos_trial(run, QOS_USER_INTERACTIVE, "qos-interactive")
        if not run.stopped:
            copy_trial(run)
    except Exception as exc:
        run.stopped = run.stopped or f"{type(exc).__name__}: {exc}"
    thermal_after = thermal_text()
    write_csv(run.samples, out / "samples.csv")
    write_summary(run, out / "summary.md", thermal_before, thermal_after)
    write_plot(run.samples, out / "axes.svg")
    (out / "notes.txt").write_text("\n".join(run.notes) + "\n")
    print(out)
    print(run.stopped or "completed")
    print("\n".join(run.notes))
    return 0 if not run.stopped else 2


if __name__ == "__main__":
    raise SystemExit(main())
