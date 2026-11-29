"""Host signals and the abort rule for the bottleneck runs.

The samples are the same counters the profiler uses. The guard is what stops a
phase: pressure leaving Normal, compression or swap starting, this process
growing past its cap, or the canary taking several times its quiet time.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import time
from ctypes import (
    POINTER,
    byref,
    c_double,
    c_int,
    c_int32,
    c_size_t,
    c_uint,
    c_uint32,
    c_uint64,
    c_void_p,
)
from dataclasses import dataclass

_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_libc.mach_host_self.restype = c_uint
_libc.mach_task_self.restype = c_uint
_libc.host_statistics64.argtypes = [c_uint, c_int, POINTER(c_int32), POINTER(c_uint)]
_libc.host_statistics64.restype = c_int
_libc.host_processor_info.argtypes = [
    c_uint,
    c_int,
    POINTER(c_uint),
    POINTER(POINTER(c_int32)),
    POINTER(c_uint),
]
_libc.host_processor_info.restype = c_int
_libc.vm_deallocate.argtypes = [c_uint, c_uint64, c_uint64]
_libc.vm_deallocate.restype = c_int
_libc.getloadavg.argtypes = [POINTER(c_double), c_int]
_libc.getloadavg.restype = c_int
_libc.sysctlbyname.argtypes = [c_void_p, c_void_p, POINTER(c_size_t), c_void_p, c_size_t]
_libc.sysctlbyname.restype = c_int
_libc.proc_pid_rusage.argtypes = [c_int, c_int, c_void_p]
_libc.proc_pid_rusage.restype = c_int

HOST_VM_INFO64 = 4
PROCESSOR_CPU_LOAD_INFO = 2
PAGE = os.sysconf("SC_PAGE_SIZE")

# Stop a phase on any of these. They are early, on purpose: the machine was
# already carrying a nearly full swap file when this was written.
PRESSURE_ABORT = 2
# One short burst at 100 MB/s showed up while this process was idle, so a
# single modest reading does not stop a run. Anything near the 4.6 GB/s seen
# on an earlier evening stops on the first sample.
COMPRESS_ABORT = 400 * 1024 * 1024
COMPRESS_SUSTAINED = 80 * 1024 * 1024
SWAPOUT_ABORT = 20 * 1024 * 1024
FOOTPRINT_ABORT = 700 * 1024 * 1024
CANARY_ABORT = 3.0


class VMStatistics64(ctypes.Structure):
    _fields_ = [
        ("free_count", c_uint),
        ("active_count", c_uint),
        ("inactive_count", c_uint),
        ("wire_count", c_uint),
        ("zero_fill_count", c_uint64),
        ("reactivations", c_uint64),
        ("pageins", c_uint64),
        ("pageouts", c_uint64),
        ("faults", c_uint64),
        ("cow_faults", c_uint64),
        ("lookups", c_uint64),
        ("hits", c_uint64),
        ("purges", c_uint64),
        ("purgeable_count", c_uint),
        ("speculative_count", c_uint),
        ("decompressions", c_uint64),
        ("compressions", c_uint64),
        ("swapins", c_uint64),
        ("swapouts", c_uint64),
        ("compressor_page_count", c_uint),
        ("throttled_count", c_uint),
        ("external_page_count", c_uint),
        ("internal_page_count", c_uint),
        ("total_uncompressed_pages_in_compressor", c_uint64),
    ]


class SwapUsage(ctypes.Structure):
    _fields_ = [
        ("total", c_uint64),
        ("avail", c_uint64),
        ("used", c_uint64),
        ("pagesize", c_uint32),
        ("encrypted", c_int),
    ]


@dataclass
class Sample:
    t: float
    phase: str
    cpu: float | None
    load1: float
    load5: float
    load15: float
    used_bytes: int
    app_bytes: int
    wired_bytes: int
    compressed_bytes: int
    pressure: int
    compress_bps: float | None
    swapout_bps: float | None
    swap_used: int
    swap_total: int
    footprint: int
    self_cpu: float | None
    cpu_canary_s: float
    mem_canary_s: float
    cpu_ratio: float | None
    mem_ratio: float | None
    note: str = ""


class Sampler:
    def __init__(self) -> None:
        self._ticks: list[tuple[int, int, int, int]] | None = None
        self._vm: VMStatistics64 | None = None
        self._t: float | None = None
        self._self_cpu_ns: int | None = None

    def read(self, phase: str, cpu_canary_s: float, mem_canary_s: float) -> Sample:
        now = time.perf_counter()
        ticks = _cpu_ticks()
        vm = _vm_statistics()
        cpu = None
        compress_bps = None
        swapout_bps = None
        if self._ticks is not None and ticks is not None and len(self._ticks) == len(ticks):
            cpu = _cpu_util(self._ticks, ticks)
        if self._vm is not None and self._t is not None and now > self._t:
            dt = now - self._t
            # A resample a few milliseconds later turns one burst into a huge rate.
            if dt >= 0.05:
                compress_bps = (vm.compressions - self._vm.compressions) * PAGE / dt
                swapout_bps = (vm.swapouts - self._vm.swapouts) * PAGE / dt
        previous_t = self._t
        self._ticks, self._vm, self._t = ticks, vm, now
        one, five, fifteen = _load()
        app = max(0, vm.internal_page_count - vm.purgeable_count) * PAGE
        wired = vm.wire_count * PAGE
        compressed = vm.compressor_page_count * PAGE
        swap_used, swap_total = _swap()
        self_ns = _self_cpu_ns()
        self_cpu = None
        if self._self_cpu_ns is not None and previous_t is not None and now > previous_t:
            self_cpu = (self_ns - self._self_cpu_ns) / 1e9 / (now - previous_t)
        self._self_cpu_ns = self_ns
        return Sample(
            t=now,
            phase=phase,
            cpu=cpu,
            load1=one,
            load5=five,
            load15=fifteen,
            used_bytes=app + wired + compressed,
            app_bytes=app,
            wired_bytes=wired,
            compressed_bytes=compressed,
            pressure=_pressure(),
            compress_bps=compress_bps,
            swapout_bps=swapout_bps,
            swap_used=swap_used,
            swap_total=swap_total,
            footprint=_footprint(),
            self_cpu=self_cpu,
            cpu_canary_s=cpu_canary_s,
            mem_canary_s=mem_canary_s,
            cpu_ratio=None,
            mem_ratio=None,
        )


def check_sampler() -> str | None:
    """Return an error string if the Mach counters disagree with vm_stat.

    The free list moves between the two calls. Compressor occupancy does not,
    so that is the field the check uses.
    """
    ours = _vm_statistics().compressor_page_count
    text = subprocess.check_output(["vm_stat"], text=True)
    reported = None
    for line in text.splitlines():
        if line.startswith("Pages occupied by compressor:"):
            reported = int(line.split(":")[1].strip().rstrip("."))
    if reported is None:
        return "vm_stat did not report compressor pages"
    if abs(ours - reported) > max(100, reported // 50):
        return f"compressor pages disagree: sampler {ours}, vm_stat {reported}"
    return None


def thermal_text() -> str:
    try:
        out = subprocess.check_output(["pmset", "-g", "therm"], text=True, timeout=2)
    except (subprocess.SubprocessError, OSError) as exc:
        return f"pmset failed: {exc}"
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    return " | ".join(lines)


def abort_reason(sample: Sample, *, ratios: bool) -> str | None:
    if sample.pressure >= PRESSURE_ABORT:
        return f"memory pressure {sample.pressure}"
    if sample.compress_bps is not None and sample.compress_bps > COMPRESS_ABORT:
        return f"compressing {sample.compress_bps / 1e6:.0f} MB/s"
    if sample.swapout_bps is not None and sample.swapout_bps > SWAPOUT_ABORT:
        return f"swapping out {sample.swapout_bps / 1e6:.0f} MB/s"
    if sample.footprint > FOOTPRINT_ABORT:
        return f"footprint {sample.footprint / 1e6:.0f} MB"
    if ratios and sample.cpu_ratio is not None and sample.cpu_ratio > CANARY_ABORT:
        return f"cpu canary {sample.cpu_ratio:.1f}x"
    if ratios and sample.mem_ratio is not None and sample.mem_ratio > CANARY_ABORT:
        return f"memory canary {sample.mem_ratio:.1f}x"
    return None


def _vm_statistics() -> VMStatistics64:
    stats = VMStatistics64()
    count = c_uint(ctypes.sizeof(stats) // 4)
    rc = _libc.host_statistics64(
        _libc.mach_host_self(),
        HOST_VM_INFO64,
        ctypes.cast(byref(stats), POINTER(c_int32)),
        byref(count),
    )
    if rc != 0:
        raise OSError(f"host_statistics64 returned {rc}")
    return stats


def _cpu_ticks() -> list[tuple[int, int, int, int]] | None:
    ncpu = c_uint()
    info = POINTER(c_int32)()
    info_count = c_uint()
    rc = _libc.host_processor_info(
        _libc.mach_host_self(),
        PROCESSOR_CPU_LOAD_INFO,
        byref(ncpu),
        byref(info),
        byref(info_count),
    )
    if rc != 0 or ncpu.value == 0:
        return None
    raw = ctypes.cast(info, POINTER(c_uint32))
    ticks = []
    for index in range(ncpu.value):
        base = index * 4
        ticks.append((raw[base], raw[base + 1], raw[base + 2], raw[base + 3]))
    _libc.vm_deallocate(
        _libc.mach_task_self(),
        ctypes.cast(info, c_void_p).value or 0,
        info_count.value * 4,
    )
    return ticks


def _cpu_util(
    old: list[tuple[int, int, int, int]],
    new: list[tuple[int, int, int, int]],
) -> float:
    busy = idle = 0
    for before, after in zip(old, new):
        user = _delta(after[0], before[0])
        system = _delta(after[1], before[1])
        nice = _delta(after[3], before[3])
        gap = _delta(after[2], before[2])
        busy += user + system + nice
        idle += gap
    total = busy + idle
    return busy / total if total else 0.0


def _delta(new: int, old: int) -> int:
    return (new - old) & 0xFFFFFFFF


def _load() -> tuple[float, float, float]:
    values = (c_double * 3)()
    if _libc.getloadavg(values, 3) != 3:
        return (0.0, 0.0, 0.0)
    return (values[0], values[1], values[2])


def _pressure() -> int:
    value = c_int()
    size = c_size_t(ctypes.sizeof(value))
    name = ctypes.create_string_buffer(b"kern.memorystatus_vm_pressure_level")
    rc = _libc.sysctlbyname(name, byref(value), byref(size), None, 0)
    if rc != 0:
        return -1
    return int(value.value)


def _swap() -> tuple[int, int]:
    usage = SwapUsage()
    size = c_size_t(ctypes.sizeof(usage))
    name = ctypes.create_string_buffer(b"vm.swapusage")
    rc = _libc.sysctlbyname(name, byref(usage), byref(size), None, 0)
    if rc != 0:
        return (0, 0)
    return (int(usage.used), int(usage.total))


def _footprint() -> int:
    return int(_rusage()[2])


def _self_cpu_ns() -> int:
    user, system, _ = _rusage()
    return user + system


def _rusage() -> tuple[int, int, int]:
    # rusage_info_v4 starts with a 16-byte uuid, then user time, system time,
    # and ri_phys_footprint is the same word v0 exposed at index 9.
    raw = (ctypes.c_uint64 * 48)()
    if _libc.proc_pid_rusage(os.getpid(), 4, byref(raw)) != 0:
        return (0, 0, 0)
    return (int(raw[2]), int(raw[3]), int(raw[9]))
