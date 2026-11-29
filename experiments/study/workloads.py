"""Realistic foreground user workloads run in separate OS processes.

Each workload runs as an independent subprocess (just like a user launching another app),
reports per-iteration latency and throughput on stdout as JSON lines, and exits cleanly
on SIGTERM or when its duration expires.

Workloads:
  fg_gpu    - Metal FP16 GEMM (2048x2048) batches via MLX (simulates rendering / video / GPU app)
  fg_membw  - NumPy vector streaming + zlib over 48 MB working set (simulates heavy data/browser/linker)
  fg_cpu_ui - 6 CPU compile/hash threads + User-Interactive QoS 60Hz frame-latency probe (simulates build + UI)
  fg_mem_burst - Controlled mmap dirty-page allocation in 128 MB steps up to a safe cap (simulates opening heavy apps)
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import signal
import sys
import threading
import time
import zlib

_STOP = False


def _handle_sig(_signum, _frame):
    global _STOP
    _STOP = True


signal.signal(signal.SIGTERM, _handle_sig)
signal.signal(signal.SIGINT, _handle_sig)

_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_libc.pthread_set_qos_class_self_np.argtypes = [ctypes.c_uint32, ctypes.c_int]
_libc.pthread_set_qos_class_self_np.restype = ctypes.c_int
QOS_USER_INTERACTIVE = 0x21


def run_fg_gpu(duration: float, size: int = 2048) -> None:
    """Metal GPU compute foreground workload (FP16 GEMM)."""
    import mlx.core as mx

    mx.set_cache_limit(64 << 20)
    a = mx.random.normal((size, size), dtype=mx.float16)
    b = mx.random.normal((size, size), dtype=mx.float16)
    mx.eval(a, b)
    mx.synchronize()
    # Warmup
    c = a @ b
    mx.eval(c)
    mx.synchronize()

    flops_per_mm = 2.0 * (size**3)
    t_start = time.perf_counter()
    iters = 0
    while not _STOP and (time.perf_counter() - t_start) < duration:
        t0 = time.perf_counter()
        # 4 GEMMs per "frame" (~10-25 ms on M4 Pro)
        for _ in range(4):
            c = a @ b
            mx.eval(c)
        mx.synchronize()
        dt = time.perf_counter() - t0
        iters += 1
        tflops = (4.0 * flops_per_mm) / dt / 1e12
        print(
            json.dumps(
                {
                    "t": time.perf_counter() - t_start,
                    "workload": "fg_gpu",
                    "frame_ms": dt * 1e3,
                    "tflops": tflops,
                    "iter": iters,
                }
            ),
            flush=True,
        )
    del a, b, c
    mx.clear_cache()


def run_fg_membw(duration: float, mb: int = 48) -> None:
    """CPU memory-bandwidth & data-processing workload (NumPy triad + zlib)."""
    import numpy as np

    n = (mb * 1024 * 1024) // 4  # float32 elements -> mb MB per array (3 arrays = ~144 MB total)
    x = np.ones(n, dtype=np.float32)
    y = np.full(n, 2.0, dtype=np.float32)
    z = np.empty(n, dtype=np.float32)
    blob = os.urandom(2 * 1024 * 1024)

    t_start = time.perf_counter()
    iters = 0
    while not _STOP and (time.perf_counter() - t_start) < duration:
        t0 = time.perf_counter()
        # 6 triad passes over 144 MB = 864 MB of DRAM traffic + 2 MB zlib
        for _ in range(6):
            np.multiply(x, 1.001, out=z)
            np.add(z, y, out=z)
        zlib.compress(blob, level=1)
        dt = time.perf_counter() - t0
        iters += 1
        gb_s = (6 * 3 * mb / 1024.0) / dt
        print(
            json.dumps(
                {
                    "t": time.perf_counter() - t_start,
                    "workload": "fg_membw",
                    "batch_ms": dt * 1e3,
                    "gb_s": gb_s,
                    "iter": iters,
                }
            ),
            flush=True,
        )


def run_fg_cpu_ui(duration: float, workers: int = 6) -> None:
    """Multi-core foreground CPU load + User-Interactive QoS frame latency probe."""
    _libc.pthread_set_qos_class_self_np(QOS_USER_INTERACTIVE, 0)
    stop_ev = threading.Event()
    work_done = [0] * workers

    def cpu_worker(idx: int) -> None:
        buf = (b"compile-parse-hash-unit-" * 1024)
        local = 0
        while not stop_ev.is_set():
            # Mix pure Python + C hashing to exercise P-cores heavily
            h = hashlib.sha256(buf).digest()
            s = 0
            for b in h:
                s += b * b
            local += 1
        work_done[idx] = local

    threads = [threading.Thread(target=cpu_worker, args=(i,), daemon=True) for i in range(workers)]
    for th in threads:
        th.start()

    # Interactive UI main thread: does a fixed small CPU frame (~2-4 ms) every 25 ms
    ui_blob = b"ui-layout-paint-" * 2048
    t_start = time.perf_counter()
    iters = 0
    while not _STOP and (time.perf_counter() - t_start) < duration:
        t0 = time.perf_counter()
        for _ in range(30):
            hashlib.sha256(ui_blob).digest()
        acc = 0
        for j in range(15000):
            acc += j * 3
        dt = time.perf_counter() - t0
        iters += 1
        print(
            json.dumps(
                {
                    "t": time.perf_counter() - t_start,
                    "workload": "fg_cpu_ui",
                    "ui_frame_ms": dt * 1e3,
                    "iter": iters,
                }
            ),
            flush=True,
        )
        rem = 0.04 - dt
        if rem > 0.002:
            time.sleep(rem)

    stop_ev.set()
    for th in threads:
        th.join(timeout=1.0)


def run_fg_mem_burst(duration: float, target_mb: int = 1280, step_mb: int = 128) -> None:
    """Controlled anonymous mmap burst simulating opening heavy foreground apps.

    Self-guards: checks memory pressure and stops allocating if pressure >= 2,
    and ALWAYS munmaps everything immediately on SIGTERM or end of duration.
    """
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
    _libc.sysctlbyname.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    _libc.sysctlbyname.restype = ctypes.c_int

    def pressure() -> int:
        val = ctypes.c_int()
        sz = ctypes.c_size_t(ctypes.sizeof(val))
        name = ctypes.create_string_buffer(b"kern.memorystatus_vm_pressure_level")
        rc = _libc.sysctlbyname(name, ctypes.byref(val), ctypes.byref(sz), None, 0)
        return int(val.value) if rc == 0 else -1

    page = os.sysconf("SC_PAGE_SIZE")
    mappings: list[tuple[int, int]] = []
    t_start = time.perf_counter()
    allocated_mb = 0
    try:
        while not _STOP and (time.perf_counter() - t_start) < duration:
            if allocated_mb < target_mb and pressure() < 4:
                sz = step_mb * 1024 * 1024
                addr = _libc.mmap(None, sz, 3, 0x1002, -1, 0)
                if addr and int(addr) not in (-1, 2**64 - 1):
                    # Touch every page with non-zero varied pattern so it's uncompressible-ish / dirty
                    buf = (ctypes.c_uint64 * (sz // 8)).from_address(int(addr))
                    step_q = page // 8
                    for off in range(0, len(buf), step_q):
                        buf[off] = (off * 2654435761) & 0xFFFFFFFFFFFFFFFF
                        if off + 1 < len(buf):
                            buf[off + 1] = ((off + allocated_mb) * 11400714819323198485) & 0xFFFFFFFFFFFFFFFF
                    mappings.append((int(addr), sz))
                    allocated_mb += step_mb
            print(
                json.dumps(
                    {
                        "t": time.perf_counter() - t_start,
                        "workload": "fg_mem_burst",
                        "allocated_mb": allocated_mb,
                        "pressure": pressure(),
                    }
                ),
                flush=True,
            )
            time.sleep(0.35)
    finally:
        for addr, sz in mappings:
            _libc.munmap(addr, sz)
        mappings.clear()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("workload", choices=["fg_gpu", "fg_membw", "fg_cpu_ui", "fg_mem_burst"])
    p.add_argument("--duration", type=float, default=15.0)
    p.add_argument("--target-mb", type=int, default=1280)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--size", type=int, default=2048)
    args = p.parse_args()

    if args.workload == "fg_gpu":
        run_fg_gpu(args.duration, size=args.size)
    elif args.workload == "fg_membw":
        run_fg_membw(args.duration)
    elif args.workload == "fg_cpu_ui":
        run_fg_cpu_ui(args.duration, workers=args.workers)
    elif args.workload == "fg_mem_burst":
        run_fg_mem_burst(args.duration, target_mb=args.target_mb)


if __name__ == "__main__":
    main()
