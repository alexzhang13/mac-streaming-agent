"""Foreground workloads for the paper's laptop-systems experiments (one OS process each).

Each workload stands in for something a user does while the agent runs in the background, and reports a
metric the user would notice. Every record is one JSON line on stdout.

  build   Compiles SQLite (the 9 MB amalgamation) with clang -O2, `--jobs` files at a time, as in
          `make -j`. Metric: wall seconds per build.
  frames  A 60 Hz GPU renderer. Each frame blurs and composites a 1920x1080 RGBA fp16 image on the GPU,
          and frames are scheduled on a fixed 16.67 ms clock. Metric: frame time and missed deadlines.
          A missed deadline is a dropped frame, which the user sees as stutter.
  stream  STREAM-style triad (a = b + s*c) over 4 threads x 3 x 64 MB float32 arrays. Metric: GB/s of
          memory traffic, i.e. how much memory bandwidth is left for the user's apps.
  ui      A user-interactive QoS thread that wakes every 8.33 ms (a 120 Hz display) and does ~1 ms of work.
          Metric: wake-up lateness, i.e. input and scroll responsiveness.
  launch  Allocates and touches `--mb` of incompressible memory in 256 MB steps, then frees it, like opening
          a heavy app. Metric: seconds to allocate. This slows down when the system must compress or swap.

Runs until --duration seconds pass or until SIGTERM.
"""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import os
import signal
import subprocess
import sys
import threading
import time

_STOP = threading.Event()


def _sig(*_):
    _STOP.set()


signal.signal(signal.SIGTERM, _sig)
signal.signal(signal.SIGINT, _sig)

_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_libc.pthread_set_qos_class_self_np.argtypes = [ctypes.c_uint32, ctypes.c_int]
QOS_USER_INTERACTIVE = 0x21
T0 = time.perf_counter()


def emit(**kw) -> None:
    kw["t"] = round(time.perf_counter() - T0, 4)
    kw["wall"] = time.time()
    print(json.dumps(kw), flush=True)


def run_build(duration: float, src: str, jobs: int) -> None:
    deadline = T0 + duration
    while not _STOP.is_set() and time.perf_counter() < deadline:
        t0 = time.perf_counter()
        procs = [subprocess.Popen(["clang", "-O2", "-w", "-c", src, "-o", "/dev/null"]) for _ in range(jobs)]
        for p in procs:
            while p.poll() is None:
                if _STOP.is_set():
                    p.terminate()
                time.sleep(0.02)
        if _STOP.is_set():
            break
        emit(workload="build", build_s=time.perf_counter() - t0, jobs=jobs)


def run_frames(duration: float, hz: float = 60.0) -> None:
    import mlx.core as mx

    mx.set_cache_limit(128 << 20)
    img = mx.random.uniform(shape=(1080, 1920, 4)).astype(mx.float16)
    overlay = mx.random.uniform(shape=(1080, 1920, 4)).astype(mx.float16)
    mx.eval(img, overlay)

    def frame(x):
        # 5-tap separable blur (x then y) + alpha composite + tone map: a bandwidth-heavy "render pass".
        h = (x[:, :-4] + 2 * x[:, 1:-3] + 3 * x[:, 2:-2] + 2 * x[:, 3:-1] + x[:, 4:]) / 9
        v = (h[:-4] + 2 * h[1:-3] + 3 * h[2:-2] + 2 * h[3:-1] + h[4:]) / 9
        a = overlay[2:-2, 2:-2, 3:4]
        out = v * (1 - a) + overlay[2:-2, 2:-2] * a
        return mx.tanh(out * 1.2)

    for _ in range(10):  # warm up the kernels
        mx.eval(frame(img))
    period = 1.0 / hz
    start = time.perf_counter()
    k = 0
    deadline = T0 + duration
    while not _STOP.is_set() and time.perf_counter() < deadline:
        target = start + k * period
        now = time.perf_counter()
        if now < target:
            time.sleep(target - now)
        t0 = time.perf_counter()
        y = frame(img)
        mx.eval(y)
        t1 = time.perf_counter()
        # Frame k must be on screen by the next vsync (target + period).
        missed = t1 > target + period
        # If we are more than one period late, the skipped vsyncs are dropped frames too.
        skipped = max(0, int((t1 - (target + period)) // period))
        emit(workload="frames", frame_ms=(t1 - t0) * 1e3, late_ms=max(0.0, (t1 - target - period) * 1e3),
             missed=bool(missed), skipped=skipped)
        k = max(k + 1, int((t1 - start) // period) + 1) if missed else k + 1


def run_stream(duration: float, threads: int = 4, mb: int = 64, report_s: float = 0.5) -> None:
    import numpy as np

    n = mb * 1024 * 1024 // 4
    moved = [0] * threads

    def worker(i: int) -> None:
        a = np.zeros(n, dtype=np.float32)
        b = np.ones(n, dtype=np.float32)
        c = np.full(n, 2.0, dtype=np.float32)
        while not _STOP.is_set():
            np.multiply(c, 1.0001, out=a)
            np.add(a, b, out=a)  # triad in two passes: reads b, c, a; writes a twice
            moved[i] += 5 * n * 4

    ths = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(threads)]
    for th in ths:
        th.start()
    deadline = T0 + duration
    last, last_t = 0, time.perf_counter()
    while not _STOP.is_set() and time.perf_counter() < deadline:
        time.sleep(report_s)
        tot, now = sum(moved), time.perf_counter()
        emit(workload="stream", gb_s=(tot - last) / (now - last_t) / 1e9)
        last, last_t = tot, now
    _STOP.set()


def run_ui(duration: float, hz: float = 120.0) -> None:
    _libc.pthread_set_qos_class_self_np(QOS_USER_INTERACTIVE, 0)
    period = 1.0 / hz
    start = time.perf_counter()
    k = 1
    deadline = T0 + duration
    buf = bytearray(os.urandom(1 << 16))
    lats: list[float] = []
    while not _STOP.is_set() and time.perf_counter() < deadline:
        target = start + k * period
        now = time.perf_counter()
        if target > now:
            time.sleep(target - now)
        woke = time.perf_counter()
        s = 0
        for i in range(0, len(buf), 64):  # ~1 ms of "layout" work
            s += buf[i]
        done = time.perf_counter()
        lats.append((done - target) * 1e3)
        k += 1
        if len(lats) >= 60:  # report every ~0.5 s
            lats.sort()
            emit(workload="ui", p50_ms=lats[len(lats) // 2], p99_ms=lats[int(len(lats) * 0.99) - 1],
                 max_ms=lats[-1], over_frame=sum(x > period * 1e3 for x in lats) / len(lats),
                 wake_late_ms=(woke - target) * 1e3, lats=[round(x, 3) for x in lats])
            lats = []


def run_launch(duration: float, mb: int, hold_s: float) -> None:
    import numpy as np

    rng = np.random.default_rng(0)
    deadline = T0 + duration
    while not _STOP.is_set() and time.perf_counter() < deadline:
        t0 = time.perf_counter()
        blocks = []
        for _ in range(mb // 256):
            if _STOP.is_set():
                break
            blk = np.empty(256 * 1024 * 1024 // 8, dtype=np.uint64)
            blk[:] = rng.integers(0, 2**63, size=blk.size, dtype=np.uint64)  # incompressible, dirty
            blocks.append(blk)
        alloc_s = time.perf_counter() - t0
        emit(workload="launch", alloc_s=alloc_s, mb=len(blocks) * 256)
        end_hold = time.perf_counter() + hold_s
        while not _STOP.is_set() and time.perf_counter() < end_hold:
            time.sleep(0.05)
        del blocks
        time.sleep(1.0)


def _screen_locked() -> bool | None:
    try:
        out = subprocess.run(["ioreg", "-n", "Root", "-d1", "-a"], capture_output=True, text=True, timeout=5).stdout
        i = out.find("CGSSessionScreenIsLocked")
        return None if i < 0 else out[i:i + 80].find("<true/>") >= 0
    except Exception:
        return None


def run_webgl(duration: float, iters: int) -> None:
    """Real-app GPU foreground: Safari renders a WebGL2 scene (WebKit -> Metal) and posts its requestAnimationFrame
    intervals here. A frame interval above 1.5 vsync periods (25 ms at 60 Hz) means at least one dropped frame."""
    import http.server
    import threading

    page = (Path(__file__).parent / "web" / "render.html").read_bytes()
    seg = str(os.getpid())
    stop_at = time.perf_counter() + duration

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(page)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            dts = body.get("dt", [])
            if dts and time.perf_counter() < stop_at:
                emit(workload="webgl", n=len(dts), dropped=sum(int(d // (1000 / 60) - 1) for d in dts if d > 25.0),
                     missed=sum(d > 25.0 for d in dts), p50_ms=sorted(dts)[len(dts) // 2], max_ms=max(dts),
                     hidden=body.get("hidden"), dt=dts)
            done = _STOP.is_set() or time.perf_counter() >= stop_at
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"stop" if done else b"ok")

    def watch_lock():  # a locked screen throttles Safari's rAF to ~30 Hz: record it so such blocks can be dropped
        while not _STOP.is_set() and time.perf_counter() < stop_at:
            emit(workload="webgl", event="screen", locked=_screen_locked())
            time.sleep(5.0)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    threading.Thread(target=watch_lock, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/?iter={iters}&seg={seg}"
    subprocess.run(["open", "-a", "Safari", url], check=False)
    while not _STOP.is_set() and time.perf_counter() < stop_at + 1.5:  # let the page receive "stop"
        time.sleep(0.1)
    srv.shutdown()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=["build", "frames", "stream", "ui", "launch", "idle", "webgl"])
    ap.add_argument("--iters", type=int, default=int(os.environ.get("WEBGL_ITERS", "48")))
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--src", default=os.environ.get("SQLITE_SRC", ""))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--mb", type=int, default=4096)
    ap.add_argument("--hold", type=float, default=5.0)
    a = ap.parse_args()
    emit(workload=a.workload, event="start", pid=os.getpid())
    if a.workload == "build":
        if not a.src:
            sys.exit("build needs --src or SQLITE_SRC pointing at sqlite3.c")
        run_build(a.duration, a.src, a.jobs)
    elif a.workload == "frames":
        run_frames(a.duration)
    elif a.workload == "stream":
        run_stream(a.duration, threads=int(os.environ.get("STREAM_THREADS", "4")))  # E10: STREAM_THREADS=1
    elif a.workload == "ui":
        run_ui(a.duration)
    elif a.workload == "webgl":
        run_webgl(a.duration, a.iters)
    elif a.workload == "launch":
        run_launch(a.duration, a.mb, a.hold)
    else:
        _STOP.wait(a.duration)
    emit(workload=a.workload, event="end")


if __name__ == "__main__":
    main()
