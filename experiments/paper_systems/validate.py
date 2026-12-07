"""E0: are the policy's zero-root sensors measuring what we say they measure? (No model is loaded.)

  power   For each load level (idle; 1, 4 and 10 CPU spin threads; a GPU GEMM loop; GPU + 4 threads), held for
          --hold s, it records SMC PSTR (what the policy reads) alongside the battery controller's own
          PowerTelemetryData.SystemLoad. These are independent power meters on the same machine.
  bw      Copies a known number of bytes on the CPU (1, 2 and 4 threads) and on the GPU (MLX), and compares the
          achieved GB/s with the IOReport PMP 'DCS BW' estimate the sensors report.
  cost    Wall-time cost of one SensorMonitor.sample() call.

Writes results/validate_<ts>.json and prints a summary.
"""

from __future__ import annotations

import json
import os
import re
import statistics as st
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from core.monitor import SensorMonitor  # noqa: E402

HOLD = float(os.environ.get("HOLD", "20"))


def system_load_w():
    out = subprocess.run(["ioreg", "-rn", "AppleSmartBattery"], capture_output=True, text=True).stdout
    m = re.search(r'"SystemLoad"=(\d+)', out)
    return int(m.group(1)) / 1000 if m else None


def spin_threads(n, stop):
    def f():
        x = 0
        while not stop.is_set():
            for i in range(10000):
                x += i * i
    # Python threads share the GIL; use processes for true parallel spin.
    return [subprocess.Popen([sys.executable, "-c", "import time\nwhile True:\n  sum(i*i for i in range(100000))"])
            for _ in range(n)]


def gpu_loop(stop):
    import mlx.core as mx

    a = mx.random.normal((4096, 4096)).astype(mx.float16)
    b = mx.random.normal((4096, 4096)).astype(mx.float16)
    while not stop.is_set():
        mx.eval(a @ b)


def power(mon):
    levels = [("idle", 0, False), ("cpu1", 1, False), ("cpu4", 4, False), ("cpu10", 10, False),
              ("gpu", 0, True), ("gpu+cpu4", 4, True), ("idle_end", 0, False)]
    res = []
    for name, ncpu, gpu in levels:
        stop = threading.Event()
        procs = spin_threads(ncpu, stop) if ncpu else []
        th = threading.Thread(target=gpu_loop, args=(stop,), daemon=True) if gpu else None
        if th:
            th.start()
        time.sleep(3.0)  # settle
        pstr, load, t_end = [], [], time.time() + HOLD
        while time.time() < t_end:
            s = mon.sample()
            pstr.append(s.system_power_w)
            l = system_load_w()
            if l is not None:
                load.append(l)
            time.sleep(0.5)
        stop.set()
        for p in procs:
            p.kill()
        if th:
            th.join()
        r = dict(level=name, pstr_w=st.fmean(pstr), load_w=st.fmean(load), pstr_sd=st.pstdev(pstr), n=len(pstr))
        print(r, flush=True)
        res.append(r)
        time.sleep(3.0)
    return res


def bandwidth(mon):
    import numpy as np

    res = []
    for nthr in (1, 2, 4):
        arrs = [(np.ones(16 << 20), np.empty(16 << 20)) for _ in range(nthr)]  # 128 MB each
        moved = [0] * nthr
        stop = threading.Event()

        def w(i):
            a, b = arrs[i]
            while not stop.is_set():
                np.copyto(b, a)
                moved[i] += 2 * a.nbytes

        ths = [threading.Thread(target=w, args=(i,)) for i in range(nthr)]
        for t in ths:
            t.start()
        time.sleep(1.0)
        mon.sample()
        m0, t0 = sum(moved), time.perf_counter()
        bw = []
        for _ in range(int(HOLD / 0.5)):
            time.sleep(0.5)
            bw.append(mon.sample())
        achieved = (sum(moved) - m0) / (time.perf_counter() - t0) / 1e9
        stop.set()
        for t in ths:
            t.join()
        r = dict(kind=f"cpu_copy_{nthr}t", achieved_gbs=achieved,
                 dcs_total=st.fmean(s.mem_bw_gbps for s in bw), dcs_cpu=st.fmean(s.cpu_bw_gbps for s in bw),
                 dcs_gpu=st.fmean(s.gpu_bw_gbps for s in bw))
        print(r, flush=True)
        res.append(r)
        time.sleep(2)
    import mlx.core as mx

    a = mx.ones((256 << 20) // 2, dtype=mx.float16)  # 256 MB
    mx.eval(a)
    stop = threading.Event()
    moved = [0]

    def g():
        while not stop.is_set():
            b = a + 1  # reads 256 MB, writes 256 MB
            mx.eval(b)
            moved[0] += 2 * a.nbytes

    th = threading.Thread(target=g)
    th.start()
    time.sleep(1.0)
    mon.sample()
    m0, t0 = moved[0], time.perf_counter()
    bw = []
    for _ in range(int(HOLD / 0.5)):
        time.sleep(0.5)
        bw.append(mon.sample())
    achieved = (moved[0] - m0) / (time.perf_counter() - t0) / 1e9
    stop.set()
    th.join()
    r = dict(kind="gpu_copy", achieved_gbs=achieved, dcs_total=st.fmean(s.mem_bw_gbps for s in bw),
             dcs_cpu=st.fmean(s.cpu_bw_gbps for s in bw), dcs_gpu=st.fmean(s.gpu_bw_gbps for s in bw))
    print(r, flush=True)
    res.append(r)
    return res


def cost(mon):
    ts = []
    for _ in range(200):
        t = time.perf_counter()
        mon.sample()
        ts.append((time.perf_counter() - t) * 1e3)
        time.sleep(0.05)
    ts.sort()
    r = dict(sample_ms_med=st.median(ts), sample_ms_p95=ts[int(0.95 * len(ts))], sample_ms_max=ts[-1])
    print(r, flush=True)
    return r


def main():
    mon = SensorMonitor()
    time.sleep(0.5)
    mon.sample()
    out = dict(ts=time.time(), cost=cost(mon), bandwidth=bandwidth(mon), power=power(mon))
    p = Path(__file__).parent / "results" / f"validate_{int(time.time())}.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
