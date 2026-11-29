"""Empirical baseline benchmark of llama.cpp (1.1.0) and Ollama (0.40.19) on Apple M4 Pro.

Runs strictly sequentially (never overlapping two 4B models in RAM), measuring:
  - Prompt prefill speed (pp128, pp512) & decode speed at short (0/128) and 8K (d=8192) context
  - Peak OS dirty footprint (`ri_phys_footprint` via proc_pid_rusage) AND peak resident RSS
  - Cold load time
  - Live SensorMonitor GPU/thermal/memory state before and after

Saves results -> experiments/metal_kernels/results/baselines_llamacpp_ollama.json
"""

from __future__ import annotations

import ctypes
import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

GGUF_PATH = "/Users/alzhang/.cache/huggingface/hub/models--unsloth--Qwen3.5-4B-GGUF/snapshots/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf"
OUT_PATH = Path("experiments/metal_kernels/results/baselines_llamacpp_ollama.json")

# ctypes wrapper for macOS proc_pid_rusage(pid, RUSAGE_INFO_V4) -> ri_phys_footprint & ri_resident_size
_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")


class _RUsageInfoV4(ctypes.Structure):
    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
        ("ri_child_user_time", ctypes.c_uint64),
        ("ri_child_system_time", ctypes.c_uint64),
        ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_child_interrupt_wkups", ctypes.c_uint64),
        ("ri_child_pageins", ctypes.c_uint64),
        ("ri_child_elapsed_abstime", ctypes.c_uint64),
        ("ri_diskio_bytesread", ctypes.c_uint64),
        ("ri_diskio_byteswritten", ctypes.c_uint64),
        ("ri_cpu_time_qos_default", ctypes.c_uint64),
        ("ri_cpu_time_qos_maintenance", ctypes.c_uint64),
        ("ri_cpu_time_qos_background", ctypes.c_uint64),
        ("ri_cpu_time_qos_utility", ctypes.c_uint64),
        ("ri_cpu_time_qos_legacy", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_initiated", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_interactive", ctypes.c_uint64),
        ("ri_billed_system_time", ctypes.c_uint64),
        ("ri_serviced_system_time", ctypes.c_uint64),
        ("ri_logical_writes", ctypes.c_uint64),
        ("ri_lifetime_max_phys_footprint", ctypes.c_uint64),
        ("ri_instructions", ctypes.c_uint64),
        ("ri_cycles", ctypes.c_uint64),
        ("ri_billed_energy", ctypes.c_uint64),
        ("ri_serviced_energy", ctypes.c_uint64),
        ("ri_interval_max_phys_footprint", ctypes.c_uint64),
        ("ri_runnable_time", ctypes.c_uint64),
    ]


def pid_mem_mb(pid: int) -> tuple[float, float, float]:
    """Return (phys_footprint_mb, resident_rss_mb, max_phys_footprint_mb) for a PID."""
    info = _RUsageInfoV4()
    if _libc.proc_pid_rusage(pid, 4, ctypes.byref(info)) != 0:
        return (0.0, 0.0, 0.0)
    mib = 1024 * 1024
    return (
        info.ri_phys_footprint / mib,
        info.ri_resident_size / mib,
        info.ri_lifetime_max_phys_footprint / mib,
    )


def sample_sensors() -> dict:
    from core.monitor.sensors import SensorMonitor
    m = SensorMonitor()
    m.sample()
    time.sleep(0.35)
    s = m.sample()
    return {
        "gpu_active_pct": s.gpu_active_pct,
        "gpu_power_w": s.gpu_power_w,
        "die_temp_c": s.die_temp_c,
        "mem_used_gib": s.mem_used_gib,
        "swap_used_gib": s.swap_used_gib,
        "pressure_level": s.pressure_level,
    }


def run_monitored_cmd(cmd: list[str], env: dict | None = None) -> tuple[str, str, float, float, float]:
    """Run cmd while polling its memory footprint every 50 ms; return (stdout, stderr, peak_phys, peak_rss, max_phys)."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    peak_phys = 0.0
    peak_rss = 0.0
    max_phys = 0.0
    while proc.poll() is None:
        p, r, mp = pid_mem_mb(proc.pid)
        if p > peak_phys: peak_phys = p
        if r > peak_rss: peak_rss = r
        if mp > max_phys: max_phys = mp
        time.sleep(0.05)
    out, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDERR:\n{err}")
    return out, err, peak_phys, peak_rss, max_phys


def wait_quiet_gpu(max_wait_s: float = 8.0) -> dict:
    t0 = time.perf_counter()
    s = sample_sensors()
    while (s.get("gpu_power_w") or 0.0) > 6.0 and (time.perf_counter() - t0) < max_wait_s:
        time.sleep(0.5)
        s = sample_sensors()
    return s


def bench_llamacpp() -> list[dict]:
    print("\n=== Benchmarking llama.cpp (llama-bench 1.1.0, Qwen3.5-4B-Q4_K_M.gguf) ===")
    cases = [
        ("llama.cpp (mmap, f16 KV) pp128+tg60 @ d=0",    ["-fa", "1", "-lm", "mmap", "-ctk", "f16",  "-ctv", "f16"],  128, 60, 0),
        ("llama.cpp (mmap, f16 KV) pp512 @ d=0",         ["-fa", "1", "-lm", "mmap", "-ctk", "f16",  "-ctv", "f16"],  512,  0, 0),
        ("llama.cpp (mmap, f16 KV) tg60 @ d=8192",       ["-fa", "1", "-lm", "mmap", "-ctk", "f16",  "-ctv", "f16"],    0, 60, 8192),
        ("llama.cpp (mmap, q8_0 KV) tg60 @ d=8192",      ["-fa", "1", "-lm", "mmap", "-ctk", "q8_0", "-ctv", "q8_0"],   0, 60, 8192),
        ("llama.cpp (resident, q8_0 KV) tg60 @ d=8192",  ["-fa", "1", "-lm", "none", "-ctk", "q8_0", "-ctv", "q8_0"],   0, 60, 8192),
    ]
    results = []
    for label, extra, pp, tg, d in cases:
        cmd = [
            "llama-bench",
            "-m", GGUF_PATH,
            "-ngl", "99",
            "-p", str(pp),
            "-n", str(tg),
            "-d", str(d),
            "-r", "3",
            "-o", "json",
            *extra,
        ]
        s_pre = wait_quiet_gpu()
        t0 = time.perf_counter()
        out, err, peak_phys, peak_rss, max_phys = run_monitored_cmd(cmd)
        wall_s = time.perf_counter() - t0
        rows = json.loads(out)
        rec = {
            "label": label,
            "cmd": " ".join(cmd),
            "wall_s": wall_s,
            "peak_phys_footprint_mb": max(peak_phys, max_phys),
            "peak_rss_mb": peak_rss,
            "pre_gpu_active_pct": s_pre["gpu_active_pct"],
            "pre_gpu_power_w": s_pre["gpu_power_w"],
            "pre_die_temp_c": s_pre["die_temp_c"],
            "rows": [
                {
                    "n_prompt": r.get("n_prompt"),
                    "n_gen": r.get("n_gen"),
                    "n_depth": r.get("n_depth"),
                    "avg_ts": r.get("avg_ts"),
                    "stddev_ts": r.get("stddev_ts"),
                    "avg_ns": r.get("avg_ns"),
                }
                for r in rows
            ],
        }
        results.append(rec)
        summary = ", ".join(
            f"{'pp'+str(r['n_prompt']) if r['n_prompt'] else 'tg'+str(r['n_gen'])}(d={r['n_depth']})={r['avg_ts']:.1f} tok/s"
            for r in rec["rows"]
        )
        print(f"  {label:46s} | {summary:42s} | phys={rec['peak_phys_footprint_mb']:6.1f} MiB | rss={peak_rss:6.1f} MiB | preW={s_pre['gpu_power_w']}")
    return results


def _ollama_post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:11434{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode())


def _sum_ollama_procs() -> tuple[float, float, int]:
    """Sum (phys_footprint_mb, rss_mb, proc_count) across all live ollama server + runner processes."""
    ps = subprocess.run(["pgrep", "-f", "ollama"], capture_output=True, text=True)
    pids = [int(x) for x in ps.stdout.split() if x.strip()]
    tot_p, tot_r, cnt = 0.0, 0.0, 0
    for pid in pids:
        if pid == os.getpid():
            continue
        p, r, mp = pid_mem_mb(pid)
        if p > 0 or r > 0:
            tot_p += p
            tot_r += r
            cnt += 1
    return tot_p, tot_r, cnt


def bench_ollama() -> list[dict]:
    print("\n=== Benchmarking Ollama (0.40.19, qwen3.5:4b) ===")
    # Build two prompts: short (~40 tok) and ~500 tok prompt to measure pp + tg at num_ctx=8192
    short_prompt = "Explain in three concise sentences why unified memory on Apple Silicon matters for local LLMs."
    filler = "Unified memory allows CPU and GPU to share one physical DRAM pool without PCIe copies. " * 32
    med_prompt = filler + "Summarize the key benefit in two sentences."

    configs = [
        ("Ollama default (f16 KV, num_ctx=8192)", {}),
        ("Ollama FA + q8_0 KV (num_ctx=8192)", {"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"}),
    ]
    results = []
    for label, extra_env in configs:
        env = os.environ.copy()
        env.update(extra_env)
        logf = open("/tmp/ollama_bench.log", "w")
        srv = subprocess.Popen(["ollama", "serve"], stdout=logf, stderr=logf, env=env)
        try:
            # Wait for API ready
            for _ in range(40):
                try:
                    urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1)
                    break
                except Exception:
                    time.sleep(0.25)

            s_pre = sample_sensors()
            # 1. Cold load + short gen (think=False so we measure clean decode tokens)
            r1 = _ollama_post("/api/generate", {
                "model": "qwen3.5:4b",
                "prompt": short_prompt,
                "stream": False,
                "think": False,
                "options": {"num_ctx": 8192, "num_predict": 60, "temperature": 0.0},
            })
            phys1, rss1, cnt1 = _sum_ollama_procs()

            # 2. Warm short decode (2nd call, model already loaded)
            r2 = _ollama_post("/api/generate", {
                "model": "qwen3.5:4b",
                "prompt": short_prompt,
                "stream": False,
                "think": False,
                "options": {"num_ctx": 8192, "num_predict": 60, "temperature": 0.0},
            })
            # 3. Medium (~500 tok) prefill + 60 tok decode
            r3 = _ollama_post("/api/generate", {
                "model": "qwen3.5:4b",
                "prompt": med_prompt,
                "stream": False,
                "think": False,
                "options": {"num_ctx": 8192, "num_predict": 60, "temperature": 0.0},
            })
            phys3, rss3, cnt3 = _sum_ollama_procs()

            def parse_run(r: dict) -> dict:
                pe = r.get("prompt_eval_count", 0)
                pd = r.get("prompt_eval_duration", 1) / 1e9
                ec = r.get("eval_count", 0)
                ed = r.get("eval_duration", 1) / 1e9
                return {
                    "load_ms": r.get("load_duration", 0) / 1e6,
                    "prompt_tokens": pe,
                    "prefill_tps": pe / pd if pd > 0 else 0.0,
                    "gen_tokens": ec,
                    "decode_tps": ec / ed if ed > 0 else 0.0,
                    "decode_ms_per_tok": (ed * 1000.0 / ec) if ec > 0 else 0.0,
                }

            p1, p2, p3 = parse_run(r1), parse_run(r2), parse_run(r3)
            rec = {
                "label": label,
                "env": extra_env,
                "pre_gpu_active_pct": s_pre["gpu_active_pct"],
                "pre_die_temp_c": s_pre["die_temp_c"],
                "cold_load_ms": p1["load_ms"],
                "warm_short": p2,
                "warm_med_prefill": p3,
                "total_phys_footprint_mb": max(phys1, phys3),
                "total_rss_mb": max(rss1, rss3),
                "ollama_proc_count": max(cnt1, cnt3),
            }
            results.append(rec)
            print(f"  {label:40s} | load={p1['load_ms']:6.0f} ms | pp({p3['prompt_tokens']})={p3['prefill_tps']:6.1f} tok/s | "
                  f"tg={p2['decode_tps']:5.1f} tok/s ({p2['decode_ms_per_tok']:.2f} ms) | "
                  f"phys={rec['total_phys_footprint_mb']:6.1f} MiB | rss={rec['total_rss_mb']:6.1f} MiB (procs={rec['ollama_proc_count']})")
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv.kill()
            subprocess.run(["pkill", "-f", "ollama"], capture_output=True)
            logf.close()
            time.sleep(1.0)
    return results


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Ensure no stray ollama processes are running
    subprocess.run(["pkill", "-f", "ollama"], capture_output=True)
    time.sleep(0.5)

    s_start = sample_sensors()
    print("=== System State Before llama.cpp / Ollama Baselines ===")
    print(json.dumps(s_start, indent=2))

    llama_res = bench_llamacpp()
    ollama_res = bench_ollama()
    s_end = sample_sensors()

    out = {
        "sensors_start": s_start,
        "sensors_end": s_end,
        "llamacpp": llama_res,
        "ollama": ollama_res,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved empirical baselines -> {OUT_PATH}")


if __name__ == "__main__":
    main()
