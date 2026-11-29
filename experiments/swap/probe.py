"""Cold-resume probe: what does loading the agent cost an app that has gone idle?

A helper process stands in for an app the user has left open. It holds some dirty
memory and stops touching it. The agent then loads Qwen3.5-4B and decodes. The probe
records where the agent's memory came from (file cache, the compressor, or the swap
file), whose memory was compressed (per process, from `top`), whether the helper's
was, and how long the helper takes to touch its memory again.

Usage, from the repo root:
    HF_HUB_OFFLINE=1 uv run python experiments/swap/probe.py
    uv run python experiments/swap/probe.py --no-model --helper-mb 64 --window 5

This loads a model (about 3.3 GB) and holds `--helper-mb` more. AGENTS.md: ask first.
A guard stops the run on critical pressure, swap growth, or memory used near the limit.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import mmap
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CHUNK = 8 << 20  # the helper is touched, and timed, in pieces of this size
MODEL_GIB = 3.4  # what the loaded agent is expected to take, for the check before starting
PROMPT = "Write a very long, detailed story about a lighthouse keeper. Do not stop."


# --- the helper: an idle app -------------------------------------------------


def _vm_info() -> dict[str, float]:
    """This process's resident, compressed, and footprint sizes in MB (TASK_VM_INFO)."""
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    libc.mach_task_self.restype = ctypes.c_uint
    buf, count = (ctypes.c_uint64 * 24)(), ctypes.c_uint(48)
    if libc.task_info(libc.mach_task_self(), 22, ctypes.byref(buf), ctypes.byref(count)) != 0:
        return {}
    return {"resident_mb": buf[2] / 2**20, "compressed_mb": buf[15] / 2**20, "footprint_mb": buf[18] / 2**20}


def helper() -> None:
    """Read commands on stdin, answer each with one JSON line."""
    import numpy as np

    mm = pages = None
    for line in sys.stdin:
        cmd, *args = line.split()
        out: dict = {}
        if cmd == "alloc":
            mm = mmap.mmap(-1, int(args[0]) << 20)
            words = np.frombuffer(mm, dtype=np.uint32)
            step = CHUNK // 4
            for i in range(0, words.size, step):  # counting integers: compressible, not empty
                words[i : i + step] = np.arange(i, min(i + step, words.size), dtype=np.uint32)
            pages = np.frombuffer(mm, dtype=np.uint8)[:: mmap.PAGESIZE]
        elif cmd == "touch":  # one byte of every page, timed per chunk
            per_chunk, times = CHUNK // mmap.PAGESIZE, []
            for i in range(0, pages.size, per_chunk):
                t = time.perf_counter()
                int(pages[i : i + per_chunk].sum())
                times.append((time.perf_counter() - t) * 1e3)
            out["chunk_ms"] = times
        elif cmd == "quit":
            break
        print(json.dumps({**out, **_vm_info()}), flush=True)


class Helper:
    def __init__(self) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, __file__, "--helper"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )

    def ask(self, command: str) -> dict:
        self.proc.stdin.write(command + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.stdin.write("quit\n")
            self.proc.stdin.close()
            self.proc.wait(timeout=5)


# --- who holds compressed memory ----------------------------------------------

_UNITS = {"B": 1 / 2**20, "K": 1 / 1024, "M": 1.0, "G": 1024.0}


def compressed_by_process() -> dict[int, tuple[str, float]]:
    """pid -> (command, MB of its memory in the compressor or swap), from one `top` sample."""
    text = subprocess.check_output(["top", "-l", "1", "-o", "cmprs", "-n", "400", "-stats", "pid,command,cmprs"], text=True)
    found = {}
    for line in text.splitlines():
        m = re.match(r"^(\d+)\s+(.*?)\s+(\d+)([BKMG])[+-]?\s*$", line)
        if m:
            found[int(m[1])] = (m[2].strip(), int(m[3]) * _UNITS[m[4]])
    return found


def biggest_changes(before: dict, after: dict, n: int = 8) -> list[dict]:
    deltas = [
        {"pid": pid, "command": name, "before_mb": round(before.get(pid, ("", 0.0))[1]), "after_mb": round(mb)}
        for pid, (name, mb) in after.items()
    ]
    deltas.sort(key=lambda d: d["after_mb"] - d["before_mb"], reverse=True)
    return [d for d in deltas[:n] if d["after_mb"] - d["before_mb"] > 0]


# --- the run -------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--helper", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--helper-mb", type=int, default=512)
    parser.add_argument("--window", type=float, default=60.0, help="seconds per phase")
    parser.add_argument("--no-model", action="store_true", help="dry run: every phase, no agent")
    args = parser.parse_args()
    if args.helper:
        return helper()

    sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "experiments" / "study")]
    from telemetry import SafetyGuard, SafetyLimits, SystemMonitor, write_csv

    monitor = SystemMonitor()
    guard = SafetyGuard(SafetyLimits(max_swap_growth_gib=1.0, max_agent_footprint_mb=4500.0))
    time.sleep(0.4)
    opening = monitor.sample("opening")
    planned = opening.mem_used_gib + args.helper_mb / 1024 + (0 if args.no_model else MODEL_GIB)
    if planned > 23.0:
        sys.exit(f"Not starting: memory used is {opening.mem_used_gib:.1f} GiB and this run would take it to {planned:.1f} GiB.")

    samples, phase, abort, done = [opening], ["start"], [], threading.Event()
    agent = {"llm": None, "decoding": threading.Event(), "tok_s": 0.0}

    def sample_loop() -> None:
        import mlx.core as mx

        last = (time.perf_counter(), 0)
        while not done.wait(0.3):
            llm = agent["llm"]
            now, seen = time.perf_counter(), len(llm.tokens) if llm else 0
            agent["tok_s"], last = max(0, seen - last[1]) / (now - last[0]), (now, seen)
            s = monitor.sample(
                phase[0],
                mlx_active_mb=mx.get_active_memory() / 1e6,
                mlx_cache_mb=mx.get_cache_memory() / 1e6,
                agent_tok_s=agent["tok_s"],
            )
            samples.append(s)
            if (trip := guard.check(s)) and not abort:
                abort.append(trip)
                agent["decoding"].clear()

    def decode_loop() -> None:
        while not done.is_set():
            if not agent["decoding"].wait(0.2):
                continue
            for _ in agent["llm"].reply(PROMPT, max_tokens=4000):
                if not agent["decoding"].is_set():
                    break

    def run(name: str, seconds: float, first: int | None = None) -> dict:
        """Hold a phase and return what the VM counters did over it, in MB.

        `first` is the index of the phase's first sample, when the phase began before this call.
        """
        phase[0], first = name, len(samples) if first is None else first
        end = time.monotonic() + seconds
        while time.monotonic() < end and not abort:
            time.sleep(0.1)
        rows = samples[first:] or samples[-1:]
        mb = lambda col: sum((getattr(a, col) or 0) * (a.t - b.t) for a, b in zip(rows[1:], rows))
        before, after = samples[first - 1], rows[-1]
        return {
            "phase": name,
            "seconds": round(after.t - before.t, 1),
            "compressed_mb": round(mb("compress_mbps")),
            "decompressed_mb": round(mb("decompress_mbps")),
            "swapped_out_mb": round(mb("swapout_mbps"), 1),
            "swapped_in_mb": round(mb("swapin_mbps"), 1),
            "peak_compress_mbps": round(max((r.compress_mbps or 0) for r in rows)),
            "peak_swapout_mbps": round(max((r.swapout_mbps or 0) for r in rows), 1),
            "swap_file_mb": round((after.swap_used_gib - before.swap_used_gib) * 1024),
            "mem_used_gib": [round(before.mem_used_gib, 2), round(after.mem_used_gib, 2)],
            "cached_gib": [round(before.mem_cached_gib, 2), round(after.mem_cached_gib, 2)],
            "compressor_gib": [round(before.mem_compressed_gib, 2), round(after.mem_compressed_gib, 2)],
            "pressure_max": max(r.pressure for r in rows),
            "agent_footprint_mb": round(after.agent_footprint_mb),
            "tok_s_median": round(statistics.median(r.agent_tok_s for r in rows), 1),
            "agent": {k: round(v, 1) for k, v in _vm_info().items()},  # this process, read directly
            "helper": {k: round(v, 1) for k, v in helper_app.ask("stat").items()},
        }

    def stats(ms: list[float]) -> dict:
        return {"total_ms": round(sum(ms), 2), "median_chunk_ms": round(statistics.median(ms), 3), "max_chunk_ms": round(max(ms), 3)}

    helper_app = Helper()
    threads = [threading.Thread(target=sample_loop, daemon=True), threading.Thread(target=decode_loop, daemon=True)]
    for t in threads:
        t.start()
    phases, who, pid = [], {}, os.getpid()
    summary = {"helper_mb": args.helper_mb, "window_s": args.window, "model": not args.no_model, "phases": phases, "who": who}
    try:
        phase[0] = "helper_alloc"
        helper_app.ask(f"alloc {args.helper_mb}")
        phases.append(run("1_helper_idle", args.window))
        top_before = compressed_by_process()

        t0, mark = time.perf_counter(), len(samples)
        phase[0] = "2_agent_loaded"
        if not args.no_model and not abort:
            from core.harness import StreamingLLM
            from core.prompts import load_prompt
            from core.runtime import DEFAULT_MODEL, load_model

            model, tokenizer = load_model(DEFAULT_MODEL)
            agent["llm"] = StreamingLLM(model, tokenizer, load_prompt("chatbot"))
            del model, tokenizer
        summary["load_s"] = round(time.perf_counter() - t0, 1)
        phases.append(run("2_agent_loaded", args.window - summary["load_s"], first=mark))
        top_loaded = compressed_by_process()
        who["after_load"] = biggest_changes(top_before, top_loaded)

        if agent["llm"]:
            agent["decoding"].set()
        phases.append(run("3_agent_decoding", args.window))
        agent["decoding"].clear()
        phases.append(run("4_agent_paused", args.window / 2))
        top_end = compressed_by_process()
        who["after_decode_and_pause"] = biggest_changes(top_before, top_end)
        summary["agent_compressed_mb"] = round(top_end.get(pid, ("", 0.0))[1])

        phase[0] = "5_helper_resumes"
        cold = helper_app.ask("touch")
        hot = helper_app.ask("touch")
        summary["helper_resume"] = {
            "compressed_mb_before": phases[-1]["helper"].get("compressed_mb"),
            "after_agent": stats(cold["chunk_ms"]),
            "again_at_once": stats(hot["chunk_ms"]),
        }
    finally:
        agent["decoding"].clear()
        if agent["llm"] is not None:
            import mlx.core as mx

            time.sleep(0.5)  # let the decode thread leave its reply
            agent["llm"] = None
            gc.collect()
            mx.clear_cache()
        if not abort:
            phases.append(run("6_agent_unloaded", args.window / 3))
            if "helper_resume" in summary:  # idle again and still resident: the comparison for step 5
                summary["helper_resume"]["after_idle_unloaded"] = stats(helper_app.ask("touch")["chunk_ms"])
        done.set()
        helper_app.close()
        summary["aborted"] = abort[0] if abort else None
        out = REPO_ROOT / "experiments" / "swap" / "results" / time.strftime("%Y%m%d-%H%M%S")
        out.mkdir(parents=True)
        write_csv(samples, out / "samples.csv")
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        monitor.close()
        print(json.dumps(summary, indent=2))
        print("written to", out)


if __name__ == "__main__":
    main()
