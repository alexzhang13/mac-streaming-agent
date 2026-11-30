"""Statistically significant 6-way BF16/FP16 comparison at 16K context (text-only parity).

Compares external serving runtimes and every incremental component of our MLX stack
on Qwen3.5-4B (4-bit weights, BF16/FP16 KV precision, text-only across all 6 engines):

  1. Ollama          -- ollama 0.40.19 (qwen3.5:4b, FA=1, f16 KV, num_ctx=17408)
  2. llama.cpp       -- llama-server 1.1.0 (Qwen3.5-4B-Q4_K_M.gguf, -fa on -ctk f16 -ctv f16 -c 17408)
  3. No StreamingLLM -- MLX stock KVCache (unbounded growing BF16 KV, no eviction)
  4. Dynamic Sink    -- MLX StreamingLLM SinkCache (dynamic 256-tok grow, copy+re-RoPE eviction)
  5. Ring KV (MLX)   -- MLX StreamingLLM + pre-allocated RingSinkCache, stock MLX ops (no custom Metal)
  6. Ring KV + Metal -- MLX StreamingLLM + pre-allocated RingSinkCache + 3-stage custom fused Metal kernels

Protocol:
  - R=3 randomized interleaved rounds (18 fresh isolated subprocesses, strictly sequential).
  - Pre-run quiet-GPU guard (waits until gpu_power_w < 4.0 W) + SensorMonitor pre/post logging.
  - Shared ~16,192-token prompt + 512 continuous greedy decoded tokens (crossing 16,384 & 16,640).
  - Records per-token latency trajectory, OS dirty RAM (ri_phys_footprint), total resident RAM (RSS),
    MLX active/peak transient spikes (for MLX modes), and server-reported decode speed.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import random
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

MODEL_REPO = "mlx-community/Qwen3.5-4B-MLX-4bit"
GGUF_PATH = "/Users/alzhang/.cache/huggingface/hub/models--unsloth--Qwen3.5-4B-GGUF/snapshots/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf"
OUT_DIR = Path("experiments/benchmarks/results/bench_6way_bf16_16k")

BUDGET = 16384
SERVER_CTX = 17408  # smallest 1024-aligned n_ctx that fits 16,192 + 512 = 16,704 without truncating
PREFILL_TARGET = 16192
DECODE_TOKENS = 512
DEFAULT_ROUNDS = 3

METHOD_ORDER = [
    "ollama",
    "llamacpp",
    "no_streaming",
    "dynamic_sink",
    "ring_mlx",
    "ring_metal",
]

METHOD_LABELS = {
    "ollama": "Ollama",
    "llamacpp": "llama.cpp",
    "no_streaming": "No StreamingLLM",
    "dynamic_sink": "Dynamic Sink",
    "ring_mlx": "Ring KV (MLX)",
    "ring_metal": "Ring KV + Metal",
}

T_CRIT_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 9: 2.262}

# ── macOS proc_pid_rusage (exact ri_phys_footprint & ri_resident_size) ────────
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
    """Return (phys_footprint_mb, resident_rss_mb, max_phys_footprint_mb)."""
    info = _RUsageInfoV4()
    if _libc.proc_pid_rusage(pid, 4, ctypes.byref(info)) != 0:
        return (0.0, 0.0, 0.0)
    mib = 1024 * 1024
    return (
        info.ri_phys_footprint / mib,
        info.ri_resident_size / mib,
        info.ri_lifetime_max_phys_footprint / mib,
    )


def sum_procs_mem_mb(pattern: str) -> tuple[float, float, float, int]:
    """Sum (phys_mb, rss_mb, max_phys_mb, proc_count) across PIDs matching pgrep -f pattern."""
    res = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
    pids = [int(p) for p in res.stdout.split() if p.strip().isdigit()]
    tot_p = tot_r = tot_mp = 0.0
    cnt = 0
    for pid in pids:
        if pid == os.getpid():
            continue
        p, r, mp = pid_mem_mb(pid)
        if p > 0 or r > 0:
            tot_p += p
            tot_r += r
            tot_mp += mp
            cnt += 1
    return tot_p, tot_r, tot_mp, cnt


def sample_sensors() -> dict:
    from core.monitor.sensors import SensorMonitor

    m = SensorMonitor()
    m.sample()
    time.sleep(0.35)
    s = m.sample()
    return {
        "gpu_active_pct": round(s.gpu_active_pct, 2),
        "gpu_power_w": round(s.gpu_power_w, 2),
        "die_temp_c": round(s.die_temp_c, 2),
        "mem_used_gib": round(s.mem_used_gib, 3),
        "swap_used_gib": round(s.swap_used_gib, 3),
        "pressure_level": int(s.pressure_level),
    }


def wait_quiet_gpu(max_gpu_w: float = 4.0, max_wait_s: float = 25.0) -> dict:
    t0 = time.perf_counter()
    s = sample_sensors()
    while s["gpu_power_w"] > max_gpu_w and (time.perf_counter() - t0) < max_wait_s:
        print(f"    [guard] waiting for quiet GPU (gpu={s['gpu_power_w']:.2f}W, temp={s['die_temp_c']:.1f}C)...", flush=True)
        time.sleep(1.5)
        s = sample_sensors()
    return s


# ── Shared Prompt Construction (~16,192 tokens) ───────────────────────────────
def build_shared_prompt_text(tokenizer) -> tuple[str, list[int], str]:
    """Build exact ~16,192-token agent stream prompt (system + desktop logs + long essay task)."""
    from core.agent.tools import TOOLS as TOOL_SCHEMAS
    from core.prompts import load_prompt

    system_prompt = load_prompt("agent")
    # Build chat-formatted prefix using tokenizer's exact template for sink measurement
    sys_msg = {"role": "system", "content": system_prompt}
    probe_u = {"role": "user", "content": "x"}
    with_sys = tokenizer.apply_chat_template([sys_msg, probe_u], tools=TOOL_SCHEMAS, tokenize=False, add_generation_prompt=True)
    without_sys = tokenizer.apply_chat_template([probe_u], tokenize=False, add_generation_prompt=True)
    sink_str = with_sys[: -len(without_sys)]
    sink_ids = tokenizer.encode(sink_str, add_special_tokens=False)

    # Craft realistic activity log entries to fill up to PREFILL_TARGET tokens
    user_task = (
        "\n\nNow write a comprehensive, deeply detailed technical reference guide "
        "explaining Apple Silicon unified memory architecture, GPU memory bandwidth, "
        "KV-cache quantization, FlashAttention tiling, ring-buffer memory management, "
        "and thermal pacing for always-on local background agents. "
        "Include at least 20 numbered sections with equations, concrete examples, "
        "and thorough explanations. Do not stop early."
    )

    sample_entry = (
        "[14:22:10] Active app: Cursor — editing core/harness/ring_attention.py (lines 120-260). "
        "Terminal output: pytest tests/test_streaming.py passed 18 tests in 5.4s. "
        "Sensors: GPU 1.2W, CPU 3.4W, die 51.3C, RAM 15.8/24.0 GiB, pressure NORMAL. "
        "Safari tab: Apple Metal Best Practices Guide — Threadgroup Memory and SIMD Reductions. "
        "Notes: Keeping KV buffers pre-allocated avoids allocator fragmentation across eviction cycles.\n"
    )
    entry_ids = tokenizer.encode(sample_entry, add_special_tokens=False)
    task_ids = tokenizer.encode(user_task, add_special_tokens=False)

    # Estimate overhead of user turn wrappers + assistant opener (with empty thinking block)
    turn_open_str = without_sys
    # Add explicit empty think tags so Qwen3.5 immediately emits content tokens (matching Ollama think=False)
    empty_think = "<think>\n\n</think>\n\n"
    overhead = len(sink_ids) + len(tokenizer.encode(turn_open_str, add_special_tokens=False)) + len(task_ids) + len(tokenizer.encode(empty_think, add_special_tokens=False))
    needed_body = max(100, PREFILL_TARGET - overhead)
    reps = max(1, needed_body // len(entry_ids))

    # Fine-tune exact length to hit PREFILL_TARGET within ±2 tokens
    body_text = sample_entry * reps
    user_content = body_text + user_task
    full_chat = tokenizer.apply_chat_template(
        [sys_msg, {"role": "user", "content": user_content}],
        tools=TOOL_SCHEMAS,
        tokenize=False,
        add_generation_prompt=True,
    ) + empty_think
    full_ids = tokenizer.encode(full_chat, add_special_tokens=False)

    # Trim/pad body_text slightly so len(full_ids) == PREFILL_TARGET
    while len(full_ids) > PREFILL_TARGET:
        # Remove one sentence chunk from body_text
        excess = len(full_ids) - PREFILL_TARGET
        cut_chars = max(1, excess * 3)
        body_text = body_text[:-cut_chars]
        user_content = body_text + user_task
        full_chat = tokenizer.apply_chat_template(
            [sys_msg, {"role": "user", "content": user_content}],
            tools=TOOL_SCHEMAS,
            tokenize=False,
            add_generation_prompt=True,
        ) + empty_think
        full_ids = tokenizer.encode(full_chat, add_special_tokens=False)

    while len(full_ids) < PREFILL_TARGET:
        body_text += " x"
        user_content = body_text + user_task
        full_chat = tokenizer.apply_chat_template(
            [sys_msg, {"role": "user", "content": user_content}],
            tools=TOOL_SCHEMAS,
            tokenize=False,
            add_generation_prompt=True,
        ) + empty_think
        full_ids = tokenizer.encode(full_chat, add_special_tokens=False)

    return full_chat, full_ids, user_content


# ── Worker: MLX modes (no_streaming, dynamic_sink, ring_mlx, ring_metal) ─────
def run_mlx_worker(mode: str, round_idx: int, out_json: Path) -> None:
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache, make_prompt_cache

    from core.agent.tools import TOOLS as TOOL_SCHEMAS
    from core.harness.streaming import StreamingLLM, RingSinkCache, SinkCache, install_ring_attention
    from core.prompts import load_prompt
    from core.runtime.loading import load_model

    t_load0 = time.perf_counter()
    model, tokenizer = load_model(MODEL_REPO, with_vision=False)
    mx.eval(model.parameters())
    load_s = time.perf_counter() - t_load0

    full_chat, full_ids, user_content = build_shared_prompt_text(tokenizer)
    system_prompt = load_prompt("agent")

    pid = os.getpid()
    phys_after_load, rss_after_load, _ = pid_mem_mb(pid)

    def _prefill_step_by_step(stream_or_cache, ids: list[int]):
        pass

    # Build cache/stream depending on mode
    is_streaming = mode in ("dynamic_sink", "ring_mlx", "ring_metal")
    stream = None
    raw_cache = None

    if is_streaming:
        use_ring = mode in ("ring_mlx", "ring_metal")
        use_custom = mode == "ring_metal"
        stream = StreamingLLM(
            model,
            tokenizer,
            system_prompt,
            budget=BUDGET,
            tools=TOOL_SCHEMAS,
            kv_mode="bf16",
            use_ring=use_ring,
            use_custom_kernels=use_custom,
        )
        # Feed exact full_ids (skipping stream.sink since stream.pending already starts with stream.sink,
        # OR simply set stream.pending = list(full_ids) directly so token count matches PREFILL_TARGET identically!)
        stream.pending = list(full_ids)
    else:
        # No StreamingLLM: pure stock mlx_lm KVCache (unbounded growing BF16 KV, no eviction)
        raw_cache = make_prompt_cache(model)

    # Prefill in 512-token chunks, tracking peak RAM
    mx.reset_peak_memory()
    prefill_peak_phys = 0.0
    prefill_peak_rss = 0.0
    t_pre0 = time.perf_counter()
    if is_streaming:
        logits = stream._feed(stream.pending)
        stream.pending.clear()
        p, r, _ = pid_mem_mb(pid)
        prefill_peak_phys = max(prefill_peak_phys, p)
        prefill_peak_rss = max(prefill_peak_rss, r)
    else:
        chunk_sz = 512
        logits = None
        for i in range(0, len(full_ids), chunk_sz):
            ch = mx.array([full_ids[i : i + chunk_sz]])
            logits = model(ch, cache=raw_cache)[:, -1, :]
            mx.eval(logits)
            p, r, _ = pid_mem_mb(pid)
            prefill_peak_phys = max(prefill_peak_phys, p)
            prefill_peak_rss = max(prefill_peak_rss, r)
    prefill_s = time.perf_counter() - t_pre0

    # Clear prefill scratch so decode trajectory starts from clean steady state
    mx.clear_cache()

    # Exact KV + DeltaNet byte accounting helper
    def _cache_bytes() -> tuple[int, int]:
        caches = stream.cache if is_streaming else raw_cache
        kv_b = 0
        dn_b = 0
        for c in caches:
            if isinstance(c, RingSinkCache):
                kv_b += c.nbytes
            elif isinstance(c, SinkCache):
                if c.keys is not None:
                    kv_b += int(c.keys.nbytes) + int(c.values.nbytes)
            elif isinstance(c, KVCache):
                if c.keys is not None:
                    kv_b += int(c.keys.nbytes) + int(c.values.nbytes)
            else:
                for arr in getattr(c, "state", ()) or ():
                    if isinstance(arr, mx.array):
                        dn_b += int(arr.nbytes)
        return kv_b, dn_b

    # Continuous greedy decode for DECODE_TOKENS
    tok = int(mx.argmax(logits, axis=-1).item())
    generated_ids: list[int] = [tok]
    traj = {
        "step": [],
        "logical_ctx": [],
        "ms": [],
        "phys_mb": [],
        "rss_mb": [],
        "mlx_active_mb": [],
        "mlx_peak_mb": [],
        "mlx_spike_mb": [],
        "kv_mb": [],
    }

    t_dec0 = time.perf_counter()
    for step in range(DECODE_TOKENS):
        mx.reset_peak_memory()
        ts0 = time.perf_counter()
        if is_streaming:
            logits = stream._feed([tok])
        else:
            logits = model(mx.array([[tok]]), cache=raw_cache)[:, -1, :]
            mx.eval(logits)
        tok = int(mx.argmax(logits, axis=-1).item())
        dt_ms = (time.perf_counter() - ts0) * 1000.0

        generated_ids.append(tok)
        p, r, _ = pid_mem_mb(pid)
        act_mb = mx.get_active_memory() / (1024 * 1024)
        pk_mb = mx.get_peak_memory() / (1024 * 1024)
        kv_b, dn_b = _cache_bytes()
        if is_streaming:
            lctx = int(stream.windows[0].offset)
        else:
            lctx = int(next(c.offset for c in raw_cache if isinstance(c, KVCache)))

        traj["step"].append(step)
        traj["logical_ctx"].append(lctx)
        traj["ms"].append(round(dt_ms, 3))
        traj["phys_mb"].append(round(p, 2))
        traj["rss_mb"].append(round(r, 2))
        traj["mlx_active_mb"].append(round(act_mb, 2))
        traj["mlx_peak_mb"].append(round(pk_mb, 2))
        traj["mlx_spike_mb"].append(round(max(0.0, pk_mb - act_mb), 2))
        traj["kv_mb"].append(round(kv_b / (1024 * 1024), 2))

    decode_wall_s = time.perf_counter() - t_dec0
    ms_list = traj["ms"]
    sorted_ms = sorted(ms_list)
    p95_ms = sorted_ms[min(len(sorted_ms) - 1, int(0.95 * len(sorted_ms)))]

    kv_b_end, dn_b_end = _cache_bytes()
    out = {
        "mode": mode,
        "label": METHOD_LABELS[mode],
        "round": round_idx,
        "prefill_tokens": len(full_ids),
        "decode_tokens": len(ms_list),
        "load_s": round(load_s, 3),
        "prefill_s": round(prefill_s, 3),
        "prefill_tps": round(len(full_ids) / prefill_s, 2),
        "decode_wall_s": round(decode_wall_s, 3),
        "decode_avg_tok_s": round(len(ms_list) / decode_wall_s, 2),
        "server_decode_tok_s": round(len(ms_list) / decode_wall_s, 2),
        "decode_median_ms": round(statistics.median(ms_list), 3),
        "decode_p95_ms": round(p95_ms, 3),
        "decode_max_ms": round(max(ms_list), 3),
        "decode_min_tok_s": round(1000.0 / max(ms_list), 2),
        "phys_after_load_mb": round(phys_after_load, 2),
        "rss_after_load_mb": round(rss_after_load, 2),
        "prefill_peak_phys_mb": round(prefill_peak_phys, 2),
        "prefill_peak_rss_mb": round(prefill_peak_rss, 2),
        "decode_phys_median_mb": round(statistics.median(traj["phys_mb"]), 2),
        "decode_phys_peak_mb": round(max(traj["phys_mb"]), 2),
        "decode_phys_delta_mb": round(max(traj["phys_mb"]) - min(traj["phys_mb"]), 2),
        "decode_rss_median_mb": round(statistics.median(traj["rss_mb"]), 2),
        "decode_rss_peak_mb": round(max(traj["rss_mb"]), 2),
        "decode_rss_delta_mb": round(max(traj["rss_mb"]) - min(traj["rss_mb"]), 2),
        "decode_mlx_active_mb": round(statistics.median(traj["mlx_active_mb"]), 2),
        "decode_mlx_peak_mb": round(max(traj["mlx_peak_mb"]), 2),
        "decode_mlx_max_spike_mb": round(max(traj["mlx_spike_mb"]), 2),
        "kv_start_mb": traj["kv_mb"][0],
        "kv_end_mb": round(kv_b_end / (1024 * 1024), 2),
        "deltanet_state_mb": round(dn_b_end / (1024 * 1024), 2),
        "output_preview": tokenizer.decode(generated_ids[:40]),
        "generated_prefix_ids": generated_ids[:64],
        "trajectory": traj,
    }
    out_json.write_text(json.dumps(out, indent=2))
    print(
        f"  [r{round_idx}] {METHOD_LABELS[mode]:16s} | avg={out['decode_avg_tok_s']:5.1f} tok/s "
        f"| med={out['decode_median_ms']:5.2f} ms | max={out['decode_max_ms']:6.2f} ms "
        f"| phys_pk={out['decode_phys_peak_mb']:6.1f} MiB | rss_pk={out['decode_rss_peak_mb']:6.1f} MiB "
        f"| mlx_spk={out['decode_mlx_max_spike_mb']:6.1f} MiB",
        flush=True,
    )


# ── Worker: llama.cpp (llama-server 1.1.0, SSE per-token streaming) ──────────
def run_llamacpp_worker(round_idx: int, prompt_text: str, out_json: Path) -> None:
    port = 18100 + round_idx
    log_path = Path(f"/tmp/llama_6way_r{round_idx}.log")
    logf = open(log_path, "w")
    t_load0 = time.perf_counter()
    srv = subprocess.Popen(
        [
            "llama-server",
            "-m", GGUF_PATH,
            "-ngl", "99",
            "-c", str(SERVER_CTX),
            "-fa", "on",
            "-ctk", "f16",
            "-ctv", "f16",
            "-np", "1",
            "--port", str(port),
        ],
        stdout=logf,
        stderr=logf,
    )
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
                break
            except Exception:
                time.sleep(0.25)
        load_s = time.perf_counter() - t_load0
        phys_after_load, rss_after_load, _ = pid_mem_mb(srv.pid)

        # Background high-rate memory poller during prefill
        prefill_peak_phys = phys_after_load
        prefill_peak_rss = rss_after_load
        polling = True

        def _poll_prefill():
            nonlocal prefill_peak_phys, prefill_peak_rss
            while polling:
                p, r, _ = pid_mem_mb(srv.pid)
                if p > prefill_peak_phys:
                    prefill_peak_phys = p
                if r > prefill_peak_rss:
                    prefill_peak_rss = r
                time.sleep(0.05)

        th = threading.Thread(target=_poll_prefill, daemon=True)
        th.start()

        payload = {
            "prompt": prompt_text,
            "n_predict": DECODE_TOKENS,
            "temperature": 0.0,
            "top_k": 1,
            "ignore_eos": True,
            "stream": True,
            "timings_per_token": False,
            "cache_prompt": True,
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/completion",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )

        traj = {
            "step": [],
            "logical_ctx": [],
            "ms": [],
            "phys_mb": [],
            "rss_mb": [],
        }
        t_req0 = time.perf_counter()
        t_prev = None
        first_tok_t = None
        timings = {}
        pieces: list[str] = []
        step = 0

        with urllib.request.urlopen(req, timeout=600) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str:
                    continue
                ev = json.loads(data_str)
                now = time.perf_counter()
                if ev.get("timings"):
                    timings = ev["timings"]
                content = ev.get("content", "")
                if first_tok_t is None:
                    polling = False
                    first_tok_t = now
                    t_prev = now
                    if content:
                        pieces.append(content)
                    continue
                if ev.get("stop") and not content:
                    break
                dt_ms = (now - t_prev) * 1000.0
                t_prev = now
                if content:
                    pieces.append(content)
                p, r, _ = pid_mem_mb(srv.pid)
                traj["step"].append(step)
                traj["logical_ctx"].append(PREFILL_TARGET + step + 1)
                traj["ms"].append(round(dt_ms, 3))
                traj["phys_mb"].append(round(p, 2))
                traj["rss_mb"].append(round(r, 2))
                step += 1
        polling = False
        th.join(timeout=2)

        prefill_s = (first_tok_t - t_req0) if first_tok_t else 0.0
        decode_wall_s = (t_prev - first_tok_t) if (t_prev and first_tok_t) else 0.0
        ms_list = traj["ms"]
        sorted_ms = sorted(ms_list)
        p95_ms = sorted_ms[min(len(sorted_ms) - 1, int(0.95 * len(sorted_ms)))]
        srv_tps = float(timings.get("predicted_per_second", len(ms_list) / max(decode_wall_s, 1e-6)))
        prompt_n = int(timings.get("prompt_n", PREFILL_TARGET))
        prompt_tps = float(timings.get("prompt_per_second", prompt_n / max(prefill_s, 1e-6)))

        out = {
            "mode": "llamacpp",
            "label": METHOD_LABELS["llamacpp"],
            "round": round_idx,
            "prefill_tokens": prompt_n,
            "decode_tokens": len(ms_list) + 1,
            "load_s": round(load_s, 3),
            "prefill_s": round(prefill_s, 3),
            "prefill_tps": round(prompt_tps, 2),
            "decode_wall_s": round(decode_wall_s, 3),
            "decode_avg_tok_s": round(len(ms_list) / max(decode_wall_s, 1e-6), 2),
            "server_decode_tok_s": round(srv_tps, 2),
            "decode_median_ms": round(statistics.median(ms_list), 3),
            "decode_p95_ms": round(p95_ms, 3),
            "decode_max_ms": round(max(ms_list), 3),
            "decode_min_tok_s": round(1000.0 / max(ms_list), 2),
            "phys_after_load_mb": round(phys_after_load, 2),
            "rss_after_load_mb": round(rss_after_load, 2),
            "prefill_peak_phys_mb": round(prefill_peak_phys, 2),
            "prefill_peak_rss_mb": round(prefill_peak_rss, 2),
            "decode_phys_median_mb": round(statistics.median(traj["phys_mb"]), 2),
            "decode_phys_peak_mb": round(max(traj["phys_mb"]), 2),
            "decode_phys_delta_mb": round(max(traj["phys_mb"]) - min(traj["phys_mb"]), 2),
            "decode_rss_median_mb": round(statistics.median(traj["rss_mb"]), 2),
            "decode_rss_peak_mb": round(max(traj["rss_mb"]), 2),
            "decode_rss_delta_mb": round(max(traj["rss_mb"]) - min(traj["rss_mb"]), 2),
            "timings": timings,
            "output_preview": "".join(pieces[:40]),
            "trajectory": traj,
        }
        out_json.write_text(json.dumps(out, indent=2))
        print(
            f"  [r{round_idx}] {METHOD_LABELS['llamacpp']:16s} | avg={out['server_decode_tok_s']:5.1f} tok/s "
            f"| med={out['decode_median_ms']:5.2f} ms | max={out['decode_max_ms']:6.2f} ms "
            f"| phys_pk={out['decode_phys_peak_mb']:6.1f} MiB | rss_pk={out['decode_rss_peak_mb']:6.1f} MiB",
            flush=True,
        )
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()
        logf.close()


# ── Worker: Ollama (0.40.19, NDJSON per-token streaming) ─────────────────────
def run_ollama_worker(round_idx: int, prompt_text: str, out_json: Path) -> None:
    subprocess.run(["pkill", "-f", "ollama"], capture_output=True)
    time.sleep(0.5)
    log_path = Path(f"/tmp/ollama_6way_r{round_idx}.log")
    logf = open(log_path, "w")
    env = os.environ.copy()
    env.update(
        {
            "OLLAMA_FLASH_ATTENTION": "1",
            "OLLAMA_KV_CACHE_TYPE": "f16",
            "OLLAMA_NUM_PARALLEL": "1",
            "OLLAMA_MAX_LOADED_MODELS": "1",
        }
    )
    srv = subprocess.Popen(["ollama", "serve"], stdout=logf, stderr=logf, env=env)
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1)
                break
            except Exception:
                time.sleep(0.25)

        # Warm load model cleanly at num_ctx=SERVER_CTX (1 token) so load time is separated from prefill
        t_load0 = time.perf_counter()
        warm_req = urllib.request.Request(
            "http://127.0.0.1:11434/api/generate",
            data=json.dumps(
                {
                    "model": "qwen3.5:4b",
                    "prompt": "Hi",
                    "raw": True,
                    "stream": False,
                    "options": {"num_ctx": SERVER_CTX, "num_predict": 1, "temperature": 0.0},
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(warm_req, timeout=180) as resp:
            _ = json.loads(resp.read())
        load_s = time.perf_counter() - t_load0
        phys_after_load, rss_after_load, _, proc_cnt = sum_procs_mem_mb("ollama")

        prefill_peak_phys = phys_after_load
        prefill_peak_rss = rss_after_load
        polling = True

        def _poll_prefill():
            nonlocal prefill_peak_phys, prefill_peak_rss
            while polling:
                p, r, _, _ = sum_procs_mem_mb("ollama")
                if p > prefill_peak_phys:
                    prefill_peak_phys = p
                if r > prefill_peak_rss:
                    prefill_peak_rss = r
                time.sleep(0.05)

        th = threading.Thread(target=_poll_prefill, daemon=True)
        th.start()

        # Raw=True feeds exact shared chat template prompt (with empty <think></think> already placed!)
        payload = {
            "model": "qwen3.5:4b",
            "prompt": prompt_text,
            "raw": True,
            "stream": True,
            "options": {
                "num_ctx": SERVER_CTX,
                "num_predict": DECODE_TOKENS,
                "temperature": 0.0,
                "top_k": 1,
                "stop": [],
            },
        }
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/generate",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )

        traj = {
            "step": [],
            "logical_ctx": [],
            "ms": [],
            "phys_mb": [],
            "rss_mb": [],
        }
        t_req0 = time.perf_counter()
        t_prev = None
        first_tok_t = None
        final_ev = {}
        pieces: list[str] = []
        step = 0
        p, r = phys_after_load, rss_after_load

        with urllib.request.urlopen(req, timeout=600) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line:
                    continue
                ev = json.loads(line)
                now = time.perf_counter()
                if ev.get("done"):
                    final_ev = ev
                    break
                tok_txt = ev.get("response", "")
                if first_tok_t is None:
                    polling = False
                    first_tok_t = now
                    t_prev = now
                    if tok_txt:
                        pieces.append(tok_txt)
                    continue
                dt_ms = (now - t_prev) * 1000.0
                t_prev = now
                if tok_txt:
                    pieces.append(tok_txt)
                # Poll server+runner memory every 4th token to keep client loop fast (~1 ms overhead)
                if step % 4 == 0 or step == 0:
                    p, r, _, proc_cnt = sum_procs_mem_mb("ollama")
                traj["step"].append(step)
                traj["logical_ctx"].append(PREFILL_TARGET + step + 1)
                traj["ms"].append(round(dt_ms, 3))
                traj["phys_mb"].append(round(p, 2))
                traj["rss_mb"].append(round(r, 2))
                step += 1

        polling = False
        th.join(timeout=2)

        prefill_s = (first_tok_t - t_req0) if first_tok_t else 0.0
        decode_wall_s = (t_prev - first_tok_t) if (t_prev and first_tok_t) else 0.0
        ms_list = traj["ms"]
        sorted_ms = sorted(ms_list)
        p95_ms = sorted_ms[min(len(sorted_ms) - 1, int(0.95 * len(sorted_ms)))]

        pe = int(final_ev.get("prompt_eval_count", PREFILL_TARGET))
        pd_s = float(final_ev.get("prompt_eval_duration", 0)) / 1e9
        ec = int(final_ev.get("eval_count", len(ms_list) + 1))
        ed_s = float(final_ev.get("eval_duration", 0)) / 1e9
        srv_tps = (ec / ed_s) if ed_s > 0 else (len(ms_list) / max(decode_wall_s, 1e-6))
        prompt_tps = (pe / pd_s) if pd_s > 0 else (pe / max(prefill_s, 1e-6))

        out = {
            "mode": "ollama",
            "label": METHOD_LABELS["ollama"],
            "round": round_idx,
            "prefill_tokens": pe,
            "decode_tokens": ec,
            "done_reason": final_ev.get("done_reason"),
            "load_s": round(load_s, 3),
            "prefill_s": round(pd_s if pd_s > 0 else prefill_s, 3),
            "prefill_tps": round(prompt_tps, 2),
            "decode_wall_s": round(decode_wall_s, 3),
            "decode_avg_tok_s": round(len(ms_list) / max(decode_wall_s, 1e-6), 2),
            "server_decode_tok_s": round(srv_tps, 2),
            "decode_median_ms": round(statistics.median(ms_list), 3),
            "decode_p95_ms": round(p95_ms, 3),
            "decode_max_ms": round(max(ms_list), 3),
            "decode_min_tok_s": round(1000.0 / max(ms_list), 2),
            "phys_after_load_mb": round(phys_after_load, 2),
            "rss_after_load_mb": round(rss_after_load, 2),
            "prefill_peak_phys_mb": round(prefill_peak_phys, 2),
            "prefill_peak_rss_mb": round(prefill_peak_rss, 2),
            "decode_phys_median_mb": round(statistics.median(traj["phys_mb"]), 2),
            "decode_phys_peak_mb": round(max(traj["phys_mb"]), 2),
            "decode_phys_delta_mb": round(max(traj["phys_mb"]) - min(traj["phys_mb"]), 2),
            "decode_rss_median_mb": round(statistics.median(traj["rss_mb"]), 2),
            "decode_rss_peak_mb": round(max(traj["rss_mb"]), 2),
            "decode_rss_delta_mb": round(max(traj["rss_mb"]) - min(traj["rss_mb"]), 2),
            "ollama_proc_count": proc_cnt,
            "output_preview": "".join(pieces[:40]),
            "trajectory": traj,
        }
        out_json.write_text(json.dumps(out, indent=2))
        print(
            f"  [r{round_idx}] {METHOD_LABELS['ollama']:16s} | avg={out['server_decode_tok_s']:5.1f} tok/s "
            f"| med={out['decode_median_ms']:5.2f} ms | max={out['decode_max_ms']:6.2f} ms "
            f"| phys_pk={out['decode_phys_peak_mb']:6.1f} MiB | rss_pk={out['decode_rss_peak_mb']:6.1f} MiB "
            f"(ec={ec}, reason={out['done_reason']})",
            flush=True,
        )
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()
        subprocess.run(["pkill", "-f", "ollama"], capture_output=True)
        logf.close()


# ── Statistics Helpers ────────────────────────────────────────────────────────
def mean_ci95(xs: list[float]) -> dict:
    n = len(xs)
    m = statistics.mean(xs)
    sd = statistics.stdev(xs) if n > 1 else 0.0
    t_crit = T_CRIT_95.get(n - 1, 2.0)
    ci = t_crit * sd / math.sqrt(n) if n > 1 else 0.0
    return {"mean": round(m, 3), "sd": round(sd, 3), "ci95": round(ci, 3), "n": n}


def paired_ttest(xs: list[float], ys: list[float]) -> dict:
    diffs = [x - y for x, y in zip(xs, ys)]
    n = len(diffs)
    m = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if n > 1 else 0.0
    t_crit = T_CRIT_95.get(n - 1, 2.0)
    ci = t_crit * sd / math.sqrt(n) if n > 1 else 0.0
    if sd == 0.0:
        return {"diff": round(m, 3), "ci95": 0.0, "t_stat": 0.0, "p_value": 1.0}
    t_stat = m / (sd / math.sqrt(n))
    # Exact two-sided Student-t p-value for small df (df = n - 1)
    df = n - 1
    if df == 2:
        p_val = 1.0 - abs(t_stat) / math.sqrt(t_stat * t_stat + 2.0)
    else:
        # Fallback normal/Betai approximation
        p_val = math.erfc(abs(t_stat) / math.sqrt(2.0))
    return {"diff": round(m, 3), "ci95": round(ci, 3), "t_stat": round(t_stat, 3), "p_value": p_val}


# ── Orchestrator ──────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    ap.add_argument("--worker-mode", type=str, default=None)
    ap.add_argument("--round-idx", type=int, default=0)
    ap.add_argument("--prompt-file", type=str, default=None)
    ap.add_argument("--out-json", type=str, default=None)
    args = ap.parse_args()

    if args.worker_mode is not None:
        out_p = Path(args.out_json)
        if args.worker_mode in ("no_streaming", "dynamic_sink", "ring_mlx", "ring_metal"):
            run_mlx_worker(args.worker_mode, args.round_idx, out_p)
        elif args.worker_mode == "llamacpp":
            run_llamacpp_worker(args.round_idx, Path(args.prompt_file).read_text(), out_p)
        elif args.worker_mode == "ollama":
            run_ollama_worker(args.round_idx, Path(args.prompt_file).read_text(), out_p)
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prompt_file = OUT_DIR / "shared_prompt.txt"

    # Generate shared prompt once using MLX tokenizer (lightweight, no weights loaded!)
    print("Building shared 16,192-token prompt...", flush=True)
    from huggingface_hub import snapshot_download
    from mlx_lm.utils import load_tokenizer

    snap = Path(snapshot_download(MODEL_REPO, allow_patterns=["*tokenizer*", "*config*"]))
    tok = load_tokenizer(snap)
    prompt_text, prompt_ids, _ = build_shared_prompt_text(tok)
    prompt_file.write_text(prompt_text)
    print(f"Shared prompt ready: {len(prompt_ids)} tokens ({len(prompt_text):,} chars)", flush=True)

    runs_by_mode: dict[str, list[dict]] = {m: [] for m in METHOD_ORDER}
    round_orders: list[list[str]] = []

    for r in range(args.rounds):
        order = list(METHOD_ORDER)
        random.Random(20261130 + r).shuffle(order)
        round_orders.append(order)
        print(f"\n=== Round {r + 1}/{args.rounds} | order: {[METHOD_LABELS[m] for m in order]} ===", flush=True)
        for m in order:
            s_pre = wait_quiet_gpu(max_gpu_w=4.0, max_wait_s=25.0)
            out_j = OUT_DIR / f"r{r}_{m}.json"
            cmd = [
                sys.executable,
                __file__,
                "--worker-mode", m,
                "--round-idx", str(r),
                "--prompt-file", str(prompt_file),
                "--out-json", str(out_j),
            ]
            env = os.environ.copy()
            env["PYTHONPATH"] = "."
            subprocess.run(cmd, check=True, env=env)
            s_post = sample_sensors()
            rec = json.loads(out_j.read_text())
            rec["sensors_pre"] = s_pre
            rec["sensors_post"] = s_post
            out_j.write_text(json.dumps(rec, indent=2))
            runs_by_mode[m].append(rec)
            time.sleep(2.0)

    # Aggregate statistics
    metrics = [
        "server_decode_tok_s",
        "decode_avg_tok_s",
        "decode_median_ms",
        "decode_p95_ms",
        "decode_max_ms",
        "decode_min_tok_s",
        "prefill_tps",
        "prefill_s",
        "decode_phys_median_mb",
        "decode_phys_peak_mb",
        "decode_phys_delta_mb",
        "decode_rss_median_mb",
        "decode_rss_peak_mb",
        "decode_rss_delta_mb",
        "prefill_peak_phys_mb",
        "prefill_peak_rss_mb",
    ]
    mlx_extra = ["decode_mlx_active_mb", "decode_mlx_peak_mb", "decode_mlx_max_spike_mb", "kv_start_mb", "kv_end_mb"]

    stats: dict[str, dict] = {}
    for m in METHOD_ORDER:
        st = {}
        for k in metrics:
            st[k] = mean_ci95([rec[k] for rec in runs_by_mode[m]])
        if m in ("no_streaming", "dynamic_sink", "ring_mlx", "ring_metal"):
            for k in mlx_extra:
                st[k] = mean_ci95([rec[k] for rec in runs_by_mode[m]])
        stats[m] = st

    # Paired comparisons: every method vs Ring KV + Metal, and vs Dynamic Sink
    paired_vs_ring_metal = {}
    paired_vs_dynamic = {}
    for m in METHOD_ORDER:
        if m != "ring_metal":
            paired_vs_ring_metal[m] = {
                k: paired_ttest([r[k] for r in runs_by_mode["ring_metal"]], [r[k] for r in runs_by_mode[m]])
                for k in ["server_decode_tok_s", "decode_median_ms", "decode_max_ms", "decode_phys_peak_mb", "decode_rss_peak_mb"]
            }
        if m != "dynamic_sink":
            paired_vs_dynamic[m] = {
                k: paired_ttest([r[k] for r in runs_by_mode[m]], [r[k] for r in runs_by_mode["dynamic_sink"]])
                for k in ["server_decode_tok_s", "decode_median_ms", "decode_max_ms", "decode_phys_peak_mb", "decode_rss_peak_mb"]
            }

    # Check greedy parity across MLX modes
    mlx_modes = ["no_streaming", "dynamic_sink", "ring_mlx", "ring_metal"]
    parity = {}
    for m in mlx_modes:
        matches = [
            runs_by_mode[m][r]["generated_prefix_ids"][:32] == runs_by_mode["dynamic_sink"][r]["generated_prefix_ids"][:32]
            for r in range(args.rounds)
        ]
        parity[m] = all(matches)

    summary = {
        "model_mlx": MODEL_REPO,
        "model_gguf": GGUF_PATH,
        "model_ollama": "qwen3.5:4b",
        "budget": BUDGET,
        "server_ctx": SERVER_CTX,
        "prefill_target": PREFILL_TARGET,
        "decode_tokens": DECODE_TOKENS,
        "rounds": args.rounds,
        "round_orders": round_orders,
        "method_order": METHOD_ORDER,
        "method_labels": METHOD_LABELS,
        "mlx_greedy_parity_vs_dynamic_32tok": parity,
        "stats": stats,
        "paired_ring_metal_minus_other": paired_vs_ring_metal,
        "paired_other_minus_dynamic_sink": paired_vs_dynamic,
    }
    sum_path = OUT_DIR / "summary_6way_stat.json"
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved statistical summary -> {sum_path}", flush=True)


if __name__ == "__main__":
    main()
