"""Long-horizon ~60,000-decoded-token multi-turn benchmark (BF16/FP16 KV, text-only).

Starts from a tiny (~80-token) prompt and runs a chained multi-turn synthetic task
where each turn asks the model to build directly on its previous answer (~500 decoded
tokens per turn, tiny ~25-token follow-up prompt between turns) until 60,000 output
tokens are decoded.

Compares 5 methods strictly sequentially (fresh isolated subprocess per method):
  1. Ollama          -- ollama 0.40.19 (qwen3.5:4b, FA=1, f16 KV, prefix-cached unbounded 0->60K)
  2. llama.cpp       -- llama-server 1.1.0 (Qwen3.5-4B-Q4_K_M.gguf, -c 65536 -fa on -ctk f16 -ctv f16)
  3. No StreamingLLM -- MLX stock KVCache (unbounded growing BF16 KV, 0->60K)
  4. Dynamic Sink    -- MLX StreamingLLM SinkCache (16K budget, drops KV via copy+re-RoPE)
  5. Ring KV + Metal -- MLX StreamingLLM RingSinkCache (16K budget, O(1) pointer drop + custom Metal)

Tracks per-token decode latency (ms), per-turn prefill latency (ms), wall-clock time (s),
and Active Unified Memory (GiB) via max(ri_phys_footprint, ri_resident_size).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

MODEL_REPO = "mlx-community/Qwen3.5-4B-MLX-4bit"
GGUF_PATH = "/Users/alzhang/.cache/huggingface/hub/models--unsloth--Qwen3.5-4B-GGUF/snapshots/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf"
OUT_DIR = Path("experiments/benchmarks/results/bench_60k_multiturn")

BUDGET = 16384
UNBOUNDED_CTX = 73728
TOKENS_PER_TURN = 500
DEFAULT_TARGET_TOKENS = 60000

METHOD_ORDER = [
    "ring_metal",
    "dynamic_sink",
    "no_streaming",
    "llamacpp",
    "ollama",
]

METHOD_LABELS = {
    "ollama": "Ollama",
    "llamacpp": "llama.cpp",
    "no_streaming": "No StreamingLLM",
    "dynamic_sink": "Dynamic Sink",
    "ring_metal": "Ring KV + Metal",
}

SYSTEM_PROMPT = (
    "You are a systems architect writing a continuous, numbered reference manual on Apple Silicon "
    "inference runtimes. On every turn, build directly on your previous section to write the next "
    "numbered section in thorough technical prose with equations and concrete examples. "
    "Never stop early or summarize."
)


def turn_user_prompt(turn_idx: int) -> str:
    if turn_idx == 0:
        return (
            "Section 1: Explain Apple Silicon unified memory architecture and how CPU and GPU "
            "share DRAM bandwidth. Write at least 400 words of detailed technical prose."
        )
    topics = [
        "KV cache memory layout and page-table fragmentation",
        "FlashAttention tiling, threadgroup memory, and online softmax",
        "rotary positional embeddings and relative phase recurrence",
        "ring-buffer indexing and O(1) eviction semantics",
        "SIMD group reductions and register pressure on Apple M4",
        "hybrid Gated DeltaNet recurrent states alongside full attention",
        "thermal throttling, power budgets, and QoS scheduling on macOS",
        "prefix caching, multi-turn memory growth, and tail-latency spikes",
    ]
    topic = topics[turn_idx % len(topics)]
    return (
        f"Section {turn_idx + 1}: Building directly on Section {turn_idx} above, "
        f"extend the manual to cover {topic} in at least 400 words of continuous prose."
    )


# ── macOS Active Unified Memory via proc_pid_rusage ──────────────────────────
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


def pid_unified_mem_gib(pid: int) -> float:
    """True active unified memory (GiB) held by PID: max(ri_phys_footprint, ri_resident_size)."""
    info = _RUsageInfoV4()
    if _libc.proc_pid_rusage(pid, 4, ctypes.byref(info)) != 0:
        return 0.0
    return max(info.ri_phys_footprint, info.ri_resident_size) / (1024 ** 3)


def pids_unified_mem_gib(pids: list[int]) -> float:
    return sum(pid_unified_mem_gib(p) for p in pids)


def find_ollama_pids() -> list[int]:
    res = subprocess.run(["pgrep", "-f", "ollama"], capture_output=True, text=True)
    return [int(p) for p in res.stdout.split() if p.strip().isdigit() and int(p) != os.getpid()]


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


def wait_quiet_gpu(max_gpu_w: float = 4.0, max_wait_s: float = 30.0) -> dict:
    t0 = time.perf_counter()
    s = sample_sensors()
    while s["gpu_power_w"] > max_gpu_w and (time.perf_counter() - t0) < max_wait_s:
        time.sleep(1.5)
        s = sample_sensors()
    return s


def summarize_and_save(
    out_json: Path,
    mode: str,
    target_tokens: int,
    tokens_per_turn: int,
    tok_ms: list[float],
    tok_wall_s: list[float],
    tok_mem_gib: list[float],
    turns: list[dict],
    extra: dict | None = None,
) -> dict:
    n = len(tok_ms)
    sorted_ms = sorted(tok_ms) if n else [0.0]
    p95 = sorted_ms[min(n - 1, int(0.95 * n))] if n else 0.0
    p99 = sorted_ms[min(n - 1, int(0.99 * n))] if n else 0.0
    total_wall = tok_wall_s[-1] if tok_wall_s else 0.0
    total_decode_s = sum(tok_ms) / 1000.0
    total_prefill_s = sum(t["prefill_ms"] for t in turns) / 1000.0

    # Downsample per-token arrays? No — 60,000 floats rounded to 2 decimals is only ~400 KB in JSON,
    # keeping exact spike peaks intact!
    rec = {
        "mode": mode,
        "label": METHOD_LABELS[mode],
        "target_tokens": target_tokens,
        "tokens_per_turn": tokens_per_turn,
        "decoded_tokens": n,
        "num_turns": len(turns),
        "total_wall_s": round(total_wall, 2),
        "total_decode_s": round(total_decode_s, 2),
        "total_prefill_s": round(total_prefill_s, 2),
        "overall_tok_s": round(n / max(total_wall, 1e-6), 2),
        "decode_only_tok_s": round(n / max(total_decode_s, 1e-6), 2),
        "median_ms": round(statistics.median(tok_ms), 3) if n else 0.0,
        "p95_ms": round(p95, 3),
        "p99_ms": round(p99, 3),
        "max_ms": round(max(tok_ms), 3) if n else 0.0,
        "mem_start_gib": round(tok_mem_gib[0], 3) if tok_mem_gib else 0.0,
        "mem_end_gib": round(tok_mem_gib[-1], 3) if tok_mem_gib else 0.0,
        "mem_peak_gib": round(max(tok_mem_gib), 3) if tok_mem_gib else 0.0,
        "turns": turns,
        "tok_ms": [round(x, 2) for x in tok_ms],
        "tok_wall_s": [round(x, 2) for x in tok_wall_s],
        "tok_mem_gib": [round(x, 3) for x in tok_mem_gib],
    }
    if extra:
        rec.update(extra)
    out_json.write_text(json.dumps(rec))
    return rec


# ── Worker 1: MLX modes (no_streaming, dynamic_sink, ring_metal) ─────────────
def run_mlx_worker(mode: str, target_tokens: int, tokens_per_turn: int, out_json: Path) -> None:
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache, make_prompt_cache

    from core.harness.streaming import StreamingLLM
    from core.runtime.loading import load_model

    t_load0 = time.perf_counter()
    model, tokenizer = load_model(MODEL_REPO, with_vision=False)
    mx.eval(model.parameters())
    load_s = time.perf_counter() - t_load0

    pid = os.getpid()
    is_streaming = mode in ("dynamic_sink", "ring_metal")
    stream = None
    raw_cache = None

    # Pre-encode chat wrapper tokens identically to Qwen3.5 template
    sys_msg = {"role": "system", "content": SYSTEM_PROMPT}
    probe_u = {"role": "user", "content": "X"}
    with_sys = tokenizer.apply_chat_template([sys_msg, probe_u], tokenize=False, add_generation_prompt=True)
    without_sys = tokenizer.apply_chat_template([probe_u], tokenize=False, add_generation_prompt=True)
    sink_text = with_sys[: -len(without_sys)]
    turn_tpl = tokenizer.apply_chat_template([probe_u], tokenize=False, add_generation_prompt=False)
    user_open, _, user_close = turn_tpl.rpartition("X")
    # Pre-close <think></think> so Qwen3.5 outputs content immediately (matches Ollama/llama.cpp)
    opener_text = without_sys[len(turn_tpl):] + "<think>\n\n</think>\n\n"
    closed_tpl = tokenizer.apply_chat_template([probe_u, {"role": "assistant", "content": "Y"}], tokenize=False, add_generation_prompt=False)
    closer_text = closed_tpl.rpartition("Y")[2]

    sink_ids = tokenizer.encode(sink_text, add_special_tokens=False)
    opener_ids = tokenizer.encode(opener_text, add_special_tokens=False)
    closer_ids = tokenizer.encode(closer_text, add_special_tokens=False)

    if is_streaming:
        stream = StreamingLLM(
            model,
            tokenizer,
            SYSTEM_PROMPT,
            budget=BUDGET,
            kv_mode="bf16",
            use_ring=(mode == "ring_metal"),
            use_custom_kernels=(mode == "ring_metal"),
        )
        # Replace default opener with empty-think opener
        stream.opener = list(opener_ids)
        stream.closer = list(closer_ids)
    else:
        raw_cache = make_prompt_cache(model)

    def _feed_ids(ids: list[int]):
        if is_streaming:
            return stream._feed(ids)
        logits = None
        for i in range(0, len(ids), 512):
            ch = mx.array([ids[i : i + 512]])
            logits = model(ch, cache=raw_cache)[:, -1, :]
            mx.eval(logits)
        return logits

    tok_ms: list[float] = []
    tok_wall_s: list[float] = []
    tok_mem_gib: list[float] = []
    turns: list[dict] = []

    t_start = time.perf_counter()
    # Feed initial system sink once on Turn 0
    pending_prefix = list(sink_ids) if not is_streaming else list(stream.sink)
    if is_streaming:
        stream.pending.clear()

    turn_idx = 0
    total_ctx_tokens = 0
    while len(tok_ms) < target_tokens:
        want = min(tokens_per_turn, target_tokens - len(tok_ms))
        u_str = user_open + turn_user_prompt(turn_idx) + user_close
        u_ids = tokenizer.encode(u_str, add_special_tokens=False)
        feed_batch = pending_prefix + u_ids + opener_ids
        pending_prefix = []

        tp0 = time.perf_counter()
        logits = _feed_ids(feed_batch)
        prefill_ms = (time.perf_counter() - tp0) * 1000.0
        total_ctx_tokens += len(feed_batch)

        tok = int(mx.argmax(logits, axis=-1).item())
        turn_ms_list: list[float] = []
        turn_mem_peak = pid_unified_mem_gib(pid)

        # First token already produced by prefill; decode remaining want tokens step-by-step
        # (feed each token into KV cache so all `want` tokens are decoded & cached!)
        for s in range(want):
            ts0 = time.perf_counter()
            if is_streaming:
                logits = stream._feed([tok])
            else:
                logits = model(mx.array([[tok]]), cache=raw_cache)[:, -1, :]
                mx.eval(logits)
            tok = int(mx.argmax(logits, axis=-1).item())
            dt_ms = (time.perf_counter() - ts0) * 1000.0
            now_s = time.perf_counter() - t_start
            mem_g = pid_unified_mem_gib(pid)
            if mem_g > turn_mem_peak:
                turn_mem_peak = mem_g

            tok_ms.append(dt_ms)
            tok_wall_s.append(now_s)
            tok_mem_gib.append(mem_g)
            turn_ms_list.append(dt_ms)

        # Queue turn closer for next turn's feed batch
        pending_prefix = list(closer_ids)
        total_ctx_tokens += want

        if is_streaming:
            active_ctx = int(stream.windows[0].offset)
        else:
            active_ctx = int(next(c.offset for c in raw_cache if isinstance(c, KVCache)))

        turns.append({
            "turn": turn_idx,
            "decoded_cum": len(tok_ms),
            "active_ctx": active_ctx,
            "prompt_new_tok": len(feed_batch),
            "prefill_ms": round(prefill_ms, 2),
            "gen_tok": want,
            "decode_med_ms": round(statistics.median(turn_ms_list), 2),
            "decode_max_ms": round(max(turn_ms_list), 2),
            "mem_gib": round(tok_mem_gib[-1], 3),
            "mem_peak_gib": round(turn_mem_peak, 3),
            "wall_s": round(tok_wall_s[-1], 2),
        })

        if (turn_idx + 1) % 10 == 0 or len(tok_ms) >= target_tokens:
            print(
                f"  [{METHOD_LABELS[mode]:15s}] turn={turn_idx+1:3d} | dec={len(tok_ms):5d}/{target_tokens} "
                f"| ctx={active_ctx:5d} | med={statistics.median(turn_ms_list):5.2f}ms | max={max(turn_ms_list):6.2f}ms "
                f"| mem={tok_mem_gib[-1]:.2f} GiB | wall={tok_wall_s[-1]:6.1f}s",
                flush=True,
            )
            summarize_and_save(out_json, mode, target_tokens, tokens_per_turn, tok_ms, tok_wall_s, tok_mem_gib, turns, {"load_s": round(load_s, 2)})

        turn_idx += 1

    summarize_and_save(out_json, mode, target_tokens, tokens_per_turn, tok_ms, tok_wall_s, tok_mem_gib, turns, {"load_s": round(load_s, 2)})


# ── Worker 2: llama.cpp (llama-server 1.1.0, -c 65536, prefix-cached) ────────
def run_llamacpp_worker(target_tokens: int, tokens_per_turn: int, out_json: Path) -> None:
    port = 18250
    log_path = Path("/tmp/llama_60k_mt.log")
    logf = open(log_path, "w")
    t_load0 = time.perf_counter()
    srv = subprocess.Popen(
        [
            "llama-server",
            "-m", GGUF_PATH,
            "-ngl", "99",
            "-c", str(UNBOUNDED_CTX),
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
        for _ in range(160):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
                break
            except Exception:
                time.sleep(0.25)
        load_s = time.perf_counter() - t_load0

        # Use Qwen3.5 chatML tags verbatim so llama.cpp prefix cache matches 100% across turns!
        acc_prompt = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        tok_ms: list[float] = []
        tok_wall_s: list[float] = []
        tok_mem_gib: list[float] = []
        turns: list[dict] = []

        t_start = time.perf_counter()
        turn_idx = 0
        decoded_total = 0
        while decoded_total < target_tokens:
            want = min(tokens_per_turn, target_tokens - decoded_total)
            acc_prompt += f"<|im_start|>user\n{turn_user_prompt(turn_idx)}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

            payload = {
                "prompt": acc_prompt,
                "n_predict": want,
                "temperature": 0.0,
                "top_k": 1,
                "ignore_eos": True,
                "stream": True,
                "cache_prompt": True,
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/completion",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )

            t_req0 = time.perf_counter()
            t_prev = None
            first_t = None
            timings = {}
            pieces: list[str] = []
            turn_ms_list: list[float] = []
            turn_mem_peak = pid_unified_mem_gib(srv.pid)
            turn_gen = 0

            with urllib.request.urlopen(req, timeout=600) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    ev = json.loads(line[5:].strip())
                    now = time.perf_counter()
                    if ev.get("timings"):
                        timings = ev["timings"]
                    content = ev.get("content", "")
                    if first_t is None:
                        first_t = now
                        t_prev = now
                        turn_gen += 1
                        if content:
                            pieces.append(content)
                        if ev.get("stop"):
                            break
                        continue
                    if ev.get("stop") and not content:
                        break
                    dt_ms = (now - t_prev) * 1000.0
                    t_prev = now
                    turn_gen += 1
                    if content:
                        pieces.append(content)
                    mem_g = pid_unified_mem_gib(srv.pid)
                    if mem_g > turn_mem_peak:
                        turn_mem_peak = mem_g
                    tok_ms.append(dt_ms)
                    tok_wall_s.append(now - t_start)
                    tok_mem_gib.append(mem_g)
                    turn_ms_list.append(dt_ms)

            # Record first token's decode latency as turn's median decode latency so len(tok_ms) == decoded_total
            if turn_gen >= 1:
                first_ms = statistics.median(turn_ms_list) if turn_ms_list else float(timings.get("predicted_per_token_ms", 18.0))
                tok_ms.insert(len(tok_ms) - len(turn_ms_list), first_ms)
                tok_wall_s.insert(len(tok_wall_s) - len(turn_ms_list), (first_t - t_start) if first_t else (time.perf_counter() - t_start))
                tok_mem_gib.insert(len(tok_mem_gib) - len(turn_ms_list), turn_mem_peak)
            decoded_total += turn_gen

            gen_text = "".join(pieces)
            acc_prompt += gen_text + "<|im_end|>\n"
            prefill_ms = float(timings.get("prompt_ms", ((first_t - t_req0) * 1000.0) if first_t else 0.0))
            cache_n = int(timings.get("cache_n", 0))
            prompt_n = int(timings.get("prompt_n", 0))
            active_ctx = cache_n + prompt_n + turn_gen

            turns.append({
                "turn": turn_idx,
                "decoded_cum": decoded_total,
                "active_ctx": active_ctx,
                "cache_n": cache_n,
                "prompt_new_tok": prompt_n,
                "prefill_ms": round(prefill_ms, 2),
                "gen_tok": turn_gen,
                "decode_med_ms": round(statistics.median(turn_ms_list), 2) if turn_ms_list else 0.0,
                "decode_max_ms": round(max(turn_ms_list), 2) if turn_ms_list else 0.0,
                "mem_gib": round(tok_mem_gib[-1], 3) if tok_mem_gib else 0.0,
                "mem_peak_gib": round(turn_mem_peak, 3),
                "wall_s": round(tok_wall_s[-1], 2) if tok_wall_s else 0.0,
            })

            if (turn_idx + 1) % 10 == 0 or decoded_total >= target_tokens or turn_idx < 2:
                print(
                    f"  [llama.cpp      ] turn={turn_idx+1:3d} | dec={decoded_total:5d}/{target_tokens} "
                    f"| ctx={active_ctx:5d} (hit={cache_n}, new={prompt_n}) | med={turns[-1]['decode_med_ms']:5.2f}ms "
                    f"| max={turns[-1]['decode_max_ms']:6.2f}ms | mem={turns[-1]['mem_gib']:.2f} GiB | wall={turns[-1]['wall_s']:6.1f}s",
                    flush=True,
                )
                summarize_and_save(out_json, "llamacpp", target_tokens, tokens_per_turn, tok_ms, tok_wall_s, tok_mem_gib, turns, {"load_s": round(load_s, 2)})

            turn_idx += 1

        summarize_and_save(out_json, "llamacpp", target_tokens, tokens_per_turn, tok_ms, tok_wall_s, tok_mem_gib, turns, {"load_s": round(load_s, 2)})
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()
        logf.close()


# ── Worker 3: Ollama (0.40.19, qwen3.5:4b, f16 KV, prefix-cached 0->60K) ────
def run_ollama_worker(target_tokens: int, tokens_per_turn: int, out_json: Path) -> None:
    subprocess.run(["pkill", "-f", "ollama"], capture_output=True)
    time.sleep(0.5)
    log_path = Path("/tmp/ollama_60k_mt.log")
    logf = open(log_path, "w")
    env = os.environ.copy()
    env.update({
        "OLLAMA_FLASH_ATTENTION": "1",
        "OLLAMA_KV_CACHE_TYPE": "f16",
        "OLLAMA_NUM_PARALLEL": "1",
        "OLLAMA_MAX_LOADED_MODELS": "1",
    })
    srv = subprocess.Popen(["ollama", "serve"], stdout=logf, stderr=logf, env=env)
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1)
                break
            except Exception:
                time.sleep(0.25)

        # Warm load model cleanly before timing
        t_load0 = time.perf_counter()
        wreq = urllib.request.Request(
            "http://127.0.0.1:11434/api/generate",
            data=json.dumps({
                "model": "qwen3.5:4b",
                "prompt": "Hi",
                "raw": True,
                "stream": False,
                "options": {"num_ctx": UNBOUNDED_CTX, "num_predict": 1, "temperature": 0.0},
            }).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(wreq, timeout=180) as resp:
            _ = json.loads(resp.read())
        load_s = time.perf_counter() - t_load0
        ollama_pids = find_ollama_pids()

        acc_prompt = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        tok_ms: list[float] = []
        tok_wall_s: list[float] = []
        tok_mem_gib: list[float] = []
        turns: list[dict] = []

        t_start = time.perf_counter()
        turn_idx = 0
        decoded_total = 0
        while decoded_total < target_tokens:
            want = min(tokens_per_turn, target_tokens - decoded_total)
            acc_prompt += f"<|im_start|>user\n{turn_user_prompt(turn_idx)}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

            payload = {
                "model": "qwen3.5:4b",
                "prompt": acc_prompt,
                "raw": True,
                "stream": True,
                "options": {
                    "num_ctx": UNBOUNDED_CTX,
                    "num_predict": want,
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

            t_req0 = time.perf_counter()
            t_prev = None
            first_t = None
            final_ev = {}
            pieces: list[str] = []
            turn_ms_list: list[float] = []
            ollama_pids = find_ollama_pids() or ollama_pids
            cur_mem = pids_unified_mem_gib(ollama_pids)
            turn_mem_peak = cur_mem
            step = 0
            turn_gen = 0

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
                    txt = ev.get("response", "")
                    if first_t is None:
                        first_t = now
                        t_prev = now
                        turn_gen += 1
                        if txt:
                            pieces.append(txt)
                        continue
                    dt_ms = (now - t_prev) * 1000.0
                    t_prev = now
                    turn_gen += 1
                    if txt:
                        pieces.append(txt)
                    if step % 8 == 0:
                        cur_mem = pids_unified_mem_gib(ollama_pids)
                        if cur_mem > turn_mem_peak:
                            turn_mem_peak = cur_mem
                    tok_ms.append(dt_ms)
                    tok_wall_s.append(now - t_start)
                    tok_mem_gib.append(cur_mem)
                    turn_ms_list.append(dt_ms)
                    step += 1

            if turn_gen >= 1:
                first_ms = statistics.median(turn_ms_list) if turn_ms_list else 18.0
                tok_ms.insert(len(tok_ms) - len(turn_ms_list), first_ms)
                tok_wall_s.insert(len(tok_wall_s) - len(turn_ms_list), (first_t - t_start) if first_t else (time.perf_counter() - t_start))
                tok_mem_gib.insert(len(tok_mem_gib) - len(turn_ms_list), cur_mem)
            decoded_total += turn_gen

            gen_text = "".join(pieces)
            acc_prompt += gen_text + "<|im_end|>\n"
            pe = int(final_ev.get("prompt_eval_count", 0))
            pd_ms = float(final_ev.get("prompt_eval_duration", 0)) / 1e6
            ec = int(final_ev.get("eval_count", turn_gen))

            turns.append({
                "turn": turn_idx,
                "decoded_cum": decoded_total,
                "active_ctx": pe + ec,
                "prompt_eval_count": pe,
                "prefill_ms": round(pd_ms, 2),
                "gen_tok": ec,
                "done_reason": final_ev.get("done_reason"),
                "decode_med_ms": round(statistics.median(turn_ms_list), 2) if turn_ms_list else 0.0,
                "decode_max_ms": round(max(turn_ms_list), 2) if turn_ms_list else 0.0,
                "mem_gib": round(tok_mem_gib[-1], 3) if tok_mem_gib else 0.0,
                "mem_peak_gib": round(turn_mem_peak, 3),
                "wall_s": round(tok_wall_s[-1], 2) if tok_wall_s else 0.0,
            })

            if (turn_idx + 1) % 10 == 0 or decoded_total >= target_tokens or turn_idx < 2:
                print(
                    f"  [Ollama         ] turn={turn_idx+1:3d} | dec={decoded_total:5d}/{target_tokens} "
                    f"| ctx={pe+ec:5d} | prefill={pd_ms:6.1f}ms | med={turns[-1]['decode_med_ms']:5.2f}ms "
                    f"| max={turns[-1]['decode_max_ms']:6.2f}ms | mem={turns[-1]['mem_gib']:.2f} GiB | wall={turns[-1]['wall_s']:6.1f}s",
                    flush=True,
                )
                summarize_and_save(out_json, "ollama", target_tokens, tokens_per_turn, tok_ms, tok_wall_s, tok_mem_gib, turns, {"load_s": round(load_s, 2)})

            turn_idx += 1

        summarize_and_save(out_json, "ollama", target_tokens, tokens_per_turn, tok_ms, tok_wall_s, tok_mem_gib, turns, {"load_s": round(load_s, 2)})
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()
        subprocess.run(["pkill", "-f", "ollama"], capture_output=True)
        logf.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-tokens", type=int, default=DEFAULT_TARGET_TOKENS)
    ap.add_argument("--tokens-per-turn", type=int, default=TOKENS_PER_TURN)
    ap.add_argument("--methods", nargs="+", default=METHOD_ORDER)
    ap.add_argument("--worker-mode", type=str, default=None)
    ap.add_argument("--out-json", type=str, default=None)
    args = ap.parse_args()

    if args.worker_mode is not None:
        out_p = Path(args.out_json)
        if args.worker_mode in ("no_streaming", "dynamic_sink", "ring_metal"):
            run_mlx_worker(args.worker_mode, args.target_tokens, args.tokens_per_turn, out_p)
        elif args.worker_mode == "llamacpp":
            run_llamacpp_worker(args.target_tokens, args.tokens_per_turn, out_p)
        elif args.worker_mode == "ollama":
            run_ollama_worker(args.target_tokens, args.tokens_per_turn, out_p)
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows = {}
    for m in args.methods:
        s_pre = wait_quiet_gpu(max_gpu_w=4.0, max_wait_s=30.0)
        print(f"\n=== Starting {METHOD_LABELS[m]} ({args.target_tokens:,} decoded tokens, gpu={s_pre['gpu_power_w']:.2f}W, temp={s_pre['die_temp_c']:.1f}C) ===", flush=True)
        out_j = OUT_DIR / f"{m}.json"
        env = os.environ.copy()
        env["PYTHONPATH"] = "."
        subprocess.run(
            [
                sys.executable,
                __file__,
                "--worker-mode", m,
                "--target-tokens", str(args.target_tokens),
                "--tokens-per-turn", str(args.tokens_per_turn),
                "--out-json", str(out_j),
            ],
            check=True,
            env=env,
        )
        s_post = sample_sensors()
        rec = json.loads(out_j.read_text())
        rec["sensors_pre"] = s_pre
        rec["sensors_post"] = s_post
        out_j.write_text(json.dumps(rec))
        summary_rows[m] = {k: rec[k] for k in rec if k not in ("tok_ms", "tok_wall_s", "tok_mem_gib", "turns")}
        print(
            f"=== Finished {METHOD_LABELS[m]} | dec={rec['decoded_tokens']:,} | wall={rec['total_wall_s']:.1f}s "
            f"| overall={rec['overall_tok_s']:.1f} tok/s | med={rec['median_ms']:.2f}ms | p99={rec['p99_ms']:.2f}ms "
            f"| max={rec['max_ms']:.1f}ms | mem={rec['mem_start_gib']:.2f}->{rec['mem_end_gib']:.2f} (pk {rec['mem_peak_gib']:.2f}) GiB ===",
            flush=True,
        )
        time.sleep(3.0)

    (OUT_DIR / "summary_60k.json").write_text(json.dumps(summary_rows, indent=2))
    print(f"\nSaved summary -> {OUT_DIR / 'summary_60k.json'}", flush=True)


if __name__ == "__main__":
    main()
