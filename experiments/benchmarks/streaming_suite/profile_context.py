"""Controlled memory + decode-speed sweep over context length, one KV configuration per process.

Every configuration is fed the same real ProAgentBench observation text, in the same user turns, through
the same `StreamingLLM` code path. At each checkpoint it measures, with the stream rolled back afterwards
so measurements never feed the context:
  - decode: 64 greedy tokens, per-token latency (model call + mx.eval, no pacing), median of the last 48;
  - prefill: tokens/s over the segment fed since the previous checkpoint;
  - memory: process phys_footprint, MLX active, MLX peak since the previous checkpoint, KV-cache bytes.

Configurations:
  stock_bf16      growing mlx_lm KVCache, bf16, stock attention   (full-context ReAct baseline)
  stock_q8        growing mlx_lm QuantizedKVCache, 8-bit g64      (quantization without eviction)
  ring_bf16       16K Ring-KV, bf16, custom kernels
  ring_q8         16K Ring-KV, q8, custom kernels                 (TinyJarvis default)
  ring_q4         16K Ring-KV, q4, custom kernels
  ring_q8_stock   16K Ring-KV, q8, stock MLX attention (use_custom_kernels=False)

Usage:
  HF_HUB_OFFLINE=1 uv run python -m experiments.benchmarks.streaming_suite.profile_context --config ring_q8
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.benchmarks.streaming_suite import (  # noqa: E402
    DATA_ROOT,
    RESULTS_ROOT,
    _stream_kv_bytes,
    check_memory_preflight,
    create_unbounded_kv_stream,
    install_feed_timer,
    read_process_memory_mb,
)

CONFIGS = ("stock_bf16", "stock_q8", "ring_bf16", "ring_q8", "ring_q4", "ring_q8_stock")
SYSTEM = "You are a local macOS assistant observing a continuous stream of desktop events."


def corpus_turns(turn_chars: int = 6000) -> list[str]:
    """Real desktop observation text (ProAgentBench, all participants), cut into fixed-size user turns."""
    data = json.loads((DATA_ROOT / "proagentbench" / "stream_200.json").read_text(encoding="utf-8"))
    parts = []
    for pid in sorted(data["sessions"]):
        for ev in data["sessions"][pid]:
            parts.append(f"App: {ev['app']} | Window: {ev['window']} | Duration: {ev['duration_s']}s\n"
                         f"Summary: {ev.get('summary', '')}\n{str(ev.get('detail', ''))[:600]}")
    text = "\n\n".join(parts)
    return [text[i : i + turn_chars] for i in range(0, len(text), turn_chars)]


def make_stream(config: str, model, tokenizer, budget: int):
    from mlx_lm.sample_utils import make_sampler

    from core.harness.streaming import StreamingLLM

    sampler = make_sampler(temp=0.0)
    if config == "stock_bf16":
        return create_unbounded_kv_stream(model, tokenizer, SYSTEM, sampler=sampler)
    if config == "stock_q8":
        from mlx_lm.models.cache import KVCache, QuantizedKVCache

        st = create_unbounded_kv_stream(model, tokenizer, SYSTEM, sampler=sampler)
        cls = type(st)

        class QuantStream(cls):  # same stream, every attention layer's cache is 8-bit quantized
            def reset(self):
                super().reset()
                self.cache = [QuantizedKVCache(group_size=64, bits=8) if isinstance(c, KVCache) else c for c in self.cache]
                self._kv_layers = [c for c in self.cache if isinstance(c, QuantizedKVCache)]

            def mark(self):
                return (len(self.tokens), list(self.pending), [int(c.offset) for c in self._kv_layers],
                        [[a for a in c.cache] for c in self.cache if not isinstance(c, QuantizedKVCache)])

            def rollback(self, mark):
                import mlx.core as mx

                n, pend, offs, rec = mark
                ki = ri = 0
                for c in self.cache:
                    if isinstance(c, QuantizedKVCache):
                        c.offset = offs[ki]
                        ki += 1
                    else:
                        for j, a in enumerate(rec[ri]):
                            c.cache[j] = a
                        ri += 1
                self.tokens, self.pending = self.tokens[:n], list(pend)
                mx.eval([c.state for c in self.cache])

        return QuantStream(model, tokenizer, SYSTEM, budget=1_048_576, sampler=sampler, kv_mode="bf16",
                           use_ring=False, use_custom_kernels=False)
    kv = {"ring_bf16": "bf16", "ring_q8": "q8", "ring_q4": "q4", "ring_q8_stock": "q8"}[config]
    return StreamingLLM(model, tokenizer, SYSTEM, budget=budget, sampler=sampler, kv_mode=kv,
                        use_custom_kernels=(config != "ring_q8_stock"), speculative=False)


def measure_decode(stream, rows: list, n: int = 64) -> list[float]:
    mark = stream.mark()
    start = len(rows)
    try:
        logprobs = stream._feed(stream.pending + stream.opener)
        for _ in range(n):
            tok = int(logprobs.argmax(axis=-1).item())
            logprobs = stream._feed([tok])
    finally:
        stream.rollback(mark)
    return [r[3] for r in rows[start:] if r[2] == 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=CONFIGS, required=True)
    ap.add_argument("--model", default="mlx-community/Qwen3.5-4B-MLX-4bit")
    ap.add_argument("--budget", type=int, default=16384)
    ap.add_argument("--max-ctx", type=int, default=131072)
    ap.add_argument("--checkpoints", default="1024,2048,4096,8192,12288,16384,24576,32768,49152,65536,81920,98304,114688,131072")
    ap.add_argument("--max-proc-gib", type=float, default=12.0)
    ap.add_argument("--max-host-gib", type=float, default=28.5)
    ap.add_argument("--out-dir", default=str(RESULTS_ROOT / "paper" / "context_sweep"))
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    gate = check_memory_preflight(max_used_gib=args.max_host_gib - 4.0)
    print(f"[preflight] {gate}", flush=True)
    if not gate["ok"]:
        raise SystemExit("memory preflight failed")

    import mlx.core as mx

    from core.runtime.loading import load_model

    model, tokenizer = load_model(args.model)
    mx.set_cache_limit(256 * 1024 * 1024)  # same as TinyJarvisAgent
    weights_mb = read_process_memory_mb()
    stream = make_stream(args.config, model, tokenizer, args.budget)
    rows: list = []
    install_feed_timer(stream, rows, time.perf_counter())
    turns = corpus_turns()
    cps = [c for c in (int(x) for x in args.checkpoints.split(",")) if c <= args.max_ctx]
    mx.reset_peak_memory()
    points, ti, seg_start, stopped = [], 0, 0, ""
    t0 = time.perf_counter()
    for cp in cps:
        while stream.fed < cp:
            stream.feed(turns[ti % len(turns)])
            ti += 1
        seg = [r for r in rows[seg_start:] if r[2] > 1]
        pre_tok, pre_ms = sum(r[2] for r in seg), sum(r[3] for r in seg)
        mem = read_process_memory_mb()
        interval_peak = mx.get_peak_memory() / 2**20
        dec = measure_decode(stream, rows)
        mx.reset_peak_memory()
        seg_start = len(rows)
        tail = dec[16:] or dec
        pt = {
            "fed_tokens": int(stream.fed),
            "context_tokens": int(stream.context),
            "kv_cache_mb": round(_stream_kv_bytes(stream) / 2**20, 2),
            "phys_footprint_mb": mem["phys_footprint_mb"],
            "mlx_active_mb": mem["mlx_active_mb"],
            "mlx_cache_mb": mem["mlx_cache_mb"],
            "mlx_interval_peak_mb": round(interval_peak, 2),
            "decode_ms_median": round(statistics.median(tail), 3),
            "decode_ms_p90": round(sorted(tail)[int(0.9 * (len(tail) - 1))], 3),
            "decode_tok_s": round(1000.0 / statistics.median(tail), 2),
            "prefill_tok_s_segment": round(pre_tok / (pre_ms / 1000.0), 1) if pre_ms else None,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        points.append(pt)
        print(json.dumps(pt), flush=True)
        if mem["phys_footprint_mb"] / 1024 > args.max_proc_gib:
            stopped = f"process {mem['phys_footprint_mb'] / 1024:.2f} GiB > {args.max_proc_gib}"
            break
        host = check_memory_preflight(max_used_gib=args.max_host_gib)
        if not host["ok"]:
            stopped = f"host {host['mem_used_gib']} GiB / swapout {host['swapout_mbps']} MB/s"
            break
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    import platform
    import subprocess

    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    (out / f"{args.config}.json").write_text(json.dumps({
        "config": args.config, "model": args.model, "budget": args.budget, "machine": chip,
        "macos": platform.mac_ver()[0], "weights_loaded": weights_mb, "stopped": stopped,
        "nax_prefill_env": os.environ.get("TINYJARVIS_NAX_PREFILL", "default"), "points": points,
    }, indent=2))
    print(f"saved {out / (args.config + '.json')} stopped={stopped!r}", flush=True)


if __name__ == "__main__":
    main()
