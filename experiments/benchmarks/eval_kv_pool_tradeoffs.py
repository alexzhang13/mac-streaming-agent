"""Real M4 Pro Benchmark: GlobalKVPool Tradeoff Space (`unbounded` vs `evict_main` vs `cap_parallel` vs `spill_main`).

Measures four policies head-to-head on real `Qwen3.5-4B-MLX-4bit` (`HF_HUB_OFFLINE=1`,
`256 MB` MLX cache cap) under a 12K-token live main window + a real OOLONG 256K
sub-agent map-reduce burst executed inside the macOS `sandbox-exec` REPL (`SandboxedRepl`)
reading a read-only mounted `CONTEXT_DIR`:

  1. Peak OS Footprint (MB) sampled continuously during the sub-agent burst
  2. Sub-Agent Burst Wall Time (s) & Aggregate Throughput (tok/s)
  3. Pool Transition Overhead (shrink / SSD spill + restore ms)
  4. Post-Burst Main-Agent Direct Recall (early in-window fact @ ~2.5K vs recent @ ~10.8K)
  5. Post-Burst Recovery Recall when `evict_main` falls back to `FolderIndex.search()`

Run with: `uv run python experiments/benchmarks/eval_kv_pool_tradeoffs.py`
"""

from __future__ import annotations

import gc
import json
import os
import re
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlx.core as mx
from mlx_lm.generate import BatchGenerator
from mlx_lm.sample_utils import make_sampler

from core.harness.pool import GlobalKVPool, estimate_stream_geometry
from core.harness.streaming import StreamingLLM
from core.memory import FolderIndex, MemoryFolder
from core.monitor import process_bytes
from core.runtime.loading import load_model
from core.sandbox import SandboxedRepl

MODEL_REPO = "mlx-community/Qwen3.5-4B-MLX-4bit"
OOLONG_PATH = Path(__file__).resolve().parent / "data" / "oolong" / "trec_coarse_256k.json"
RESULTS_DIR = Path(__file__).resolve().parent / "results" / "bench_g_kv_pool"
_GREEDY = make_sampler(temp=0.0)

_SUB_SYS = (
    "Classify each numbered question into ONE TREC code: N=numeric, H=human, E=entity, "
    "D=description, L=location, A=abbreviation. Output ONLY '<num>:<CODE>' lines."
)


class _PeakRAMSampler:
    """Samples OS physical footprint (`proc_pid_rusage`) every 50 ms during a burst."""

    def __init__(self) -> None:
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            b = process_bytes()
            if b > self.peak_bytes:
                self.peak_bytes = b
            time.sleep(0.05)

    def __enter__(self) -> "_PeakRAMSampler":
        self.peak_bytes = process_bytes()
        self._thread.start()
        return self

    def __exit__(self, *args) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        b = process_bytes()
        if b > self.peak_bytes:
            self.peak_bytes = b


def _filler_block(i: int) -> str:
    return (
        f"[Workday Log #{i:02d}] Reviewed Apple Silicon unified memory counters, MLX Metal buffer "
        f"recycling latencies, Vision OCR dHash skip rates, and SQLite WAL FTS5 query benchmarks. "
        f"Checked Activity Monitor wired/compressed memory ratios and verified 60 Hz UI frame pacing "
        f"across Safari, Cursor, Terminal, and Preview while drafting the TinyML systems evaluation. "
        f"Confirmed zero cloud calls, offline HF cache operation, and clean kernel Seatbelt isolation "
        f"for the sandboxed Python REPL worker reading the context folder. Additional notes on KV cache "
        f"rotation in bfloat16, Gated DeltaNet recurrent state sizing, DVFS eco-gear duty cycling, and "
        f"bounded background memory footprints on 24 GB consumer MacBooks during sustained deep work. "
        f"Reviewed git diff hunks, unit test execution speeds, and benchmark CSV schemas carefully."
    )


def _build_main_stream_and_memory(model, tokenizer, mem_dir: Path) -> tuple[StreamingLLM, MemoryFolder, FolderIndex]:
    """Build a ~10K-token live main StreamingLLM (12K budget) with 2 planted facts logged to memory."""
    folder = MemoryFolder(mem_dir)
    index = FolderIndex(folder, mem_dir.parent / "memory.index.db")
    sys_p = (
        "You are TinyJarvis, a precise local assistant. Answer concisely in 1 sentence using only "
        "what is in your context. If you cannot see the information, say 'Not in my current window.'"
    )
    stream = StreamingLLM(model, tokenizer, sys_p, budget=12288, sampler=_GREEDY)

    base_ts = 1_700_000_000.0
    # 72 blocks (~10,000 tokens total -> fits inside 12,288 window with zero eviction yet!)
    for i in range(72):
        if i == 10:
            body = (
                "EARLY CRITICAL NOTE (09:15 AM): The staging deploy token is HELIOS-8841 "
                "and the backup gateway port is 9120.\n" + _filler_block(i)
            )
        elif i == 66:
            body = (
                "RECENT CRITICAL NOTE (04:45 PM): The sprint lead is Priya Patel "
                "and the target release version is v2.4.\n" + _filler_block(i)
            )
        else:
            body = _filler_block(i)
        folder.log_observation(f"[OBS #{i:02d}]\n{body}", ts=base_ts + i * 180.0)
        ids = stream._encode(f"[OBS #{i:02d}] {body}\n")
        stream._feed(stream.pending + ids if not stream.tokens else ids)
        stream.pending = []
    index.refresh()
    mx.clear_cache()
    return stream, folder, index


def _run_batched_subagents(
    model,
    tokenizer,
    tasks: list[dict[str, str]],
    *,
    parallel: int,
    max_tokens: int = 130,
) -> tuple[list[str], int, float]:
    """Execute depth-1 sub-agent tasks via `BatchGenerator` with explicit batch width `parallel`."""
    encoded = []
    for t in tasks:
        rendered = tokenizer.apply_chat_template(
            [{"role": "system", "content": _SUB_SYS}, {"role": "user", "content": t["context"] + "\n" + t["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        encoded.append(tokenizer.encode(rendered, add_special_tokens=False))

    t0 = time.perf_counter()
    gen = BatchGenerator(
        model,
        max_tokens=max_tokens,
        stop_tokens=[[tid] for tid in tokenizer.eos_token_ids],
        sampler=_GREEDY,
        completion_batch_size=parallel,
        prefill_batch_size=parallel,
    )
    try:
        uids = gen.insert(encoded, [max_tokens] * len(encoded))
        results = {uid: [] for uid in uids}
        total_gen_toks = 0
        while responses := gen.next_generated():
            for r in responses:
                if r.finish_reason != "stop":
                    results[r.uid].append(r.token)
                    total_gen_toks += 1
        answers = [tokenizer.decode(results[uid]).strip() for uid in uids]
    finally:
        gen.close()
        mx.clear_cache()
    dt = time.perf_counter() - t0
    return answers, total_gen_toks, dt


def _ask_main(stream: StreamingLLM, question: str) -> str:
    return "".join(stream.reply(question, max_tokens=40)).strip()


def run_policy(model, tokenizer, ctx_file: Path, policy: str, *, pool_mb: float = 480.0) -> dict[str, Any]:
    print(f"\n--- Policy: {policy} (pool_mb={pool_mb:.0f} MiB, requested_slots=4, 16 real OOLONG batches) ---", flush=True)
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        stream, folder, index = _build_main_stream_and_memory(model, tokenizer, td_path / "memory")
        kv_per_tok, fixed_bytes = estimate_stream_geometry(stream)
        base_ram_mb = process_bytes() / (1024**2)
        main_ctx_before = stream.context
        main_kv_before_mb = stream.cache_bytes / (1024**2)
        print(
            f"  Main stream ready: {main_ctx_before:,} tok | KV+GDN={main_kv_before_mb:.1f} MiB "
            f"(kv={kv_per_tok/1024:.0f} KB/tok, gdn={fixed_bytes/(1024**2):.1f} MiB) | OS RAM={base_ram_mb:.0f} MB",
            flush=True,
        )

        pool = GlobalKVPool(policy=policy, pool_mb=pool_mb, min_main_window=1536, spill_dir=td_path / "spill")
        burst_stats: dict[str, Any] = {}

        def _subagents_handler(tasks: list[dict[str, str]], max_tokens: int = 130) -> list[str]:
            with pool.reserve(stream, requested_slots=4, sub_budget_tokens=2048) as res:
                with _PeakRAMSampler() as sampler:
                    ans, gen_toks, burst_s = _run_batched_subagents(
                        model, tokenizer, tasks, parallel=res.granted_slots, max_tokens=max_tokens
                    )
                burst_stats.update({
                    "granted_slots": res.granted_slots,
                    "main_tokens_during": res.main_tokens_during,
                    "evicted_tokens": res.evicted_tokens,
                    "shrink_or_spill_ms": res.shrink_or_spill_ms,
                    "burst_s": round(burst_s, 2),
                    "gen_tokens": gen_toks,
                    "agg_gen_tps": round(gen_toks / max(1e-3, burst_s), 1),
                    "peak_ram_mb": round(sampler.peak_bytes / (1024**2), 1),
                })
            # Grab restore_ms after exiting `with pool.reserve(...)`!
            assert pool.last_reservation is not None
            burst_stats["restore_ms"] = pool.last_reservation.restore_ms
            return ans

        repl = SandboxedRepl(
            folder.root,
            handlers={"subagents": _subagents_handler},
            read_only=("log", "sent"),
            extra_read_only=(ctx_file.parent,),
            timeout_s=120.0,
        )
        try:
            # Real Seatbelt-sandboxed REPL code reading CONTEXT_DIR/ctx9.txt and dispatching 16x25=400 TREC lines!
            repl_code = """
lines = [l.split(' || Instance: ', 1)[1].strip() for l in (CONTEXT_DIR / 'ctx9.txt').read_text().splitlines() if ' || Instance: ' in l][:400]
tasks = [('Classify each line:', '\\n'.join(f'{i+1}. {x}' for i, x in enumerate(lines[k:k+25]))) for k in range(0, len(lines), 25)]
outs = subagents(tasks, max_tokens=130)
parsed = sum(len(re.findall(r'\\d+\\s*:\\s*[NHEDLA]\\b', o)) for o in outs)
print(f'PARSED={parsed}/{len(lines)}')
"""
            repl_out = repl.run(repl_code)
        finally:
            repl.close()

        m_parsed = re.search(r"PARSED=(\d+)/(\d+)", repl_out)
        parsed_ok = int(m_parsed.group(1)) if m_parsed else 0
        parsed_tot = int(m_parsed.group(2)) if m_parsed else 400

        # Post-burst main-agent recall (directly from main stream's surviving KV cache, NO RAG!)
        ans_early = _ask_main(stream, "What is the staging deploy token and backup gateway port from the early note?")
        early_direct_ok = ("helios-8841" in ans_early.lower()) and ("9120" in ans_early.lower())

        ans_recent = _ask_main(stream, "Who is the sprint lead and target release version from the recent note?")
        recent_direct_ok = ("priya patel" in ans_recent.lower()) and ("2.4" in ans_recent.lower())

        # Fallback recovery with FolderIndex.search() (chronological BM25) if direct recall missed
        t_rec = time.perf_counter()
        hits = index.search("staging deploy token HELIOS backup gateway port", k=3, chronological=True)
        rag_ms = (time.perf_counter() - t_rec) * 1000.0
        rag_ctx = "\n".join(h["text"] for h in hits)
        early_with_rag_ok = early_direct_ok
        if not early_direct_ok:
            s_rag = StreamingLLM(model, tokenizer, "Answer in 1 short sentence.", budget=2048, sampler=_GREEDY)
            ans_rag = "".join(s_rag.reply(f"Retrieved log:\n{rag_ctx}\n\nWhat is the staging deploy token and backup gateway port?", max_tokens=40))
            early_with_rag_ok = ("helios-8841" in ans_rag.lower()) and ("9120" in ans_rag.lower())

        index.close()
        del stream
        gc.collect()
        mx.clear_cache()

    rec = {
        "policy": policy,
        "pool_mb": pool_mb,
        "base_ram_mb": round(base_ram_mb, 1),
        "main_tokens_before": main_ctx_before,
        "main_kv_before_mb": round(main_kv_before_mb, 1),
        "parsed_lines": f"{parsed_ok}/{parsed_tot}",
        "early_direct_ok": early_direct_ok,
        "recent_direct_ok": recent_direct_ok,
        "early_with_rag_ok": early_with_rag_ok,
        "rag_recovery_ms": round(rag_ms, 2),
        "ans_early": ans_early,
        "ans_recent": ans_recent,
        **burst_stats,
    }
    print(
        f"  => {policy:<12} | slots={rec['granted_slots']} | burst={rec['burst_s']:5.2f}s ({rec['agg_gen_tps']:5.1f} tok/s) | "
        f"peakRAM={rec['peak_ram_mb']:.0f} MB (+{rec['peak_ram_mb']-base_ram_mb:+.0f} MB) | "
        f"shrink/spill={rec['shrink_or_spill_ms']:.1f}ms, restore={rec['restore_ms']:.1f}ms | "
        f"evicted={rec['evicted_tokens']:,} tok | early={early_direct_ok} (w/RAG={early_with_rag_ok}), recent={recent_direct_ok} | lines={rec['parsed_lines']}",
        flush=True,
    )
    return rec


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    oolong = json.loads(OOLONG_PATH.read_text(encoding="utf-8"))

    print(f"Loading {MODEL_REPO} (HF_HUB_OFFLINE=1, 256 MB MLX cache cap)...", flush=True)
    model, tokenizer = load_model(MODEL_REPO)
    mx.set_cache_limit(256 * 1024 * 1024)
    mx.clear_cache()

    results = []
    with tempfile.TemporaryDirectory() as ctx_td:
        ctx_file = Path(ctx_td) / "ctx9.txt"
        ctx_file.write_text(oolong["contexts"]["9"], encoding="utf-8")
        for policy in ("unbounded", "evict_main", "cap_parallel", "spill_main"):
            results.append(run_policy(model, tokenizer, ctx_file, policy, pool_mb=512.0))

    del model, tokenizer
    gc.collect()
    mx.clear_cache()

    out = {"model": MODEL_REPO, "pool_mb": 512.0, "policies": results}
    out_file = RESULTS_DIR / "summary.json"
    out_file.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved GlobalKVPool tradeoff results to {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
