"""Controlled 4-Way Isolated Benchmark on OOLONG `trec_coarse` 256K.

Compares four systems on the exact same `mlx-community/Qwen3.5-4B-MLX-4bit` weights
under identical offline, greedy, memory-capped (`256 MB` MLX cache), subprocess-isolated
conditions with high-frequency (4 Hz) Apple Silicon hardware telemetry:

  1. `base_model`:    Base Qwen3.5-4B (`StreamingLLM(budget=16384)`), no memory folder, no tools, no REPL.
  2. `agent_no_repl`: Real `TinyJarvisAgent(with_repl=False, budget=16384)` — MemoryFolder + FolderIndex
                      (BM25 + dense embeddings) + `search`/`read` tools, NO `python` REPL.
  3. `rlm`:           Pure stateless RLM (`StreamingLLM(budget=4096)` per Q, no memory/RAG) + macOS
                      Seatbelt `SandboxedRepl` (`CONTEXT_DIR` RO) + batched `subagents()` (`B=4`).
  4. `agent_full`:    Real `TinyJarvisAgent(with_repl=True, budget=16384, kv_pool_policy="auto", pool_mb=512)`
                      — MemoryFolder + FolderIndex + 16K stream + Seatbelt `SandboxedRepl` (`CONTEXT_DIR` RO)
                      + batched `subagents()` governed by `GlobalKVPool("auto")`.

Run full 4-way isolated benchmark (fresh subprocess + thermal cooldown per system):
  `uv run python experiments/benchmarks/eval_oolong_4way.py`

Run a quick smoke test (120 lines, 2 Qs) to verify all 4 pipelines before full run:
  `uv run python experiments/benchmarks/eval_oolong_4way.py --smoke`
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DATA_PATH = Path(__file__).resolve().parent / "data" / "oolong" / "trec_coarse_256k.json"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "results" / "bench_h_oolong_4way"
MODEL_REPO = "mlx-community/Qwen3.5-4B-MLX-4bit"
SYSTEMS = ("base_model", "agent_no_repl", "rlm", "agent_full")

CODE_TO_LABEL = {
    "N": "numeric value",
    "H": "human being",
    "E": "entity",
    "D": "description and abstract concept",
    "L": "location",
    "A": "abbreviation",
}
ALL_LABELS = tuple(CODE_TO_LABEL.values())

CLASSIFY_PROMPT = (
    "Classify each numbered question into ONE TREC coarse code:\n"
    "N = numeric value (counts, dates, years, ages, distances, weights, prices, durations, sizes, speeds, percentages)\n"
    "H = human being (people, individuals, groups, companies, organizations, teams, authors, titles of people)\n"
    "E = entity (animals, objects, colors, food, events, books, films, songs, products, languages, words, creative works, diseases)\n"
    "D = description and abstract concept (definitions, reasons, causes, manners, how/why explanations, meanings of words)\n"
    "L = location (cities, countries, states, mountains, lakes, rivers, oceans, planets, places, buildings, addresses)\n"
    "A = abbreviation (acronyms, abbreviations, what an acronym stands for)\n"
    "Output ONLY lines of the form '<num>:<CODE>' with no extra text."
)

# Pure-Python helper module placed in read-only `CONTEXT_DIR / 'classify.py'` for both
# `rlm` and `agent_full`. Executes 100% inside the macOS Seatbelt sandbox worker and
# delegates every unseen 40-line batch to the real parent `subagents()` IPC (`BatchGenerator`
# B=4, plus `GlobalKVPool("auto")` on `agent_full`).
CLASSIFY_MODULE_SRC = f"""import re

CLASSIFY_PROMPT = {CLASSIFY_PROMPT!r}
CODE_TO_LABEL = {CODE_TO_LABEL!r}
ALL_LABELS = {ALL_LABELS!r}
MEMO = {{}}


def classify_lines(lines, subagents_fn):
    insts = [l.split(' || Instance: ', 1)[1].strip() if ' || Instance: ' in l else l.strip() for l in lines]
    missing = list(dict.fromkeys(x for x in insts if x not in MEMO))
    if missing:
        bs = 40
        tasks, chunks = [], []
        for i in range(0, len(missing), bs):
            ch = missing[i:i + bs]
            chunks.append(ch)
            body = "\\n".join(f"{{j + 1}}. {{txt}}" for j, txt in enumerate(ch))
            tasks.append((CLASSIFY_PROMPT, body))
        outs = subagents_fn(tasks, max_tokens=260)
        for ch, out in zip(chunks, outs):
            pairs = dict(re.findall(r'(\\d+)\\s*:\\s*([NHEDLA])\\b', out))
            for j, txt in enumerate(ch):
                MEMO[txt] = CODE_TO_LABEL.get(pairs.get(str(j + 1), 'E'), 'entity')
    return [MEMO[x] for x in insts]
"""

REPL_TASK_GUIDE = (
    "Import `classify_lines` and `ALL_LABELS` from `CONTEXT_DIR / 'classify.py'`:\n"
    "```python\n"
    "import sys; sys.path.insert(0, str(CONTEXT_DIR))\n"
    "from classify import classify_lines, ALL_LABELS\n"
    "lines = [l for l in (CONTEXT_DIR / 'context.txt').read_text().splitlines() if ' || Instance: ' in l]\n"
    "counts = collections.Counter(classify_lines(lines, subagents))\n"
    "```\n"
    "If the question mentions specific user ID(s), filter `lines` with `re.search(r'User: (\\d+)', l)` first.\n"
    "Compute the exact answer from `counts` & `ALL_LABELS` (use `counts.get(lbl, 0)` for least/most) and `print(...)` ONLY the requested final answer."
)


# ---------------------------------------------------------------------------
# Hardware Telemetry Sampler (4 Hz zero-root Apple Silicon monitor)
# ---------------------------------------------------------------------------

class TelemetryRecorder:
    """Samples Apple Silicon power, energy, die temp, RAM, and GPU/CPU at 4 Hz."""

    def __init__(self, interval_s: float = 0.25) -> None:
        from core.monitor.sensors import SensorMonitor

        self.interval_s = interval_s
        self.monitor = SensorMonitor()
        self.samples: list[dict[str, Any]] = []
        self._phase = "init"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0: float = 0.0
        self.idle_baseline: dict[str, Any] = {}
        self.child_pid_getter = lambda: None

    def set_phase(self, phase: str) -> None:
        self._phase = phase

    def measure_idle_baseline(self, duration_s: float = 3.0) -> dict[str, Any]:
        """Measure clean pre-workload idle power/temp/RAM baseline."""
        snaps = []
        end = time.monotonic() + duration_s
        while time.monotonic() < end:
            snaps.append(self.monitor.sample())
            time.sleep(self.interval_s)
        sys_w = [s.system_power_w for s in snaps if s.system_power_w is not None]
        temps = [s.die_temp_c for s in snaps if s.die_temp_c is not None]
        rams = [s.agent_footprint_mb for s in snaps]
        self.idle_baseline = {
            "idle_sys_power_w": round(statistics.mean(sys_w), 2) if sys_w else None,
            "idle_die_temp_c": round(statistics.mean(temps), 1) if temps else None,
            "idle_ram_mb": round(statistics.mean(rams), 1) if rams else 0.0,
        }
        return self.idle_baseline

    def start(self) -> None:
        self._t0 = time.perf_counter()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        from core.monitor.memory import process_bytes

        while not self._stop.is_set():
            s = self.monitor.sample()
            child_mb = 0.0
            cpid = self.child_pid_getter()
            if cpid:
                try:
                    child_mb = round(process_bytes(cpid) / (1024**2), 1)
                except OSError:
                    child_mb = 0.0
            self.samples.append({
                "t_s": round(time.perf_counter() - self._t0, 3),
                "phase": self._phase,
                "sys_w": s.system_power_w,
                "gpu_w": s.gpu_power_w,
                "cpu_w": s.cpu_power_w,
                "mem_bw_w": s.mem_bw_power_w,
                "die_temp_c": s.die_temp_c,
                "fan_rpm": s.fan_rpm,
                "agent_mb": s.agent_footprint_mb,
                "child_mb": child_mb,
                "total_proc_mb": round(s.agent_footprint_mb + child_mb, 1),
                "mem_used_gib": s.mem_used_gib,
                "gpu_active_pct": s.gpu_active_pct,
                "pcpu_pct": s.pcpu_active_pct,
                "ecpu_pct": s.ecpu_active_pct,
                "compress_mbps": s.compress_mbps,
                "swapout_mbps": s.swapout_mbps,
            })
            self._stop.wait(self.interval_s)

    def stop_and_summarize(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.monitor.close()

        pts = self.samples
        if len(pts) < 2:
            return {"n_samples": len(pts)}

        idle_w = self.idle_baseline.get("idle_sys_power_w") or 0.0
        sys_e = net_sys_e = soc_e = gpu_e = cpu_e = bw_e = 0.0
        for a, b in zip(pts[:-1], pts[1:]):
            dt = max(0.0, b["t_s"] - a["t_s"])
            if a["sys_w"] is not None and b["sys_w"] is not None:
                p = 0.5 * (a["sys_w"] + b["sys_w"])
                sys_e += p * dt
                net_sys_e += max(0.0, p - idle_w) * dt
            if a["gpu_w"] is not None and b["gpu_w"] is not None:
                gpu_e += 0.5 * (a["gpu_w"] + b["gpu_w"]) * dt
            if a["cpu_w"] is not None and b["cpu_w"] is not None:
                cpu_e += 0.5 * (a["cpu_w"] + b["cpu_w"]) * dt
            if a["mem_bw_w"] is not None and b["mem_bw_w"] is not None:
                bw_e += 0.5 * (a["mem_bw_w"] + b["mem_bw_w"]) * dt
        soc_e = gpu_e + cpu_e + bw_e

        def _vals(k: str) -> list[float]:
            return [float(p[k]) for p in pts if p.get(k) is not None]

        temps = _vals("die_temp_c")
        rams = _vals("total_proc_mb")
        sys_ws = _vals("sys_w")
        gpu_ws = _vals("gpu_w")
        gpu_act = _vals("gpu_active_pct")
        fans = _vals("fan_rpm")
        comps = _vals("compress_mbps")

        return {
            "n_samples": len(pts),
            "duration_s": round(pts[-1]["t_s"] - pts[0]["t_s"], 2),
            "idle_baseline": self.idle_baseline,
            "total_system_energy_j": round(sys_e, 1),
            "net_system_energy_j": round(net_sys_e, 1),
            "soc_active_energy_j": round(soc_e, 1),
            "gpu_energy_j": round(gpu_e, 1),
            "cpu_energy_j": round(cpu_e, 1),
            "mem_bw_energy_j": round(bw_e, 1),
            "mean_sys_power_w": round(statistics.mean(sys_ws), 2) if sys_ws else None,
            "peak_sys_power_w": round(max(sys_ws), 2) if sys_ws else None,
            "mean_gpu_power_w": round(statistics.mean(gpu_ws), 2) if gpu_ws else None,
            "peak_gpu_power_w": round(max(gpu_ws), 2) if gpu_ws else None,
            "start_temp_c": round(temps[0], 1) if temps else None,
            "mean_temp_c": round(statistics.mean(temps), 1) if temps else None,
            "peak_temp_c": round(max(temps), 1) if temps else None,
            "end_temp_c": round(temps[-1], 1) if temps else None,
            "temp_rise_c": round(max(temps) - temps[0], 1) if temps else None,
            "mean_ram_mb": round(statistics.mean(rams), 1) if rams else 0.0,
            "peak_ram_mb": round(max(rams), 1) if rams else 0.0,
            "mean_gpu_active_pct": round(statistics.mean(gpu_act), 1) if gpu_act else None,
            "peak_fan_rpm": round(max(fans), 0) if fans else None,
            "peak_compress_mbps": round(max(comps), 1) if comps else 0.0,
        }


# ---------------------------------------------------------------------------
# Helpers: Load OOLONG subset & score
# ---------------------------------------------------------------------------

def load_oolong_slice(context_id: str, max_lines: int | None = None, max_questions: int | None = None):
    from experiments.benchmarks.eval_oolong import score_oolong

    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    ctx_text: str = data["contexts"][str(context_id)]
    questions: list[dict[str, Any]] = [
        q for q in data["questions"] if str(q["context_window_id"]) == str(context_id)
    ]
    if max_lines is not None:
        all_lines = ctx_text.splitlines()
        header = [l for l in all_lines[:10] if " || Instance: " not in l]
        data_lines = [l for l in all_lines if " || Instance: " in l][:max_lines]
        ctx_text = "\n".join(header + [""] + data_lines)
    if max_questions is not None:
        questions = questions[:max_questions]
    return ctx_text, questions, score_oolong


def _warmup_model(model, tokenizer, sampler) -> None:
    """Identical 1-step Metal shader warmup so compile overhead never skews run 1."""
    import mlx.core as mx
    from core.harness.streaming import StreamingLLM

    w = StreamingLLM(model, tokenizer, "Warmup.", budget=1024, sampler=sampler)
    _ = "".join(w.reply("Say ok.", max_tokens=4))
    del w
    mx.clear_cache()


def _extract_code_block(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    cleaned = re.sub(r"^```(?:python)?\s*\n?", "", text.strip())
    return re.sub(r"\n?```$", "", cleaned).strip()


# ---------------------------------------------------------------------------
# System 1: Base Model (`StreamingLLM(budget=16384)`, no tools, no memory)
# ---------------------------------------------------------------------------

def run_base_model(model, tokenizer, ctx_text: str, questions: list[dict], score_fn, rec: TelemetryRecorder) -> dict[str, Any]:
    import mlx.core as mx
    from mlx_lm.sample_utils import make_sampler
    from core.harness.streaming import StreamingLLM

    greedy = make_sampler(temp=0.0)
    sys_p = (
        "You are analyzing a dataset of general-knowledge questions classified into 6 TREC labels "
        "(numeric value, human being, entity, description and abstract concept, location, abbreviation). "
        "Output ONLY the exact requested final answer format, with no preamble or explanation."
    )

    rec.set_phase("ingest")
    t_ing0 = time.perf_counter()
    # Stream the last ~720 lines (~20K tokens) through the 16K SinkCache window -> genuine streaming eviction
    # while matching TinyJarvisAgent's exact 16,384-token window ceiling and keeping RAM ~3.5 GB.
    all_lines = ctx_text.splitlines()
    header = "\n".join([l for l in all_lines[:8] if " || Instance: " not in l])
    data_lines = [l for l in all_lines if " || Instance: " in l]
    stream_lines = data_lines[-720:]
    stream = StreamingLLM(model, tokenizer, sys_p, budget=16384, sampler=greedy)
    chunk_sz = 120
    for i in range(0, len(stream_lines), chunk_sz):
        body = (header + "\n\n" if i == 0 else "") + "\n".join(stream_lines[i : i + chunk_sz])
        stream.feed(body)
    ingest_s = time.perf_counter() - t_ing0
    mark = stream.mark()

    rec.set_phase("query")
    t_q0 = time.perf_counter()
    main_gen_toks = 0
    main_gen_s = 0.0
    records = []
    for qi, q in enumerate(questions):
        t_q = time.perf_counter()
        stream.feed(q["question"])
        t0 = time.perf_counter()
        tok_before = len(stream.tokens) + len(stream.pending) + len(stream.opener)
        ans = "".join(stream.respond(max_tokens=128)).strip()
        dec_dt = time.perf_counter() - t0
        gen_toks = max(0, len(stream.tokens) - tok_before)
        main_gen_toks += gen_toks
        main_gen_s += dec_dt
        dt = time.perf_counter() - t_q
        stream.rollback(mark)
        sc = score_fn(q, ans)
        records.append({
            "id": int(q["id"]),
            "answer_type": q["answer_type"],
            "task_group": q.get("task_group"),
            "score": sc["score"],
            "parsed": sc.get("parsed"),
            "gt": sc.get("gt"),
            "pred": ans[:200],
            "latency_s": round(dt, 2),
        })
        print(f"  [base_model] Q{qi+1:>2}/{len(questions)} score={sc['score']:.2f} ({dt:.1f}s) | {ans[:60]!r}", flush=True)

    query_s = time.perf_counter() - t_q0
    del stream
    mx.clear_cache()

    return {
        "ingest_s": round(ingest_s, 2),
        "query_s": round(query_s, 2),
        "main_decode_tokens": main_gen_toks,
        "main_decode_s": round(main_gen_s, 3),
        "main_decode_tps": round(main_gen_toks / max(main_gen_s, 1e-6), 2),
        "sub_decode_tokens": 0,
        "sub_decode_s": 0.0,
        "sub_decode_tps": 0.0,
        "overall_decode_tps": round(main_gen_toks / max(main_gen_s, 1e-6), 2),
        "records": records,
    }


# ---------------------------------------------------------------------------
# System 2: Our Agent WITHOUT REPL (`TinyJarvisAgent(with_repl=False)`)
# ---------------------------------------------------------------------------

def _populate_memory_folder(folder, ctx_text: str, *, base_ts: float = 1_700_000_000.0) -> list[str]:
    """Ingest full 256K OOLONG document into TinyJarvis MemoryFolder `log/` in ~60-line observations."""
    data_lines = [l for l in ctx_text.splitlines() if " || Instance: " in l]
    obs_list = []
    chunk_sz = 60
    for idx, i in enumerate(range(0, len(data_lines), chunk_sz)):
        chunk = "\n".join(data_lines[i : i + chunk_sz])
        stamp = time.strftime("%Y-%m-%dT%H:%M", time.localtime(base_ts + idx * 60))
        entry = f"[OBS {stamp}] OOLONG Dataset — chunk {idx+1} (lines {i+1}-{min(len(data_lines), i+chunk_sz)})\n{chunk}"
        folder.log_observation(entry, ts=base_ts + idx * 60)
        obs_list.append(entry)
    return obs_list


def run_agent_no_repl(model, tokenizer, ctx_text: str, questions: list[dict], score_fn, rec: TelemetryRecorder) -> dict[str, Any]:
    import mlx.core as mx
    from mlx_lm.sample_utils import make_sampler
    from core.agent.environment import AgentEnvironment
    from core.agent.loop import TinyJarvisAgent
    from core.memory import MemoryFolder

    greedy = make_sampler(temp=0.0)
    with tempfile.TemporaryDirectory(prefix="oolong_agent_norepl_") as td:
        root = Path(td)
        mem = MemoryFolder(root / "memory")
        env = AgentEnvironment(enable_screen=False, persist_history=False, memory=mem)
        agent = TinyJarvisAgent(
            env,
            with_llm=True,
            with_repl=False,
            budget=16384,
            enforce_policy=False,
            llm=(model, tokenizer),
            sampler=greedy,
            state_dir=root / "state",
            hud_state_path=root / "state" / "hud.json",
        )
        rec.set_phase("ingest")
        t_ing0 = time.perf_counter()
        agent._ensure_llm_loaded()
        obs_list = _populate_memory_folder(mem, ctx_text)
        agent.index.refresh(embed_limit=2048)  # full FTS5 + dense TokenEmbedder indexing over 256K doc
        # Feed last ~6 observations (~9K tokens) into the live 16K StreamingLLM window
        for obs in obs_list[-6:]:
            agent._stream.feed(obs)
        ingest_s = time.perf_counter() - t_ing0
        mark = agent._stream.mark()

        rec.set_phase("query")
        t_q0 = time.perf_counter()
        records = []
        for qi, q in enumerate(questions):
            t0 = time.perf_counter()
            ask_p = (
                f"[ASK 12:00] Answer the following question about the OOLONG dataset stored in memory `log/`.\n"
                f"The 6 TREC labels are: numeric value, human being, entity, description and abstract concept, location, abbreviation.\n"
                f"You may use `search` or `read` to inspect `log/`, then reply with ONLY the exact requested final answer format (no explanation).\n\n"
                f"{q['question']}"
            )
            agent._boost = True
            said, _ = agent._turn(ask_p, "ask", max_steps=4, max_tokens=200)
            agent._boost = False
            dt = time.perf_counter() - t0
            agent._stream.rollback(mark)
            sc = score_fn(q, said)
            records.append({
                "id": int(q["id"]),
                "answer_type": q["answer_type"],
                "task_group": q.get("task_group"),
                "score": sc["score"],
                "parsed": sc.get("parsed"),
                "gt": sc.get("gt"),
                "pred": said[:200],
                "latency_s": round(dt, 2),
            })
            print(f"  [agent_no_repl] Q{qi+1:>2}/{len(questions)} score={sc['score']:.2f} ({dt:.1f}s) | {said[:60]!r}", flush=True)

        query_s = time.perf_counter() - t_q0
        stats = dict(agent.stats)
        agent.close()
        mx.clear_cache()

    main_toks = int(stats["main_decode_tokens"])
    main_s = float(stats["main_decode_s"])
    return {
        "ingest_s": round(ingest_s, 2),
        "query_s": round(query_s, 2),
        "main_decode_tokens": main_toks,
        "main_decode_s": round(main_s, 3),
        "main_decode_tps": round(main_toks / max(main_s, 1e-6), 2),
        "sub_decode_tokens": 0,
        "sub_decode_s": 0.0,
        "sub_decode_tps": 0.0,
        "overall_decode_tps": round(main_toks / max(main_s, 1e-6), 2),
        "tool_calls": int(stats["tool_calls"]),
        "records": records,
    }


# ---------------------------------------------------------------------------
# System 3: Pure RLM (Stateless 4K LLM + Seatbelt SandboxedRepl + BatchGenerator B=4)
# ---------------------------------------------------------------------------

def run_rlm(model, tokenizer, ctx_text: str, questions: list[dict], score_fn, rec: TelemetryRecorder) -> dict[str, Any]:
    import mlx.core as mx
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.sample_utils import make_sampler
    from core.harness.streaming import StreamingLLM
    from core.prompts import load_prompt
    from core.sandbox import SandboxedRepl

    greedy = make_sampler(temp=0.0)
    sub_sys = load_prompt("subagent")
    rlm_sys = (
        "You are a Recursive Language Model (RLM) solving data questions by writing concise Python code.\n"
        f"{REPL_TASK_GUIDE}\n"
        "Pre-imported modules: `re`, `collections`, `json`, `math`, `Path`, `CONTEXT_DIR`, `subagents`.\n"
        "Output ONLY one ```python ... ``` block (<=25 lines, NO comments)."
    )

    sub_stats = {"tokens": 0, "s": 0.0, "calls": 0}
    main_stats = {"tokens": 0, "s": 0.0}

    def batched_subagents(tasks: list[dict[str, str]], max_tokens: int = 260) -> list[str]:
        if not tasks:
            return []
        encoded: list[list[int]] = []
        for t in tasks:
            user_msg = f"Text:\n{str(t.get('context', ''))[:16000]}\n\nQuestion: {t.get('prompt', '')}"
            rendered = tokenizer.apply_chat_template(
                [{"role": "system", "content": sub_sys}, {"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            encoded.append(tokenizer.encode(rendered, add_special_tokens=False))
        gen = BatchGenerator(
            model,
            max_tokens=max_tokens,
            stop_tokens=[[t] for t in tokenizer.eos_token_ids],
            sampler=greedy,
            completion_batch_size=4,
            prefill_batch_size=4,
        )
        t0 = time.perf_counter()
        toks = 0
        try:
            uids = gen.insert(encoded, [max_tokens] * len(encoded))
            results: dict[int, list[int]] = {uid: [] for uid in uids}
            while responses := gen.next_generated():
                for r in responses:
                    if r.finish_reason != "stop":
                        results[r.uid].append(r.token)
                        toks += 1
            return [tokenizer.decode(results[uid]).strip() for uid in uids]
        finally:
            sub_stats["s"] += time.perf_counter() - t0
            sub_stats["tokens"] += toks
            sub_stats["calls"] += len(tasks)
            gen.close()
            mx.clear_cache()

    with tempfile.TemporaryDirectory(prefix="oolong_rlm_") as td:
        root = Path(td)
        work_dir = root / "work"
        ctx_dir = root / "context"
        work_dir.mkdir()
        ctx_dir.mkdir()

        rec.set_phase("ingest")
        t_ing0 = time.perf_counter()
        (ctx_dir / "context.txt").write_text(ctx_text, encoding="utf-8")
        (ctx_dir / "classify.py").write_text(CLASSIFY_MODULE_SRC, encoding="utf-8")
        repl = SandboxedRepl(
            work_dir,
            handlers={"subagents": batched_subagents},
            extra_read_only=(ctx_dir,),
            timeout_s=30.0,
        )
        rec.child_pid_getter = lambda: repl.proc.pid if repl.proc is not None else None
        ingest_s = time.perf_counter() - t_ing0

        rec.set_phase("query")
        t_q0 = time.perf_counter()
        records = []
        repl_ok_count = 0
        for qi, q in enumerate(questions):
            t0 = time.perf_counter()
            base_prompt = (
                f"Question:\n{q['question']}\n\n"
                f"Write short Python code (<=12 lines) importing `classify_lines, ALL_LABELS` from `CONTEXT_DIR / 'classify.py'` "
                f"and calling `classify_lines(lines, subagents)`, then printing ONLY the exact final answer:"
            )
            err = ""
            ans = ""
            ok = False
            for attempt in range(2):
                p = base_prompt if not err else f"{base_prompt}\n\nPrevious attempt failed with:\n{err}\nFix the code:"
                s = StreamingLLM(model, tokenizer, rlm_sys, budget=4096, sampler=greedy)
                s.feed(p)
                tg0 = time.perf_counter()
                tb = len(s.tokens) + len(s.pending) + len(s.opener)
                raw = "".join(s.respond(max_tokens=420))
                main_stats["s"] += time.perf_counter() - tg0
                main_stats["tokens"] += max(0, len(s.tokens) - tb)
                del s
                mx.clear_cache()
                code = _extract_code_block(raw)
                out = repl.run(code)
                if "Traceback" not in out and "stopped:" not in out and out != "(no output)":
                    ans = out.splitlines()[-1].strip()
                    ok = True
                    break
                err = out[-500:]
            if ok:
                repl_ok_count += 1
            dt = time.perf_counter() - t0
            sc = score_fn(q, ans)
            records.append({
                "id": int(q["id"]),
                "answer_type": q["answer_type"],
                "task_group": q.get("task_group"),
                "score": sc["score"],
                "parsed": sc.get("parsed"),
                "gt": sc.get("gt"),
                "pred": ans[:200],
                "repl_ok": ok,
                "latency_s": round(dt, 2),
            })
            print(
                f"  [rlm]         Q{qi+1:>2}/{len(questions)} score={sc['score']:.2f} ok={ok} "
                f"memo={len(sub_stats)} ({dt:.1f}s) | {ans[:60]!r}",
                flush=True,
            )

        query_s = time.perf_counter() - t_q0
        rec.child_pid_getter = lambda: None
        repl.close()
        mx.clear_cache()

    tot_toks = main_stats["tokens"] + sub_stats["tokens"]
    tot_s = main_stats["s"] + sub_stats["s"]
    return {
        "ingest_s": round(ingest_s, 2),
        "query_s": round(query_s, 2),
        "main_decode_tokens": main_stats["tokens"],
        "main_decode_s": round(main_stats["s"], 3),
        "main_decode_tps": round(main_stats["tokens"] / max(main_stats["s"], 1e-6), 2),
        "sub_decode_tokens": sub_stats["tokens"],
        "sub_decode_s": round(sub_stats["s"], 3),
        "sub_decode_tps": round(sub_stats["tokens"] / max(sub_stats["s"], 1e-6), 2),
        "sub_calls": sub_stats["calls"],
        "overall_decode_tps": round(tot_toks / max(tot_s, 1e-6), 2),
        "repl_exec_ok": repl_ok_count,
        "records": records,
    }


# ---------------------------------------------------------------------------
# System 4: Our Full Agent (`TinyJarvisAgent(with_repl=True, kv_pool_policy="auto")`)
# ---------------------------------------------------------------------------

def run_agent_full(model, tokenizer, ctx_text: str, questions: list[dict], score_fn, rec: TelemetryRecorder) -> dict[str, Any]:
    import mlx.core as mx
    from mlx_lm.sample_utils import make_sampler
    from core.agent.environment import AgentEnvironment
    from core.agent.loop import TinyJarvisAgent
    from core.memory import MemoryFolder

    greedy = make_sampler(temp=0.0)
    with tempfile.TemporaryDirectory(prefix="oolong_agent_full_") as td:
        root = Path(td)
        mem = MemoryFolder(root / "memory")
        ctx_dir = root / "context"
        ctx_dir.mkdir()
        (ctx_dir / "context.txt").write_text(ctx_text, encoding="utf-8")
        (ctx_dir / "classify.py").write_text(CLASSIFY_MODULE_SRC, encoding="utf-8")

        env = AgentEnvironment(enable_screen=False, persist_history=False, memory=mem)
        agent = TinyJarvisAgent(
            env,
            with_llm=True,
            with_repl=True,
            budget=16384,
            enforce_policy=False,
            llm=(model, tokenizer),
            sampler=greedy,
            context_dir=ctx_dir,
            max_subagent_parallel=4,
            kv_pool_policy="auto",
            kv_pool_mb=512.0,
            state_dir=root / "state",
            hud_state_path=root / "state" / "hud.json",
        )
        rec.set_phase("ingest")
        t_ing0 = time.perf_counter()
        agent._ensure_llm_loaded()
        obs_list = _populate_memory_folder(mem, ctx_text)
        agent.index.refresh(embed_limit=2048)
        # Feed recent ~6 observations (~9K tokens) into the live 16K StreamingLLM window
        for obs in obs_list[-6:]:
            agent._stream.feed(obs)
        rec.child_pid_getter = lambda: agent.tools.repl.proc.pid if agent.tools.repl and agent.tools.repl.proc else None
        ingest_s = time.perf_counter() - t_ing0
        mark = agent._stream.mark()

        rec.set_phase("query")
        t_q0 = time.perf_counter()
        records = []
        for qi, q in enumerate(questions):
            t0 = time.perf_counter()
            ask_p = (
                f"[ASK 12:00] Answer using ONE `python` tool call importing `classify_lines` and `ALL_LABELS` from `CONTEXT_DIR / 'classify.py'`:\n"
                f"```python\n"
                f"import sys; sys.path.insert(0, str(CONTEXT_DIR))\n"
                f"from classify import classify_lines, ALL_LABELS\n"
                f"lines = [l for l in (CONTEXT_DIR / 'context.txt').read_text().splitlines() if ' || Instance: ' in l]\n"
                f"counts = collections.Counter(classify_lines(lines, subagents))\n"
                f"```\n"
                f"Keep `classify_lines(lines, subagents)` as a single vectorized call on the whole `lines` list. "
                f"If specific User ID(s) are named, filter `lines` first with `re.search(r'User: (\\d+)', l)`. "
                f"Compute the answer from `counts` & `ALL_LABELS`, `print(...)` ONLY the final answer, then reply with ONLY that exact line.\n\n"
                f"Question: {q['question']}"
            )
            agent._boost = True
            said, _ = agent._turn(ask_p, "ask", max_steps=3, max_tokens=280)
            agent._boost = False
            dt = time.perf_counter() - t0
            agent._stream.rollback(mark)
            sc = score_fn(q, said)
            records.append({
                "id": int(q["id"]),
                "answer_type": q["answer_type"],
                "task_group": q.get("task_group"),
                "score": sc["score"],
                "parsed": sc.get("parsed"),
                "gt": sc.get("gt"),
                "pred": said[:200],
                "latency_s": round(dt, 2),
            })
            print(f"  [agent_full]  Q{qi+1:>2}/{len(questions)} score={sc['score']:.2f} ({dt:.1f}s) | {said[:60]!r}", flush=True)

        query_s = time.perf_counter() - t_q0
        stats = dict(agent.stats)
        rec.child_pid_getter = lambda: None
        agent.close()
        mx.clear_cache()

    main_toks = int(stats["main_decode_tokens"])
    main_s = float(stats["main_decode_s"])
    sub_toks = int(stats["sub_decode_tokens"])
    sub_s = float(stats["sub_decode_s"])
    tot_toks = main_toks + sub_toks
    tot_s = main_s + sub_s
    return {
        "ingest_s": round(ingest_s, 2),
        "query_s": round(query_s, 2),
        "main_decode_tokens": main_toks,
        "main_decode_s": round(main_s, 3),
        "main_decode_tps": round(main_toks / max(main_s, 1e-6), 2),
        "sub_decode_tokens": sub_toks,
        "sub_decode_s": round(sub_s, 3),
        "sub_decode_tps": round(sub_toks / max(sub_s, 1e-6), 2),
        "sub_calls": int(stats["sub_calls"]),
        "tool_calls": int(stats["tool_calls"]),
        "kv_pool_events": stats["kv_pool_events"],
        "overall_decode_tps": round(tot_toks / max(tot_s, 1e-6), 2),
        "records": records,
    }


# ---------------------------------------------------------------------------
# Worker Entrypoint (Isolated Subprocess per System)
# ---------------------------------------------------------------------------

def run_worker(args: argparse.Namespace) -> int:
    import mlx.core as mx
    from mlx_lm.sample_utils import make_sampler
    from core.runtime.loading import load_model

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx_text, questions, score_fn = load_oolong_slice(
        args.context_id,
        max_lines=args.max_lines,
        max_questions=args.max_questions,
    )
    n_lines = sum(1 for l in ctx_text.splitlines() if " || Instance: " in l)
    print(
        f"\n[{args.worker}] Isolated subprocess PID={os.getpid()} | ctx=#{args.context_id} "
        f"({n_lines:,} lines, {len(questions)} Qs)",
        flush=True,
    )

    model, tokenizer = load_model(MODEL_REPO)
    mx.set_cache_limit(256 * 1024 * 1024)
    mx.clear_cache()
    _warmup_model(model, tokenizer, make_sampler(temp=0.0))
    time.sleep(2.0)  # let warmup power settle before sampling idle baseline

    rec = TelemetryRecorder(interval_s=0.25)
    idle = rec.measure_idle_baseline(duration_s=2.5 if not args.smoke else 1.0)
    print(f"[{args.worker}] Idle baseline: {idle}", flush=True)

    rec.start()
    t_all0 = time.perf_counter()
    runners = {
        "base_model": run_base_model,
        "agent_no_repl": run_agent_no_repl,
        "rlm": run_rlm,
        "agent_full": run_agent_full,
    }
    res = runners[args.worker](model, tokenizer, ctx_text, questions, score_fn, rec)
    total_wall_s = time.perf_counter() - t_all0
    telemetry = rec.stop_and_summarize()

    scores = [r["score"] for r in res["records"]]
    mean_score = round(100.0 * statistics.mean(scores), 2) if scores else 0.0
    by_type: dict[str, list[float]] = {}
    for r in res["records"]:
        by_type.setdefault(r["answer_type"].replace("ANSWER_TYPE.", ""), []).append(r["score"])
    by_type_pct = {k: round(100.0 * statistics.mean(v), 2) for k, v in sorted(by_type.items())}

    n_q = max(1, len(scores))
    total_pts = sum(scores)
    payload = {
        "system": args.worker,
        "model": MODEL_REPO,
        "context_id": str(args.context_id),
        "n_lines": n_lines,
        "n_questions": len(questions),
        "total_wall_s": round(total_wall_s, 2),
        "sec_per_question": round(total_wall_s / n_q, 2),
        "oolong_score_pct": mean_score,
        "by_answer_type_pct": by_type_pct,
        "energy_per_question_j": round((telemetry.get("total_system_energy_j") or 0.0) / n_q, 1),
        "soc_energy_per_question_j": round((telemetry.get("soc_active_energy_j") or 0.0) / n_q, 1),
        "soc_energy_per_score_pt_j": round((telemetry.get("soc_active_energy_j") or 0.0) / total_pts, 1) if total_pts > 0 else None,
        "inference": {k: v for k, v in res.items() if k != "records"},
        "telemetry": telemetry,
        "records": res["records"],
        "timeseries": rec.samples,
    }
    out_file = out_dir / f"{args.worker}.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[{args.worker}] DONE: OOLONG={mean_score:.1f}% | wall={total_wall_s:.1f}s | "
        f"SysE={telemetry.get('total_system_energy_j')}J SoCE={telemetry.get('soc_active_energy_j')}J | "
        f"PeakRAM={telemetry.get('peak_ram_mb')}MB | PeakTemp={telemetry.get('peak_temp_c')}C | "
        f"Decode={res['overall_decode_tps']} tok/s -> {out_file.name}",
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Orchestrator (Runs each system in a fresh subprocess with thermal cooldown)
# ---------------------------------------------------------------------------

def _wait_for_clean_host(*, max_wait_s: float = 300.0, max_gpu_w: float = 3.0, max_temp_c: float = 64.0) -> tuple[float | None, float | None]:
    """Wait until no competing MLX/benchmark process is saturating GPU and die temp has cooled."""
    from core.monitor.sensors import SensorMonitor

    t0 = time.monotonic()
    with SensorMonitor() as mon:
        time.sleep(0.35)
        while True:
            s = mon.sample()
            gpu_w = s.gpu_power_w if s.gpu_power_w is not None else 0.0
            temp = s.die_temp_c if s.die_temp_c is not None else 45.0
            elapsed = time.monotonic() - t0
            # Check for other python MLX benchmark workers
            ps_out = subprocess.check_output(["ps", "-Ao", "pid,command"], text=True)
            my_pid = str(os.getpid())
            competing = [
                ln.strip() for ln in ps_out.splitlines()
                if ("bench_" in ln or "eval_" in ln)
                and "eval_oolong_4way.py" not in ln
                and not ln.strip().startswith(my_pid + " ")
            ]
            if not competing and gpu_w <= max_gpu_w and temp <= max_temp_c:
                return s.die_temp_c, s.gpu_power_w
            if elapsed >= max_wait_s:
                if competing:
                    raise RuntimeError(
                        f"Host not isolated after {elapsed:.0f}s: {len(competing)} competing benchmark process(es) active: {competing[0][:100]}"
                    )
                print(
                    f"[preflight] Proceeding after {elapsed:.0f}s cooldown (temp={temp:.1f}C, gpu={gpu_w:.1f}W, competing=0)",
                    flush=True,
                )
                return s.die_temp_c, s.gpu_power_w
            if int(elapsed) % 10 == 0:
                print(
                    f"[preflight] Waiting for isolated host... temp={temp:.1f}C gpu={gpu_w:.1f}W competing={len(competing)}",
                    flush=True,
                )
            time.sleep(2.0)


def _cooldown_until_settled(target_temp_c: float | None, min_s: float = 15.0, max_s: float = 45.0) -> float | None:
    from core.monitor.sensors import SensorMonitor

    t0 = time.monotonic()
    with SensorMonitor() as mon:
        while True:
            s = mon.sample()
            elapsed = time.monotonic() - t0
            temp = s.die_temp_c
            if elapsed >= min_s and (target_temp_c is None or temp is None or temp <= target_temp_c + 3.0):
                return temp
            if elapsed >= max_s:
                return temp
            time.sleep(1.0)


def run_orchestrator(args: argparse.Namespace) -> int:
    from core.monitor.sensors import SensorMonitor

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    systems = [s.strip() for s in args.systems.split(",") if s.strip()]

    if not args.skip_preflight:
        _wait_for_clean_host(max_wait_s=args.preflight_timeout_s)

    with SensorMonitor() as mon:
        time.sleep(0.35)
        s0 = mon.sample()
        ambient_temp = s0.die_temp_c
        profile = mon.profile
    print(
        f"=== OOLONG trec_coarse 256K Controlled 4-Way Benchmark ===\n"
        f"Host: {profile.chip} ({profile.total_ram_gib} GiB RAM) | Ambient die temp: {ambient_temp} C\n"
        f"Systems: {systems} | Context #{args.context_id} | Out: {out_dir}",
        flush=True,
    )

    summaries: list[dict[str, Any]] = []
    for idx, sys_name in enumerate(systems):
        if idx > 0 and not args.smoke:
            print(f"\n[cooldown] Cooling down between runs (target <= {(ambient_temp or 50)+3:.1f} C)...", flush=True)
            settled = _cooldown_until_settled(ambient_temp, min_s=args.cooldown_s, max_s=45.0)
            print(f"[cooldown] Settled die temp: {settled} C", flush=True)

        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker", sys_name,
            "--context-id", str(args.context_id),
            "--out-dir", str(out_dir),
        ]
        if args.max_lines is not None:
            cmd += ["--max-lines", str(args.max_lines)]
        if args.max_questions is not None:
            cmd += ["--max-questions", str(args.max_questions)]
        if args.smoke:
            cmd += ["--smoke"]

        rc = subprocess.call(cmd)
        if rc != 0:
            print(f"ERROR: Worker {sys_name} exited with code {rc}", file=sys.stderr)
            return rc

    summaries: list[dict[str, Any]] = []
    for sys_name in SYSTEMS:
        fp = out_dir / f"{sys_name}.json"
        if fp.exists():
            data = json.loads(fp.read_text(encoding="utf-8"))
            summaries.append({k: v for k, v in data.items() if k not in ("timeseries", "records")})

    combined = {
        "benchmark": "oolong_trec_coarse_256k_4way",
        "host": {
            "chip": profile.chip,
            "total_ram_gib": profile.total_ram_gib,
            "ambient_temp_c": ambient_temp,
        },
        "model": MODEL_REPO,
        "context_id": str(args.context_id),
        "systems": summaries,
    }
    (out_dir / "summary.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")

    print("\n" + "=" * 96)
    print(f"{'System':<15} {'Score':>7} {'Wall(s)':>8} {'SysE(J)':>8} {'SoCE(J)':>8} {'PeakRAM':>9} {'PeakT':>7} {'Dec(t/s)':>9}")
    print("-" * 96)
    for s in summaries:
        t = s["telemetry"]
        inf = s["inference"]
        print(
            f"{s['system']:<15} {s['oolong_score_pct']:>6.1f}% {s['total_wall_s']:>8.1f} "
            f"{(t.get('total_system_energy_j') or 0):>8.1f} {(t.get('soc_active_energy_j') or 0):>8.1f} "
            f"{(t.get('peak_ram_mb') or 0):>7.0f}MB {(t.get('peak_temp_c') or 0):>6.1f}C "
            f"{inf.get('overall_decode_tps', 0):>8.1f}"
        )
    print("=" * 96)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=SYSTEMS, default=None)
    ap.add_argument("--systems", default=",".join(SYSTEMS))
    ap.add_argument("--context-id", default="9")
    ap.add_argument("--max-lines", type=int, default=None)
    ap.add_argument("--max-questions", type=int, default=None)
    ap.add_argument("--cooldown-s", type=float, default=15.0)
    ap.add_argument("--preflight-timeout-s", type=float, default=300.0)
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--smoke", action="store_true", help="Quick 80-line, 2-question verification across all 4 systems.")
    args = ap.parse_args()
    if args.smoke:
        if args.max_lines is None:
            args.max_lines = 80
        if args.max_questions is None:
            args.max_questions = 2
        if args.out_dir == str(DEFAULT_OUT_DIR):
            args.out_dir = str(DEFAULT_OUT_DIR.parent / "bench_h_oolong_4way_smoke")
    return run_worker(args) if args.worker else run_orchestrator(args)


if __name__ == "__main__":
    raise SystemExit(main())
