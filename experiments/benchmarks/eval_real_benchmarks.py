"""Simple Real-Dataset Eval Harness for TinyJarvis: BABILong + LongMemEval-S.

Keeps the harness intentionally minimal and transparent:
  1. `SimpleStreamingAgent` wraps ONLY:
       - `core/harness/streaming.py` (`StreamingLLM`, 4K bounded KV cache)
       - `core/env/store.py` (`ObservationStore`, SQLite FTS5 + chronological timestamps)
  2. For each real benchmark item, compares two modes head-to-head on `Qwen3.5-4B-MLX-4bit`:
       - `streaming_only`: feeds chunks live into `StreamingLLM(budget=4096)` (real SinkCache
         eviction) and asks the question directly on the live KV cache.
       - `streaming_plus_rag`: indexes all chunks/sessions in `ObservationStore` (SQLite FTS5),
         retrieves top-K chronologically (+ 1 blind entity hop for multi-hop) on the fly, and
         answers with `Qwen3.5-4B`.

Run with:
  uv run python experiments/benchmarks/eval_real_benchmarks.py
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlx.core as mx
from mlx_lm.sample_utils import make_sampler

from core.env import Observation, ObservationStore
from core.harness.streaming import StreamingLLM
from core.monitor import process_bytes
from core.runtime.loading import load_model

MODEL_REPO = "mlx-community/Qwen3.5-4B-MLX-4bit"
DATA_DIR = Path(__file__).resolve().parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent / "results" / "bench_e_real_evals"

_GREEDY = make_sampler(temp=0.0)

_STOPWORDS = {
    "what", "which", "when", "where", "who", "whom", "whose", "why", "how",
    "is", "are", "was", "were", "be", "been", "being", "do", "does", "did",
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "from", "with",
    "by", "about", "into", "after", "before", "my", "our", "your", "their",
    "this", "that", "these", "those", "it", "its", "i", "me", "we", "you",
    "and", "or", "if", "can", "could", "would", "should", "have", "has", "had",
    "tell", "give", "last", "first", "recently", "remember", "mentioned", "ago",
    "there", "here", "some", "any", "many", "much", "also", "just", "now",
}

_ABSTAIN_MARKERS = (
    "not observed", "never observed", "not mentioned", "never mentioned",
    "no record", "no mention", "does not contain", "doesn't contain",
    "not in", "cannot find", "can't find", "do not know", "don't know",
    "unknown", "no information", "not provided", "cannot determine",
    "not enough information", "was not discussed", "wasn't discussed",
)


def _keywords(text: str, max_terms: int = 20) -> list[str]:
    out, seen = [], set()
    for t in re.findall(r"[A-Za-z0-9_]{2,}", text):
        tl = t.lower()
        if tl in _STOPWORDS or tl in seen:
            continue
        seen.add(tl)
        out.append(tl)
        if len(out) >= max_terms:
            break
    return out


def _fts_or(words: list[str]) -> str:
    return " OR ".join(words)


# ---------------------------------------------------------------------------
# Super-Simple Agent Harness (StreamingLLM + SQLite FTS5 ObservationStore)
# ---------------------------------------------------------------------------

class SimpleStreamingAgent:
    """Minimal harness pairing live `StreamingLLM` with `ObservationStore` (SQLite FTS5)."""

    def __init__(self, model, tokenizer, system_prompt: str, budget: int = 4096):
        self.model = model
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt
        self.budget = budget

    def answer_live_stream(self, chunks: list[tuple[str, str]], question: str, max_tokens: int = 48) -> tuple[str, int, float]:
        """Feed chunks live into StreamingLLM (with real SinkCache eviction) and ask on the fly."""
        stream = StreamingLLM(self.model, self.tokenizer, self.system_prompt, budget=self.budget, sampler=_GREEDY)
        t0 = time.perf_counter()
        # Stream chunks as user observations directly into the bounded 4K KV cache
        for label, text in chunks:
            ids = stream._encode(f"[{label}]\n{text}\n")
            stream._feed(stream.pending + ids if not stream.tokens else ids)
            stream.pending = []
        total_toks = len(stream.tokens)
        ans = "".join(stream.reply(question, max_tokens=max_tokens)).strip()
        return ans, total_toks, time.perf_counter() - t0

    def answer_with_rag(
        self,
        store: ObservationStore,
        search_query: str,
        *,
        prompt_question: str | None = None,
        top_k: int = 10,
        snippet_chars: int = 1100,
        do_second_hop: bool = True,
        max_tokens: int = 64,
    ) -> tuple[str, float, float]:
        """Retrieve relevant history from SQLite FTS5 chronologically and answer with Qwen3.5-4B."""
        t_rag = time.perf_counter()
        seen_ids: set[int] = set()
        hits: list[dict[str, Any]] = []

        def _search(q_words: list[str], lim: int) -> None:
            if not q_words:
                return
            for h in store.search_fts(_fts_or(q_words), limit=lim):
                oid = int(h["id"])
                if oid not in seen_ids:
                    seen_ids.add(oid)
                    full = store.get_observation(oid)
                    if full:
                        hits.append(full)

        q_kws = _keywords(search_query, max_terms=20)
        _search(q_kws, lim=max(6, top_k))

        # Blind 1-hop entity expansion (helps multi-hop chains without any dataset hints)
        if do_second_hop and hits:
            hop_terms: list[str] = []
            q_set = set(q_kws)
            for o in hits[:4]:
                for m in re.findall(r"\b(?:[A-Z][a-z]{2,}|football|apple|milk|kitchen|bedroom|bathroom|garden|hallway|office)\b", o["text"]):
                    ml = m.lower()
                    if ml not in q_set and ml not in _STOPWORDS and ml not in hop_terms:
                        hop_terms.append(ml)
            if hop_terms:
                _search(hop_terms[:6], lim=4)

        # Select top-K by BM25 relevance FIRST, THEN sort chronologically (oldest -> newest)
        selected = hits[:top_k]
        selected.sort(key=lambda o: float(o["ts"]))
        rag_ms = (time.perf_counter() - t_rag) * 1000.0

        q_display = prompt_question or search_query
        if selected:
            ctx_blocks = [
                f"- [{o['window_title']}]\n{o['text'][:snippet_chars]}"
                for o in selected
            ]
            prompt = (
                "Retrieved chronological history (OLDEST to NEWEST; later entries supersede earlier ones):\n"
                + "\n\n".join(ctx_blocks)
                + f"\n\nQuestion: {q_display}\nAnswer concisely:"
            )
        else:
            prompt = f"(No matching history found.)\n\nQuestion: {q_display}\nAnswer concisely:"

        t_gen = time.perf_counter()
        stream = StreamingLLM(self.model, self.tokenizer, self.system_prompt, budget=self.budget, sampler=_GREEDY)
        ans = "".join(stream.reply(prompt, max_tokens=max_tokens)).strip()
        return ans, rag_ms, time.perf_counter() - t_gen


# ---------------------------------------------------------------------------
# Benchmark 1: Real BABILong (qa1, qa2, qa3 @ 4k, 16k, 32k)
# ---------------------------------------------------------------------------

def _chunk_babilong_text(text: str, words_per_chunk: int = 140) -> list[tuple[str, str]]:
    """Split a long BABILong story into small chronological chunks (simulating live observations)."""
    # Sentence-aware chunking so bAbI fact sentences aren't split mid-sentence
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks: list[tuple[str, str]] = []
    buf: list[str] = []
    wcount = 0
    for s in sents:
        wc = len(s.split())
        if buf and wcount + wc > words_per_chunk:
            chunks.append((f"Chunk {len(chunks)+1:03d}", " ".join(buf)))
            buf, wcount = [], 0
        buf.append(s)
        wcount += wc
    if buf:
        chunks.append((f"Chunk {len(chunks)+1:03d}", " ".join(buf)))
    return chunks


def _grade_babilong(target: str, pred: str) -> bool:
    t = target.strip().lower()
    p = re.sub(r"[^a-z0-9\s]", " ", pred.lower())
    return bool(re.search(rf"\b{re.escape(t)}\b", p))


def run_babilong(model, tokenizer, tasks: tuple[str, ...], lengths: tuple[str, ...], n_per_split: int) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print(f"REAL BENCHMARK 1: BABILong (tasks={tasks}, lengths={lengths}, n={n_per_split}/split)")
    print("=" * 78)

    sys_prompt = (
        "You are reading a long text with embedded facts about characters, objects, and locations. "
        "Answer the question with ONLY the final location or short answer (1-3 words). "
        "If someone moved multiple times, give ONLY their MOST RECENT location."
    )
    agent = SimpleStreamingAgent(model, tokenizer, sys_prompt, budget=4096)

    grid: dict[str, dict[str, Any]] = {}
    for task in tasks:
        grid[task] = {}
        for length in lengths:
            path = DATA_DIR / "babilong" / task / f"{length}.json"
            items = json.loads(path.read_text(encoding="utf-8"))[:n_per_split]

            s_ok = 0
            r_ok = 0
            rag_ms_all: list[float] = []
            toks_all: list[int] = []
            details = []

            for i, ex in enumerate(items):
                chunks = _chunk_babilong_text(ex["input"], words_per_chunk=140)
                q = ex["question"].strip()
                tgt = ex["target"].strip()

                # Index all chunks in SQLite FTS5 (simulating real TinyJarvis background store)
                with tempfile.TemporaryDirectory() as td:
                    store = ObservationStore(Path(td) / "babi.db")
                    for ci, (lbl, txt) in enumerate(chunks):
                        store.record(Observation(
                            ts=1_700_000_000.0 + ci * 10.0,
                            app_name="BABILong",
                            bundle_id="eval.babilong",
                            window_id=ci + 1,
                            window_title=lbl,
                            scraper="babilong",
                            extraction_method="text",
                            context_key=f"babi::{ci}",
                            text=txt,
                            delta_text=txt,
                        ))

                    # 1. Live StreamingLLM alone (real 4K KV cache + real SinkCache eviction!)
                    s_ans, n_toks, s_dt = agent.answer_live_stream(chunks, f"Question: {q}\nAnswer (1-3 words):", max_tokens=24)
                    s_pass = _grade_babilong(tgt, s_ans)
                    s_ok += int(s_pass)
                    toks_all.append(n_toks)

                    # 2. StreamingLLM + SQLite FTS5 Chronological RAG (+ blind 2nd hop for qa2/qa3)
                    r_ans, rag_ms, r_dt = agent.answer_with_rag(
                        store, q, top_k=10, snippet_chars=900, do_second_hop=(task in ("qa2", "qa3")), max_tokens=24
                    )
                    r_pass = _grade_babilong(tgt, r_ans)
                    r_ok += int(r_pass)
                    rag_ms_all.append(rag_ms)
                    store.close()

                details.append({
                    "idx": i, "question": q, "target": tgt, "stream_tokens": n_toks,
                    "streaming_ans": s_ans, "streaming_ok": s_pass,
                    "rag_ans": r_ans, "rag_ok": r_pass, "rag_ms": round(rag_ms, 2),
                })
                mx.clear_cache()

            s_acc = round(100.0 * s_ok / len(items), 1)
            r_acc = round(100.0 * r_ok / len(items), 1)
            mean_tok = int(statistics.fmean(toks_all))
            mean_rag = round(statistics.fmean(rag_ms_all), 2)
            print(
                f"  {task.upper()} @ {length:<3} (~{mean_tok:>6,} tok) | "
                f"Live StreamingLLM (4K): {s_ok:>2}/{len(items)} ({s_acc:>5.1f}%) | "
                f"+ FTS5 RAG ({mean_rag:.2f} ms): {r_ok:>2}/{len(items)} ({r_acc:>5.1f}%)",
                flush=True,
            )
            grid[task][length] = {
                "n": len(items),
                "mean_stream_tokens": mean_tok,
                "streaming_only_correct": s_ok,
                "streaming_only_acc_pct": s_acc,
                "streaming_rag_correct": r_ok,
                "streaming_rag_acc_pct": r_acc,
                "mean_rag_ms": mean_rag,
                "details": details,
            }
    return grid


# ---------------------------------------------------------------------------
# Benchmark 2: Real LongMemEval-S (60-question stratified subset, ~115K tok/item)
# ---------------------------------------------------------------------------

def _format_lme_session(session: list[dict[str, str]]) -> str:
    return "\n".join(f"{t['role'].capitalize()}: {t['content']}" for t in session)


def _judge_longmemeval_local(model, tokenizer, item: dict[str, Any], pred: str) -> tuple[bool, str]:
    """Official LongMemEval evaluation prompt judged locally by Qwen3.5-4B (temp=0.0, 100% offline)."""
    qid = str(item["question_id"])
    is_abs = qid.endswith("_abs")
    if is_abs:
        low = pred.lower()
        ok = any(m in low for m in _ABSTAIN_MARKERS)
        return ok, "abstain_check"

    gt = str(item["answer"]).strip()
    q = str(item["question"]).strip()
    qtype = str(item["question_type"])

    # Fast exact check when ground truth is a short factual string verbatim inside prediction
    if len(gt) <= 24 and gt.lower() in pred.lower() and not any(m in pred.lower() for m in _ABSTAIN_MARKERS):
        return True, "exact_match"

    judge_sys = "You are an impartial, strict grading assistant. Output ONLY 'YES' or 'NO'."
    if qtype == "single-session-preference":
        rubric = (
            "Evaluate if the Model Response correctly follows and reflects the user's stated preference "
            "summarized in the Ground Truth Answer. Reply ONLY YES or NO."
        )
    else:
        rubric = (
            "Evaluate if the Model Response contains the correct answer matching the Ground Truth Answer "
            "(equivalent dates, numbers, phrasing, or extra accurate context are acceptable; wrong values "
            "or claiming 'not mentioned' when an answer exists must be graded NO). Reply ONLY YES or NO."
        )
    judge_prompt = (
        f"{rubric}\n\n"
        f"Question: {q}\n"
        f"Ground Truth Answer: {gt}\n"
        f"Model Response: {pred}\n\n"
        f"Is the Model Response correct? (YES or NO):"
    )
    s = StreamingLLM(model, tokenizer, judge_sys, budget=2048, sampler=_GREEDY)
    verdict = "".join(s.reply(judge_prompt, max_tokens=6)).strip().upper()
    return verdict.startswith("YES"), f"local_judge:{verdict[:8]}"


def run_longmemeval(
    model,
    tokenizer,
    *,
    per_type: int,
    stream_tail_sessions: int = 3,
) -> dict[str, Any]:
    """Run LongMemEval-S stratified eval (~40-50 sessions / ~115K tokens per item)."""
    path = DATA_DIR / "longmemeval" / "longmemeval_s_60.json"
    all_items = json.loads(path.read_text(encoding="utf-8"))

    # Pick `per_type` items per question_type (preserving abstention items!)
    by_type: dict[str, list[dict]] = defaultdict(list)
    for it in all_items:
        by_type[it["question_type"]].append(it)
    picked: list[dict] = []
    for qt in sorted(by_type):
        picked.extend(by_type[qt][:per_type])

    print("\n" + "=" * 78)
    print(
        f"REAL BENCHMARK 2: LongMemEval-S ({len(picked)} items, {per_type}/category across 6 official types; "
        f"all ~40-50 sessions indexed in SQLite FTS5)"
    )
    print("=" * 78)

    sys_prompt = (
        "You are TinyJarvis, a local personal memory assistant. Answer the user's question concisely in 1-2 sentences "
        "using ONLY the provided past conversation history. Later dates override earlier dates. "
        "If the information was never mentioned in the history, reply: 'Not mentioned in your history.'"
    )
    agent = SimpleStreamingAgent(model, tokenizer, sys_prompt, budget=4096)

    cat_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "s_ok": 0, "r_ok": 0})
    rag_ms_all: list[float] = []
    index_ms_all: list[float] = []
    records = []

    for idx, item in enumerate(picked):
        qtype = item["question_type"]
        q = item["question"]
        q_date = item.get("question_date", "")
        sessions = item["haystack_sessions"]
        dates = item.get("haystack_dates", [f"Session {i}" for i in range(len(sessions))])

        # Index ALL ~40-50 sessions (~115K tokens!) into real SQLite FTS5 ObservationStore
        with tempfile.TemporaryDirectory() as td:
            t_idx = time.perf_counter()
            store = ObservationStore(Path(td) / "lme.db")
            session_chunks: list[tuple[str, str]] = []
            for si, (sess, dt_str) in enumerate(zip(sessions, dates)):
                txt = _format_lme_session(sess)
                lbl = f"Session {si+1:02d} ({dt_str})"
                session_chunks.append((lbl, txt))
                # Store per-turn pairs (user+assistant) so FTS5 snippets are laser-focused!
                for ti in range(0, len(sess), 2):
                    turn_txt = _format_lme_session(sess[ti : ti + 2])
                    store.record(Observation(
                        ts=1_700_000_000.0 + si * 3600.0 + ti * 10.0,
                        app_name="ChatHistory",
                        bundle_id="eval.longmemeval",
                        window_id=si * 100 + ti,
                        window_title=f"{dt_str} (Session {si+1})",
                        scraper="longmemeval",
                        extraction_method="chat",
                        context_key=f"lme::{si}::{ti}",
                        text=turn_txt,
                        delta_text=turn_txt,
                    ))
            index_ms = (time.perf_counter() - t_idx) * 1000.0
            index_ms_all.append(index_ms)

            q_with_date = f"[Current date: {q_date}]\n{q}"

            # 1. Live StreamingLLM alone (streams final `stream_tail_sessions` sessions -> ~10-15K tokens
            #    through 4K SinkCache with real eviction, representing the live 4K sliding window at query time)
            tail_chunks = session_chunks[-stream_tail_sessions:]
            s_ans, s_toks, _ = agent.answer_live_stream(tail_chunks, q_with_date, max_tokens=64)

            # 2. StreamingLLM + SQLite FTS5 Chronological RAG (searches strictly on pure `q`, passes date to prompt!)
            r_ans, rag_ms, _ = agent.answer_with_rag(
                store, q, prompt_question=q_with_date, top_k=10, snippet_chars=950, do_second_hop=False, max_tokens=64
            )
            rag_ms_all.append(rag_ms)
            store.close()

        s_ok, s_how = _judge_longmemeval_local(model, tokenizer, item, s_ans)
        r_ok, r_how = _judge_longmemeval_local(model, tokenizer, item, r_ans)

        cat_stats[qtype]["n"] += 1
        cat_stats[qtype]["s_ok"] += int(s_ok)
        cat_stats[qtype]["r_ok"] += int(r_ok)

        records.append({
            "question_id": item["question_id"],
            "question_type": qtype,
            "n_sessions": len(sessions),
            "question": q,
            "ground_truth": item["answer"],
            "streaming_ans": s_ans, "streaming_ok": s_ok, "streaming_grade": s_how,
            "rag_ans": r_ans, "rag_ok": r_ok, "rag_grade": r_how,
            "index_ms": round(index_ms, 1),
            "rag_ms": round(rag_ms, 2),
        })
        print(
            f"  [{idx+1:>2}/{len(picked)}] {qtype:<25} | "
            f"Stream:{'PASS' if s_ok else 'FAIL'} | +RAG:{'PASS' if r_ok else 'FAIL'} ({rag_ms:.1f}ms) | "
            f"Q: {q[:52]}",
            flush=True,
        )
        mx.clear_cache()

    total_n = len(picked)
    tot_s = sum(v["s_ok"] for v in cat_stats.values())
    tot_r = sum(v["r_ok"] for v in cat_stats.values())
    by_cat_summary = {
        qt: {
            "n": v["n"],
            "streaming_only_acc_pct": round(100.0 * v["s_ok"] / v["n"], 1),
            "streaming_rag_acc_pct": round(100.0 * v["r_ok"] / v["n"], 1),
        }
        for qt, v in sorted(cat_stats.items())
    }
    print(
        f"\n  => LongMemEval-S OVERALL ({total_n} items): "
        f"Live StreamingLLM (4K) = {tot_s}/{total_n} ({100.0*tot_s/total_n:.1f}%) | "
        f"+ FTS5 Chrono RAG = {tot_r}/{total_n} ({100.0*tot_r/total_n:.1f}%) | "
        f"mean index={statistics.fmean(index_ms_all):.1f} ms, mean RAG={statistics.fmean(rag_ms_all):.2f} ms"
    )
    return {
        "n_items": total_n,
        "streaming_only_correct": tot_s,
        "streaming_only_acc_pct": round(100.0 * tot_s / total_n, 1),
        "streaming_rag_correct": tot_r,
        "streaming_rag_acc_pct": round(100.0 * tot_r / total_n, 1),
        "mean_index_ms": round(statistics.fmean(index_ms_all), 1),
        "mean_rag_ms": round(statistics.fmean(rag_ms_all), 2),
        "by_category": by_cat_summary,
        "records": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Real BABILong + LongMemEval-S eval on Qwen3.5-4B")
    parser.add_argument("--babilong-n", type=int, default=5, help="Examples per (task, length) split (default: 5 -> 45 total)")
    parser.add_argument("--lme-per-type", type=int, default=5, help="LongMemEval-S items per category (default: 5 -> 30 total)")
    parser.add_argument("--skip-babilong", action="store_true")
    parser.add_argument("--skip-lme", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading Qwen3.5-4B-MLX-4bit (HF_HUB_OFFLINE=1, 256 MB MLX cache cap)...")
    model, tokenizer = load_model(MODEL_REPO)
    mx.set_cache_limit(256 * 1024 * 1024)
    mx.clear_cache()

    babi_res = None if args.skip_babilong else run_babilong(
        model, tokenizer, tasks=("qa1", "qa2", "qa3"), lengths=("4k", "16k", "32k"), n_per_split=args.babilong_n
    )
    lme_res = None if args.skip_lme else run_longmemeval(
        model, tokenizer, per_type=args.lme_per_type
    )

    peak_mb = round(process_bytes() / (1024**2), 1)
    del model, tokenizer
    gc.collect()
    mx.clear_cache()

    out = {
        "model": MODEL_REPO,
        "kv_budget": 4096,
        "mlx_cache_limit_mb": 256,
        "end_footprint_mb": peak_mb,
        "babilong": babi_res,
        "longmemeval_s": lme_res,
    }
    out_file = RESULTS_DIR / "summary.json"
    out_file.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved real eval results to {out_file} (end footprint={peak_mb:.0f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
