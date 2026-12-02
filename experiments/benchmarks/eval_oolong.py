"""Real OOLONG `trec_coarse` 256K Benchmark: Live StreamingLLM (4K) vs. Minimal RLM (Python REPL + sub_lm).

Evaluates all 50 official `oolong-synth` (`trec_coarse`, `context_len=262144`) questions
on local `Qwen3.5-4B-MLX-4bit` (`HF_HUB_OFFLINE=1`, `256 MB` MLX cache cap, ~2.8 GB RAM):

  Mode 1 — `streaming_only`:
    Streams the chronological tail (~12K tokens -> real 4K SinkCache eviction) through
    `StreamingLLM(budget=4096)` and asks each question directly on the bounded 4K window.

  Mode 2 — `rlm_repl`:
    A minimal Recursive Language Model (RLM) sandboxed Python REPL (~40 lines):
      - `context` holds the full 256K-token document (never stuffed into a 256K KV cache).
      - `classify_lines(lines)` invokes local `Qwen3.5-4B` (`sub_lm`) in 50-line batches
        with persistent per-line memoization (mirroring TinyJarvis's history store H).
      - For every question, `Qwen3.5-4B` generates Python code that filters (if a user
        subset is requested), calls `classify_lines(...)`, computes exact counts/comparisons,
        and sets `FINAL_ANSWER`.

Scores with the official OOLONG metric:
  - LABEL / COMPARISON: exact match (1.0 or 0.0)
  - NUMERIC: 0.75 ** |pred - gt| (plus raw abs/rel error logged)

Run with: `uv run python experiments/benchmarks/eval_oolong.py`
"""

from __future__ import annotations

import ast
import gc
import json
import os
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlx.core as mx
from mlx_lm.sample_utils import make_sampler

from core.harness.streaming import StreamingLLM
from core.monitor import process_bytes
from core.runtime.loading import load_model

MODEL_REPO = "mlx-community/Qwen3.5-4B-MLX-4bit"
DATA_PATH = Path(__file__).resolve().parent / "data" / "oolong" / "trec_coarse_256k.json"
RESULTS_DIR = Path(__file__).resolve().parent / "results" / "bench_f_oolong"

_GREEDY = make_sampler(temp=0.0)

CODE_TO_LABEL = {
    "N": "numeric value",
    "H": "human being",
    "E": "entity",
    "D": "description and abstract concept",
    "L": "location",
    "A": "abbreviation",
}
ALL_LABELS = tuple(CODE_TO_LABEL.values())

_CLASSIFY_SYS = (
    "Classify each numbered question into ONE TREC coarse code:\n"
    "N = numeric value (counts, dates, years, ages, distances, weights, prices, durations, sizes, speeds, percentages)\n"
    "H = human being (people, individuals, groups, companies, organizations, teams, authors, titles of people)\n"
    "E = entity (animals, objects, colors, food, events, books, films, songs, products, languages, words, creative works, diseases)\n"
    "D = description and abstract concept (definitions, reasons, causes, manners, how/why explanations, meanings of words)\n"
    "L = location (cities, countries, states, mountains, lakes, rivers, oceans, planets, places, buildings, addresses)\n"
    "A = abbreviation (acronyms, abbreviations, what an acronym stands for)\n"
    "Output ONLY lines of the form '<num>:<CODE>' with no extra text."
)

_REPL_SYS = (
    "You are a Recursive Language Model (RLM) writing short top-level Python code for a REPL over a 256K-token `context`.\n"
    "Pre-loaded globals (no imports needed): `context: str`, `classify_lines(lines: list[str]) -> list[str]`, `Counter`, `re`.\n"
    "Each data line in `context` has format: 'Date: <date> || User: <id> || Instance: <question>'.\n"
    "`classify_lines(lines)` returns one of the 6 labels for each line:\n"
    "  ['numeric value', 'human being', 'entity', 'description and abstract concept', 'location', 'abbreviation']\n"
    "Rules:\n"
    "  - Write SHORT top-level Python (<=15 lines, NO comments, NO helper functions) inside ```python ... ```.\n"
    "  - Start with: `lines = [l for l in context.splitlines() if ' || Instance: ' in l]`\n"
    "  - If the question mentions specific user ID(s) (e.g. 'user IDs 84905'), filter with `re.search(r'User: (\\d+)', l)`.\n"
    "  - Call `counts = Counter(classify_lines(lines))`.\n"
    "  - For least/most common, use `all_labels = ['numeric value', 'human being', 'entity', 'description and abstract concept', 'location', 'abbreviation']` and `counts.get(lbl, 0)`.\n"
    "  - Assign the final formatted string to `FINAL_ANSWER`.\n"
    "Output ONLY one ```python ... ``` block."
)


# ---------------------------------------------------------------------------
# Official OOLONG Grader
# ---------------------------------------------------------------------------

def _parse_gt(raw_answer: str) -> list[Any]:
    try:
        val = ast.literal_eval(raw_answer)
        return val if isinstance(val, list) else [val]
    except Exception:
        return [raw_answer]


def score_oolong(q: dict[str, Any], pred: str) -> dict[str, Any]:
    """Official OOLONG scoring: exact match for LABEL/COMPARISON, 0.75^|d| for NUMERIC."""
    atype = q["answer_type"]
    gt_list = _parse_gt(q["answer"])
    low = pred.lower().strip()

    if atype == "ANSWER_TYPE.LABEL":
        # Match the label mentioned in prediction (preferring after 'label:' if present)
        tail = low.split("label:", 1)[-1].strip() if "label:" in low else low
        matched = None
        for lbl in sorted(ALL_LABELS, key=len, reverse=True):
            if lbl in tail:
                matched = lbl
                break
        if matched is None:
            for lbl in sorted(ALL_LABELS, key=len, reverse=True):
                if lbl in low:
                    matched = lbl
                    break
        gt_norm = [str(g).lower().strip() for g in gt_list]
        score = 1.0 if (matched in gt_norm) else 0.0
        return {"score": score, "parsed": matched, "gt": gt_norm}

    if atype == "ANSWER_TYPE.COMPARISON":
        tail = low.split("answer:", 1)[-1].strip() if "answer:" in low else low
        parsed = None
        for cmp_str in ("more common than", "less common than", "same frequency as"):
            if cmp_str in tail:
                parsed = cmp_str
                break
        if parsed is None:
            for cmp_str in ("more common than", "less common than", "same frequency as"):
                if cmp_str in low:
                    parsed = cmp_str
                    break
        gt_norm = [str(g).lower().strip() for g in gt_list]
        score = 1.0 if (parsed in gt_norm) else 0.0
        return {"score": score, "parsed": parsed, "gt": gt_norm}

    if atype == "ANSWER_TYPE.NUMERIC":
        tail = low.split("answer:", 1)[-1].strip() if "answer:" in low else low
        nums = re.findall(r"\d+", tail.replace(",", "")) or re.findall(r"\d+", low.replace(",", ""))
        gt_val = int(gt_list[0])
        if not nums:
            return {"score": 0.0, "parsed": None, "gt": gt_val, "abs_err": gt_val, "rel_err_pct": 100.0}
        pred_val = int(nums[-1])
        abs_err = abs(pred_val - gt_val)
        score = 0.75 ** abs_err
        rel_err_pct = round(100.0 * abs_err / max(1, gt_val), 2)
        return {"score": round(score, 6), "parsed": pred_val, "gt": gt_val, "abs_err": abs_err, "rel_err_pct": rel_err_pct}

    return {"score": 0.0, "parsed": pred, "gt": gt_list}


# ---------------------------------------------------------------------------
# Local Qwen3.5-4B Sub-LM Classifier (with per-context checkpointing)
# ---------------------------------------------------------------------------

class SubLMClassifier:
    """Batch classifies TREC lines with local Qwen3.5-4B, memoized per context (like history H)."""

    def __init__(self, model, tokenizer, cid: str, cache_dir: Path, batch_size: int = 50):
        self.model = model
        self.tokenizer = tokenizer
        self.cid = cid
        self.batch_size = batch_size
        self.cache_file = cache_dir / f"labels_ctx{cid}.json"
        self.memo: dict[str, str] = {}
        self.sub_lm_calls = 0
        self.classify_s = 0.0
        if self.cache_file.exists():
            self.memo = json.loads(self.cache_file.read_text(encoding="utf-8"))
            print(f"  [ctx {cid}] Loaded {len(self.memo):,} memoized Qwen3.5-4B line labels from {self.cache_file.name}", flush=True)

    def _classify_batch(self, instances: list[str]) -> list[str]:
        prompt = "\n".join(f"{i+1}. {txt}" for i, txt in enumerate(instances))
        t0 = time.perf_counter()
        s = StreamingLLM(self.model, self.tokenizer, _CLASSIFY_SYS, budget=4096, sampler=_GREEDY)
        out = "".join(s.reply(prompt, max_tokens=max(64, len(instances) * 6)))
        self.classify_s += time.perf_counter() - t0
        self.sub_lm_calls += 1
        pairs = dict(re.findall(r"(\d+)\s*:\s*([NHEDLA])\b", out))
        return [CODE_TO_LABEL.get(pairs.get(str(i + 1), "E"), "entity") for i in range(len(instances))]

    def classify_lines(self, lines: list[str]) -> list[str]:
        instances = [l.split(" || Instance: ", 1)[1].strip() if " || Instance: " in l else l.strip() for l in lines]
        missing = [txt for txt in instances if txt not in self.memo]
        if missing:
            # Deduplicate missing instances while preserving order
            uniq_missing = list(dict.fromkeys(missing))
            total_batches = (len(uniq_missing) + self.batch_size - 1) // self.batch_size
            t_start = time.perf_counter()
            for bi in range(total_batches):
                chunk = uniq_missing[bi * self.batch_size : (bi + 1) * self.batch_size]
                preds = self._classify_batch(chunk)
                for txt, lbl in zip(chunk, preds):
                    self.memo[txt] = lbl
                if (bi + 1) % 20 == 0 or (bi + 1) == total_batches:
                    elapsed = time.perf_counter() - t_start
                    fp_mb = process_bytes() / (1024**2)
                    print(
                        f"    [ctx {self.cid}] sub_lm batch {bi+1:>3}/{total_batches} "
                        f"({len(self.memo):,} lines labeled | {elapsed:.1f}s | RAM={fp_mb:.0f} MB)",
                        flush=True,
                    )
                    mx.clear_cache()
            self.cache_file.write_text(json.dumps(self.memo, ensure_ascii=False), encoding="utf-8")
        return [self.memo[txt] for txt in instances]


# ---------------------------------------------------------------------------
# Sandboxed Python REPL Execution (Minimal RLM)
# ---------------------------------------------------------------------------

def _safe_import(name: str, *args, **kwargs):
    if name in ("re", "collections", "math", "datetime"):
        return __import__(name, *args, **kwargs)
    raise ImportError(f"Module '{name}' is not allowed in the RLM sandbox.")


_SAFE_BUILTINS = {
    "__import__": _safe_import,
    "len": len, "sum": sum, "min": min, "max": max, "sorted": sorted,
    "list": list, "dict": dict, "set": set, "tuple": tuple, "str": str,
    "int": int, "float": float, "bool": bool, "abs": abs, "round": round,
    "enumerate": enumerate, "zip": zip, "range": range, "any": any, "all": all,
    "print": lambda *a, **k: None,
}


def _extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    cleaned = re.sub(r"^```(?:python)?\s*\n?", "", text.strip())
    return re.sub(r"\n?```$", "", cleaned).strip()


def run_rlm_repl_question(model, tokenizer, context: str, classifier: SubLMClassifier, question: str) -> tuple[str, str, bool]:
    """Let Qwen3.5-4B write Python code and execute it in a sandboxed REPL (with 1 error retry)."""
    prompt = f"Question:\n{question}\n\nWrite Python code setting `FINAL_ANSWER`:"
    err_msg = ""
    code = ""
    for attempt in range(2):
        full_p = prompt if not err_msg else f"{prompt}\n\nYour previous code failed with: {err_msg}\nFix the code:"
        s = StreamingLLM(model, tokenizer, _REPL_SYS, budget=4096, sampler=_GREEDY)
        raw = "".join(s.reply(full_p, max_tokens=360))
        code = _extract_code(raw)
        env: dict[str, Any] = {
            "__builtins__": _SAFE_BUILTINS,
            "context": context,
            "classify_lines": classifier.classify_lines,
            "Counter": Counter,
            "re": re,
        }
        try:
            exec(code, env, env)
            if "FINAL_ANSWER" in env and env["FINAL_ANSWER"] is not None:
                return str(env["FINAL_ANSWER"]), code, True
            err_msg = "Code executed but did not assign `FINAL_ANSWER`."
        except Exception as e:
            err_msg = f"{type(e).__name__}: {e}"
    return f"REPL_ERROR: {err_msg}", code, False


# ---------------------------------------------------------------------------
# Baseline: Live StreamingLLM Alone (4K Window)
# ---------------------------------------------------------------------------

def run_streaming_only_context(model, tokenizer, context: str, questions: list[dict[str, Any]]) -> dict[int, str]:
    """Stream the chronological tail (~12K tokens -> real 4K SinkCache eviction) and answer each Q."""
    sys_p = (
        "You are analyzing a dataset of general-knowledge questions classified into 6 TREC labels "
        "(numeric value, human being, entity, description and abstract concept, location, abbreviation). "
        "Follow the exact output format requested by the user's question."
    )
    # Keep header + final ~420 lines (~12K tokens -> 3x the 4K SinkCache window, guaranteeing real eviction!)
    all_lines = context.splitlines()
    header = "\n".join(all_lines[:6])
    data_lines = [l for l in all_lines if " || Instance: " in l]
    tail_text = header + "\n\n" + "\n".join(data_lines[-420:])

    # Stream once through 4K StreamingLLM to measure real eviction, then answer each Q cleanly off the final 3.4K window
    stream = StreamingLLM(model, tokenizer, sys_p, budget=4096, sampler=_GREEDY)
    ids = stream._encode(tail_text)
    stream._feed(stream.pending + ids)
    stream.pending = []
    window_text = tokenizer.decode(stream.tokens[-3300:])
    del stream
    mx.clear_cache()

    preds: dict[int, str] = {}
    for q in questions:
        s = StreamingLLM(model, tokenizer, sys_p, budget=4096, sampler=_GREEDY)
        ans = "".join(s.reply(f"{window_text}\n\n{q['question']}", max_tokens=48)).strip()
        preds[int(q["id"])] = ans
    return preds


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    contexts: dict[str, str] = data["contexts"]
    questions: list[dict[str, Any]] = data["questions"]

    print(f"Loading {MODEL_REPO} (HF_HUB_OFFLINE=1, 256 MB MLX cache cap)...", flush=True)
    model, tokenizer = load_model(MODEL_REPO)
    mx.set_cache_limit(256 * 1024 * 1024)
    mx.clear_cache()

    by_ctx: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for q in questions:
        by_ctx[str(q["context_window_id"])].append(q)

    all_records: list[dict[str, Any]] = []
    ctx_timing: dict[str, dict[str, Any]] = {}

    for cid, q_list in sorted(by_ctx.items()):
        ctx_text = contexts[cid]
        n_data_lines = sum(1 for l in ctx_text.splitlines() if " || Instance: " in l)
        print("\n" + "=" * 78)
        print(f"OOLONG trec_coarse 256K — Context #{cid} ({n_data_lines:,} lines, {len(ctx_text):,} chars, {len(q_list)} questions)")
        print("=" * 78, flush=True)

        # 1. Mode 1: StreamingLLM Alone (4K window)
        print(f"  [1/2] Running Live StreamingLLM (4K) baseline on {len(q_list)} questions...", flush=True)
        t_s = time.perf_counter()
        s_preds = run_streaming_only_context(model, tokenizer, ctx_text, q_list)
        s_dt = time.perf_counter() - t_s
        print(f"        Done in {s_dt:.1f}s.", flush=True)

        # 2. Mode 2: Minimal RLM (Sandboxed Python REPL + local Qwen3.5-4B sub_lm)
        print(f"  [2/2] Running Minimal RLM (Python REPL + Qwen3.5-4B sub_lm) on {len(q_list)} questions...", flush=True)
        clf = SubLMClassifier(model, tokenizer, cid=cid, cache_dir=RESULTS_DIR, batch_size=50)
        t_r = time.perf_counter()
        repl_ok_count = 0
        for qi, q in enumerate(q_list):
            r_ans, code, repl_ok = run_rlm_repl_question(model, tokenizer, ctx_text, clf, q["question"])
            repl_ok_count += int(repl_ok)
            s_ans = s_preds[int(q["id"])]
            s_sc = score_oolong(q, s_ans)
            r_sc = score_oolong(q, r_ans)
            all_records.append({
                "id": int(q["id"]),
                "context_window_id": cid,
                "task": q["task"],
                "answer_type": q["answer_type"],
                "input_subset": q["input_subset"],
                "question": q["question"],
                "gt": q["answer"],
                "streaming_ans": s_ans,
                "streaming_score": s_sc["score"],
                "streaming_eval": s_sc,
                "rlm_ans": r_ans,
                "rlm_score": r_sc["score"],
                "rlm_eval": r_sc,
                "repl_ok": repl_ok,
            })
            print(
                f"    [{qi+1:>2}/{len(q_list)}] {q['task'].replace('TASK_TYPE.',''):<18} sub={q['input_subset']:<5} | "
                f"Stream={s_sc['score']:.2f} ({str(s_sc.get('parsed'))[:16]:<16}) | "
                f"RLM={r_sc['score']:.2f} ({str(r_sc.get('parsed'))[:16]:<16}) | GT={q['answer']}",
                flush=True,
            )
        r_dt = time.perf_counter() - t_r
        ctx_timing[cid] = {
            "n_lines": n_data_lines,
            "n_questions": len(q_list),
            "streaming_s": round(s_dt, 1),
            "rlm_total_s": round(r_dt, 1),
            "sub_lm_calls": clf.sub_lm_calls,
            "sub_lm_classify_s": round(clf.classify_s, 1),
            "repl_exec_success": f"{repl_ok_count}/{len(q_list)}",
        }
        mx.clear_cache()

    # Aggregate official OOLONG scores
    def _agg(recs: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(recs),
            "streaming_mean_pct": round(100.0 * statistics.fmean(r["streaming_score"] for r in recs), 1),
            "rlm_mean_pct": round(100.0 * statistics.fmean(r["rlm_score"] for r in recs), 1),
        }

    by_task = {}
    for t in sorted({r["task"] for r in all_records}):
        by_task[t] = _agg([r for r in all_records if r["task"] == t])

    by_subset = {
        "global_all_6374_lines": _agg([r for r in all_records if r["input_subset"] == "False"]),
        "user_filtered_subset": _agg([r for r in all_records if r["input_subset"] == "True"]),
    }

    # Numeric relative error summary (transparent alongside official 0.75^|d| score)
    num_recs = [r for r in all_records if r["answer_type"] == "ANSWER_TYPE.NUMERIC"]
    num_summary = {
        "n": len(num_recs),
        "streaming_mean_abs_err": round(statistics.fmean(r["streaming_eval"]["abs_err"] for r in num_recs), 1),
        "streaming_mean_rel_err_pct": round(statistics.fmean(r["streaming_eval"]["rel_err_pct"] for r in num_recs), 1),
        "rlm_mean_abs_err": round(statistics.fmean(r["rlm_eval"]["abs_err"] for r in num_recs), 1),
        "rlm_mean_rel_err_pct": round(statistics.fmean(r["rlm_eval"]["rel_err_pct"] for r in num_recs), 1),
    }

    overall = _agg(all_records)
    peak_mb = round(process_bytes() / (1024**2), 1)

    print("\n" + "=" * 78)
    print(f"OOLONG trec_coarse 256K OVERALL (50 questions, RAM={peak_mb:.0f} MB):")
    print(f"  StreamingLLM (4K) Alone : {overall['streaming_mean_pct']:.1f}%")
    print(f"  Minimal RLM (REPL+4B)   : {overall['rlm_mean_pct']:.1f}%")
    for t, v in by_task.items():
        print(f"    - {t.replace('TASK_TYPE.',''):<20} (n={v['n']:>2}): Stream={v['streaming_mean_pct']:5.1f}% | RLM={v['rlm_mean_pct']:5.1f}%")
    print(f"  Numeric count mean rel error: Stream={num_summary['streaming_mean_rel_err_pct']}% vs RLM={num_summary['rlm_mean_rel_err_pct']}%")
    print("=" * 78)

    del model, tokenizer
    gc.collect()
    mx.clear_cache()

    out = {
        "model": MODEL_REPO,
        "dataset": "oolongbench/oolong-synth (trec_coarse, validation, 256K)",
        "kv_budget": 4096,
        "mlx_cache_limit_mb": 256,
        "end_footprint_mb": peak_mb,
        "overall": overall,
        "by_task": by_task,
        "by_subset": by_subset,
        "numeric_error_summary": num_summary,
        "context_timing": ctx_timing,
        "records": all_records,
    }
    out_file = RESULTS_DIR / "summary.json"
    out_file.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved OOLONG results to {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
