"""Shared scoring, causality primitives, and TinyJarvisAgent replay helpers for the
long-horizon streaming benchmark suite:

  1. ProAgentBench  (real desktop proactive monitoring: When + How to notify)
  2. EMemBench      (Crafter 2D visual game monitoring & 7-axis episodic memory)
  3. Vending-Bench  (local deterministic long-horizon interactive coherence)

All scorers are 100% deterministic Python (zero cloud APIs, zero LLM-as-a-judge).
"""

from __future__ import annotations

import ast
import ctypes
import math
import os
import re
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from experiments.benchmarks.streaming_suite import _env_compat

ENV_SHIM_ACTIVE = _env_compat.install()  # replay-only `core.env` stand-in when the real package is missing

from core.agent import AgentEnvironment, TinyJarvisAgent  # noqa: E402
from core.env import Observation  # noqa: E402
from core.memory import MemoryFolder

DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results" / "streaming_suite"


# ---------------------------------------------------------------------------
# 1. Binary Proactive Metrics (OSWorld-Persona / ProAgentBench exact schema)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BinaryMetrics:
    total: int
    scored: int
    parse_failures: int
    tp: int
    fp: int
    fn: int
    tn: int
    accuracy: float | None
    strict_accuracy: float | None
    precision: float | None
    recall: float | None
    f1: float | None
    false_alarm: float | None
    specificity: float | None
    support_positive: int
    support_negative: int

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["confusion"] = {"tp": d.pop("tp"), "fp": d.pop("fp"), "fn": d.pop("fn"), "tn": d.pop("tn")}
        return d


def _r4(v: float | None) -> float | None:
    return round(v, 4) if v is not None else None


def compute_binary_metrics(records: list[dict[str, Any]]) -> BinaryMetrics:
    """Compute TP/FP/FN/TN, Precision, Recall, F1, Accuracy, False-Alarm.

    Each record expects `ground_truth: bool` and `predicted: bool | None`.
    """
    tp = fp = fn = tn = parse_failures = 0
    for rec in records:
        pred = rec.get("predicted")
        gt = bool(rec.get("ground_truth"))
        if pred is None:
            parse_failures += 1
            continue
        if bool(pred) and gt:
            tp += 1
        elif bool(pred) and not gt:
            fp += 1
        elif not bool(pred) and gt:
            fn += 1
        else:
            tn += 1

    scored = tp + fp + fn + tn
    total = len(records)
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    if precision is None or recall is None:
        f1 = None
    elif (precision + recall) > 0:
        f1 = 2.0 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return BinaryMetrics(
        total=total,
        scored=scored,
        parse_failures=parse_failures,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        accuracy=_r4((tp + tn) / scored) if scored else None,
        strict_accuracy=_r4((tp + tn) / total) if total else None,
        precision=_r4(precision),
        recall=_r4(recall),
        f1=_r4(f1),
        false_alarm=_r4(fp / (fp + tn)) if (fp + tn) else None,
        specificity=_r4(tn / (fp + tn)) if (fp + tn) else None,
        support_positive=sum(1 for r in records if bool(r.get("ground_truth"))),
        support_negative=sum(1 for r in records if not bool(r.get("ground_truth"))),
    )


def token_cosine_similarity(a: str, b: str) -> float:
    """Lightweight deterministic bag-of-tokens + char-bigram cosine similarity (EN + ZH)."""
    def _features(text: str) -> dict[str, float]:
        text = text.lower().strip()
        counts: dict[str, float] = defaultdict(float)
        # Word tokens for Latin/ASCII
        for tok in re.findall(r"[a-z0-9_]{2,}", text):
            counts[f"w:{tok}"] += 1.0
        # Character unigrams + bigrams for CJK
        cjk = re.findall(r"[\u4e00-\u9fff]", text)
        for ch in cjk:
            counts[f"c:{ch}"] += 1.0
        for i in range(len(cjk) - 1):
            counts[f"b:{cjk[i]}{cjk[i + 1]}"] += 1.5
        return counts

    fa, fb = _features(a), _features(b)
    if not fa or not fb:
        return 0.0
    dot = sum(v * fb.get(k, 0.0) for k, v in fa.items())
    na = math.sqrt(sum(v * v for v in fa.values()))
    nb = math.sqrt(sum(v * v for v in fb.values()))
    return round(dot / (na * nb), 4) if na > 0 and nb > 0 else 0.0


# ---------------------------------------------------------------------------
# 2. EMemBench Exact Scorer (ported directly from InternLM/EMemBench eval_score.py)
# ---------------------------------------------------------------------------


def levenshtein_distance(s1: str, s2: str) -> int:
    if len(s1) > len(s2):
        s1, s2 = s2, s1
    distances = list(range(len(s1) + 1))
    for i2, c2 in enumerate(s2):
        next_d = [i2 + 1]
        for i1, c1 in enumerate(s1):
            if c1 == c2:
                next_d.append(distances[i1])
            else:
                next_d.append(1 + min(distances[i1], distances[i1 + 1], next_d[-1]))
        distances = next_d
    return distances[-1]


def anls_compute(groundtruth: str, prediction: str, threshold: float = 0.5) -> float:
    dist = levenshtein_distance(groundtruth.upper(), prediction.upper())
    length = max(len(groundtruth), len(prediction))
    anls = 1.0 - (0.0 if length == 0 else float(dist) / float(length))
    return 0.0 if anls <= threshold else anls


def get_clean_string(s: Any) -> str:
    s = str(s).lower().strip()
    s = re.sub(r"\s*\([^)]*\)", "", s).strip()
    s = re.sub(r"^['\"]|['\"]$", "", s).strip()
    s = s.strip().lstrip("$").strip().rstrip("%").strip()
    return s


def isfloat(num: Any) -> bool:
    try:
        float(num)
        return True
    except (ValueError, TypeError):
        return False


def is_float_equal(reference: Any, prediction: Any, include_percentage: bool = False, is_close: bool = False) -> bool:
    def get_precision(gt_ans: float) -> int:
        s = str(gt_ans)
        return len(s.split(".")[-1]) if "." in s else 3

    try:
        ref = float(str(reference).strip().rstrip("%").strip())
        pred = float(str(prediction).strip().rstrip("%").strip())
    except (ValueError, TypeError):
        return False

    candidates = [ref / 100.0, ref, ref * 100.0] if include_percentage else [ref]
    for item in candidates:
        if is_close and math.isclose(item, pred, rel_tol=0.01):
            return True
        prec = max(min(get_precision(pred), get_precision(item)), 2)
        if round(pred, prec) == round(item, prec):
            return True
    return False


def is_exact_match_token(s: str) -> bool:
    if "https://" in s or s.endswith((".py", "ipynb")) or s.startswith("page"):
        return True
    if re.fullmatch(r"\b\d+(-\d+|\s\d+)?\b", s):
        return True
    if "a.m." in s or "p.m." in s:
        return True
    if re.fullmatch(r"\b\d{4}[-\s]\d{2}([-\s]\d{2})?\b", s):
        return True
    if re.fullmatch(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", s):
        return True
    return False


def canonicalize_not_answerable(s: Any) -> Any:
    cs = get_clean_string(s)
    if cs in {
        "not answerable",
        "unanswerable",
        "cannot be answered",
        "cannot answer",
        "no information",
        "not mentioned",
        "never happened",
        "never",
        "none",
        "n/a",
    }:
        return "Not answerable"
    return s


def infer_answer_type(gt: Any) -> str:
    if isinstance(gt, list):
        return "List"
    if isinstance(gt, str) and gt.strip().startswith("["):
        return "List"
    gt_s = get_clean_string(gt)
    if isfloat(gt_s):
        v = float(gt_s)
        return "Int" if v.is_integer() else "Float"
    return "Str"


def emem_eval_score(gt: Any, pred: Any, answer_type: str | None = None) -> float:
    """Exact port of `InternLM/EMemBench/visual_game/eval_score.py`."""
    answer_type = answer_type or infer_answer_type(gt)
    gt = canonicalize_not_answerable(gt)
    pred = canonicalize_not_answerable(pred)

    # Adversarial exact check
    if gt == "Not answerable":
        return 1.0 if pred == "Not answerable" else 0.0
    if pred == "Not answerable":
        return 0.0

    if answer_type == "Int":
        try:
            gt_v = float(get_clean_string(gt))
            pred_s = get_clean_string(pred)
            # Extract first integer if model wrapped answer in short phrase
            m = re.search(r"-?\d+(?:\.\d+)?", pred_s)
            pred_v = float(m.group(0)) if m else float(pred_s)
            return 1.0 if int(round(gt_v)) == int(round(pred_v)) else 0.0
        except Exception:
            return 0.0

    if answer_type == "Float":
        try:
            gt_f = float(get_clean_string(gt))
            pred_s = get_clean_string(pred)
            m = re.search(r"-?\d+(?:\.\d+)?", pred_s)
            pred_f = float(m.group(0)) if m else float(pred_s)
            return 1.0 if is_float_equal(gt_f, pred_f, include_percentage=True, is_close=True) else 0.0
        except Exception:
            return 0.0

    if answer_type in {"Str", "None"}:
        gt_s = get_clean_string(gt)
        pred_s = get_clean_string(pred)
        if is_exact_match_token(gt_s):
            return 1.0 if gt_s == pred_s else 0.0
        return float(anls_compute(gt_s, pred_s))

    # List-like answers with max-over-views
    def to_list(x: Any) -> list[Any]:
        if isinstance(x, str) and x.strip().startswith("["):
            try:
                y = ast.literal_eval(x)
                if isinstance(y, list):
                    return y
            except Exception:
                pass
        return x if isinstance(x, list) else [x]

    def atomic_score(g_item: str, p_item: str) -> float:
        g_item, p_item = get_clean_string(g_item), get_clean_string(p_item)
        if not g_item and not p_item:
            return 1.0
        if isfloat(g_item) and isfloat(p_item):
            return 1.0 if is_float_equal(g_item, p_item, include_percentage=True, is_close=True) else 0.0
        if is_exact_match_token(g_item):
            return 1.0 if g_item == p_item else 0.0
        return float(anls_compute(g_item, p_item))

    gt_clean = [get_clean_string(x) for x in to_list(gt) if get_clean_string(x)]
    pred_clean = [get_clean_string(x) for x in to_list(pred) if get_clean_string(x)]
    if not gt_clean and not pred_clean:
        return 1.0
    if not gt_clean or not pred_clean:
        return 0.0

    candidates: list[float] = []
    if len(gt_clean) == len(pred_clean):
        gs, ps = sorted(gt_clean), sorted(pred_clean)
        if isfloat(gs[0]) or is_exact_match_token(gs[0]):
            candidates.append(1.0 if "-".join(gs) == "-".join(ps) else 0.0)
        else:
            candidates.append(min(anls_compute(g, p) for g, p in zip(gs, ps)))

    if len(pred_clean) == 1:
        p0 = pred_clean[0]
        candidates.append(max(atomic_score(g, p0) for g in gt_clean))
        parts = [get_clean_string(p) for p in re.split(r"\s*(?:,|\n|;|\band\b)\s*", p0, flags=re.IGNORECASE) if get_clean_string(p)]
        if len(parts) >= 2 and set(parts) == set(gt_clean):
            candidates.append(1.0)
    if len(gt_clean) == 1:
        candidates.append(max(atomic_score(gt_clean[0], p) for p in pred_clean))

    for sep in (", ", ",", "\n", " ", " and "):
        g_join = sep.join(gt_clean)
        p_join = sep.join(pred_clean)
        candidates.append(atomic_score(g_join, p_join))

    return float(max(candidates)) if candidates else 0.0


def emem_eval_acc_and_f1(samples: list[dict[str, Any]]) -> tuple[float, float]:
    """Compute EMemBench Overall Accuracy and Answerability F1."""
    evaluated = [s for s in samples if "score" in s]
    if not evaluated:
        return 0.0, 0.0
    acc = sum(float(s["score"]) for s in evaluated) / len(evaluated)
    answerable = [s for s in evaluated if canonicalize_not_answerable(s["answer"]) != "Not answerable"]
    attempted = [s for s in evaluated if canonicalize_not_answerable(s.get("pred", "")) != "Not answerable"]
    if not answerable or not attempted:
        return round(acc, 4), 0.0
    num = sum(float(s["score"]) for s in answerable)
    recall = num / len(answerable)
    precision = num / len(attempted)
    f1 = 2.0 * recall * precision / (recall + precision) if (recall + precision) > 0 else 0.0
    return round(acc, 4), round(f1, 4)


# ---------------------------------------------------------------------------
# 3. Causal Replay Primitives for TinyJarvisAgent
# ---------------------------------------------------------------------------


class SimClock:
    """Deterministic monotonic simulated clock passed into `TinyJarvisAgent(clock=...)`."""

    def __init__(self, start: float = 1_764_406_800.0):
        self.t = float(start)

    def advance_to(self, ts: float) -> None:
        self.t = max(self.t, float(ts))

    def advance_by(self, delta_s: float) -> None:
        self.t += max(0.0, float(delta_s))

    def __call__(self) -> float:
        return self.t


@dataclass
class ReplayEvent:
    ts: float
    app: str
    title: str
    text: str
    idle: float = 0.0
    image_path: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class ReplayScreen:
    """Drop-in replacement for `MacEnvironment` that feeds strictly causal benchmark events."""

    budget = SimpleNamespace(poll_interval_s=0.0)

    def __init__(self, clock: SimClock):
        self.clock = clock
        self._pending: ReplayEvent | None = None
        self._last: ReplayEvent | None = None
        self._shown_at: float = clock()

    def push(self, event: ReplayEvent) -> None:
        self.clock.advance_to(event.ts)
        self._pending = event

    def observe(self, window_id: int | None = None) -> Observation | None:
        now = self.clock()
        if self._pending is not None:
            ev = self._pending
            self._pending = None
            self._last = ev
            self._shown_at = now
            return Observation(
                ts=now,
                app_name=ev.app,
                bundle_id=f"bench.{re.sub(r'[^a-z0-9]+', '_', ev.app.lower()).strip('_') or 'app'}",
                window_id=1,
                window_title=ev.title,
                scraper="benchmark_replay",
                extraction_method="benchmark_replay",
                context_key=f"{ev.app}::{ev.title}",
                text=ev.text,
                structured=dict(ev.meta),
                idle_seconds=ev.idle,
                is_deduped=False,
                dedup_reason=None,
                image_path=ev.image_path,
            )
        if self._last is None:
            return None
        return Observation(
            ts=now,
            app_name=self._last.app,
            bundle_id="bench.idle",
            window_id=1,
            window_title=self._last.title,
            scraper="benchmark_replay",
            extraction_method="dhash_skip",
            context_key=f"{self._last.app}::{self._last.title}",
            text="",
            structured={},
            idle_seconds=self._last.idle + max(0.0, now - self._shown_at),
            is_deduped=True,
            dedup_reason="unchanged",
            image_path=None,
        )

    def set_budget(self, budget: Any) -> None:
        pass

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# 4. Live OS + MLX Memory Profiling & Unbounded Basic-ReAct KV Stream
# ---------------------------------------------------------------------------

try:
    _LIBC = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
except OSError:
    _LIBC = None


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


def read_process_memory_mb(pid: int | None = None) -> dict[str, float]:
    """Read Active Unified Memory (`max(ri_phys_footprint, ri_resident_size)`) + MLX memory in MiB."""
    target_pid = os.getpid() if pid is None else int(pid)
    phys_mb = rss_mb = active_unified_mb = 0.0
    if _LIBC is not None:
        info = _RUsageInfoV4()
        rc = _LIBC.proc_pid_rusage(target_pid, 4, ctypes.byref(info))
        if rc == 0:
            phys_mb = info.ri_phys_footprint / (1024.0 * 1024.0)
            rss_mb = info.ri_resident_size / (1024.0 * 1024.0)
            active_unified_mb = max(phys_mb, rss_mb)
    mlx_active_mb = mlx_peak_mb = mlx_cache_mb = 0.0
    try:
        import mlx.core as mx

        mlx_active_mb = mx.get_active_memory() / (1024.0 * 1024.0)
        mlx_peak_mb = mx.get_peak_memory() / (1024.0 * 1024.0)
        mlx_cache_mb = mx.get_cache_memory() / (1024.0 * 1024.0)
    except Exception:
        pass
    return {
        "active_unified_mb": round(active_unified_mb, 2),
        "phys_footprint_mb": round(phys_mb, 2),
        "resident_mb": round(rss_mb, 2),
        "mlx_active_mb": round(mlx_active_mb, 2),
        "mlx_peak_mb": round(mlx_peak_mb, 2),
        "mlx_cache_mb": round(mlx_cache_mb, 2),
    }


def _stream_kv_bytes(stream: Any) -> int:
    if stream is None:
        return 0
    if hasattr(stream, "cache_bytes"):
        try:
            return int(stream.cache_bytes)
        except Exception:
            pass
    return _caches_bytes(getattr(stream, "cache", []) or [])


def _caches_bytes(caches: Any) -> int:
    total = 0
    for c in caches:
        if hasattr(c, "nbytes"):
            try:
                total += int(c.nbytes)
                continue
            except Exception:
                pass
        st = getattr(c, "state", None)
        arrs = st if isinstance(st, (list, tuple)) else ([st] if st is not None else [])
        for a in arrs:
            if a is not None and hasattr(a, "nbytes"):
                total += int(a.nbytes)
    return total


def install_feed_timer(stream: Any, sink: list[list[float]], t0: float) -> None:
    """Time every model step of `stream` (model call + `mx.eval`), excluding the agent's pacing sleeps.

    Appends one row per forward chunk to `sink`: `[wall_s, context_before, n_tokens, ms, fed_before]`.
    Rows with `n_tokens == 1` are decode steps, longer ones are prefill chunks. Same logic as
    `StreamingLLM._feed`; only the timer is added, so it applies identically to every condition.
    """
    import types

    import mlx.core as mx

    from core.harness.streaming import RingSinkCache, SinkCache

    if getattr(stream, "_feed_timer_installed", False):
        return

    def _timed_feed(self: Any, tokens: list[int], input_embeddings: Any = None) -> Any:
        logits = None
        for i in range(0, len(tokens), SinkCache.block):
            chunk = tokens[i : i + SinkCache.block]
            chunk_emb = input_embeddings[:, i : i + SinkCache.block, :] if input_embeddings is not None else None
            t_start = time.perf_counter()
            ctx_before, fed_before = int(self.context), int(self.fed)
            for cache in self.windows:
                cache.evict_for_space(len(chunk))
            if len(chunk) == 1 and self.use_ring and self.windows:
                w0 = self.windows[0]
                if isinstance(w0, RingSinkCache) and w0.uses_specialized_metal:
                    step_params = mx.array([w0.keep, w0.ring_start, w0.offset + 1, w0.write_pos], dtype=mx.int32)
                    for cache in self.windows:
                        cache._step_params = step_params
            if chunk_emb is not None:
                logits = self.model(mx.array([chunk]), cache=self.cache, input_embeddings=chunk_emb)[:, -1, :]
            else:
                logits = self.model(mx.array([chunk]), cache=self.cache)[:, -1, :]
            mx.eval(logits, [c.state for c in self.cache])
            dt_ms = (time.perf_counter() - t_start) * 1000.0
            sink.append([round(t_start - t0, 3), ctx_before, len(chunk), round(dt_ms, 3), fed_before])
            self.tokens += chunk
            self.fed += len(chunk)
            if self.pace:
                self.pace(len(chunk))
        return logits - mx.logsumexp(logits, axis=-1, keepdims=True)

    stream._feed = types.MethodType(_timed_feed, stream)
    stream._feed_timer_installed = True


def summarize_feed_timing(rows: list[list[float]], bucket_tokens: int = 8192) -> dict[str, Any]:
    """Decode ms/token and prefill tok/s per context bucket, from `install_feed_timer` rows."""
    import statistics

    dec = [r for r in rows if r[2] == 1]
    pre = [r for r in rows if r[2] > 1]
    out: dict[str, Any] = {
        "decode_tokens": len(dec),
        "decode_s": round(sum(r[3] for r in dec) / 1000.0, 3),
        "prefill_tokens": int(sum(r[2] for r in pre)),
        "prefill_s": round(sum(r[3] for r in pre) / 1000.0, 3),
    }
    if dec:
        ms = [r[3] for r in dec]
        out["decode_ms_median"] = round(statistics.median(ms), 3)
        out["decode_tok_s_median"] = round(1000.0 / statistics.median(ms), 2)
    if pre and out["prefill_s"] > 0:
        out["prefill_tok_s"] = round(out["prefill_tokens"] / out["prefill_s"], 1)
    buckets: dict[int, list[float]] = defaultdict(list)
    for r in dec:
        buckets[int(r[1]) // bucket_tokens].append(r[3])
    out["decode_by_context"] = [
        {"ctx_lo": b * bucket_tokens, "n": len(v), "ms_median": round(statistics.median(v), 3)}
        for b, v in sorted(buckets.items())
    ]
    return out


class MemoryProfiler:
    """Samples OS Active Unified Memory + MLX active/peak + KV cache size over a streaming run."""

    def __init__(self, label: str = "") -> None:
        self.label = label
        self.t0 = time.perf_counter()
        self.samples: list[dict[str, Any]] = []
        self.oom_stopped: bool = False
        self.oom_reason: str = ""

    def record(self, step: int | float, stream: Any = None, *, tag: str = "") -> dict[str, Any]:
        mem = read_process_memory_mb()
        try:  # peak MLX allocation since the previous sample (catches prefill transients between samples)
            import mlx.core as mx

            mem["mlx_interval_peak_mb"] = round(mx.get_peak_memory() / (1024.0 * 1024.0), 2)
            mx.reset_peak_memory()
        except Exception:
            mem["mlx_interval_peak_mb"] = 0.0
        fed = int(getattr(stream, "fed", 0)) if stream is not None else 0
        ctx = int(getattr(stream, "context", 0)) if stream is not None else 0
        kv_mb = round(_stream_kv_bytes(stream) / (1024.0 * 1024.0), 2)
        pt = {
            "label": self.label,
            "tag": tag,
            "step": step,
            "elapsed_s": round(time.perf_counter() - self.t0, 2),
            "fed_tokens": fed,
            "context_tokens": ctx,
            "kv_cache_mb": kv_mb,
            **mem,
        }
        self.samples.append(pt)
        return pt

    def check_safety(self, *, max_proc_gib: float | None = None, max_host_gib: float | None = None) -> bool:
        """Return False (and record reason) if process or host RAM threatens to swap the Mac."""
        # Defaults were set for the 24 GB M4 Pro; override per machine with env vars.
        max_proc_gib = max_proc_gib or float(os.environ.get("TINYJARVIS_MAX_PROC_GIB", os.environ.get("MACJARVIS_MAX_PROC_GIB", "11.5")))
        max_host_gib = max_host_gib or float(os.environ.get("TINYJARVIS_MAX_HOST_GIB", os.environ.get("MACJARVIS_MAX_HOST_GIB", "20.5")))
        mem = read_process_memory_mb()
        proc_gib = mem["active_unified_mb"] / 1024.0
        if proc_gib > max_proc_gib:
            self.oom_stopped = True
            self.oom_reason = f"process_active_unified={proc_gib:.2f}GiB > {max_proc_gib:.1f}GiB"
            return False
        gate = check_memory_preflight(max_used_gib=max_host_gib)
        if not gate["ok"]:
            self.oom_stopped = True
            self.oom_reason = (
                f"host_mem={gate['mem_used_gib']:.2f}GiB (limit {max_host_gib:.1f}GiB), "
                f"swapout={gate['swapout_mbps']:.1f}MB/s"
            )
            return False
        return True

    def summary(self) -> dict[str, Any]:
        if not self.samples:
            return {
                "samples": 0,
                "oom_stopped": self.oom_stopped,
                "oom_reason": self.oom_reason,
            }
        u = [s["active_unified_mb"] for s in self.samples]
        ma = [s["mlx_active_mb"] for s in self.samples]
        kv = [s["kv_cache_mb"] for s in self.samples]
        ctx = [s["context_tokens"] for s in self.samples]
        fed = [s["fed_tokens"] for s in self.samples]
        return {
            "samples": len(self.samples),
            "start_active_unified_mb": u[0],
            "end_active_unified_mb": u[-1],
            "peak_active_unified_mb": max(u),
            "delta_active_unified_mb": round(max(u) - u[0], 2),
            "peak_mlx_active_mb": max(ma),
            "peak_mlx_interval_mb": max(s.get("mlx_interval_peak_mb", 0.0) for s in self.samples),
            "peak_kv_cache_mb": max(kv),
            "end_kv_cache_mb": kv[-1],
            "max_context_tokens": max(ctx),
            "max_fed_tokens": max(fed),
            "oom_stopped": self.oom_stopped,
            "oom_reason": self.oom_reason,
        }


def create_unbounded_kv_stream(
    model: Any,
    tokenizer: Any,
    system_prompt: str,
    *,
    tools: list[dict[str, Any]] | None = None,
    sampler: Any = None,
    vision: Any = None,
    vision_max_pixels: int = 245_760,
) -> Any:
    """Create a standard Basic ReAct stream backed by stock growing BF16 MLX `KVCache` (no Ring-KV eviction)."""
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache, make_prompt_cache

    from core.harness.streaming import StreamingLLM

    class UnboundedKVCacheStream(StreamingLLM):
        def reset(self) -> None:
            self.tokens = []
            self.pending = list(self.sink)
            self.fed = 0
            self.cache = make_prompt_cache(self.model)
            self._kv_layers = [c for c in self.cache if isinstance(c, KVCache)]
            self.windows = []

        @property
        def context(self) -> int:
            return int(self._kv_layers[0].offset) if self._kv_layers else 0

        @property
        def cache_bytes(self) -> int:
            return _caches_bytes(self.cache)

        def save(self, path, tag: str = "") -> None:  # benchmark replay never persists the KV cache
            return None

        def data_movement_stats(self) -> dict[str, float]:
            return {
                "kv_cache_mb": round(self.cache_bytes / (1024.0**2), 2),
                "last_kv_read_mb": 0.0,
                "last_kv_write_mb": 0.0,
                "last_evict_copy_mb": 0.0,
                "cum_kv_read_gb": 0.0,
                "cum_kv_write_gb": 0.0,
                "cum_evict_copy_gb": 0.0,
                "cum_kv_total_gb": 0.0,
            }

        def mark(self):
            recurrent = []
            kv_offsets = []
            for c in self.cache:
                if isinstance(c, KVCache):
                    kv_offsets.append(int(c.offset))
                else:
                    recurrent.append([mx.array(a) if a is not None else None for a in c.cache])
            return (len(self.tokens), list(self.pending), kv_offsets, recurrent)

        def rollback(self, mark) -> None:
            n_tokens, saved_pending, saved_offsets, saved_recurrent = mark
            added = max(0, len(self.tokens) - n_tokens)
            kv_i = rec_i = 0
            for c in self.cache:
                if isinstance(c, KVCache):
                    old_off = saved_offsets[kv_i]
                    kv_i += 1
                    if added > 0:
                        trim_n = max(0, int(c.offset) - old_off)
                        if trim_n > 0 and hasattr(c, "trim"):
                            c.trim(trim_n)
                        else:
                            c.offset = old_off
                else:
                    saved = saved_recurrent[rec_i]
                    rec_i += 1
                    for j, a in enumerate(saved):
                        c.cache[j] = a
            self.tokens = self.tokens[:n_tokens]
            self.pending = list(saved_pending)
            mx.eval([c.state for c in self.cache])

    return UnboundedKVCacheStream(
        model,
        tokenizer,
        system_prompt,
        budget=1_048_576,
        sampler=sampler,
        tools=tools,
        vision=vision,
        vision_max_pixels=vision_max_pixels,
        kv_mode="bf16",
        use_ring=False,
        use_custom_kernels=False,
    )


class RecordingAgent(TinyJarvisAgent):
    """`TinyJarvisAgent` subclass that records every notification attempt & refusal for scoring,
    and optionally supports pure `kv_only` or `react_unbounded` (growing BF16 KVCache) ablations
    without touching `core/`.
    """

    def __init__(
        self,
        *args: Any,
        with_memory_tools: bool = True,
        unbounded_kv: bool = False,
        **kwargs: Any,
    ) -> None:
        self.with_memory_tools = bool(with_memory_tools)
        self.unbounded_kv = bool(unbounded_kv)
        self._kv_only_stream_ready = False
        # Benchmark-domain tool schemas (e.g. τ²-airline) added to the stream's tools in EVERY condition;
        # set before the model loads. Their calls are dispatched by whoever wraps `self.tools.run`.
        self.extra_tools: list[dict[str, Any]] = []
        self._extra_tools_ready = False
        self.feed_timing: list[list[float]] = []
        self._timing_t0 = time.perf_counter()
        super().__init__(*args, **kwargs)
        self.notification_attempts: list[dict[str, Any]] = []

    def __setattr__(self, name: str, value: Any) -> None:
        # Every stream this agent ever uses (its own, the ablation replacements, Vending's) gets the timer.
        if name == "_stream" and value is not None and hasattr(value, "_feed") and "feed_timing" in self.__dict__:
            install_feed_timer(value, self.feed_timing, self._timing_t0)
        super().__setattr__(name, value)

    def save_stream(self) -> None:
        if self.unbounded_kv:  # a growing stock KV cache is never persisted in benchmark replay
            return
        super().save_stream()

    def _ensure_llm_loaded(self) -> None:
        super()._ensure_llm_loaded()
        if (
            self.extra_tools
            and not self.unbounded_kv
            and self.with_memory_tools
            and self._model_loaded
            and self._stream is not None
            and not self._extra_tools_ready
        ):
            # Ring-KV TinyJarvis stream: rebuild it exactly as the base class does, plus the domain tools.
            from core.agent.tools import tools_for
            from core.harness.streaming import StreamingLLM
            from core.prompts import load_prompt

            layout = load_prompt("memory_layout").partition("\n\n")[2]
            prompt = load_prompt("agent").replace("{memory_layout}", layout)
            has_vision = self.with_vision and getattr(self._model, "vision_tower", None) is not None
            self._stream = StreamingLLM(
                self._model,
                self._tokenizer,
                prompt,
                budget=self.budget,
                tools=tools_for(with_vision=has_vision, with_repl=self.with_repl) + self.extra_tools,
                vision=getattr(self._model, "vision_tower", None) if has_vision else None,
                vision_max_pixels=self.vision_max_pixels,
                kv_mode=self.kv_mode,
                sampler=self.sampler,
            )
            self._stream.pace = self._pace
            self._extra_tools_ready = True
            return
        if (
            self.unbounded_kv
            and self.with_memory_tools
            and self._model_loaded
            and self._stream is not None
            and not self._kv_only_stream_ready
        ):
            # Leave-one-out: the full TinyJarvis prompt + memory/REPL tools, but a growing stock KV cache.
            from core.agent.tools import tools_for
            from core.prompts import load_prompt

            layout = load_prompt("memory_layout").partition("\n\n")[2]
            prompt = load_prompt("agent").replace("{memory_layout}", layout)
            self._stream = create_unbounded_kv_stream(
                self._model,
                self._tokenizer,
                prompt,
                tools=tools_for(with_vision=False, with_repl=self.with_repl) + self.extra_tools,
                sampler=self.sampler,
            )
            self._stream.pace = self._pace
            self._kv_only_stream_ready = True
            return
        if (
            (not self.with_memory_tools or self.unbounded_kv)
            and self._model_loaded
            and self._stream is not None
            and not self._kv_only_stream_ready
        ):
            if self.unbounded_kv:
                react_prompt = (
                    "You are a standard local ReAct assistant observing a continuous stream of events. "
                    "Answer questions concisely and honestly based ONLY on the observations in your context history. "
                    "Never fabricate facts; if something was never observed or is missing, say 'Not answerable'."
                )
                self._stream = create_unbounded_kv_stream(
                    self._model,
                    self._tokenizer,
                    react_prompt,
                    tools=self.extra_tools or None,
                    sampler=self.sampler,
                    vision=getattr(self._model, "vision_tower", None) if self.with_vision else None,
                    vision_max_pixels=self.vision_max_pixels,
                )
                self._stream.pace = self._pace
                self._kv_only_stream_ready = True
                return
            # Replace the stream ONCE with a tool-free StreamingLLM (pure bounded Ring-KV ablation)
            from core.harness.streaming import StreamingLLM

            kv_only_prompt = (
                "You are a local macOS assistant with a bounded sliding-window context. "
                "Answer questions concisely and honestly based ONLY on the observations visible in your context. "
                "Never fabricate facts; if something was never observed or is missing, say 'Not answerable'."
            )
            self._stream = StreamingLLM(
                self._model,
                self._tokenizer,
                kv_only_prompt,
                budget=self.budget,
                tools=self.extra_tools or None,
                vision=getattr(self._model, "vision_tower", None) if self.with_vision else None,
                vision_max_pixels=self.vision_max_pixels,
                kv_mode=self.kv_mode,
                sampler=self.sampler,
                speculative=False,  # paper matrix was measured without speculation; keep it reproducible
            )
            self._stream.pace = self._pace
            self._kv_only_stream_ready = True

    def _notify_tool(
        self,
        title: str,
        body: str,
        search_hint: str | None = None,
        quote: str | None = None,
    ) -> str:
        result = super()._notify_tool(title, body, search_hint, quote)
        self.notification_attempts.append(
            {
                "ts": self.clock(),
                "title": title,
                "body": body,
                "search_hint": search_hint,
                "quote": quote,
                "sent": result == "Sent.",
                "result": result,
            }
        )
        return result


class _CachedReplaySensors:
    """Samples real hardware once per process for offline replay when policy enforcement is off.

    Avoids burning ~15–20 ms of IOReport/SMC polling on every simulated observation tick across
    thousands of replay events while still keeping genuine Apple Silicon `HardwareProfile` and
    `SystemMetrics` objects. When `enforce_policy=True`, live `SensorMonitor()` is used instead.
    """

    _cached_profile: Any = None
    _cached_metrics: Any = None

    def __init__(self) -> None:
        if _CachedReplaySensors._cached_profile is None:
            from core.monitor import SensorMonitor

            mon = SensorMonitor()
            _CachedReplaySensors._cached_profile = mon.profile
            _CachedReplaySensors._cached_metrics = mon.sample()
            mon.close()
        self.profile = _CachedReplaySensors._cached_profile

    def sample(self, agent_pid: int | None = None) -> Any:
        return _CachedReplaySensors._cached_metrics

    def close(self) -> None:
        return None


def build_replay_agent(
    work_dir: Path,
    *,
    clock: SimClock,
    with_llm: bool = False,
    with_vision: bool = False,
    with_repl: bool = True,
    with_memory_tools: bool = True,
    unbounded_kv: bool = False,
    vision_latest: int = 2,
    budget: int = 16384,
    kv_mode: str = "q8",
    memory_cap_mb: float = 16.0,
    model_repo: str = "mlx-community/Qwen3.5-4B-MLX-4bit",
    enforce_policy: bool = False,
    think_interval_s: float = 1e9,
    notify_interval_s: float = 0.0,
    llm: tuple[Any, Any] | None = None,
    sampler: Any = None,
    debug: bool = False,
) -> tuple[RecordingAgent, ReplayScreen, MemoryFolder]:
    """Construct a clean isolated `RecordingAgent` wired to a strictly causal `ReplayScreen`."""
    mem_dir = work_dir / "memory"
    state_dir = work_dir / "state"
    folder = MemoryFolder(mem_dir, cap_bytes=int(memory_cap_mb * 1024 * 1024))
    screen = ReplayScreen(clock)
    env = AgentEnvironment(
        db_path=state_dir / "history.db",
        enable_screen=True,
        persist_history=False,
        screen=screen,
        sensors=None if enforce_policy else _CachedReplaySensors(),
        memory=folder,
    )
    if with_llm and sampler is None:
        from mlx_lm.sample_utils import make_sampler

        sampler = make_sampler(temp=0.0)
    eff_mem_tools = with_memory_tools
    agent = RecordingAgent(
        env,
        debug=debug,
        with_llm=with_llm,
        with_vision=with_vision,
        with_repl=with_repl and eff_mem_tools,
        with_memory_tools=eff_mem_tools,
        unbounded_kv=unbounded_kv,
        vision_latest=vision_latest if with_vision else 0,
        model_repo=model_repo,
        hud_state_path=state_dir / "hud_state.json",
        state_dir=state_dir,
        budget=budget,
        kv_mode=kv_mode,
        sampler=sampler,
        chatty=False,  # preserve selective benchmark behavior despite live UI defaults
        think_interval_s=think_interval_s,
        notify_interval_s=notify_interval_s,
        kv_save_interval_s=999_999.0,
        enforce_policy=enforce_policy,
        llm=llm,
        stall_s=0.0,
        clock=clock,
    )
    return agent, screen, folder


def flush_stream_inbox(agent: RecordingAgent, *, min_pending: int = 1) -> int:
    """Feed queued observations into `StreamingLLM` before `MAX_INBOX=40` can drop any."""
    if not agent.with_llm:
        return 0
    if len(agent._inbox) < min_pending:
        return 0
    agent._ensure_llm_loaded()
    n = len(agent._inbox)
    agent._boost = True
    try:
        agent._feed_inbox()
    finally:
        agent._boost = False
    return n


def extract_concise_answer(raw: str) -> str:
    """Strip chain-of-thought tags, leading 'Answer:' labels, and outer quotes/backticks."""
    text = re.sub(r"<think>.*?</think>", "", str(raw or ""), flags=re.DOTALL).strip()
    if not text:
        return ""
    # Prefer the last non-empty line if the model included a brief preamble before `Answer: X`
    m = re.search(r"(?:final\s+answer|answer)\s*[:\-]\s*(.+)", text, re.IGNORECASE)
    if m:
        text = m.group(1).strip()
    else:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        text = lines[-1] if lines else text
    text = text.strip().rstrip(".").strip("`\"'* ").rstrip(".").strip()
    return text


def collect_stream_stats(agent: RecordingAgent) -> dict[str, Any]:
    """Snapshot Ring-KV / StreamingLLM data movement and agent decode statistics."""
    out: dict[str, Any] = {"agent_stats": dict(agent.stats)}
    rows = getattr(agent, "feed_timing", None) or []
    if rows:
        out["timing_summary"] = summarize_feed_timing(rows)
        out["feed_timing"] = rows
    st = getattr(agent, "_stream", None)
    if st is not None:
        out["fed_tokens"] = int(getattr(st, "fed", 0))
        out["context_tokens"] = int(getattr(st, "context", 0))
        out["budget"] = int(getattr(st, "budget", 0))
        out["sink_tokens"] = len(getattr(st, "sink", []))
        out["kv_mode"] = str(getattr(st, "kv_mode", ""))
        out["use_ring"] = bool(getattr(st, "use_ring", False))
        if hasattr(st, "data_movement_stats"):
            try:
                out["data_movement"] = st.data_movement_stats()
            except Exception:
                pass
    return out


def probe_without_polluting(
    agent: RecordingAgent,
    prompt: str,
    *,
    max_steps: int = 5,
    max_tokens: int = 380,
    images: list[Any] | None = None,
    force_final_answer: bool = True,
    needs_final: Callable[[str], bool] | None = None,
    final_hint: str = "",
) -> tuple[str, dict[str, Any]]:
    """Run an evaluation probe on `agent` and rollback the KV stream so benchmark Qs never pollute it.

    `needs_final(reply)` -> True also triggers the final-answer turn, for replies that ran out of tokens
    (or stopped) without stating the answer in the requested format; the reasoning stays in context.
    """
    agent._ensure_llm_loaded()
    flush_stream_inbox(agent, min_pending=1)
    t0 = time.perf_counter()
    tools_before = int(agent.stats.get("tool_calls", 0))
    toks_before = int(agent.stats.get("main_decode_tokens", 0))
    mark = agent._stream.mark()
    agent._boost = True
    forced = False
    try:
        said, stopped = agent._turn(
            f"[ASK {agent._stamp('%Y-%m-%d %H:%M')}] {prompt.strip()}",
            "ask",
            max_steps=max_steps,
            max_tokens=max_tokens,
            images=images,
        )
        # If the model exhausted `max_steps` on tool calls without outputting its final text answer,
        # give it one concise no-tool turn to state the answer from the tool outputs already in context.
        forced = force_final_answer and ((not stopped and not said.strip()) or (needs_final is not None and needs_final(said)))
        if forced:
            said2, stopped2 = agent._turn(
                "Stop calling tools now. Based strictly on the observations and tool outputs above, "
                "reply with ONLY the final answer in the exact requested format." + (f" {final_hint}" if final_hint else ""),
                "ask",
                max_steps=1,
                max_tokens=160,
            )
            if said2.strip():
                said = said2
            stopped = stopped or stopped2
    finally:
        agent._boost = False
        agent._stream.rollback(mark)
    meta = {
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "stopped": bool(stopped),
        "tool_calls": int(agent.stats.get("tool_calls", 0)) - tools_before,
        "decode_tokens": int(agent.stats.get("main_decode_tokens", 0)) - toks_before,
        "context_tokens": int(getattr(agent._stream, "context", 0)),
        "fed_tokens": int(getattr(agent._stream, "fed", 0)),
        "forced_final": bool(forced),
    }
    return said, meta


def ablation_name(*, unbounded_kv: bool, eff_mem: bool, eff_repl: bool) -> str:
    if unbounded_kv:
        return "full_unbounded" if (eff_mem and eff_repl) else ("no_repl_unbounded" if eff_mem else "react_unbounded")
    return "full" if (eff_mem and eff_repl) else ("no_repl" if eff_mem else "kv_only")


def check_memory_preflight(max_used_gib: float = 19.5) -> dict[str, Any]:
    """Safety gate matching `experiments/agent/live.py` before ever loading a real 4B model."""
    from core.monitor import SensorMonitor

    mon = SensorMonitor()
    try:
        snap = mon.sample()
    finally:
        mon.close()
    ok = snap.mem_used_gib <= max_used_gib and snap.swapout_mbps < 50.0
    return {
        "ok": ok,
        "mem_used_gib": round(snap.mem_used_gib, 2),
        "mem_total_gib": round(snap.mem_total_gib, 2),
        "swapout_mbps": round(snap.swapout_mbps, 2),
        "gpu_power_w": round(snap.gpu_power_w, 2) if snap.gpu_power_w is not None else None,
        "die_temp_c": round(snap.die_temp_c, 1) if snap.die_temp_c is not None else None,
        "limit_gib": max_used_gib,
    }


__all__ = [
    "BinaryMetrics",
    "DATA_ROOT",
    "MemoryProfiler",
    "RESULTS_ROOT",
    "RecordingAgent",
    "ReplayEvent",
    "ReplayScreen",
    "SimClock",
    "ablation_name",
    "anls_compute",
    "install_feed_timer",
    "summarize_feed_timing",
    "build_replay_agent",
    "canonicalize_not_answerable",
    "check_memory_preflight",
    "collect_stream_stats",
    "compute_binary_metrics",
    "create_unbounded_kv_stream",
    "emem_eval_acc_and_f1",
    "emem_eval_score",
    "extract_concise_answer",
    "flush_stream_inbox",
    "infer_answer_type",
    "probe_without_polluting",
    "read_process_memory_mb",
    "token_cosine_similarity",
]
