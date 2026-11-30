"""Shared scoring, causality primitives, and MacJarvisAgent replay helpers for the
long-horizon streaming benchmark suite:

  1. ProAgentBench  (real desktop proactive monitoring: When + How to notify)
  2. EMemBench      (Crafter 2D visual game monitoring & 7-axis episodic memory)
  3. Vending-Bench  (local deterministic long-horizon interactive coherence)

All scorers are 100% deterministic Python (zero cloud APIs, zero LLM-as-a-judge).
"""

from __future__ import annotations

import ast
import math
import re
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from core.agent import AgentEnvironment, MacJarvisAgent
from core.env import Observation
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
# 3. Causal Replay Primitives for MacJarvisAgent
# ---------------------------------------------------------------------------


class SimClock:
    """Deterministic monotonic simulated clock passed into `MacJarvisAgent(clock=...)`."""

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


class RecordingAgent(MacJarvisAgent):
    """`MacJarvisAgent` subclass that records every notification attempt & refusal for scoring."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.notification_attempts: list[dict[str, Any]] = []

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
    vision_latest: int = 2,
    budget: int = 16384,
    kv_mode: str = "q8",
    memory_cap_mb: float = 16.0,
    model_repo: str = "mlx-community/Qwen3.5-4B-MLX-4bit",
    enforce_policy: bool = False,
    think_interval_s: float = 0.0,
    notify_interval_s: float = 0.0,
    llm: tuple[Any, Any] | None = None,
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
    agent = RecordingAgent(
        env,
        debug=debug,
        with_llm=with_llm,
        with_vision=with_vision,
        with_repl=with_repl,
        vision_latest=vision_latest if with_vision else 0,
        model_repo=model_repo,
        hud_state_path=state_dir / "hud_state.json",
        state_dir=state_dir,
        budget=budget,
        kv_mode=kv_mode,
        think_interval_s=think_interval_s,
        notify_interval_s=notify_interval_s,
        kv_save_interval_s=999_999.0,
        enforce_policy=enforce_policy,
        llm=llm,
        stall_s=0.0,
        clock=clock,
    )
    return agent, screen, folder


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
    "RESULTS_ROOT",
    "RecordingAgent",
    "ReplayEvent",
    "ReplayScreen",
    "SimClock",
    "anls_compute",
    "build_replay_agent",
    "canonicalize_not_answerable",
    "check_memory_preflight",
    "compute_binary_metrics",
    "emem_eval_acc_and_f1",
    "emem_eval_score",
    "infer_answer_type",
    "token_cosine_similarity",
]
