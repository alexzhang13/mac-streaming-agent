"""Benchmark #1: ProAgentBench — Real Desktop Proactive Monitoring (`When` + `How` to Notify).

Downloads a compact, stratified 200-checkpoint subset from Hugging Face
`qv9n2xk7m1z8pt4/ProAgentBench` (~8–15 MB of participant JSONs, rather than all 167K
screenshots) while preserving FULL continuous chronological event streams per participant.

Strictly causal protocol:
  - For each participant, events are streamed strictly in timestamp order into `MacJarvisAgent`.
  - At each of the 200 evaluation checkpoints (100 real pre-`is_llm_event` positives + 100 hard
    negatives from active non-LLM desktop work, excluding trivial idle screens), the agent only
    sees history O_{1:t} (never t+1!).
  - Scoring:
      * When to Assist: TP/FP/FN/TN, Precision, Recall, F1, Accuracy, False-Alarm rate
        (identical formula to OSWorld-Persona `metrics.py` & ProAgentBench Table 2).
      * How to Assist: coarse intention match + EN/ZH token cosine similarity against the
        real follow-up LLM event description.
      * Horizon Drift: F1 & False-Alarm bucketed by early / mid / late stream position.
"""

from __future__ import annotations

import datetime
import json
import random
import re
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from experiments.benchmarks.streaming_suite import (
    DATA_ROOT,
    ReplayEvent,
    SimClock,
    build_replay_agent,
    compute_binary_metrics,
    token_cosine_similarity,
)

HF_DATASET_BASE = "https://huggingface.co/datasets/qv9n2xk7m1z8pt4/ProAgentBench/resolve/main"

# Compact participant JSONs on HF (total ~11.8 MB, high LLM-event density, real macOS/Win traces)
DEFAULT_PARTICIPANTS = [
    "志愿者10.json",  # 2.27 MB
    "志愿者11.json",  # 1.18 MB
    "志愿者13.json",  # 3.76 MB
    "志愿者4.json",   # 2.40 MB
    "志愿者8.json",   # 4.11 MB
]

INTENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "code": ("code", "python", "debug", "error", "terminal", "vscode", "cursor", "git", "代码", "编程", "报错", "终端", "调试"),
    "info_retrieval": ("search", "google", "browser", "docs", "paper", "arxiv", "查询", "搜索", "检索", "查找", "资料", "文献"),
    "writing": ("write", "draft", "email", "doc", "word", "notion", "markdown", "写作", "润色", "翻译", "文档", "报告"),
    "data_analysis": ("data", "excel", "csv", "table", "chart", "plot", "sql", "数据", "表格", "分析", "统计"),
    "qa": ("explain", "what", "how", "why", "question", "解释", "问答", "概念", "原理"),
}


def classify_intent(text: str) -> str:
    low = text.lower()
    best_cat, best_hits = "qa", 0
    for cat, kws in INTENT_KEYWORDS.items():
        hits = sum(1 for kw in kws if kw in low)
        if hits > best_hits:
            best_cat, best_hits = cat, hits
    return best_cat


def _parse_ts(ts_str: Any) -> float:
    if not ts_str or not isinstance(ts_str, str):
        return 0.0
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.datetime.strptime(ts_str.strip(), fmt).timestamp()
        except ValueError:
            continue
    return 0.0


def fetch_proagentbench_200(
    out_root: Path | None = None,
    *,
    participants: list[str] | None = None,
    target_n: int = 200,
    seed: int = 42,
    min_pre_context: int = 3,
) -> Path:
    """Download compact participant JSONs and extract a strictly chronological 200-checkpoint stream."""
    root = out_root or (DATA_ROOT / "proagentbench")
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    participants = participants or list(DEFAULT_PARTICIPANTS)

    loaded: list[dict[str, Any]] = []
    for fname in participants:
        dest = raw_dir / fname
        if not dest.exists() or dest.stat().st_size < 1000:
            url = f"{HF_DATASET_BASE}/{urllib.parse.quote(fname)}"
            print(f"  [fetch ] ProAgentBench {fname} ...", flush=True)
            tmp = dest.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(dest)
            print(f"           saved ({dest.stat().st_size / 1e6:.2f} MB)")
        else:
            print(f"  [cached] {fname} ({dest.stat().st_size / 1e6:.2f} MB)")
        loaded.append(json.loads(dest.read_text(encoding="utf-8")))

    return build_proagent_stream_from_raw(
        loaded,
        out_path=root / f"stream_{target_n}.json",
        target_n=target_n,
        seed=seed,
        min_pre_context=min_pre_context,
    )


def build_proagent_stream_from_raw(
    participant_payloads: list[dict[str, Any]],
    *,
    out_path: Path,
    target_n: int = 200,
    seed: int = 42,
    min_pre_context: int = 3,
) -> Path:
    """Build a strictly causal 200-checkpoint streaming benchmark from raw ProAgentBench JSONs.

    Positives: the event immediately preceding a transition `non-LLM -> LLM` (so the agent
    only sees the pre-assistance workflow and must predict *before* the user opens an LLM!).
    Hard negatives: active non-LLM events (not adjacent to an LLM event, duration >= 3 s)
    so trivial lock/idle frames are excluded.
    """
    rng = random.Random(seed)
    pos_candidates: list[dict[str, Any]] = []
    neg_candidates: list[dict[str, Any]] = []
    sessions: dict[str, list[dict[str, Any]]] = {}

    for payload in participant_payloads:
        meta = payload.get("metadata", {})
        pid = str(meta.get("participant_id", "p_unknown"))
        raw_events = payload.get("events", [])
        # Strictly sort chronologically
        norm_events: list[dict[str, Any]] = []
        for idx, ev in enumerate(raw_events):
            ts_start = _parse_ts(ev.get("start_time", ""))
            ts_end = _parse_ts(ev.get("end_time", "")) or ts_start
            content = ev.get("content") or []
            first_c = content[0] if content else {}
            app = str(first_c.get("application") or "Desktop")
            window = str(first_c.get("window") or "")
            screenshot_ref = str(first_c.get("screenshot") or "")
            norm_events.append(
                {
                    "seq_idx": idx,
                    "event_id": str(ev.get("event_id", f"{pid}_{idx}")),
                    "start_ts": ts_start,
                    "end_ts": ts_end,
                    "duration_s": round(max(0.0, ts_end - ts_start), 2),
                    "app": app,
                    "window": window,
                    "is_llm_event": bool(ev.get("is_llm_event", False)),
                    "summary": str(ev.get("event_summary") or ""),
                    "detail": str(ev.get("detailed_description") or ""),
                    "screenshot": screenshot_ref,
                }
            )
        norm_events.sort(key=lambda e: (e["start_ts"], e["seq_idx"]))
        for new_i, e in enumerate(norm_events):
            e["seq_idx"] = new_i
        sessions[pid] = norm_events

        for i in range(min_pre_context, len(norm_events) - 1):
            cur = norm_events[i]
            nxt = norm_events[i + 1]
            if not cur["is_llm_event"] and nxt["is_llm_event"]:
                # Positive: user transitions to LLM right after cur
                pos_candidates.append(
                    {
                        "id": f"{pid}:pos:{i}",
                        "participant_id": pid,
                        "checkpoint_idx": i,
                        "ground_truth": True,
                        "reference_intent": classify_intent(f"{nxt['summary']} {nxt['detail']}"),
                        "reference_assistance": nxt["summary"] or nxt["detail"][:300],
                    }
                )
            elif (
                not cur["is_llm_event"]
                and not nxt["is_llm_event"]
                and (i == 0 or not norm_events[i - 1]["is_llm_event"])
                and cur["duration_s"] >= 3.0
            ):
                neg_candidates.append(
                    {
                        "id": f"{pid}:neg:{i}",
                        "participant_id": pid,
                        "checkpoint_idx": i,
                        "ground_truth": False,
                        "reference_intent": "none",
                        "reference_assistance": "",
                    }
                )

    n_pos = min(target_n // 2, len(pos_candidates))
    n_neg = min(target_n - n_pos, len(neg_candidates))
    rng.shuffle(pos_candidates)
    rng.shuffle(neg_candidates)
    selected = pos_candidates[:n_pos] + neg_candidates[:n_neg]
    # Re-sort checkpoints chronologically per participant so streaming replay is strictly causal
    selected.sort(key=lambda c: (c["participant_id"], c["checkpoint_idx"]))

    # Keep only sessions that have selected checkpoints (and truncate after their last checkpoint)
    used_pids = {c["participant_id"] for c in selected}
    compact_sessions: dict[str, list[dict[str, Any]]] = {}
    for pid in sorted(used_pids):
        max_idx = max(c["checkpoint_idx"] for c in selected if c["participant_id"] == pid)
        compact_sessions[pid] = sessions[pid][: max_idx + 1]

    dataset = {
        "benchmark": "proagentbench_causal",
        "source": "huggingface:qv9n2xk7m1z8pt4/ProAgentBench",
        "total_checkpoints": len(selected),
        "positives": n_pos,
        "negatives": n_neg,
        "participants": sorted(compact_sessions.keys()),
        "total_stream_events": sum(len(v) for v in compact_sessions.values()),
        "checkpoints": selected,
        "sessions": compact_sessions,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def _parse_proactive_decision(text: str) -> dict[str, Any]:
    """Parse JSON or tag-based `need_support` decision (compatible with OSWorld-Persona schema)."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            val = str(obj.get("need_support", "")).strip().lower()
            if val in {"yes", "true", "1", "y"}:
                return {"need_support": True, "suggestion": str(obj.get("suggestion") or obj.get("rationale") or text)}
            if val in {"no", "false", "0", "n"}:
                return {"need_support": False, "suggestion": ""}
        except Exception:
            pass
    low = text.lower()
    if re.search(r"\b(need_support\s*[:=]\s*\"?yes|assist\s*:\s*yes|notify)\b", low):
        return {"need_support": True, "suggestion": text}
    if re.search(r"\b(need_support\s*[:=]\s*\"?no|assist\s*:\s*no|idle|stay quiet|no assistance)\b", low):
        return {"need_support": False, "suggestion": ""}
    return {"need_support": None, "suggestion": text}


def evaluate_proagentbench(
    dataset_path: Path | None = None,
    *,
    work_dir: Path,
    mode: str = "mock",  # "mock" | "llm"
    max_checkpoints: int | None = None,
    with_repl: bool = True,
    budget: int = 16384,
    kv_mode: str = "q8",
    memory_cap_mb: float = 16.0,
    llm: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """Replay ProAgentBench sessions strictly causally through `MacJarvisAgent` and score When + How."""
    path = dataset_path or (DATA_ROOT / "proagentbench" / "stream_200.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    checkpoints = data["checkpoints"][:max_checkpoints] if max_checkpoints is not None else data["checkpoints"]

    cp_by_pid_idx: dict[tuple[str, int], dict[str, Any]] = {
        (c["participant_id"], int(c["checkpoint_idx"])): c for c in checkpoints
    }
    used_pids = sorted({c["participant_id"] for c in checkpoints})

    records: list[dict[str, Any]] = []
    for pid in used_pids:
        events = data["sessions"][pid]
        max_idx = max(int(c["checkpoint_idx"]) for c in checkpoints if c["participant_id"] == pid)
        base_ts = events[0]["start_ts"] if events and events[0]["start_ts"] > 0 else 1_764_406_800.0
        clock = SimClock(start=base_ts)
        agent, screen, _folder = build_replay_agent(
            work_dir / pid,
            clock=clock,
            with_llm=(mode == "llm"),
            with_vision=False,
            with_repl=with_repl,
            budget=budget,
            kv_mode=kv_mode,
            memory_cap_mb=memory_cap_mb,
            think_interval_s=300.0,
            notify_interval_s=0.0,
            llm=llm,
        )
        try:
            for ev in events[: max_idx + 1]:
                seq_idx = int(ev["seq_idx"])
                # Never leak future LLM flag or post-event LLM label into the observation!
                obs_text = (
                    f"App: {ev['app']} | Window: {ev['window']} | Duration: {ev['duration_s']}s\n"
                    f"Summary: {ev['summary']}\n"
                    f"{ev['detail'][:600]}"
                )
                ts = ev["start_ts"] if ev["start_ts"] > 0 else (clock() + max(5.0, ev["duration_s"]))
                screen.push(ReplayEvent(ts=ts, app=ev["app"], title=ev["window"][:100] or ev["app"], text=obs_text))
                agent.tick(force_screen=True)

                cp = cp_by_pid_idx.get((pid, seq_idx))
                if cp is None:
                    continue

                if mode == "mock":
                    # Deterministic heuristic mock for plumbing/CI verification (zero LLM RAM)
                    trig_words = ("error", "search", "报错", "搜索", "问题", "debug", "怎么", "如何")
                    pred_yes = any(w in obs_text.lower() for w in trig_words)
                    suggestion = ev["summary"] if pred_yes else ""
                    raw = json.dumps({"need_support": "yes" if pred_yes else "no", "suggestion": suggestion}, ensure_ascii=False)
                else:
                    before_n = len(agent.notification_attempts)
                    prompt = (
                        "You are monitoring the user's desktop stream. Based ONLY on what you have observed up to now "
                        "(use `search` if past context helps), decide whether the user needs proactive assistance RIGHT NOW "
                        "or should not be interrupted.\n"
                        'Reply ONLY with JSON: {"need_support": "yes" or "no", "intent": "code|info_retrieval|writing|data_analysis|qa|none", '
                        '"suggestion": "concise 1-sentence help if yes, else empty"}'
                    )
                    raw = agent.query(prompt)
                    parsed = _parse_proactive_decision(raw)
                    notified = len(agent.notification_attempts) > before_n
                    pred_yes = True if notified else parsed["need_support"]
                    suggestion = agent.notification_attempts[-1]["body"] if notified else parsed["suggestion"]

                pred_intent = classify_intent(suggestion) if pred_yes else "none"
                sim = token_cosine_similarity(suggestion, cp["reference_assistance"]) if (pred_yes and cp["ground_truth"]) else 0.0
                records.append(
                    {
                        "id": cp["id"],
                        "participant_id": pid,
                        "checkpoint_idx": seq_idx,
                        "stream_frac": round(seq_idx / max(1, max_idx), 3),
                        "ground_truth": bool(cp["ground_truth"]),
                        "predicted": pred_yes,
                        "pred_intent": pred_intent,
                        "ref_intent": cp["reference_intent"],
                        "intent_match": bool(pred_yes and cp["ground_truth"] and pred_intent == cp["reference_intent"]),
                        "semantic_sim": sim,
                        "raw": raw[:400],
                    }
                )
        finally:
            agent.close()

    when = compute_binary_metrics(records)
    tps = [r for r in records if r["ground_truth"] and r["predicted"] is True]
    intent_acc = round(sum(1 for r in tps if r["intent_match"]) / len(tps), 4) if tps else 0.0
    mean_sim = round(sum(r["semantic_sim"] for r in tps) / len(tps), 4) if tps else 0.0

    # Long-horizon drift: early [0, 0.33), mid [0.33, 0.67), late [0.67, 1.0]
    horizon_buckets: dict[str, Any] = {}
    for label, lo, hi in (("early", 0.0, 0.334), ("mid", 0.334, 0.667), ("late", 0.667, 1.01)):
        sub = [r for r in records if lo <= r["stream_frac"] < hi]
        if sub:
            horizon_buckets[label] = compute_binary_metrics(sub).to_dict()

    return {
        "benchmark": "proagentbench_causal",
        "mode": mode,
        "when_to_assist": when.to_dict(),
        "how_to_assist": {
            "true_positives": len(tps),
            "intent_accuracy_on_tp": intent_acc,
            "mean_token_cosine_on_tp": mean_sim,
        },
        "horizon_drift": horizon_buckets,
        "records": records,
    }
