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
    MemoryProfiler,
    ReplayEvent,
    SimClock,
    build_replay_agent,
    collect_stream_stats,
    compute_binary_metrics,
    flush_stream_inbox,
    probe_without_polluting,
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

# Non-task OS chrome / idle trays excluded symmetrically from BOTH positives & negatives
NOISE_APPS = {
    "winoptimizertray.exe",
    "doubao.exe",
    "explorer.exe",
    "lockapp.exe",
    "searchhost.exe",
    "shellexperiencehost.exe",
    "loginwindow",
    "aidesktray.exe",
}

INTENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "code": ("code", "python", "debug", "error", "terminal", "vscode", "cursor", "git", "react", "sql", "代码", "编程", "报错", "终端", "调试", "函数"),
    "info_retrieval": ("search", "google", "browser", "docs", "paper", "arxiv", "查询", "搜索", "检索", "查找", "资料", "文献", "查阅"),
    "writing": ("write", "draft", "email", "doc", "word", "notion", "markdown", "论文", "写作", "润色", "翻译", "文档", "报告", "扩写", "删减", "总结"),
    "data_analysis": ("data", "excel", "csv", "table", "chart", "plot", "cagr", "数据", "表格", "分析", "统计", "公式", "模型"),
    "qa": ("explain", "what", "how", "why", "question", "解释", "问答", "概念", "原理", "什么", "如何", "怎么"),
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
            conv = ev.get("conversation") or {}
            user_queries = [str(q).strip() for q in (conv.get("user_queries") or []) if q and str(q).strip()]
            llm_responses = [str(r).strip() for r in (conv.get("llm_responses") or []) if r and str(r).strip()]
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
                    "user_queries": user_queries[:3],
                    "llm_responses": [r[:300] for r in llm_responses[:2]],
                    "screenshot": screenshot_ref,
                }
            )
        norm_events.sort(key=lambda e: (e["start_ts"], e["seq_idx"]))
        for new_i, e in enumerate(norm_events):
            e["seq_idx"] = new_i
        sessions[pid] = norm_events

        def _is_active_work(ev_d: dict[str, Any]) -> bool:
            app_l = ev_d["app"].strip().lower()
            summ = ev_d["summary"]
            if app_l in NOISE_APPS or "空闲" in summ:
                return False
            return bool(summ.strip() or ev_d["detail"].strip() or ev_d["window"].strip())

        for i in range(min_pre_context, len(norm_events) - 1):
            cur = norm_events[i]
            nxt = norm_events[i + 1]
            if not cur["is_llm_event"] and nxt["is_llm_event"]:
                if not _is_active_work(cur):
                    continue
                # Extract actual user queries / LLM help from the immediately following contiguous LLM burst
                burst_queries: list[str] = []
                burst_resps: list[str] = []
                j = i + 1
                while j < len(norm_events) and norm_events[j]["is_llm_event"] and j < i + 6:
                    burst_queries.extend(norm_events[j].get("user_queries") or [])
                    burst_resps.extend(norm_events[j].get("llm_responses") or [])
                    j += 1
                # Fallback to summary/detail for synthetic unit-test payloads without `conversation`
                fallback_ref = (nxt["summary"] or nxt["detail"][:300]).strip()
                real_queries = [q for q in burst_queries if len(q) >= 6]
                if real_queries:
                    ref_assist = real_queries[0][:300]
                    if burst_resps:
                        ref_assist = f"{ref_assist} | {burst_resps[0][:180]}"
                elif fallback_ref:
                    ref_assist = fallback_ref
                else:
                    # Skip empty LLM tab opens / trivial greetings with no genuine assistance need
                    continue
                pos_candidates.append(
                    {
                        "id": f"{pid}:pos:{i}",
                        "participant_id": pid,
                        "checkpoint_idx": i,
                        "ground_truth": True,
                        "reference_intent": classify_intent(f"{ref_assist} {cur['summary']}"),
                        "reference_assistance": ref_assist,
                    }
                )
            elif (
                not cur["is_llm_event"]
                and not nxt["is_llm_event"]
                and (i == 0 or not norm_events[i - 1]["is_llm_event"])
                and cur["duration_s"] >= 3.0
                and _is_active_work(cur)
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


VALID_INTENTS = {"code", "info_retrieval", "writing", "data_analysis", "qa", "none"}


def _parse_proactive_decision(text: str) -> dict[str, Any]:
    """Parse JSON or tag-based `need_support` decision + calibrated `p_assist` confidence."""
    clean = re.sub(r"<think>.*?</think>", "", str(text or ""), flags=re.DOTALL).strip()
    m = re.search(r"\{.*\}", clean, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            val = str(obj.get("need_support", "")).strip().lower()
            conf_raw = obj.get("p_assist", obj.get("confidence"))
            conf = float(conf_raw) if conf_raw is not None else None
            if conf is not None:
                conf = max(0.0, min(1.0, conf / 100.0 if conf > 1.0 else conf))
            raw_intent = str(obj.get("intent") or "").strip().lower()
            intent = raw_intent if raw_intent in VALID_INTENTS else None
            if val in {"yes", "true", "1", "y"}:
                # Normalize decision-confidence vs p_assist: for "yes", probability of needing help >= 0.5
                p_assist = (1.0 - conf) if (conf is not None and conf < 0.5) else (conf if conf is not None else 0.85)
                return {
                    "need_support": True,
                    "confidence": round(p_assist, 4),
                    "intent": intent if intent != "none" else None,
                    "suggestion": str(obj.get("suggestion") or obj.get("rationale") or clean),
                }
            if val in {"no", "false", "0", "n"}:
                # Models often output confidence=0.95 meaning "95% sure no help is needed" -> p_assist=0.05
                p_assist = (1.0 - conf) if (conf is not None and conf > 0.5) else (conf if conf is not None else 0.15)
                return {
                    "need_support": False,
                    "confidence": round(p_assist, 4),
                    "intent": "none",
                    "suggestion": "",
                }
        except Exception:
            pass
    low = clean.lower()
    if re.search(r"\b(need_support\s*[:=]\s*\"?yes|assist\s*:\s*yes|notify)\b", low):
        return {"need_support": True, "confidence": 0.8, "intent": None, "suggestion": clean}
    if re.search(r"\b(need_support\s*[:=]\s*\"?no|assist\s*:\s*no|idle|stay quiet|no assistance)\b", low):
        return {"need_support": False, "confidence": 0.2, "intent": "none", "suggestion": ""}
    return {"need_support": None, "confidence": 0.5, "intent": None, "suggestion": clean}


def _compute_roc_auc(records: list[dict[str, Any]]) -> float | None:
    """Exact rank-based ROC-AUC (zero sklearn dependency)."""
    pos = [float(r["confidence"]) for r in records if r.get("ground_truth") and r.get("confidence") is not None]
    neg = [float(r["confidence"]) for r in records if (not r.get("ground_truth")) and r.get("confidence") is not None]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def evaluate_proagentbench(
    dataset_path: Path | None = None,
    *,
    work_dir: Path,
    mode: str = "mock",  # "mock" | "llm"
    max_checkpoints: int | None = None,
    with_repl: bool = True,
    with_memory_tools: bool = True,
    unbounded_kv: bool = False,
    budget: int = 16384,
    kv_mode: str = "q8",
    memory_cap_mb: float = 16.0,
    llm: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """Replay ProAgentBench sessions strictly causally through `MacJarvisAgent` and score When + How."""
    path = dataset_path or (DATA_ROOT / "proagentbench" / "stream_200.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    all_cps = data["checkpoints"]
    if max_checkpoints is not None and max_checkpoints < len(all_cps):
        # Stratified 50/50 pos/neg slice (preferring fewest participants first for fast pilots), then chronological
        pos_cps = [c for c in all_cps if c["ground_truth"]]
        neg_cps = [c for c in all_cps if not c["ground_truth"]]
        n_pos = min(max_checkpoints // 2, len(pos_cps))
        n_neg = min(max_checkpoints - n_pos, len(neg_cps))
        checkpoints = sorted(pos_cps[:n_pos] + neg_cps[:n_neg], key=lambda c: (c["participant_id"], int(c["checkpoint_idx"])))
    else:
        checkpoints = all_cps

    cp_by_pid_idx: dict[tuple[str, int], dict[str, Any]] = {
        (c["participant_id"], int(c["checkpoint_idx"])): c for c in checkpoints
    }
    used_pids = sorted({c["participant_id"] for c in checkpoints})

    eff_mem = with_memory_tools and (not unbounded_kv)
    eff_repl = with_repl and eff_mem
    ablation = "react_unbounded" if unbounded_kv else ("full" if (eff_mem and eff_repl) else ("no_repl" if eff_mem else "kv_only"))

    records: list[dict[str, Any]] = []
    session_stats: dict[str, Any] = {}
    all_mem_samples: list[dict[str, Any]] = []
    for pid in used_pids:
        events = data["sessions"][pid]
        max_idx = max(int(c["checkpoint_idx"]) for c in checkpoints if c["participant_id"] == pid)
        base_ts = events[0]["start_ts"] if events and events[0]["start_ts"] > 0 else 1_764_406_800.0
        clock = SimClock(start=base_ts)
        profiler = MemoryProfiler(label=pid)
        agent, screen, _folder = build_replay_agent(
            work_dir / pid,
            clock=clock,
            with_llm=(mode == "llm"),
            with_vision=False,
            with_repl=eff_repl,
            with_memory_tools=eff_mem,
            unbounded_kv=unbounded_kv,
            budget=budget,
            kv_mode=kv_mode,
            memory_cap_mb=memory_cap_mb,
            think_interval_s=1e9,
            notify_interval_s=0.0,
            llm=llm,
        )
        try:
            if mode == "llm":
                agent._ensure_llm_loaded()
                profiler.record(0, agent._stream, tag="start")
            oom_halted = False
            for ev in events[: max_idx + 1]:
                seq_idx = int(ev["seq_idx"])
                # Strictly causal observation: past events only, never leaking future checkpoint t+1
                if ev.get("is_llm_event"):
                    prev_q = (ev.get("user_queries") or [""])[0][:180]
                    obs_text = (
                        f"App: {ev['app']} | Window: {ev['window']} | Duration: {ev['duration_s']}s\n"
                        f"Summary: User consulted AI assistant"
                        + (f" — asked: {prev_q}" if prev_q else "")
                    )
                else:
                    obs_text = (
                        f"App: {ev['app']} | Window: {ev['window']} | Duration: {ev['duration_s']}s\n"
                        f"Summary: {ev['summary']}\n"
                        f"{ev['detail'][:600]}"
                    )
                ts = ev["start_ts"] if ev["start_ts"] > 0 else (clock() + max(5.0, ev["duration_s"]))
                screen.push(ReplayEvent(ts=ts, app=ev["app"], title=ev["window"][:100] or ev["app"], text=obs_text))
                agent.tick(force_screen=True)
                if mode == "llm":
                    flushed = flush_stream_inbox(agent, min_pending=16)
                    if flushed > 0 and (seq_idx <= 32 or seq_idx % 32 < 16):
                        profiler.record(seq_idx, agent._stream, tag="stream")
                        if unbounded_kv and not profiler.check_safety():
                            oom_halted = True
                            break

                cp = cp_by_pid_idx.get((pid, seq_idx))
                if cp is None:
                    continue

                probe_meta: dict[str, Any] = {}
                if mode == "mock":
                    trig_words = ("error", "search", "报错", "搜索", "问题", "debug", "怎么", "如何", "论文", "excel", "文档")
                    pred_yes = any(w in obs_text.lower() for w in trig_words)
                    conf = 0.8 if pred_yes else 0.2
                    suggestion = ev["summary"] if pred_yes else ""
                    raw = json.dumps({"need_support": "yes" if pred_yes else "no", "confidence": conf, "suggestion": suggestion}, ensure_ascii=False)
                else:
                    mem_hint = (
                        "You may call `search` once if earlier session history helps clarify what task the user is solving. "
                        if eff_mem
                        else ""
                    )
                    prompt = (
                        "Evaluate the user's current desktop state and recent activity stream to predict whether they are about to need AI assistance RIGHT NOW.\n"
                        "- Answer \"yes\" if the user is actively engaged in a knowledge, writing, coding, spreadsheet/data analysis, translation, or study/research task "
                        "(e.g., cross-referencing coursework/docs/PDFs with a document or spreadsheet, debugging code, or continuing an active AI-assisted workflow) "
                        "where a concrete 1-sentence suggestion would help.\n"
                        "- Answer \"no\" if the user is doing routine/passive activity that does not need AI right now "
                        "(e.g., browsing local folders/screenshots, viewing images, casual video/chat, or simple file navigation).\n"
                        f"{mem_hint}"
                        "Write `suggestion` in the SAME language as the user's desktop logs (Chinese for Chinese logs, English for English logs).\n"
                        'Reply ONLY with strict JSON: {"need_support": "yes" or "no", "confidence": 0.0-1.0, '
                        '"intent": "code|info_retrieval|writing|data_analysis|qa|none", '
                        '"suggestion": "concise 1-sentence proactive help if yes, else empty"}'
                    )
                    raw, probe_meta = probe_without_polluting(
                        agent,
                        prompt,
                        max_steps=2 if eff_mem else 1,
                        max_tokens=220,
                    )
                    profiler.record(seq_idx, agent._stream, tag="checkpoint")
                    parsed = _parse_proactive_decision(raw)
                    pred_yes = parsed["need_support"]
                    conf = parsed["confidence"]
                    suggestion = parsed["suggestion"]
                    parsed_intent = parsed.get("intent")

                if mode == "mock":
                    parsed_intent = None
                pred_intent = (parsed_intent or classify_intent(suggestion)) if pred_yes else "none"
                sim = token_cosine_similarity(suggestion, cp["reference_assistance"]) if (pred_yes and cp["ground_truth"]) else 0.0
                records.append(
                    {
                        "id": cp["id"],
                        "participant_id": pid,
                        "checkpoint_idx": seq_idx,
                        "stream_frac": round(seq_idx / max(1, max_idx), 3),
                        "ground_truth": bool(cp["ground_truth"]),
                        "predicted": pred_yes,
                        "confidence": conf,
                        "pred_intent": pred_intent,
                        "ref_intent": cp["reference_intent"],
                        "intent_match": bool(pred_yes and cp["ground_truth"] and pred_intent == cp["reference_intent"]),
                        "semantic_sim": sim,
                        "probe_meta": probe_meta,
                        "raw": raw[:400],
                    }
                )
            if oom_halted:
                done_ids = {r["id"] for r in records}
                for cp in checkpoints:
                    if cp["participant_id"] == pid and cp["id"] not in done_ids:
                        records.append(
                            {
                                "id": cp["id"],
                                "participant_id": pid,
                                "checkpoint_idx": int(cp["checkpoint_idx"]),
                                "stream_frac": round(int(cp["checkpoint_idx"]) / max(1, max_idx), 3),
                                "ground_truth": bool(cp["ground_truth"]),
                                "predicted": None,
                                "confidence": 0.5,
                                "pred_intent": "none",
                                "ref_intent": cp["reference_intent"],
                                "intent_match": False,
                                "semantic_sim": 0.0,
                                "probe_meta": {"oom_stopped": True},
                                "raw": f"[OOM_GUARD_STOPPED] {profiler.oom_reason}",
                            }
                        )
            if mode == "llm":
                profiler.record(max_idx, agent._stream, tag="end")
                stats = collect_stream_stats(agent)
                stats["memory_summary"] = profiler.summary()
                stats["memory_profile"] = profiler.samples
                session_stats[pid] = stats
                all_mem_samples.extend(profiler.samples)
        finally:
            agent.close()
            if mode == "llm":
                try:
                    import mlx.core as mx

                    mx.clear_cache()
                except Exception:
                    pass

    when = compute_binary_metrics(records)
    when_d = when.to_dict()
    when_d["roc_auc"] = _compute_roc_auc(records)
    tps = [r for r in records if r["ground_truth"] and r["predicted"] is True]
    intent_acc = round(sum(1 for r in tps if r["intent_match"]) / len(tps), 4) if tps else 0.0
    mean_sim = round(sum(r["semantic_sim"] for r in tps) / len(tps), 4) if tps else 0.0

    # Long-horizon drift: early [0, 0.33), mid [0, 0.67), late [0.67, 1.0]
    horizon_buckets: dict[str, Any] = {}
    for label, lo, hi in (("early", 0.0, 0.334), ("mid", 0.334, 0.667), ("late", 0.667, 1.01)):
        sub = [r for r in records if lo <= r["stream_frac"] < hi]
        if sub:
            horizon_buckets[label] = compute_binary_metrics(sub).to_dict()

    mem_summary: dict[str, Any] = {}
    if all_mem_samples:
        mem_summary = {
            "peak_active_unified_mb": max(s["active_unified_mb"] for s in all_mem_samples),
            "peak_mlx_active_mb": max(s["mlx_active_mb"] for s in all_mem_samples),
            "peak_kv_cache_mb": max(s["kv_cache_mb"] for s in all_mem_samples),
            "max_context_tokens": max(s["context_tokens"] for s in all_mem_samples),
            "oom_sessions": sum(1 for v in session_stats.values() if v.get("memory_summary", {}).get("oom_stopped")),
        }

    return {
        "benchmark": "proagentbench_causal",
        "mode": mode,
        "ablation": ablation,
        "when_to_assist": when_d,
        "how_to_assist": {
            "true_positives": len(tps),
            "intent_accuracy_on_tp": intent_acc,
            "mean_token_cosine_on_tp": mean_sim,
        },
        "horizon_drift": horizon_buckets,
        "memory_summary": mem_summary,
        "session_stats": session_stats,
        "records": records,
    }
