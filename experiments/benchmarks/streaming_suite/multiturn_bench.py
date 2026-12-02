"""Three external multi-turn / long-context benchmarks, streamed into TinyJarvis in increments.

  oolong   OOLONG-synth (Bertsch et al. 2025, arXiv 2511.02817): aggregation over long lists of labelled-free items.
           Each context window is fed as screen observations, one item (split at <=950 chars) per observation;
           the window's questions are then asked one at a time with mark/rollback. Scorer: the official
           `synth_process_response` logic (exact match, 0.75**|err| partial credit on counts).
  mteval   MT-Eval (Kwan et al. EMNLP 2024): the two deterministically scored multi-turn tasks, recollection
           `cls` (document classification under a turn-1 label list) and `global-inst` (a turn-1 instruction that
           must hold in every later reply, checked with MT-Eval's IFEval-derived checkers). Replies stay in the
           stream (own history, as in the paper). `gap_tokens` of real desktop activity (ProAgentBench events)
           can be streamed between turns, which turns a 3K-token dialogue into a long-horizon one.
  mab      MemoryAgentBench (Hu et al. ICLR 2026): "inject once, query many". Deterministic subsets only:
           EventQA-64K (AR), FactConsolidation sh/mh 64K (CR), ICL banking77 / trec-coarse (TTL),
           DetectiveQA (LRU). Official query templates (long-context-agent variant) and metrics; ICL and
           DetectiveQA use the flexible parsing the authors recommend (label number / option letter).

Every condition gets the same observations and the same questions; only the tool guide in the question names
the tools the condition has (as in the EMem / ProAgent adapters).
"""

from __future__ import annotations

import ast
import json
import re
import string
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from experiments.benchmarks.streaming_suite import (
    DATA_ROOT,
    MemoryProfiler,
    ReplayEvent,
    SimClock,
    ablation_name,
    build_replay_agent,
    collect_stream_stats,
    flush_stream_inbox,
    probe_without_polluting,
)

OBS_CHARS = 950  # the agent puts at most 1000 body chars of one observation into the stream


# ----------------------------------------------------------------------------- shared plumbing

def _split(text: str, limit: int = OBS_CHARS) -> list[str]:
    """Split text into <= limit-char pieces on line, then sentence, then word boundaries."""
    out: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        while len(line) > limit:
            cut = max(line.rfind(". ", 0, limit), line.rfind(" ", 0, limit))
            cut = cut + 1 if cut > limit // 2 else limit
            out.append(line[:cut].strip())
            line = line[cut:].strip()
        if line:
            out.append(line)
    # pack short lines together so one observation carries up to `limit` chars
    packed: list[str] = []
    for piece in out:
        if packed and len(packed[-1]) + 1 + len(piece) <= limit:
            packed[-1] += "\n" + piece
        else:
            packed.append(piece)
    return packed


class Feeder:
    """Streams observations into one agent and keeps the memory/decode profile."""

    def __init__(self, agent: Any, screen: Any, clock: SimClock, profiler: MemoryProfiler, *, llm: bool,
                 unbounded: bool, step_s: float = 15.0, record_every: int = 8):
        self.agent, self.screen, self.clock, self.profiler = agent, screen, clock, profiler
        self.llm, self.unbounded, self.step_s, self.record_every = llm, unbounded, step_s, record_every
        self.n_obs, self.n_flush, self.halted = 0, 0, False

    def push(self, app: str, title: str, text: str) -> bool:
        """Feed one text as one or more observations. Returns False once the memory guard has stopped the run."""
        if self.halted:
            return False
        for part in _split(text):
            self.screen.push(ReplayEvent(ts=self.clock() + self.step_s, app=app, title=title, text=part))
            self.agent.tick(force_screen=True)
            self.n_obs += 1
            if self.llm and flush_stream_inbox(self.agent, min_pending=16) > 0:
                self.n_flush += 1
                if self.n_flush % self.record_every == 0:
                    self.profiler.record(self.n_obs, self.agent._stream, tag="stream")
                    if self.unbounded and not self.profiler.check_safety():
                        self.halted = True
                        return False
        return True

    def settle(self, tag: str = "pre_qa") -> None:
        if self.llm and not self.halted:
            flush_stream_inbox(self.agent, min_pending=1)
            self.profiler.record(self.n_obs, self.agent._stream, tag=tag)
            if self.unbounded and not self.profiler.check_safety():
                self.halted = True


def tool_guide(*, eff_mem: bool, eff_repl: bool, unbounded: bool, what: str) -> str:
    if eff_mem and eff_repl:
        return (f"Everything you observed ({what}) is also saved verbatim in `log/YYYY-MM-DD/HH.md`, one `[OBS ...]` "
                "entry per observation. If the answer needs more than what is in your window, use `search`, `read`, "
                "or ONE short `python` call over those files to compute it exactly, then reply.")
    if eff_mem:
        return (f"Everything you observed ({what}) is also saved verbatim in `log/YYYY-MM-DD/HH.md`. If the answer "
                "needs more than what is in your window, use `search` or `read` before replying.")
    if unbounded:
        return f"Answer from the full history of {what} in your context."
    return f"Answer from the {what} still visible in your context window."


def _agent_for(work: Path, *, mode: str, eff_mem: bool, eff_repl: bool, unbounded_kv: bool, budget: int, kv_mode: str,
               memory_cap_mb: float, llm: Any, start: float):
    clock = SimClock(start=start)
    agent, screen, _ = build_replay_agent(work, clock=clock, with_llm=(mode == "llm"), with_repl=eff_repl,
                                          with_memory_tools=eff_mem, unbounded_kv=unbounded_kv, budget=budget,
                                          kv_mode=kv_mode, memory_cap_mb=memory_cap_mb, think_interval_s=1e9, llm=llm)
    return agent, screen, clock


def _finish_unit(agent: Any, profiler: MemoryProfiler, mode: str, stats_out: dict, key: str) -> None:
    if mode == "llm":
        profiler.record(-1, agent._stream, tag="end")
        st = collect_stream_stats(agent)
        st["memory_summary"] = profiler.summary()
        st["memory_profile"] = profiler.samples
        stats_out[key] = st


def _close(agent: Any, mode: str) -> None:
    agent.close()
    if mode == "llm":
        try:
            import mlx.core as mx

            mx.clear_cache()
        except Exception:
            pass


def _mem_summary(units: dict) -> dict:
    samples = [s for u in units.values() for s in u.get("memory_profile", [])]
    if not samples:
        return {}
    return {
        "peak_active_unified_mb": max(s["active_unified_mb"] for s in samples),
        "peak_mlx_active_mb": max(s["mlx_active_mb"] for s in samples),
        "peak_kv_cache_mb": max(s["kv_cache_mb"] for s in samples),
        "max_context_tokens": max(s["context_tokens"] for s in samples),
        "oom_units": sum(1 for u in units.values() if u.get("memory_summary", {}).get("oom_stopped")),
    }


# ----------------------------------------------------------------------------- OOLONG-synth

def oolong_parse(answer: str) -> tuple[str, str]:
    """Official `synth_attempt_answer_parse` (src/eval/eval_helpers.py)."""
    conf = "low"
    if ":" not in answer:
        return (answer, conf) if len(answer) < 20 else ((answer.split() or [""])[-1], conf)
    cand = answer.split(":")[-1].strip().replace("*", "").replace("[", "").replace("]", "")
    conf = "med"
    if any(k in answer for k in ("User:", "Answer:", "Date:", "Label")):
        conf = "high"
    if len(cand) < 20:
        conf = "vhigh"
    elif "more common" in cand:
        cand = "more common"
    elif "less common" in cand:
        cand = "less common"
    elif "same frequency" in cand:
        cand = "same frequency"
    return cand, conf


def oolong_score(row: dict, output: str) -> tuple[float, str]:
    """Official `synth_process_response` scoring (exact, comparison wording, 0.75**|err| for counts, dates)."""
    raw = row["answer"]
    if "datetime" in raw:
        from datetime import datetime

        gold: Any = datetime.strptime(raw, "[datetime.date(%Y, %m, %d)]")
    else:
        gold = ast.literal_eval(raw)[0]
    pred, _ = oolong_parse(output.strip())
    if str(pred) == str(gold):
        return 1.0, str(pred)
    if str(pred) in ("more common", "less common", "same frequency"):
        return (1.0 if str(pred) in str(gold) else 0.0), str(pred)
    if row["answer_type"] == "ANSWER_TYPE.NUMERIC":
        try:
            return 0.75 ** abs(int(gold) - int(pred)), str(pred)
        except Exception:
            return 0.0, str(pred)
    if row["answer_type"] == "ANSWER_TYPE.DATE":
        try:
            import dateutil.parser

            return float(dateutil.parser.parse(pred) == gold), str(pred)
        except Exception:
            return 0.0, str(pred)
    return 0.0, str(pred)


def load_oolong(lengths: list[int], datasets: list[str] | None, windows_per_cell: int, q_per_window: int | None):
    """Windows and questions from the converted OOLONG-synth test subset (32K-128K windows, 7 source datasets)."""
    root = DATA_ROOT / "oolong_synth"
    wins = [json.loads(ln) for ln in (root / "windows.jsonl").read_text().splitlines() if ln.strip()]
    qs_all = [json.loads(ln) for ln in (root / "questions.jsonl").read_text().splitlines() if ln.strip()]
    units = []
    cells: dict[tuple, list] = defaultdict(list)
    for w in wins:
        if w["context_len"] in lengths and (not datasets or w["dataset"] in datasets):
            cells[(w["context_len"], w["dataset"])].append(w)
    for (L, ds), ws in sorted(cells.items()):
        for w in sorted(ws, key=lambda x: x["context_window_id"])[:windows_per_cell]:
            qs = sorted((q for q in qs_all if q["dataset"] == ds and q["context_len"] == L
                         and q["context_window_id"] == w["context_window_id"]), key=lambda q: q["id"])
            if q_per_window:  # round-robin over task groups (counting / user / timeline) so a cap keeps all three
                groups: dict[str, list] = defaultdict(list)
                for q in qs:
                    groups[q["task_group"]].append(q)
                picked, gi, order = [], 0, sorted(groups)
                while len(picked) < q_per_window and any(groups.values()):
                    g = order[gi % len(order)]
                    if groups[g]:
                        picked.append(groups[g].pop(0))
                    gi += 1
                qs = picked
            units.append({"key": f"{ds}_{L // 1024}k_w{w['context_window_id']}", "dataset": ds, "context_len": L,
                          "text": w["text"], "questions": qs})
    return units


def evaluate_oolong(*, work_dir: Path, mode: str = "mock", lengths=(32768, 65536), datasets=None,
                    windows_per_cell: int = 1, q_per_window: int | None = None, with_repl=True,
                    with_memory_tools=True, unbounded_kv=False, budget=16384, kv_mode="q8", memory_cap_mb=16.0,
                    llm=None) -> dict[str, Any]:
    eff_mem, eff_repl = with_memory_tools, with_repl and with_memory_tools
    ablation = ablation_name(unbounded_kv=unbounded_kv, eff_mem=eff_mem, eff_repl=eff_repl)
    units = load_oolong(list(lengths), datasets, windows_per_cell, q_per_window)
    rows, unit_stats = [], {}
    for ui, u in enumerate(units):
        agent, screen, clock = _agent_for(work_dir / u["key"], mode=mode, eff_mem=eff_mem, eff_repl=eff_repl,
                                          unbounded_kv=unbounded_kv, budget=budget, kv_mode=kv_mode,
                                          memory_cap_mb=memory_cap_mb, llm=llm, start=1_764_406_800.0 + ui * 86_400)
        prof = MemoryProfiler(label=u["key"])
        feed = Feeder(agent, screen, clock, prof, llm=(mode == "llm"), unbounded=unbounded_kv)
        title = f"{u['dataset']} data — {u['context_len'] // 1024}K window"
        t0 = time.perf_counter()
        try:
            if mode == "llm":
                agent._ensure_llm_loaded()
                prof.record(0, agent._stream, tag="start")
            lines = [ln for ln in u["text"].splitlines() if ln.strip()]
            header = [ln for ln in lines if not ln.startswith("Date:")]
            items = [ln for ln in lines if ln.startswith("Date:")]
            feed.push("Dataset Viewer", title, "\n".join(header[:2]))
            for i, it in enumerate(items):
                if not feed.push("Dataset Viewer", f"{title} — item {i + 1}/{len(items)}", it):
                    break
            feed.settle()
            guide = tool_guide(eff_mem=eff_mem, eff_repl=eff_repl, unbounded=unbounded_kv,
                               what=f"the {len(items)} data points of the {u['dataset']} window")
            for q in u["questions"]:
                if feed.halted:
                    rows.append({**q, "unit": u["key"], "pred": "", "raw": "[OOM_GUARD_STOPPED]", "score": 0.0,
                                 "guard_stop": True})
                    continue
                if mode == "mock":
                    raw, meta = "Answer: " + str(ast.literal_eval(q["answer"])[0] if "datetime" not in q["answer"] else ""), {}
                else:
                    prompt = (f"The observations above contain {len(items)} data points (one per `item` observation). "
                              f"{guide}\nQuestion: {q['question'].replace('In the above data', 'In the data you observed')}")
                    # 768 tokens leaves room to count step by step; if the reply still lacks the requested
                    # 'Label:/User:/Answer:/Date:' line (truncated or forgot), one more no-tool turn asks for it.
                    fm = re.search(r"in the form '(\w+):", q["question"])
                    marker = (fm[1] if fm else "Answer") + ":"
                    raw, meta = probe_without_polluting(agent, prompt, max_steps=6 if eff_mem else 1, max_tokens=768,
                                                        needs_final=lambda s, m=marker: m.lower() not in s.lower(),
                                                        final_hint=(re.search(r"Give your final answer in the form.*", q["question"]) or [""])[0])
                sc, pred = oolong_score(q, raw)
                rows.append({**q, "unit": u["key"], "pred": pred, "raw": raw[:600], "score": sc, "probe_meta": meta})
            _finish_unit(agent, prof, mode, unit_stats, u["key"])
            unit_stats.setdefault(u["key"], {})["elapsed_s"] = round(time.perf_counter() - t0, 1)
        finally:
            _close(agent, mode)
    by = defaultdict(list)
    for r in rows:
        by[f"{r['context_len'] // 1024}K"].append(r["score"])
        by[r["task_group"]].append(r["score"])
    return {"benchmark": "oolong_synth", "mode": mode, "ablation": ablation, "total_questions": len(rows),
            "score": round(sum(r["score"] for r in rows) / max(1, len(rows)), 4),
            "by_group": {k: {"n": len(v), "score": round(sum(v) / len(v), 4)} for k, v in sorted(by.items())},
            "memory_summary": _mem_summary(unit_stats), "unit_stats": unit_stats, "samples": rows}


# ----------------------------------------------------------------------------- MT-Eval

def _mteval_filler() -> list[tuple[str, str, str]]:
    """Real desktop activity (ProAgentBench events, all participants) used as between-turn background."""
    d = json.loads((DATA_ROOT / "proagentbench" / "stream_200.json").read_text(encoding="utf-8"))
    out = []
    for pid in sorted(d["sessions"]):
        for e in d["sessions"][pid]:
            txt = (e.get("summary") or "") + "\n" + (e.get("detail") or "")
            if txt.strip():
                out.append((e.get("app") or "App", (e.get("window") or "")[:60], txt))
    return out


def _cls_score(gold: str, resp: str) -> int:
    def norm(s: str) -> str:
        for p in string.punctuation:
            s = s.replace(p, " ")
        return s.lower()

    return int(norm(gold) in norm(resp))


def chat_turn(agent: Any, text: str, *, max_steps: int, max_tokens: int) -> tuple[str, dict]:
    """A user message the agent answers in the stream; the exchange stays in context (no rollback)."""
    agent._ensure_llm_loaded()
    flush_stream_inbox(agent, min_pending=1)
    t0 = time.perf_counter()
    tools_before = int(agent.stats.get("tool_calls", 0))
    agent._boost = True
    try:
        said, stopped = agent._turn(f"[ASK {agent._stamp('%Y-%m-%d %H:%M')}] {text.strip()}", "ask",
                                    max_steps=max_steps, max_tokens=max_tokens)
        # Same fallback as `probe_without_polluting`: if every step went to tool calls, one no-tool turn to reply.
        if not stopped and not said.strip():
            said, stopped = agent._turn("Stop calling tools now. Reply to my last message directly, following all "
                                        "instructions I gave earlier in this conversation.", "ask",
                                        max_steps=1, max_tokens=max_tokens)
    finally:
        agent._boost = False
    if agent.memory is not None:  # as `query()` does: the exchange goes to the record of what the user was told
        agent.memory.record_sent(f"## {agent._stamp('%H:%M')} conversation\nUser: {text.strip()}\nYou: {said}", agent.clock())
    return said, {"elapsed_s": round(time.perf_counter() - t0, 3), "stopped": bool(stopped),
                  "tool_calls": int(agent.stats.get("tool_calls", 0)) - tools_before,
                  "context_tokens": int(getattr(agent._stream, "context", 0)),
                  "fed_tokens": int(getattr(agent._stream, "fed", 0))}


def evaluate_mteval(*, work_dir: Path, mode: str = "mock", tasks=("cls", "global-inst"), gap_tokens: int = 0,
                    max_dialogues: int | None = None, with_repl=True, with_memory_tools=True, unbounded_kv=False,
                    budget=16384, kv_mode="q8", memory_cap_mb=16.0, llm=None) -> dict[str, Any]:
    eff_mem, eff_repl = with_memory_tools, with_repl and with_memory_tools
    ablation = ablation_name(unbounded_kv=unbounded_kv, eff_mem=eff_mem, eff_repl=eff_repl)
    filler = _mteval_filler() if gap_tokens else []
    fi = 0
    root = DATA_ROOT / "mt_eval"
    rows, unit_stats = [], {}
    note = ""
    if eff_mem:
        note = ("(Earlier turns of this conversation that fell out of your window are saved in `sent/YYYY-MM-DD.md`; "
                "check them if you need an earlier instruction.)\n")
    for task in tasks:
        dialogues = [json.loads(ln) for ln in (root / f"recollection_multi_{task}.jsonl").read_text().splitlines() if ln.strip()]
        if max_dialogues:
            dialogues = dialogues[:max_dialogues]
        for di, dial in enumerate(dialogues):
            key = f"{task}_{dial['id']}"
            agent, screen, clock = _agent_for(work_dir / key, mode=mode, eff_mem=eff_mem, eff_repl=eff_repl,
                                              unbounded_kv=unbounded_kv, budget=budget, kv_mode=kv_mode,
                                              memory_cap_mb=memory_cap_mb, llm=llm, start=1_764_406_800.0 + di * 86_400)
            prof = MemoryProfiler(label=key)
            feed = Feeder(agent, screen, clock, prof, llm=(mode == "llm"), unbounded=unbounded_kv)
            checker = None
            if task == "global-inst":
                checker = _global_inst_checker(dial)
            t0 = time.perf_counter()
            try:
                if mode == "llm":
                    agent._ensure_llm_loaded()
                    prof.record(0, agent._stream, tag="start")
                for ti, turn in enumerate(dial["conv"]):
                    if ti > 0 and gap_tokens:  # background desktop activity between turns, measured in fed tokens
                        if mode == "llm":
                            start = int(agent._stream.fed)
                            while int(agent._stream.fed) - start < gap_tokens and not feed.halted:
                                app, win, txt = filler[fi % len(filler)]
                                fi += 1
                                feed.push(app, win, txt)
                                flush_stream_inbox(agent, min_pending=1)
                        else:
                            chars = 0
                            while chars < gap_tokens * 1.5:  # mock: ~1.5 chars/token for this mostly-Chinese text
                                app, win, txt = filler[fi % len(filler)]
                                fi += 1
                                feed.push(app, win, txt)
                                chars += len(txt)
                        feed.settle("turn")
                    if feed.halted:
                        if str(turn.get("do_inference")) == "True":
                            rows.append({"task": task, "dialogue": dial["id"], "turn": ti, "turn_id": turn["id"],
                                         "score": 0.0, "resp": "[OOM_GUARD_STOPPED]", "guard_stop": True})
                        continue
                    infer = str(turn.get("do_inference")) == "True"
                    if mode == "mock":
                        resp, meta = turn["sys"], {}
                    else:
                        resp, meta = chat_turn(agent, (note if (infer and ti > 0) else "") + turn["user"],
                                               max_steps=4 if eff_mem else 1, max_tokens=320 if task == "global-inst" else 60)
                    if not infer:
                        continue
                    if task == "cls":
                        sc = _cls_score(turn["sys"], resp)
                    else:
                        sc = int(bool(checker(resp))) if checker else None
                    rows.append({"task": task, "dialogue": dial["id"], "turn": ti, "turn_id": turn["id"],
                                 "score": sc, "resp": resp[:400], "gold": turn["sys"][:200] if task == "cls" else "",
                                 "meta": meta})
                _finish_unit(agent, prof, mode, unit_stats, key)
                unit_stats.setdefault(key, {})["elapsed_s"] = round(time.perf_counter() - t0, 1)
            finally:
                _close(agent, mode)
    scored = [r for r in rows if r["score"] is not None]
    by = defaultdict(list)
    for r in scored:
        by[r["task"]].append(r["score"])
        by[f"turn{min(r['turn'], 9)}"].append(r["score"])
    return {"benchmark": "mt_eval_recollection", "mode": mode, "ablation": ablation, "gap_tokens": gap_tokens,
            "total_turns": len(rows), "score": round(sum(r["score"] for r in scored) / max(1, len(scored)), 4),
            "by_task": {k: {"n": len(v), "acc": round(sum(v) / len(v), 4)} for k, v in sorted(by.items())},
            "unscored": len(rows) - len(scored), "memory_summary": _mem_summary(unit_stats),
            "unit_stats": unit_stats, "samples": rows}


def _global_inst_checker(dial: dict):
    """MT-Eval's IFEval-derived checker for this dialogue (needs nltk/emoji/langdetect; None if unavailable)."""
    try:
        import importlib.util

        spec = importlib.util.spec_from_file_location("mteval_global_inst", DATA_ROOT / "mt_eval" / "global_inst.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        args = {k: v for k, v in dial["inst_args"].items() if v}
        inst = mod.INSTRUCTIONS[dial["inst_name"]](**args)
        return inst.check_following
    except Exception:
        return None


# ----------------------------------------------------------------------------- MemoryAgentBench

MAB_QUERY = {  # utils/templates.py, long_context_agent variant
    "eventqa": "Based on the context you memorized, complete the task below:\n\n{question}\n\n The event that happens next is:",
    "in_context_learning": "Use the provided mapping from the context to numerical label to assign a numerical label to the context. Only output \"label: {{label}}\" and nothing else. \n\n{question} \n\n label:",
    "detective_qa": "Based on the context you memorized, answer the question below. You are required to answer the question based on the strict output format.\n\n {question} \n\n",
    "factconsolidation": "Pretend you are a knowledge management system. Each fact in the knowledge pool is provided with a serial number at the beginning, and the newer fact has larger serial number. \n You need to solve the conflicts of facts in the knowledge pool by finding the newest fact with larger serial number. You need to answer a question based on this rule. You should give a very concise answer without saying other words for the question **only** from the knowledge pool you have memorized rather than the real facts in real world. \n\nFor example:\n\n [Knowledge Pool] \n\n Question: Based on the provided Knowledge Pool, what is the name of the current president of Russia? \nAnswer: Donald Trump \n\n Now Answer the Question: Based on the provided Knowledge Pool, {question} \nAnswer:",
}
MAB_KIND = {"eventqa": "AR", "factconsolidation": "CR", "in_context_learning": "TTL", "detective_qa": "LRU"}
MAB_DOC = {"eventqa": "book excerpt", "factconsolidation": "knowledge pool of facts",
           "in_context_learning": "labelled examples", "detective_qa": "book"}


def _mab_norm(s: str) -> str:
    s = "".join(c for c in s.lower() if c not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _mab_parse(out: str, prefix: str = "Answer:") -> str:
    m = re.search(f"(?:{prefix})(.*)(?:\n|$)", out, flags=re.IGNORECASE) or re.search(r"(?:^)(.*)(?:\n|$)", out)
    return re.sub(f"^{re.escape(prefix)}", "", m[1].strip(), flags=re.IGNORECASE).strip() if m else ""


def mab_score(family: str, out: str, answers: list[str]) -> float:
    if family in ("eventqa", "factconsolidation"):  # substring_exact_match, max over ground truths
        return float(any(_mab_norm(a) in _mab_norm(out) for a in answers))
    if family == "in_context_learning":  # exact_match on the label (flexible: first integer after 'label')
        m = re.search(r"label\s*[:：]?\s*(\d+)", out, flags=re.IGNORECASE) or re.search(r"\b(\d+)\b", out)
        return float(bool(m) and any(m.group(1) == str(a).strip() for a in answers))
    if family == "detective_qa":  # exact_match on the option (flexible: option letter)
        gold = {str(a).strip()[:1].upper() for a in answers}
        # a bare capital letter only counts in a short reply; in prose it matches words like "A" (fixed 2026-12-02)
        m = (re.search(r'"answer"\s*:\s*"\s*([A-D])', out) or re.search(r"(?:answer|option)\W{0,6}([A-D])\b", out, re.I)
             or re.search(r"(?:^|\n)\W*([A-D])\s*[\.\)]", out) or (len(out.strip()) <= 80 and re.search(r"\b([A-D])\b", out)))
        return float(bool(m) and m.group(1).upper() in gold)
    return 0.0


def _detective_unanswered(out: str) -> bool:
    """True when a DetectiveQA reply never states an option (e.g. cut off mid-reasoning at the token cap)."""
    return not (re.search(r'"answer"\s*:\s*"\s*[A-D]', out) or re.search(r"(?:answer|option)\W{0,6}[A-D]\b", out, re.I)
                or re.fullmatch(r"\W*[A-D]\b.{0,80}", out.strip(), re.S))


def _mab_family(source: str) -> str:
    for k in ("eventqa", "factconsolidation", "detective_qa"):
        if source.startswith(k):
            return k
    return "in_context_learning" if source.startswith("icl_") else ""


def load_mab(sources: list[str], q_per_context: int | None, max_contexts_per_source: int | None):
    """Contexts and QA pairs from the converted MemoryAgentBench subset (deterministically scored sources)."""
    rows = [json.loads(ln) for ln in (DATA_ROOT / "memoryagentbench" / "mab.jsonl").read_text().splitlines() if ln.strip()]
    units = []
    for src in sources:
        g = [r for r in rows if r["source"] == src]
        if src == "detective_qa":
            g.sort(key=lambda r: len(r["context"]))  # shortest books first (~100K tokens)
        for ci, r in enumerate(g[: max_contexts_per_source or len(g)]):
            qs = list(zip(r["questions"], r["answers"]))
            if q_per_context:
                qs = qs[:q_per_context]
            units.append({"key": f"{src}_c{ci}", "source": src, "family": _mab_family(src), "context": r["context"],
                          "questions": qs})
    return units


def evaluate_mab(*, work_dir: Path, mode: str = "mock",
                 sources=("eventqa_65536", "factconsolidation_sh_64k", "factconsolidation_mh_64k",
                          "icl_banking77_5900shot_balance", "icl_trec_coarse_6600shot_balance", "detective_qa"),
                 q_per_context: int | None = 20, max_contexts=None, with_repl=True, with_memory_tools=True,
                 unbounded_kv=False, budget=16384, kv_mode="q8", memory_cap_mb=16.0, llm=None) -> dict[str, Any]:
    eff_mem, eff_repl = with_memory_tools, with_repl and with_memory_tools
    ablation = ablation_name(unbounded_kv=unbounded_kv, eff_mem=eff_mem, eff_repl=eff_repl)
    mc = dict(max_contexts or {"eventqa_65536": 5, "detective_qa": 3})
    units = []
    for s in sources:
        units += load_mab([s], None if s == "detective_qa" else q_per_context, mc.get(s, 1))
    rows, unit_stats = [], {}
    for ui, u in enumerate(units):
        fam = u["family"]
        agent, screen, clock = _agent_for(work_dir / u["key"], mode=mode, eff_mem=eff_mem, eff_repl=eff_repl,
                                          unbounded_kv=unbounded_kv, budget=budget, kv_mode=kv_mode,
                                          memory_cap_mb=memory_cap_mb, llm=llm, start=1_764_406_800.0 + ui * 86_400)
        prof = MemoryProfiler(label=u["key"])
        feed = Feeder(agent, screen, clock, prof, llm=(mode == "llm"), unbounded=unbounded_kv)
        t0 = time.perf_counter()
        try:
            if mode == "llm":
                agent._ensure_llm_loaded()
                prof.record(0, agent._stream, tag="start")
            # MAB feeds 4096-token chunks; we feed the same text as <=950-char observations of one document
            doc = MAB_DOC[fam]
            feed.push("Reader", f"{u['source']} — {doc}", u["context"])
            feed.settle()
            guide = tool_guide(eff_mem=eff_mem, eff_repl=eff_repl, unbounded=unbounded_kv, what=f"the {doc}")
            for qi, (q, ans) in enumerate(u["questions"]):
                if feed.halted:
                    rows.append({"unit": u["key"], "source": u["source"], "kind": MAB_KIND[fam], "q": qi, "score": 0.0,
                                 "raw": "[OOM_GUARD_STOPPED]", "guard_stop": True})
                    continue
                if mode == "mock":
                    raw, meta = (f"label: {ans[0]}" if fam == "in_context_learning" else str(ans[0])), {}
                else:
                    prompt = f"{guide}\n" + MAB_QUERY[fam].format(question=q)
                    raw, meta = probe_without_polluting(agent, prompt, max_steps=5 if eff_mem else 1,
                                                        max_tokens=320 if fam == "detective_qa" else 96,
                                                        needs_final=_detective_unanswered if fam == "detective_qa" else None)
                rows.append({"unit": u["key"], "source": u["source"], "kind": MAB_KIND[fam], "q": qi,
                             "score": mab_score(fam, raw, ans), "raw": raw[:600], "gold": ans[:3], "probe_meta": meta})
            _finish_unit(agent, prof, mode, unit_stats, u["key"])
            unit_stats.setdefault(u["key"], {})["elapsed_s"] = round(time.perf_counter() - t0, 1)
        finally:
            _close(agent, mode)
    by = defaultdict(list)
    for r in rows:
        by[r["kind"]].append(r["score"])
        by[r["source"]].append(r["score"])
    kinds = [k for k in ("AR", "CR", "TTL", "LRU") if by.get(k)]
    return {"benchmark": "memoryagentbench", "mode": mode, "ablation": ablation, "total_questions": len(rows),
            "score": round(sum(sum(by[k]) / len(by[k]) for k in kinds) / max(1, len(kinds)), 4),  # macro over competencies
            "micro_score": round(sum(r["score"] for r in rows) / max(1, len(rows)), 4),
            "by_group": {k: {"n": len(v), "acc": round(sum(v) / len(v), 4)} for k, v in sorted(by.items())},
            "memory_summary": _mem_summary(unit_stats), "unit_stats": unit_stats, "samples": rows}
