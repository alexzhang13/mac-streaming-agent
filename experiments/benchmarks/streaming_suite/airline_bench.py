"""τ²-bench airline (Barres et al. 2025, sierra-research/tau2-bench), as a long-horizon session for TinyJarvis.

τ² runs one customer conversation per task: an LLM user simulator with a task scenario talks to the agent, which
follows the airline `policy.md` and calls 14 airline tools against a mock DB. The reward is τ²'s own:
DB (final DB hash == the hash after replaying the task's gold actions) × COMMUNICATE (required facts said to the
customer, τ²'s non-LLM `substring` scorer). Both run in τ²'s code via `tau2_server.py` in τ²'s venv.

What we change, identically for every condition, so that long-horizon memory matters:
  * Sessions: the 50 `base` tasks in id order, `per_session` customers per session. One agent and one persistent
    stream per session: conversations stay in the stream (no rollback), as a real always-on agent would see them.
  * The policy is fed ONCE at session start, as screen observations of an "Airline Ops Portal" document (so it is
    also in `log/` for memory conditions). Under Ring-KV it is evicted after a few customers.
  * `gap_tokens` of real desktop activity (ProAgentBench events, as MT-Eval's filler) between customers.
  * The user simulator is the same local Qwen3.5-4B with τ²'s user-simulator system prompt + the task scenario, on
    its own fresh StreamingLLM per conversation (no cloud). Scores compare our conditions, not the leaderboard.
  * τ²'s first agent message "Hi! How can I help you today?" is fixed; a conversation ends when the customer emits
    ###STOP### / ###TRANSFER### / ###OUT-OF-SCOPE### (USER_STOP), at τ²'s max_steps=100 (one step per agent message,
    airline tool call, tool result and user message; our memory tools are not counted), or at τ²'s max_errors=10
    airline tool errors. The last two score 0, as in τ²'s evaluate_simulation.

Every condition gets the airline tools in its stream's tool schema; only the memory conditions also have
search/read/write (+python). An empty trajectory scores 23/50 (tasks whose correct outcome is "change nothing",
measured with `tau2_server.py`), which is the do-nothing floor.
"""

from __future__ import annotations

import json
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from experiments.benchmarks.streaming_suite import DATA_ROOT, MemoryProfiler, ablation_name, flush_stream_inbox
from experiments.benchmarks.streaming_suite.multiturn_bench import (
    Feeder,
    _agent_for,
    _close,
    _finish_unit,
    _mem_summary,
    _mteval_filler,
    tool_guide,
)

TAU2_DIR = DATA_ROOT / "tau2-bench"
SERVER = Path(__file__).with_name("tau2_server.py")
GREETING = "Hi! How can I help you today?"
STOP_TOKENS = ("###STOP###", "###TRANSFER###", "###OUT-OF-SCOPE###")
MEMORY_TOOLS = {"search", "read", "write", "python", "notify", "view_image"}
DO_NOTHING_FLOOR = 23 / 50
MAX_TOOL_RESULT_CHARS = 8000


class Tau2Env:
    """The τ² airline environment + evaluator, in τ²'s own venv, over JSON lines."""

    def __init__(self) -> None:
        py = TAU2_DIR / ".venv" / "bin" / "python"
        if not py.is_file():
            raise SystemExit(f"Missing {py}. Clone tau2-bench into {TAU2_DIR} and run `uv sync` there.")
        self.p = subprocess.Popen([str(py), "-I", str(SERVER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1)

    def __call__(self, **req: Any) -> dict:
        assert self.p.stdin and self.p.stdout
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        out = json.loads(self.p.stdout.readline())
        if "exception" in out and req.get("cmd") != "tool":
            raise RuntimeError(f"tau2 server: {out['exception']}")
        return out

    def close(self) -> None:
        try:
            self.p.stdin.close()  # type: ignore[union-attr]
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


def _first_prompt(guide: str, instruction: str) -> str:
    return ("A new customer has opened a chat. For this chat you are the airline's customer service agent. "
            f"{instruction} The airline policy is the 'Airline Ops Portal' document you observed earlier. {guide} "
            "Use the airline tools to look up and change bookings. Reply with ONLY your next message to the customer.")


def _agent_reply(agent: Any, text: str, *, max_steps: int, max_tokens: int) -> tuple[str, bool]:
    """One customer-facing turn; it stays in the stream. If every step went to tools, one no-tool step to reply."""
    agent._ensure_llm_loaded()
    flush_stream_inbox(agent, min_pending=1)
    agent._boost = True
    try:
        said, stopped = agent._turn(text, "ask", max_steps=max_steps, max_tokens=max_tokens)
        if not stopped and not said.strip():
            said, stopped = agent._turn("Stop calling tools now. Write your next message to the customer.", "ask",
                                        max_steps=1, max_tokens=max_tokens)
    finally:
        agent._boost = False
    return said.strip(), stopped


def evaluate_tau2(*, work_dir: Path, mode: str = "mock", per_session: int = 10, max_tasks: int | None = None,
                  gap_tokens: int = 3000, max_turns: int = 50, max_steps: int = 100, max_errors: int = 10, max_tool_steps: int = 6, max_tokens: int = 400,
                  with_repl=True, with_memory_tools=True, unbounded_kv=False, budget=16384, kv_mode="q8",
                  memory_cap_mb=16.0, llm=None) -> dict[str, Any]:
    eff_mem, eff_repl = with_memory_tools, with_repl and with_memory_tools
    ablation = ablation_name(unbounded_kv=unbounded_kv, eff_mem=eff_mem, eff_repl=eff_repl)
    env = Tau2Env()
    info = env(cmd="info")
    airline_tools = info["tools"]
    airline_names = {t["function"]["name"] for t in airline_tools}
    task_ids = info["task_ids"][: max_tasks or None]
    trivial = {}  # tasks an empty conversation already passes (correct outcome: change nothing)
    for tid in task_ids:
        env(cmd="reset", task_id=tid)
        trivial[tid] = env(cmd="evaluate", termination="user_stop")["reward"] == 1.0
    sessions = [task_ids[i:i + per_session] for i in range(0, len(task_ids), per_session)]
    filler = _mteval_filler() if gap_tokens else []
    fi = 0
    guide = tool_guide(eff_mem=eff_mem, eff_repl=eff_repl, unbounded=unbounded_kv, what="the airline policy")
    instruction = " ".join(info["agent_instruction"].replace("<policy> provided below", "airline policy").split())
    rows: list[dict] = []
    unit_stats: dict = {}
    try:
        for si, ids in enumerate(sessions):
            key = f"session{si}"
            agent, screen, clock = _agent_for(work_dir / key, mode=mode, eff_mem=eff_mem, eff_repl=eff_repl,
                                              unbounded_kv=unbounded_kv, budget=budget, kv_mode=kv_mode,
                                              memory_cap_mb=memory_cap_mb, llm=llm, start=1_715_760_000.0 + si * 86_400)
            agent.extra_tools = airline_tools
            counts: dict[str, int] = defaultdict(int)
            orig_run = agent.tools.run

            def run_tool(name: str, args: dict, _orig=orig_run, _counts=counts) -> str:
                if name in airline_names:
                    _counts["domain"] += 1
                    r = env(cmd="tool", name=name, arguments=args)
                    _counts["domain_errors"] += int(bool(r.get("error") or r.get("exception")))
                    out = r.get("content") or r.get("exception") or ""
                    return out if len(out) <= MAX_TOOL_RESULT_CHARS else out[:MAX_TOOL_RESULT_CHARS] + "\n... [cut]"
                _counts["memory" if name in MEMORY_TOOLS else "unknown"] += 1
                return _orig(name, args)

            agent.tools.run = run_tool
            prof = MemoryProfiler(label=key)
            feed = Feeder(agent, screen, clock, prof, llm=(mode == "llm"), unbounded=unbounded_kv)
            t_sess = time.perf_counter()
            try:
                if mode == "llm":
                    agent._ensure_llm_loaded()
                    prof.record(0, agent._stream, tag="start")
                feed.push("Airline Ops Portal", "Customer service policy (airline)", info["policy"])
                feed.settle("policy")
                for pos, tid in enumerate(ids):
                    if pos > 0 and gap_tokens and not feed.halted:
                        if mode == "llm":
                            start = int(agent._stream.fed)
                            while int(agent._stream.fed) - start < gap_tokens and not feed.halted:
                                app, win, txt = filler[fi % len(filler)]
                                fi += 1
                                feed.push(app, win, txt)
                                flush_stream_inbox(agent, min_pending=1)
                        feed.settle("gap")
                    row: dict[str, Any] = {"task_id": tid, "session": si, "position": pos, "trivial": trivial[tid]}
                    if feed.halted:
                        rows.append({**row, "reward": 0.0, "db": 0.0, "communicate": 0.0, "termination": "guard_stop",
                                     "guard_stop": True})
                        continue
                    rows.append(row)
                    reset = env(cmd="reset", task_id=tid)
                    env(cmd="say", role="assistant", content=GREETING)
                    before = dict(counts)
                    t0 = time.perf_counter()
                    termination, turns, transcript = "user_stop", 0, [f"agent: {GREETING}"]
                    # τ²'s orchestrator: one step per routed message (agent message, each tool call and its result,
                    # user message); MAX_STEPS at 100, TOO_MANY_ERRORS at 10 tool errors. Only messages τ² would see
                    # count, so our memory tools (search/read/write/python) do not.
                    steps, tool_steps_counted = 1, 0
                    if mode == "llm":
                        from core.harness.streaming import StreamingLLM

                        user = StreamingLLM(agent._model, agent._tokenizer, reset["user_system_prompt"], budget=8192,
                                            sampler=agent.sampler)
                        try:
                            msg = "".join(user.reply(GREETING, max_tokens=200)).strip()
                            while True:
                                transcript.append(f"customer: {msg}")
                                if any(t in msg for t in STOP_TOKENS) or not msg:
                                    break
                                env(cmd="say", role="user", content=msg)
                                steps += 1
                                if steps >= max_steps or turns >= max_turns:
                                    termination = "max_steps"
                                    break
                                stamp = agent._stamp("%Y-%m-%d %H:%M")
                                prompt = (f"[CUSTOMER CHAT {stamp}] " + (_first_prompt(guide, instruction) + "\n" if turns == 0 else "")
                                          + f"Customer: {msg}")
                                said, stopped = _agent_reply(agent, prompt, max_steps=max_tool_steps, max_tokens=max_tokens)
                                turns += 1
                                steps += 1 + 2 * (counts["domain"] - before.get("domain", 0)) - 2 * tool_steps_counted
                                tool_steps_counted = counts["domain"] - before.get("domain", 0)
                                env(cmd="say", role="assistant", content=said)
                                if counts["domain_errors"] - before.get("domain_errors", 0) >= max_errors:
                                    termination = "too_many_errors"
                                    break
                                if steps >= max_steps:
                                    termination = "max_steps"
                                    break
                                transcript.append(f"agent: {said}")
                                if agent.memory is not None:
                                    agent.memory.record_sent(f"## {agent._stamp('%H:%M')} customer chat\nCustomer: {msg}\n"
                                                             f"You: {said}", agent.clock())
                                if unbounded_kv:
                                    prof.record(feed.n_obs, agent._stream, tag="chat")
                                    if not prof.check_safety():
                                        feed.halted = True
                                        termination = "guard_stop"
                                        break
                                msg = "".join(user.reply(said or "(no reply)", max_tokens=200)).strip()
                        finally:
                            del user
                            try:
                                import mlx.core as mx

                                mx.clear_cache()
                            except Exception:
                                pass
                    res = env(cmd="evaluate", termination=termination)
                    row.update(reward=res["reward"], db=res.get("db"), communicate=res.get("communicate"),
                               action=res.get("action"), termination=termination, agent_turns=turns,
                               steps=steps, domain_tool_calls=counts["domain"] - before.get("domain", 0),
                               memory_tool_calls=counts["memory"] - before.get("memory", 0),
                               unknown_tool_calls=counts["unknown"] - before.get("unknown", 0),
                               elapsed_s=round(time.perf_counter() - t0, 1),
                               context_tokens=int(getattr(agent._stream, "context", 0)) if mode == "llm" else 0,
                               fed_tokens=int(getattr(agent._stream, "fed", 0)) if mode == "llm" else 0,
                               transcript=transcript[:80])
                    print(f"[tau2] ({ablation}) s{si} #{pos} task {tid}: reward={row['reward']} db={row['db']} "
                          f"comm={row['communicate']} turns={turns} tools={row['domain_tool_calls']}/"
                          f"{row['memory_tool_calls']} {termination} {row['elapsed_s']}s ctx={row['context_tokens']}",
                          flush=True)
                _finish_unit(agent, prof, mode, unit_stats, key)
                unit_stats.setdefault(key, {}).update(elapsed_s=round(time.perf_counter() - t_sess, 1),
                                                      tool_counts=dict(counts))
            finally:
                _close(agent, mode)
    finally:
        env.close()

    def mean(xs: list[float]) -> float:
        return round(sum(xs) / max(1, len(xs)), 4)

    by: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by["pos1-3" if r["position"] < 3 else "pos4+"].append(r["reward"])
        by[f"session{r['session']}"].append(r["reward"])
    return {"benchmark": "tau2_airline", "mode": mode, "ablation": ablation, "gap_tokens": gap_tokens,
            "per_session": per_session, "total_tasks": len(rows),
            "score": mean([r["reward"] for r in rows]),
            "db_score": mean([r.get("db") or 0.0 for r in rows]),
            "do_nothing_floor": DO_NOTHING_FLOOR,
            "nontrivial_score": mean([r["reward"] for r in rows if r.get("trivial") is False]),
            "nontrivial_n": sum(1 for r in rows if r.get("trivial") is False),
            "trivial_score": mean([r["reward"] for r in rows if r.get("trivial")]),
            "by_group": {k: {"n": len(v), "score": mean(v)} for k, v in sorted(by.items())},
            "terminations": dict(Counter(r.get("termination") for r in rows)),
            "domain_tool_calls": sum(r.get("domain_tool_calls", 0) for r in rows),
            "memory_tool_calls": sum(r.get("memory_tool_calls", 0) for r in rows),
            "memory_summary": _mem_summary(unit_stats), "unit_stats": unit_stats, "samples": rows}
