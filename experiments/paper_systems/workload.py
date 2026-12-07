"""E10 workload: one long-horizon benchmark streamed through the background agent (bgagent.py --workload).

Question (paper E10): does backing off cost the agent accuracy, or only latency?

Benchmark: MT-Eval recollection, `cls` task (Kwan et al. EMNLP 2024), as the paper's ext phase runs it
(experiments/benchmarks/streaming_suite/multiturn_bench.py:evaluate_mteval, --mteval-gap 3000).
Why this one:
  - Deterministic scoring with no second model and no extra dependencies: a reply is correct iff the gold
    category appears in it (`_cls_score`). τ² needs an LLM user; MT-Eval `global-inst` needs nltk/emoji/langdetect
    checkers (it can be added with --wl-tasks cls,global-inst; score_e10.py then rescores it offline).
  - Questions are spread evenly through the stream: each dialogue is a turn-1 label list, then 10 documents to
    classify, with 3000 tokens of real desktop activity (ProAgentBench events) streamed between turns. One
    question about every 3.5K tokens, i.e. every ~3.5 s of unthrottled ingest.
  - It is long-horizon for the windowed agent: by turn ~5 the turn-1 instruction has left the 16K window, so
    the windowed agent has to recall it from `sent/` with its tools, while full-context ReAct still sees it.
    The paper measured a real gap here (full 0.58 vs react 0.77 on all 10 dialogues), so a backoff-induced
    accuracy change is not hidden at a floor or a ceiling.
  - Short answers (<= 60 decoded tokens), so answer latency is dominated by the agent keeping up with the
    stream, which is exactly what backing off affects.
  ProAgentBench was the alternative; rejected because one participant stream is 55K-377K tokens with only
  11-107 checkpoints and a 12 s tool-using probe each, so a ~6 min run would hold ~20 binary items (too few for
  a paired test), against ~70 here.

Subset and timing (estimates from the paper's measured cells on the M5, experiments/benchmarks/results/
streaming_suite/paper2/ext/mteval/{full,react_unbounded}/mteval.json): one cls dialogue feeds ~35K tokens and
took a median 34 s for `full` (1037 tok/s prefill, 40 tok/s decode) and 44 s for `react_unbounded` (812 tok/s,
the context grows to ~35K). The default subset is 7 of the 10 dialogues, chosen with random.Random(0): 70 scored
questions, ~245K tokens, ~240 s of unthrottled work for `full` and ~310 s for `react`.

Arrival clock. Questions must arrive on a clock that does not depend on the agent, or "latency" would only
measure the agent's position in its own queue. Every item of the stream (one desktop event, or one user turn)
gets an arrival time: its cumulative token estimate, spread linearly over --wl-span seconds (default 330 s,
~740 tok/s). An unthrottled `full` agent then runs at ~73% utilisation and keeps up; `react` at ~94%; an agent
that backs off falls behind during busy foreground phases and catches up when the user is idle. Latency of a
question = answer wall time - arrival wall time of its turn. The agent never sees an item before it arrives.

Protocol per dialogue (as evaluate_mteval): a fresh agent of the condition (memory folder, sandbox, stream)
over the shared weights; turn 0 (the label list) is answered but not scored; before each later turn, the
planned desktop events are pushed as screen observations and fed; every turn is answered with
`multiturn_bench.chat_turn` and stays in the stream. The gap filler is planned ahead from token estimates so that
every mode sees exactly the same items (the paper loop decided on the fly from fed tokens; the content is the
same up to the last event of each gap).

Pacing. Every model step (prefill chunk or decode step, including tool turns and sub-agents) calls the agent
stream's `pace`. The agent normally installs its own `TinyJarvisAgent._pace` there (with `_boost` during a
question, which skips throttling). Here `agent._pace` is replaced, per instance, by an adapter that calls
bgagent's `Runner.pace`, so the policy (duty sleeps, pauses, KV trim, MLX cache cap, unload) applies to all of
the benchmark's work, questions included. The adapter is needed because bgagent's `Stop` and `Unload` derive
from `Exception`, and the agent's tool dispatcher (`core/agent/tools.py:Tools.run`) catches `Exception` and
turns it into tool output text: a stop or unload raised inside a sub-agent call would be swallowed. The adapter
re-raises them as BaseException subclasses (as the agent's own `_Stop` is; the sandbox also handles those).
On unload: an interrupted answer is rolled back to the mark taken before the question (an interrupted
observation is always finished by StreamingLLM.feed), the agent saves its window (`_unload`), the weights are
dropped; once the policy allows (strategy <= S1, as bgagent and core/agent/loop.py) the weights are reloaded,
the agent restores its window, and the question is asked again. The react stream (stock growing cache) cannot be
saved, so an unload loses its context, as in bgagent's react mode; E10 runs react unthrottled, so it never unloads.
"""

from __future__ import annotations

import gc
import json
import random
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "experiments" / "benchmarks" / "data"
CONDITIONS = ("react_unbounded", "kv_only", "no_repl", "full", "full_unbounded")
OBS_CHARS = 950  # multiturn_bench.OBS_CHARS: one observation carries at most this many chars
OBS_OVERHEAD_TOKENS = 32  # [OBS <time>] header, window title and chat-template tokens around one observation
TURN_OVERHEAD_TOKENS = 16  # [ASK <time>] prefix and chat-template tokens around one user turn
NOTE = ("(Earlier turns of this conversation that fell out of your window are saved in `sent/YYYY-MM-DD.md`; "
        "check them if you need an earlier instruction.)\n")  # evaluate_mteval's note for conditions with memory


class WorkloadStop(BaseException):
    """bgagent's Stop, as a BaseException so no tool handler can swallow it."""


class WorkloadUnload(BaseException):
    """bgagent's Unload, as a BaseException so no tool handler can swallow it."""


def condition_flags(condition: str) -> dict[str, bool]:
    """The paper's condition -> agent flags (run_suite.py lines 98-100)."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}; one of {CONDITIONS}")
    unbounded = condition in ("react_unbounded", "full_unbounded")
    mem = condition in ("full", "no_repl", "full_unbounded")
    repl = condition in ("full", "full_unbounded")
    return {"unbounded_kv": unbounded, "with_memory_tools": mem, "with_repl": repl}


def split_obs(text: str, limit: int = OBS_CHARS) -> list[str]:
    """multiturn_bench._split (copied so planning needs no package import; a test checks they agree)."""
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
    packed: list[str] = []
    for piece in out:
        if packed and len(packed[-1]) + 1 + len(piece) <= limit:
            packed[-1] += "\n" + piece
        else:
            packed.append(piece)
    return packed


# ----------------------------------------------------------------------------- plan

@dataclass
class Item:
    kind: str  # "obs" (one desktop event, possibly several observations) or "turn" (one user message)
    tokens: int  # estimated tokens this item adds to the stream
    unit: int  # index of the dialogue
    app: str = ""
    window: str = ""
    text: str = ""
    turn: int = -1
    qid: str | None = None  # set for scored turns
    gold: str = ""
    offset_s: float = 0.0  # arrival time after "go"


@dataclass
class Unit:
    key: str  # e.g. "cls_3"
    task: str
    dialogue: dict
    index: int  # position of the dialogue in its task file (sets its simulated day, as evaluate_mteval)
    items: list[Item] = field(default_factory=list)


def load_filler() -> list[tuple[str, str, str]]:
    """multiturn_bench._mteval_filler: real desktop activity, all ProAgentBench participants in order."""
    d = json.loads((DATA_ROOT / "proagentbench" / "stream_200.json").read_text(encoding="utf-8"))
    out = []
    for pid in sorted(d["sessions"]):
        for e in d["sessions"][pid]:
            txt = (e.get("summary") or "") + "\n" + (e.get("detail") or "")
            if txt.strip():
                out.append((e.get("app") or "App", (e.get("window") or "")[:60], txt))
    return out


def load_dialogues(tasks: list[str]) -> list[tuple[str, int, dict]]:
    out = []
    for task in tasks:
        path = DATA_ROOT / "mt_eval" / f"recollection_multi_{task}.jsonl"
        rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
        out += [(task, i, d) for i, d in enumerate(rows)]
    return out


def select_dialogues(pool: list[tuple[str, int, dict]], n: int | None, seed: int) -> list[tuple[str, int, dict]]:
    """A fixed-seed subset of n dialogues, streamed in file order (task, then position)."""
    if n is not None and n < len(pool):
        pool = random.Random(seed).sample(pool, n)
    return sorted(pool, key=lambda x: (x[0], x[1]))


def plan_mteval(dialogues: list[tuple[str, int, dict]], filler: list[tuple[str, str, str]], *, gap_tokens: int,
                count_tokens: Callable[[str], int], span_s: float) -> list[Unit]:
    """The whole stream, item by item, with arrival offsets. Identical for every mode of one session."""
    units: list[Unit] = []
    fi = 0
    for ui, (task, idx, dial) in enumerate(dialogues):
        unit = Unit(key=f"{task}_{dial['id']}", task=task, dialogue=dial, index=idx)
        for ti, turn in enumerate(dial["conv"]):
            if ti > 0 and gap_tokens:
                got = 0
                while got < gap_tokens:
                    app, win, txt = filler[fi % len(filler)]
                    fi += 1
                    n = sum(count_tokens(p) + OBS_OVERHEAD_TOKENS for p in split_obs(txt))
                    unit.items.append(Item("obs", n, ui, app=app, window=win, text=txt))
                    got += n
            infer = str(turn.get("do_inference")) == "True"
            unit.items.append(Item("turn", count_tokens(turn["user"]) + TURN_OVERHEAD_TOKENS, ui, text=turn["user"], turn=ti,
                                   qid=f"{unit.key}_t{ti}" if infer else None, gold=turn["sys"] if infer else ""))
        units.append(unit)
    total = sum(it.tokens for u in units for it in u.items)
    rate = total / span_s if span_s > 0 else float("inf")
    cum = 0
    for u in units:
        for it in u.items:
            it.offset_s = cum / rate if rate != float("inf") else 0.0
            cum += it.tokens
    return units


def cls_score(gold: str, resp: str) -> int:
    """multiturn_bench._cls_score."""
    import string

    def norm(s: str) -> str:
        for p in string.punctuation:
            s = s.replace(p, " ")
        return s.lower()

    return int(norm(gold) in norm(resp))


# ----------------------------------------------------------------------------- driver

class MTEvalWorkload:
    """Streams the plan through one agent per dialogue, under bgagent's Runner (its pace, policy and log)."""

    def __init__(self, runner: Any, a: Any, *, stop_exc: type, unload_exc: type, condition: str,
                 count_tokens: Callable[[str], int] | None = None, work_dir: Path | None = None):
        self.r, self.a = runner, a
        self.stop_exc, self.unload_exc = stop_exc, unload_exc
        self.condition = condition
        self.flags = condition_flags(condition)
        self.count_tokens = count_tokens
        self.work_dir = Path(work_dir or (str(a.out) + ".work"))
        self.tasks = [t for t in a.wl_tasks.split(",") if t]
        self.units: list[Unit] = []
        self.answered = 0
        self.unloads = 0
        self.go_mono = self.go_wall = 0.0
        self._checkers: dict[str, Any] = {}

    # --- the pace adapter --------------------------------------------------------------------
    def pace(self, tokens: int) -> None:
        try:
            self.r.pace(tokens)
        except self.stop_exc:
            raise WorkloadStop from None
        except self.unload_exc:
            raise WorkloadUnload from None

    # --- model and agent lifecycle (overridden in the offline tests) ---------------------------
    def load_weights(self) -> float:
        import mlx.core as mx
        from mlx.utils import tree_flatten

        from core.runtime.loading import DEFAULT_MODEL, load_model

        t = time.monotonic()
        self.r.model, self.r.tok = load_model(DEFAULT_MODEL, loader="download")
        mx.set_cache_limit(256 << 20)
        self.r.weight_gib = sum(x.nbytes for _, x in tree_flatten(self.r.model.parameters())) / 2**30
        self.r.unloaded = False
        return time.monotonic() - t

    def build_agent(self, unit: Unit, work: Path) -> tuple[Any, Any, Any]:
        """A fresh agent of the condition, as multiturn_bench._agent_for, over the shared weights."""
        from experiments.benchmarks.streaming_suite import SimClock, build_replay_agent

        clock = SimClock(start=1_764_406_800.0 + unit.index * 86_400)
        agent, screen, _ = build_replay_agent(work, clock=clock, with_llm=True, with_repl=self.flags["with_repl"],
                                              with_memory_tools=self.flags["with_memory_tools"],
                                              unbounded_kv=self.flags["unbounded_kv"], budget=self.a.budget,
                                              kv_mode="q8", memory_cap_mb=16.0, think_interval_s=1e9,
                                              llm=(self.r.model, self.r.tok))
        agent._pace = self.pace  # every stream the agent builds (its own, the condition's, sub-agents) takes this
        agent._ensure_llm_loaded()
        self.r.stream = agent._stream
        self.reapply_strategy()
        return agent, screen, clock

    def reapply_strategy(self) -> None:
        """A new stream starts at the agent's defaults (MLX cache cap 256 MB, full window). Give it what the policy's
        current strategy says, as Runner.enact would have done had the stream existed at the switch."""
        r = self.r
        if r.policy is None or r.strategy is None or not r.mode.startswith("adaptive"):
            return
        import mlx.core as mx

        from core.control.strategies import get_spec

        spec = get_spec(r.strategy)
        mx.set_cache_limit(spec.mlx_cache_limit_mb << 20)
        if spec.shrink_kv_to is not None and r.stream is not None:
            keep = min(self.a.budget, len(r.stream.sink) + spec.shrink_kv_to)
            for c in r.stream.windows:
                if c.size > keep:
                    c.size = keep
                    if c.offset > keep:
                        c.evict_for_space(0)
            r.shrunk = True

    def push_obs(self, agent: Any, screen: Any, clock: Any, item: Item) -> None:
        """Feeder.push without its flush: one observation per <= 950-char piece, 15 simulated seconds apart."""
        from experiments.benchmarks.streaming_suite import ReplayEvent

        for part in split_obs(item.text):
            screen.push(ReplayEvent(ts=clock() + 15.0, app=item.app, title=item.window, text=part))
            agent.tick(force_screen=True)

    def flush(self, agent: Any) -> None:
        from experiments.benchmarks.streaming_suite import flush_stream_inbox

        flush_stream_inbox(agent, min_pending=1)

    def ask(self, agent: Any, text: str, task: str) -> tuple[str, dict]:
        from experiments.benchmarks.streaming_suite.multiturn_bench import chat_turn

        mem = self.flags["with_memory_tools"]
        return chat_turn(agent, text, max_steps=4 if mem else 1, max_tokens=320 if task == "global-inst" else 60)

    def unload(self, agent: Any) -> None:
        import mlx.core as mx

        if agent is not None:
            agent._unload()  # saves the window (not for the growing react cache) and drops the agent's refs
            agent._llm = None
        self.r.model = self.r.tok = self.r.stream = None
        gc.collect()
        mx.clear_cache()
        self.r.unloaded, self.r.must_unload = True, False
        self.unloads += 1
        self.r.log(kind="unloaded")

    def reload(self, agent: Any) -> None:
        load_s = self.load_weights()
        how = "none"
        if agent is not None:
            agent._llm = (self.r.model, self.r.tok)
            # RecordingAgent replaces the base stream once per load; let it do so again for this load.
            agent._kv_only_stream_ready = False
            agent._extra_tools_ready = False
            agent._ensure_llm_loaded()  # restores the saved window (TinyJarvis stream; react starts empty)
            self.r.stream = agent._stream
            self.reapply_strategy()
            how = "lost" if self.flags["unbounded_kv"] else ("restored" if agent._stream.context > 0 else "fresh")
        self.r.step_started = None
        self.r.log(kind="reloaded", load_s=load_s, kv=how)

    def close_agent(self, agent: Any, work: Path) -> None:
        import mlx.core as mx

        try:
            agent.close()
        finally:
            self.r.stream = None
            gc.collect()
            mx.clear_cache()
            for p in (work / "state").glob("*.safetensors"):  # the dialogue's saved window: ~0.3 GB each
                p.unlink(missing_ok=True)

    def checker(self, unit: Unit):
        """MT-Eval's global-inst checker, when its deps are installed (else None: score_e10 rescores)."""
        if unit.key not in self._checkers:
            try:
                from experiments.benchmarks.streaming_suite.multiturn_bench import _global_inst_checker

                self._checkers[unit.key] = _global_inst_checker(unit.dialogue)
            except Exception:
                self._checkers[unit.key] = None
        return self._checkers[unit.key]

    # --- waiting -----------------------------------------------------------------------------
    def _check_end(self) -> None:
        if self.r.end is not None and time.monotonic() >= self.r.end:
            raise WorkloadStop

    def _tick_if_due(self) -> None:
        if self.r.policy is not None or self.r.mode == "naive":
            if time.monotonic() - self.r.last_tick >= 0.5:
                self.r.tick()

    def wait_until(self, t_mono: float, agent: Any) -> None:
        """Idle until the next item arrives. The policy keeps ticking (as the live agent's loop does), an unload it
        asks for is carried out, and the weights come back as soon as it allows."""
        while True:
            self._check_end()
            self._tick_if_due()
            if self.r.must_unload and not self.r.unloaded:
                self.unload(agent)
            if self.r.unloaded and self._may_reload():
                self.reload(agent)
            now = time.monotonic()
            if now >= t_mono:
                return
            time.sleep(min(0.2, t_mono - now))

    def _may_reload(self) -> bool:
        s = self.r.strategy
        return s is None or self.r.policy is None or s <= self.r.Strategy.ECO_CRUISE

    def ensure_loaded(self, agent: Any) -> None:
        """Before model work: if unloaded, wait (ticking) until the policy allows S1 or better, then reload."""
        while self.r.unloaded:
            self._check_end()
            if self._may_reload():
                self.reload(agent)
                return
            time.sleep(0.5)
            self.r.tick()

    def guarded(self, agent: Any, fn: Callable[[], Any], *, mark_before: bool = False) -> tuple[Any, int]:
        """Run model work; on an unload, roll back (questions only), unload, wait, reload and run it again."""
        retries = 0
        while True:
            self.ensure_loaded(agent)
            mark = agent._stream.mark() if mark_before else None
            self.r.step_started = None  # tool and file work between calls is not a model step
            try:
                return fn(), retries
            except WorkloadUnload:
                if mark is not None and agent._stream is not None:
                    agent._stream.rollback(mark)
                self.unload(agent)
                retries += 1

    # --- the run -----------------------------------------------------------------------------
    def plan(self) -> None:
        count = self.count_tokens or (lambda s: len(self.r.tok.encode(s)))
        dialogues = select_dialogues(load_dialogues(self.tasks), self.a.wl_dialogues, self.a.wl_seed)
        self.units = plan_mteval(dialogues, load_filler(), gap_tokens=self.a.wl_gap, count_tokens=count,
                                 span_s=self.a.wl_span)

    def warmup(self) -> None:
        """Compile kernels and calibrate the policy's solo token time on a throwaway agent of the condition."""
        if not self.units:
            return
        unit = self.units[0]
        work = self.work_dir / "_warmup"
        agent, screen, clock = self.build_agent(unit, work)
        try:
            for item in [it for it in unit.items if it.kind == "obs"][:4]:
                self.push_obs(agent, screen, clock, item)
                self.flush(agent)
            for _ in range(2):  # >= 32 single-token decode steps between them
                self.ask(agent, "Describe in three sentences what the user has been doing on screen.", "warmup")
        finally:
            self.close_agent(agent, work)
            shutil.rmtree(work, ignore_errors=True)

    def plan_record(self) -> dict:
        qs = [{"id": it.qid, "task": u.task, "dialogue": u.dialogue["id"], "turn": it.turn,
               "arrival_offset_s": round(it.offset_s, 3)} for u in self.units for it in u.items if it.qid]
        return {"kind": "workload_plan", "workload": self.a.workload, "agent_mode": self.a.mode,
                "condition": self.condition, "tasks": self.tasks, "dialogues": [u.key for u in self.units],
                "gap_tokens": self.a.wl_gap, "span_s": self.a.wl_span, "seed": self.a.wl_seed,
                "items": sum(len(u.items) for u in self.units),
                "est_tokens": sum(it.tokens for u in self.units for it in u.items), "questions": qs}

    def stream(self) -> None:
        """Measured part: every item at its arrival time, then idle until stop."""
        self.go_mono, self.go_wall = time.monotonic(), time.time()
        done = False
        try:
            for unit in self.units:
                self._run_unit(unit)
            done = True
            self.r.log(kind="workload_done", answered=self.answered, elapsed_s=round(time.monotonic() - self.go_mono, 3))
        except WorkloadStop:
            self.r.log(kind="workload_stopped", answered=self.answered,
                       elapsed_s=round(time.monotonic() - self.go_mono, 3))
        if done:  # the stream ended before "stop": idle until it comes
            while self.r.end is None or time.monotonic() < self.r.end:
                time.sleep(0.2)

    def _run_unit(self, unit: Unit) -> None:
        work = self.work_dir / unit.key
        self.ensure_loaded(None)
        # No model step runs here: the sink prefill happens before the stream gets its `pace`.
        agent, screen, clock = self.build_agent(unit, work)
        mem = self.flags["with_memory_tools"]
        try:
            for item in unit.items:
                self.wait_until(self.go_mono + item.offset_s, agent)
                if item.kind == "obs":
                    self.push_obs(agent, screen, clock, item)  # no model work: the screen and the inbox
                    self.guarded(agent, lambda: self.flush(agent))
                    continue
                infer = item.qid is not None
                text = (NOTE if (mem and infer and item.turn > 0) else "") + item.text
                self.guarded(agent, lambda: self.flush(agent))  # anything still waiting is not part of the answer
                start_wall = time.time()
                unloads0 = self.unloads
                try:
                    (resp, meta), retries = self.guarded(agent, lambda: self.ask(agent, text, unit.task), mark_before=True)
                except WorkloadStop:
                    if infer:
                        self.r.log(kind="question_stopped", id=item.qid, arrival_wall=self.go_wall + item.offset_s,
                                   start_wall=start_wall)
                    raise
                answer_wall = time.time()
                if not infer:
                    continue
                if unit.task == "cls":
                    score = cls_score(item.gold, resp)
                else:
                    chk = self.checker(unit)
                    score = int(bool(chk(resp))) if chk else None
                arrival = self.go_wall + item.offset_s
                self.answered += 1
                self.r.log(kind="question", id=item.qid, task=unit.task, dialogue=unit.dialogue["id"], turn=item.turn,
                           arrival_wall=arrival, start_wall=start_wall, answer_wall=answer_wall,
                           latency_s=round(answer_wall - arrival, 3), wait_s=round(start_wall - arrival, 3),
                           service_s=round(answer_wall - start_wall, 3), resp=resp[:2000], gold=item.gold,
                           score=score, retries=retries, unloads=self.unloads - unloads0,
                           strategy=None if self.r.strategy is None else int(self.r.strategy), meta=meta)
        finally:
            self.close_agent(agent, work)


def run_workload(runner: Any, *, stop_exc: type, unload_exc: type) -> None:
    """bgagent.Runner.run for --workload: load, plan, warm up, READY/go, stream the benchmark, summary."""
    import mlx.core as mx

    a = runner.a
    condition = a.condition
    if condition == "auto":
        condition = "react_unbounded" if runner.react else "full"
    if a.workload != "mteval":
        raise SystemExit(f"unknown workload {a.workload!r}")
    wl = MTEvalWorkload(runner, a, stop_exc=stop_exc, unload_exc=unload_exc, condition=condition)
    runner.stream = None
    load_s = wl.load_weights()
    wl.plan()
    # Warm-up without the policy, as bgagent's run(): compile kernels, calibrate solo token time (>= 32 steps).
    saved_duty, runner.duty = runner.duty, 1.0
    policy, runner.policy = runner.policy, None
    runner.calib_policy = policy
    mode, runner.mode = runner.mode, "warmup"
    wl.warmup()
    if policy is not None and runner.best_tok_ms is None and runner.tok_ms is not None:
        policy.calibrate_solo_token_ms(runner.tok_ms)
    runner.duty, runner.policy, runner.mode = saved_duty, policy, mode
    mx.synchronize()
    runner.log(kind="ready", load_s=load_s, kv="per_dialogue", context=0, best_tok_ms=runner.best_tok_ms,
               solo_token_ms=None if policy is None else policy.solo_token_ms, weight_gib=runner.weight_gib)
    runner.log(**wl.plan_record())
    print(f"READY {time.time()}", flush=True)
    runner.await_go()
    start = time.monotonic()
    try:
        wl.stream()
    finally:
        elapsed = time.monotonic() - start
        runner.log(kind="summary", mode=runner.mode, workload=a.workload, condition=condition, duration=elapsed,
                   tokens=runner.tokens, questions=wl.answered, unloads=wl.unloads, tok_s=runner.tokens / max(elapsed, 1e-9),
                   best_tok_ms=runner.best_tok_ms)
        shutil.rmtree(wl.work_dir, ignore_errors=True)
    print(f"DONE tokens={runner.tokens} questions={wl.answered}", flush=True)
