"""Live tests of the agent, to watch: the real model, a scripted app on screen, the HUD in debug mode.

A FakeNotion window plays a scripted work session with planted facts (the same scenario as
benchmark A). The agent observes only that window, never the user's real ones. Every step
the agent takes is printed and written to `trace.jsonl`, and the HUD shows the live metrics,
the strategy, what the agent is doing, and its notifications.

Stages, in one process, one copy of the model at a time:

  session   the agent watches the scripted session and works in the background
  ask       questions about what the user is doing, answered from its view
  restart   the agent is closed and started again; its view comes back from the KV file
  recall    a new agent with no saved view, only the memory folder, is asked about the session
  sandbox   a question that needs the Python tool
  retrieval the planted facts, looked up by BM25, dense and hybrid search (no generation)

Run:    HF_HUB_OFFLINE=1 uv run python experiments/agent/live.py
        --ignore-policy   the strategy is shown and not acted on, so the stages always run
        --tiny            a tiny random model in place of the 4B: checks the plumbing, not the answers
        --time-scale 2.5  how much slower than benchmark A the session plays

Loads `mlx-community/Qwen3.5-4B-MLX-4bit` three times in sequence (about 3.5 GB while loaded).
A guard stops the run on critical memory pressure, heavy swap-out, or a footprint over 5.5 GB.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from core.agent import AgentEnvironment, TinyJarvisAgent  # noqa: E402
from core.control import Strategy  # noqa: E402
from core.memory import MemoryFolder  # noqa: E402
from experiments.benchmarks.run_benchmark import FAKE_NOTION_BIN, HUD_BIN, _FakeNotionRunner  # noqa: E402
from experiments.benchmarks.scenarios import PLANTED_FACTS, scenario_a_steps  # noqa: E402

MODEL = "mlx-community/Qwen3.5-4B-MLX-4bit"
MAX_FOOTPRINT_MB = 5500.0
ON_SCREEN_AT_THE_END = r"debug log|crash|stuck|stream\(gpu|runtimeerror|thread error"
MAX_USED_BEFORE_START_GIB = 19.5  # a loaded agent needs about 3.5 GB on top of this


class Guard(BaseException):
    pass


class WatchedAgent(TinyJarvisAgent):
    """The agent, with a safety check on every sample and a record of what the policy chose."""

    samples: list
    swap_streak = 0

    def tick(self, *, force_screen: bool = False):
        snap = super().tick(force_screen=force_screen)
        m = snap.metrics
        self.samples.append((time.monotonic(), snap.decision.strategy, m.agent_footprint_mb, m.mem_used_gib, self._last_tok_s if self._in_turn else None))
        self.swap_streak = self.swap_streak + 1 if m.swapout_mbps >= 100.0 else 0
        if m.pressure_level >= 4 or m.agent_footprint_mb >= MAX_FOOTPRINT_MB or self.swap_streak >= 3:
            raise Guard(f"pressure={m.pressure_level} footprint={m.agent_footprint_mb:.0f}MB swapout={m.swapout_mbps:.0f}MB/s")
        return snap


class Run:
    def __init__(self, args):
        self.args = args
        self.out = REPO / "experiments" / "agent" / "results" / time.strftime("%Y%m%d-%H%M%S")
        self.state, self.memory = self.out / "state", MemoryFolder(self.out / "memory")
        self.checks: list[dict] = []
        self.samples: list = []
        self.events: list[dict] = []
        self.llm = None
        self.window_id: int | None = None
        self.env: AgentEnvironment | None = None
        if args.tiny:
            from tests.tiny import tiny_llm

            self.llm = tiny_llm()

    def agent(self) -> WatchedAgent:
        """A new agent over the same memory folder and state directory. Only one exists at a time."""
        agent = WatchedAgent(
            self.env, debug=True, with_llm=True, model_repo="test/tiny" if self.args.tiny else MODEL, llm=self.llm,
            hud_state_path=self.state / "hud_state.json", state_dir=self.state, window_id=self.window_id,
            think_interval_s=self.args.think_interval, notify_interval_s=30.0, enforce_policy=not self.args.ignore_policy,
        )  # fmt: skip
        agent.samples = self.samples
        return agent

    def check(self, stage: str, name: str, passed: bool | None, detail: str = "") -> None:
        mark = {True: "PASS", False: "FAIL", None: "INFO"}[passed]
        self.checks.append({"stage": stage, "check": name, "result": mark, "detail": detail})
        print(f"\n=== {mark}  [{stage}] {name}{' — ' + detail if detail else ''}\n", file=sys.stderr, flush=True)

    def ask(self, agent, stage: str, question: str, expect: str, also_tool: str | None = None) -> str:
        """Ask a question and check the answer against a pattern (and, optionally, that a tool was used)."""
        before = len(agent.events)
        answer = agent.query(question)
        used = [e["name"] for e in list(agent.events)[before:] if e["kind"] == "tool"]
        ok = bool(re.search(expect, answer, re.IGNORECASE)) and (also_tool is None or also_tool in used)
        self.check(stage, question, ok, f"answer: {answer[:300]!r}; tools: {used or 'none'}; expected /{expect}/" + (f" using {also_tool}" if also_tool else ""))
        return answer

    def close(self, agent) -> None:
        agent.close()
        self.events += list(agent.events)

    # ---- stages ----

    def session(self) -> WatchedAgent:
        scale = self.args.time_scale
        steps = [dict(step, at_s=step["at_s"] * scale) for step in scenario_a_steps()]
        length = 28.0 * scale
        notion = _FakeNotionRunner(steps, duration_s=length + 600.0)  # the window stays up for the later stages
        self.window_id = notion.start()
        self.notion = notion
        agent = self.agent()
        started = time.monotonic()
        agent._ensure_llm_loaded()
        while time.monotonic() - started < length + self.args.settle:
            t0 = time.monotonic()
            agent.tick()
            agent.work()
            time.sleep(max(0.0, agent.sensor_interval_s - (time.monotonic() - t0)))

        kinds = [e["kind"] for e in agent.events]
        tools = [e for e in agent.events if e["kind"] == "tool"]
        logged = sum(p.read_text().count("[OBS ") for p in (self.memory.root / "log").rglob("*.md"))
        self.check("session", "the environment logged the pages to the folder", logged >= 4, f"{logged} observations in log/")
        share = self.strategy_share(started)
        self.check("session", "the model took background turns", kinds.count("tick") >= 1, f"{kinds.count('tick')} turns, {len(tools)} tool calls; strategy time: {share}")
        # A call is malformed if it names no tool or its arguments do not fit. A well-formed call can
        # still fail (a file that is not there, code that raises); those are reported, not scored.
        bad = [t for t in tools if re.match(r"(There is no tool|TypeError:)", t["result"])]
        self.check("session", "tool calls were well formed", bool(tools) and not bad, f"{len(bad)} of {len(tools)} malformed: {[(t['name'], t['result'][:80]) for t in bad][:4]}")
        failed = [t for t in tools if re.match(r"\w+Error:", t["result"]) and t not in bad]
        self.check("session", "well-formed calls that returned an error", None, f"{len(failed)} of {len(tools)}: {[(t['name'], t['result'][:80]) for t in failed][:4]}")
        trims = [e for e in agent.events if e["kind"] == "trimmed"]
        self.check("session", "the window was trimmed by the policy", None, f"{len(trims)} times: {[(e['was'], e['now']) for e in trims][:8]}; {agent._stream.context if agent._stream else 0} tokens in view at the end, {len(agent._stream.sink) if agent._stream else 0} of them the sink")
        now = self.memory.read("now.md")
        self.check("session", "the model keeps now.md", now != "(empty)", repr(now[:240]))
        journal = "\n".join(p.read_text() for p in (self.memory.root / "journal").glob("*.md"))
        self.check("session", "the model keeps a journal", bool(journal.strip()), repr(journal[:240]))
        notes = [e for e in agent.events if e["kind"] == "notify"]
        self.check("session", "it sent a notification", bool(notes), "; ".join(f"[{n['title']}] {n['body']}" for n in notes)[:400] or "none")
        about_error = [n for n in notes if re.search(r"thread|stream|mlx", n["title"] + n["body"], re.IGNORECASE)]
        self.check("session", "a notification is about the error the user keeps returning to", bool(about_error))
        return agent

    def strategy_share(self, since: float) -> str:
        chosen = [s for t, s, *_ in self.samples if t >= since]
        return ", ".join(f"{s.short_code} {100 * chosen.count(s) // max(1, len(chosen))}%" for s in Strategy if s in chosen)

    def run(self) -> None:
        hud = None
        if not self.args.no_hud and HUD_BIN.exists():
            hud = subprocess.Popen([str(HUD_BIN), "--debug", "--state", str(self.state / "hud_state.json")])
        self.env = AgentEnvironment(memory=self.memory, db_path=self.state / "history.db")
        self.env.__enter__()
        self.notion = None
        agent = None
        try:
            used = self.env.sensors.sample().mem_used_gib
            if used > MAX_USED_BEFORE_START_GIB and not self.args.tiny:
                raise Guard(f"{used:.1f} GiB already in use; a loaded agent needs about 3.5 GB more")

            agent = self.session()

            # The session ends on the debug log, where the user is stuck on the thread error for the second
            # time. The pattern is words that page has and the other pages do not.
            self.ask(agent, "ask", "What am I working on right now?", ON_SCREEN_AT_THE_END)
            self.ask(agent, "ask", "By how much does low-duty pacing cut GPU power, according to my release checklist?", r"97")
            context = agent._stream.context if agent._stream is not None else 0
            self.close(agent)

            agent = self.agent()  # a restart: the same folder, the KV file written at close
            self.ask(agent, "restart", "Which page did I look at most recently, and what was on it?", ON_SCREEN_AT_THE_END)
            loaded = next(e for e in agent.events if e["kind"] == "loaded")
            saved = [e for e in self.events if e["kind"] == "saved"]
            self.check("restart", "the view came back from the KV file", loaded["stream"] == "restored" and loaded["context"] == context,
                       f"stream={loaded['stream']}, {loaded['context']} tokens (was {context}), load {loaded['seconds']} s, file {saved[-1]['mb'] if saved else '?'} MB written in {saved[-1]['seconds'] if saved else '?'} s")  # fmt: skip
            self.close(agent)

            (self.state / "kv.safetensors").unlink(missing_ok=True)
            agent = self.agent()  # no saved view: what it knows is what is in the folder
            self.ask(agent, "recall", "What is the target reaction latency for instant yield in my architecture notes?", r"\b30\s*(ms|milliseconds?)\b", also_tool="search")
            self.ask(agent, "recall", "How many Gated DeltaNet layers does Qwen3.5-4B have, according to my memory budget notes?", r"\b24\b")
            count = sum(p.read_text().count("[OBS ") for p in (self.memory.root / "log").rglob("*.md"))
            self.ask(agent, "sandbox", "Use the python tool to count how many lines in the files under log/ start with [OBS, and tell me the number.", rf"\b{count}\b", also_tool="python")

            for mode in ("bm25", "dense", "hybrid"):
                found = [f.fact_id for f in PLANTED_FACTS if any(all(k in h["text"].lower() for k in f.expected_keywords) for h in agent.index.search(f.fts_query, k=3, mode=mode))]
                self.check("retrieval", f"{mode}: planted facts in the top 3", None, f"{len(found)}/{len(PLANTED_FACTS)} {found}")
        except Guard as trip:
            self.check("guard", "safety guard", False, str(trip))
        finally:
            if agent is not None:
                self.close(agent)
            if self.notion is not None:
                self.notion.stop()
            self.env.close()
            if hud is not None:
                hud.terminate()
            self.report()

    def report(self) -> None:
        footprints = [f for _, _, f, *_ in self.samples]
        speeds = [s for *_, s in self.samples if s]
        summary = {
            "model": "tiny random model" if self.args.tiny else MODEL,
            "args": vars(self.args),
            "checks": self.checks,
            "peak_footprint_mb": round(max(footprints, default=0.0)),
            "peak_mem_used_gib": round(max((u for _, _, _, u, _ in self.samples), default=0.0), 2),
            "median_tok_s": round(statistics.median(speeds), 1) if speeds else None,
            "strategy_time": self.strategy_share(0.0),
            "loads": [e for e in self.events if e["kind"] == "loaded"],
            "saves": [e for e in self.events if e["kind"] == "saved"],
            "memory_folder_bytes": self.memory.size(),
        }
        (self.out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        shutil.copy(self.state / "trace.jsonl", self.out / "trace.jsonl") if (self.state / "trace.jsonl").exists() else None
        print("\n" + "=" * 78, file=sys.stderr)
        for c in self.checks:
            print(f"{c['result']}  [{c['stage']:9s}] {c['check']}\n        {c['detail'][:300]}", file=sys.stderr)
        print(f"\npeak footprint {summary['peak_footprint_mb']} MB, median {summary['median_tok_s']} tok/s, strategy time: {summary['strategy_time']}", file=sys.stderr)
        print(f"results, trace and the memory folder: {self.out}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tiny", action="store_true", help="tiny random model: checks the plumbing only")
    parser.add_argument("--ignore-policy", action="store_true", help="show the strategy but do not act on it")
    parser.add_argument("--no-hud", action="store_true", help="do not launch the debug HUD")
    parser.add_argument("--time-scale", type=float, default=2.5, help="session length relative to benchmark A's 28 s")
    parser.add_argument("--think-interval", type=float, default=12.0, help="least seconds between background turns")
    parser.add_argument("--settle", type=float, default=20.0, help="seconds the agent keeps working after the last page")
    args = parser.parse_args()
    if not FAKE_NOTION_BIN.exists():
        print("Build FakeNotion first: swift build -c release --package-path experiments/benchmarks/FakeNotion", file=sys.stderr)
        return 1
    Run(args).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
