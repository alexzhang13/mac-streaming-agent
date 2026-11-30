"""A long run of the agent, to read afterwards: a simulated working day streamed through the real model.

The day is `experiments/agent/workday.py`: about 1,400 screen observations at full length, which is
some 365K tokens of observations and, with the agent's own turns, a stream in the 500K range. The
agent's window is 16K, so nearly all of the day is out of view when it is needed, and what the agent
can still say about it has to come from its memory folder.

The day is not played in real time and nothing is shown on the real screen. Each observation is
handed to the agent, the agent does whatever is due (reads it, takes a background turn, answers a
question), and only then does the simulated clock move on. So this shows what the model does when it
has the time to keep up. It does not show whether it would keep up.

In the day are moments where a notification would help (the user is stuck in a document, is looking
for something, is trying to remember something seen hours earlier, keeps hitting the same error),
and a lunch break where none should be sent. The agent is closed and started again during lunch.

Written to `experiments/agent/results/<time>-long/`:

    report.md      what happened at each moment, every notification, every answer, and the folder at the end
    trace.jsonl    every step, with the time of day in the simulated day
    progress.log   one line every 25 observations while it runs
    memory/        the memory folder as the agent left it

Run:    HF_HUB_OFFLINE=1 uv run python experiments/agent/long.py --tokens 60000
        --tokens N        the length of the stream to aim for; 500000 is the whole day
        --ignore-policy   the strategy is shown and not acted on (the run competes with the user's own work)
        --tiny            a tiny random model in place of the 4B: checks the plumbing only
        --dry             print the day and its size, load nothing
        --hud             show the debug HUD while it runs

One copy of the 4B (about 3.5 GB, more as the window fills). A guard stops the run on critical
memory pressure, heavy swap-out, or a footprint over 5.5 GB.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from core.agent import AgentEnvironment  # noqa: E402
from core.control import Strategy, get_spec  # noqa: E402
from core.env import Observation  # noqa: E402
from core.memory import MemoryFolder  # noqa: E402
from experiments.agent.live import MAX_USED_BEFORE_START_GIB, MODEL, Guard, WatchedAgent  # noqa: E402
from experiments.agent.workday import START_HOUR, Day, Event, workday  # noqa: E402
from experiments.benchmarks.run_benchmark import HUD_BIN  # noqa: E402

FULL_DAY_TOKENS = 480_000  # the stream at scale 1: about 365K of observations plus the agent's turns (an estimate until measured)
RUNAWAY = 5  # stop when the model has read this many times `--tokens`. A 60K day came to 100K, then to over 120K once each tick carried the notes.
IDLE_STEP_S = 30.0  # how often the agent looks at a screen that is not changing


class Clock:
    """The time of day in the simulated day."""

    def __init__(self, start: float):
        self.start = self.t = start

    def __call__(self) -> float:
        return self.t


class ScriptedScreen:
    """Stands where the screen observer does. Shows what the day says is on screen."""

    budget = SimpleNamespace(poll_interval_s=0.0)

    def __init__(self, clock: Clock):
        self.clock, self.next, self.last, self.shown_at = clock, None, None, 0.0

    def show(self, event: Event) -> None:
        self.next = event

    def observe(self, window_id=None) -> Observation | None:
        now = self.clock()
        if self.next is not None:
            self.last, self.next, self.shown_at = self.next, None, now
            return self._observation(self.last, now, self.last.idle, changed=True)
        if self.last is None:
            return None
        return self._observation(self.last, now, self.last.idle + now - self.shown_at, changed=False)

    def _observation(self, e: Event, now: float, idle: float, changed: bool) -> Observation:
        return Observation(
            ts=now, app_name=e.app, bundle_id=f"sim.{e.app.lower()}", window_id=1, window_title=e.title, scraper="scripted",
            extraction_method="scripted" if changed else "dhash_skip", context_key=f"{e.app}::{e.title}",
            text=e.text if changed else "", structured=dict(e.meta), idle_seconds=idle,
            is_deduped=not changed, dedup_reason=None if changed else "unchanged",
        )  # fmt: skip

    def set_budget(self, budget) -> None:
        pass

    def close(self) -> None:
        pass


class SimAgent(WatchedAgent):
    """The agent, with a record of every notification it tried to send and what was on screen then."""

    notes: list

    def _notify_tool(self, title: str, body: str, search_hint: str | None = None, quote: str | None = None) -> str:
        result = super()._notify_tool(title, body, search_hint, quote)
        self.notes.append({"at": self.clock() - self.clock.start, "title": title, "body": body, "search_hint": search_hint, "quote": quote, "sent": result == "Sent.", "result": result, "screen": self._last_obs_summary})
        return result


def timeline(day: Day):
    """The day in order: observations, the questions, the restart, and a look at the screen every 30 s when nothing changes."""
    marks = [(e.at, 1, "event", e) for e in day.events] + [(q.at, 2, "question", q) for q in day.questions] + [(day.restart_at, 0, "restart", None)]
    marks.sort(key=lambda mark: mark[:2])
    out, last = [], 0.0
    for at, _, kind, item in marks:
        t = last + IDLE_STEP_S
        while t < at - IDLE_STEP_S / 2:
            out.append((t, "idle", None))
            t += IDLE_STEP_S
        out.append((at, kind, item))
        last = at
    return out


def hhmm(seconds: float) -> str:
    minutes = START_HOUR * 60 + int(seconds // 60)
    return f"{minutes // 60}:{minutes % 60:02d}"


class Run:
    def __init__(self, args):
        self.args = args
        self.day = workday(args.tokens / FULL_DAY_TOKENS, args.seed)
        self.out = REPO / "experiments" / "agent" / "results" / (time.strftime("%Y%m%d-%H%M%S") + "-long")
        self.state, self.memory = self.out / "state", MemoryFolder(self.out / "memory")
        today = datetime.datetime.combine(datetime.date.today(), datetime.time(START_HOUR))
        self.clock = Clock(today.timestamp())
        self.screen = ScriptedScreen(self.clock)
        self.samples: list = []
        self.notes: list = []
        self.answers: list = []
        self.restart: dict = {}
        self.llm = None
        self.streamed = self.seen = self.observations = 0
        self.waited_s = 0.0
        self.stopped = "the day ended"
        if args.tiny:
            from tests.tiny import tiny_llm

            self.llm = tiny_llm()

    def agent(self) -> SimAgent:
        agent = SimAgent(
            self.env, debug=True, with_llm=True, model_repo="test/tiny" if self.args.tiny else MODEL, llm=self.llm,
            hud_state_path=self.state / "hud_state.json", state_dir=self.state, clock=self.clock,
            enforce_policy=not self.args.ignore_policy,
        )  # fmt: skip
        agent.samples, agent.notes = self.samples, self.notes
        agent._ensure_llm_loaded()
        self.seen = agent._stream.fed
        return agent

    def count(self, agent) -> None:
        if agent._stream is not None:
            self.streamed += max(0, agent._stream.fed - self.seen)
            self.seen = agent._stream.fed

    def advance(self, agent) -> None:
        """The agent looks at the screen and does whatever is due. The simulated day waits for it."""
        agent.tick(force_screen=True)
        waiting = time.monotonic()
        while get_spec(agent._strategy).duty_cycle <= 0.0:  # paused or unloaded by the policy
            time.sleep(agent.sensor_interval_s)
            agent.tick()
        self.waited_s += time.monotonic() - waiting
        if not agent._model_loaded:
            agent.work()  # loads it again, with its view
            self.seen = agent._stream.fed if agent._stream is not None else self.seen
        agent.work()
        self.count(agent)

    def run(self) -> None:
        hud = None
        if self.args.hud and HUD_BIN.exists():
            hud = subprocess.Popen([str(HUD_BIN), "--debug", "--state", str(self.state / "hud_state.json")])
        self.env = AgentEnvironment(screen=self.screen, memory=self.memory, persist_history=False)
        agent, self.started = None, time.monotonic()
        try:
            used = self.env.sensors.sample().mem_used_gib
            if used > MAX_USED_BEFORE_START_GIB and not self.args.tiny:
                raise Guard(f"{used:.1f} GiB already in use; a loaded agent needs about 3.5 GB more")
            agent = self.agent()
            for at, kind, item in timeline(self.day):
                self.clock.t = self.clock.start + at
                if kind == "restart":
                    agent = self.restart_agent(agent)
                    continue
                if kind == "question":
                    self.ask(agent, item)
                    continue
                if kind == "event":
                    self.screen.show(item)
                    self.observations += 1
                self.advance(agent)
                if kind == "event" and self.observations % 25 == 0:
                    self.progress(at)
                if self.streamed >= self.args.tokens * RUNAWAY:
                    self.stopped = f"the stream passed {self.args.tokens * RUNAWAY:,} tokens before the day ended"
                    break
        except Guard as trip:
            self.stopped = f"the safety guard stopped it: {trip}"
        except KeyboardInterrupt:
            self.stopped = "interrupted"
        finally:
            if agent is not None:
                self.count(agent)
                agent.close()
            self.env.close()
            if hud is not None:
                hud.terminate()
            self.report()

    def restart_agent(self, agent) -> SimAgent:
        """Close the agent and start it again: the same folder, and the view saved in the KV file."""
        self.count(agent)
        context = agent._stream.context if agent._stream is not None else 0
        agent.close()
        saved = next((e for e in reversed(agent.events) if e["kind"] == "saved"), {})
        agent = self.agent()
        loaded = next(e for e in agent.events if e["kind"] == "loaded")
        self.restart = {"at": hhmm(self.day.restart_at), "context_before": context, "context_after": loaded["context"], "stream": loaded["stream"], "load_s": loaded["seconds"], "file_mb": saved.get("mb"), "save_s": saved.get("seconds")}
        return agent

    def ask(self, agent, question) -> None:
        before = len(agent.events)
        answer = agent.query(question.text)
        self.count(agent)
        used = [e["name"] for e in list(agent.events)[before:] if e["kind"] == "tool"]
        right = bool(re.search(question.expect, answer, re.IGNORECASE)) if question.expect else None
        self.answers.append({"at": question.at, "question": question.text, "answer": answer, "tools": used, "expect": question.expect, "matched": right})

    def progress(self, at: float) -> None:
        real = time.monotonic() - self.started
        sent = sum(1 for n in self.notes if n["sent"])
        line = f"{time.strftime('%H:%M:%S')}  day {hhmm(at)}  {self.observations}/{len(self.day.events)} observations  {self.streamed:,} tokens  {sent} notifications  {real / 60:.1f} min real, {self.waited_s / 60:.1f} of them waiting on the policy"
        with (self.out / "progress.log").open("a") as file:
            file.write(line + "\n")
        print(f"\n=== {line}\n", file=sys.stderr, flush=True)

    # ---- the report ----

    def report(self) -> None:
        trace_path = self.state / "trace.jsonl"
        trace = [json.loads(line) for line in trace_path.read_text().splitlines()] if trace_path.exists() else []
        if trace_path.exists():
            shutil.copy(trace_path, self.out / "trace.jsonl")
        kinds = Counter(e["kind"] for e in trace)
        tools = [e for e in trace if e["kind"] == "tool"]
        errors = [t for t in tools if re.match(r"(There is no tool|\w+Error:)", t["result"])]
        sent = [n for n in self.notes if n["sent"]]
        reasons = {"you already told": "a repeat of one sent today", "a notification went out": "too soon after the last one", "the user asked": "sent while answering a question"}
        refused = Counter(next((why for start, why in reasons.items() if start in n["result"]), "no quote from the log for something said to be remembered") for n in self.notes if not n["sent"])
        real = time.monotonic() - self.started
        speeds = [s for *_, s in self.samples if s]
        chosen = [s for _, s, *_ in self.samples]
        share = ", ".join(f"{s.short_code} {100 * chosen.count(s) // max(1, len(chosen))}%" for s in Strategy if s in chosen)
        saves = [e for e in trace if e["kind"] == "saved"]

        by_hour: dict = {}  # what the agent did in each hour of the day, to see whether it changes as the day goes on
        for e in trace:
            what = {"tick": "turns", "journal": "journal lines"}.get(e["kind"]) or (e["kind"] == "tool" and e["name"])
            if what and e.get("sim"):
                hour = by_hour.setdefault(e["sim"][:2] + ":00", Counter())
                hour[what] += 1
                if what == "write":
                    hour["write " + e["args"].get("path", "?").split("/")[0]] += 1

        moments = []
        for m in self.day.moments:
            inside = [n for n in sent if m.start <= n["at"] <= m.end]
            for n in inside:
                n["moment"] = m.name
            hits = [n for n in inside if m.expect and re.search(m.expect, f"{n['title']} {n['body']} {n['search_hint'] or ''} {n.get('quote') or ''}", re.IGNORECASE)]
            reached = any(e.at >= m.start for e in self.day.events[: self.observations])
            if not reached:
                verdict = "not reached"
            elif not m.expect:
                verdict = "false alarm" if inside else "quiet, as it should be"
            else:
                verdict = "matched" if hits else "notified, off the pattern" if inside else "silent"
            moments.append({"kind": m.kind, "name": m.name, "what": m.what, "from": hhmm(m.start), "to": hhmm(m.end), "expect": m.expect, "verdict": verdict, "notifications": inside})

        summary = {
            "model": "tiny random model" if self.args.tiny else MODEL,
            "args": vars(self.args),
            "stopped": self.stopped,
            "real_minutes": round(real / 60, 1),
            "waiting_on_policy_minutes": round(self.waited_s / 60, 1),
            "day": f"{hhmm(0)} to {hhmm(self.clock.t - self.clock.start)}",
            "observations": self.observations,
            "tokens_streamed": self.streamed,
            "background_turns": kinds["tick"],
            "turns_that_used_all_rounds": sum(1 for e in trace if e["kind"] == "stopped" and "steps" in e.get("why", "")),
            "tool_calls": dict(Counter(t["name"] for t in tools)),
            "tool_errors": len(errors),
            "subagent_calls": kinds["subagent"],
            "journal_lines": kinds["journal"],
            "by_hour": by_hour,
            "notifications_sent": len(sent),
            "notifications_refused": len(self.notes) - len(sent),
            "refused_because": dict(refused),
            "trims": kinds["trimmed"],
            "strategy_time": share,
            "peak_footprint_mb": round(max((f for _, _, f, *_ in self.samples), default=0.0)),
            "peak_mem_used_gib": round(max((u for _, _, _, u, _ in self.samples), default=0.0), 2),
            "median_tok_s": round(statistics.median(speeds), 1) if speeds else None,
            "kv_saves": [{"context": e["context"], "mb": e["mb"], "seconds": e["seconds"]} for e in saves],
            "restart": self.restart,
            "moments": moments,
            "notifications": self.notes,
            "answers": self.answers,
            "memory_folder_bytes": self.memory.size(),
        }
        (self.out / "summary.json").write_text(json.dumps(summary, indent=2, default=str, ensure_ascii=False))

        def quote(text: str, limit: int = 1200) -> str:
            text = text.strip() or "(empty)"
            return "\n".join("> " + line for line in (text[:limit] + (" …" if len(text) > limit else "")).splitlines())

        lines = [
            "# Long run of the agent over a simulated day",
            "",
            f"- Model: {summary['model']}. Command: `{' '.join(sys.argv)}`",
            f"- The run ended because {self.stopped}.",
            f"- Simulated day {summary['day']}; {self.observations} of {len(self.day.events)} observations; {self.streamed:,} tokens through the 16K window.",
            f"- Real time {summary['real_minutes']} min, {summary['waiting_on_policy_minutes']} of them waiting because the policy had stopped the agent. Strategy share of samples{' (shown, not acted on)' if self.args.ignore_policy else ''}: {share or 'none'}.",
            f"- {kinds['tick']} background turns ({summary['turns_that_used_all_rounds']} used all six rounds), {len(tools)} tool calls {summary['tool_calls']}, {len(errors)} returned an error, {kinds['subagent']} sub-agent calls. {kinds['journal']} journal lines.",
            f"- {len(sent)} notifications sent, {len(self.notes) - len(sent)} refused: {dict(refused) or 'none'}. The window was trimmed {kinds['trimmed']} times.",
            f"- Peak footprint {summary['peak_footprint_mb']} MB, peak memory used {summary['peak_mem_used_gib']} GiB, median {summary['median_tok_s']} tokens/s while writing.",
            f"- KV saves: {[(e['context'], e['mb'], e['seconds']) for e in summary['kv_saves']] or 'none'} (tokens, MB, seconds).",
            f"- Restart at {self.restart.get('at')}: {self.restart or 'not reached'}",
            "",
            "## The moments",
            "",
            "The verdict is a pattern match on the notification text. Read the text.",
            "",
        ]
        for m in moments:
            lines += [f"### {m['from']} to {m['to']}: {m['kind']}, {m['name']}: **{m['verdict']}**", "", m["what"], ""]
            if m["expect"]:
                lines += [f"A helpful notification would match `{m['expect']}`.", ""]
            for n in m["notifications"]:
                lines += [f"Sent at {hhmm(n['at'])}: **{n['title']}**", quote(n["body"] + (f"\nSuggested search: {n['search_hint']}" if n["search_hint"] else "")), ""]
        columns = ["turns", "journal lines", "write now.md", "write topics", "search", "python", "notify"]
        lines += ["## By hour", "", "| Hour | " + " | ".join(columns) + " |", "| --- |" + " --- |" * len(columns)]
        lines += [f"| {hour} | " + " | ".join(str(counts[c]) for c in columns) + " |" for hour, counts in sorted(by_hour.items())]
        lines += ["", "## Every notification, in order", ""]
        for n in self.notes:
            where = f"during '{n['moment']}'" if n.get("moment") else "outside every moment"
            status = "sent" if n["sent"] else f"refused ({n['result']})"
            lines += [f"**{hhmm(n['at'])}, {status}, {where}.** On screen: {n['screen']}. Title: {n['title']}", quote(n["body"] + (f"\nQuote: {n['quote']}" if n.get("quote") else "") + (f"\nSuggested search: {n['search_hint']}" if n["search_hint"] else "")), ""]
        lines += ["## Questions", ""]
        for a in self.answers:
            verdict = {True: "matched", False: "did not match", None: "not scored"}[a["matched"]]
            lines += [f"**{hhmm(a['at'])}: {a['question']}** ({verdict} `{a['expect']}`; tools: {a['tools'] or 'none'})", quote(a["answer"]), ""]
        lines += ["## The memory folder at the end", "", "```", self.memory.listing(""), "```", ""]
        for path in sorted(self.memory.root.rglob("*.md")):
            relative = path.relative_to(self.memory.root)
            if relative.parts[0] in ("log", "sent") or relative.name == "README.md":
                continue
            text = path.read_text(errors="replace")
            shown = text if len(text) <= 3000 else text[:1500] + "\n\n[...]\n\n" + text[-1500:]
            lines += [f"### `{relative}` ({len(text):,} characters)", "", "```", shown.strip(), "```", ""]
        if errors:
            lines += ["## Tool calls that returned an error", ""] + [f"- {e.get('sim', '')} `{e['name']}`: {e['result'][:200]}" for e in errors[:40]] + [""]
        (self.out / "report.md").write_text("\n".join(lines))
        (self.state / "kv.safetensors").unlink(missing_ok=True)  # up to 0.6 GB, and of no use once the run is over
        print(f"\n{'=' * 78}\n" + "\n".join(lines[2:11]), file=sys.stderr)
        for m in moments:
            print(f"  {m['from']}  {m['kind']:9s} {m['name']:36s} {m['verdict']}", file=sys.stderr)
        print(f"\nreport: {self.out / 'report.md'}", file=sys.stderr)


def describe(day: Day) -> None:
    apps = Counter(e.app for e in day.events)
    print(f"{len(day.events)} observations over {day.length / 3600:.1f} h of the day, {sum(len(e.text) for e in day.events) / 1e6:.2f} MB of screen text")
    print("by app:", ", ".join(f"{app} {n}" for app, n in apps.most_common()))
    for m in day.moments:
        print(f"  {hhmm(m.start)} to {hhmm(m.end)}  {m.kind:9s} {m.name}")
    for q in day.questions:
        print(f"  {hhmm(q.at)}  asked: {q.text}")
    print(f"  {hhmm(day.restart_at)}  restart")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tokens", type=int, default=60_000, help="length of the stream to aim for; 500000 is the whole day")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tiny", action="store_true", help="tiny random model: checks the plumbing only")
    parser.add_argument("--ignore-policy", action="store_true", help="show the strategy but do not act on it")
    parser.add_argument("--hud", action="store_true", help="launch the debug HUD")
    parser.add_argument("--dry", action="store_true", help="print the day and stop")
    args = parser.parse_args()
    if args.dry:
        describe(workday(args.tokens / FULL_DAY_TOKENS, args.seed))
        return 0
    Run(args).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
