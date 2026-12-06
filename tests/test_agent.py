"""The agent loop end to end, without the 4B.

Everything here is the real thing (stream, KV cache, chat template, tools, sandbox, memory
folder, index, HUD file) except three stand-ins: a tiny random model (conftest.py), whose
"generated" tokens are taken from a script; a screen that returns scripted observations;
and a policy that returns the strategy the test sets.
"""

import json
import re
import time
from collections import deque
from types import SimpleNamespace

import mlx.core as mx
import pytest

from core.agent import AgentEnvironment, TinyJarvisAgent
from core.agent.tools import parse_calls, spoken
from core.control import Strategy
from core.control.policy import NormalizedPressure, PolicyDecision
from core.env import Observation
from core.memory import MemoryFolder


def call(name, **parameters):
    """A tool call written the way the model writes one."""
    body = "".join(f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in parameters.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


class Screen:
    budget = SimpleNamespace(poll_interval_s=0.0)

    def __init__(self):
        self.pages = deque()

    def show(self, title, text):
        self.pages.append(Observation(
            ts=time.time(), app_name="FakeNotion", bundle_id="test.fakenotion", window_id=7, window_title=title,
            scraper="test", extraction_method="vision_ocr:fast", context_key=f"FakeNotion::{title}", text=text,
        ))  # fmt: skip

    def observe(self, window_id=None):
        return self.pages.popleft() if self.pages else None

    def set_budget(self, budget):
        pass

    def close(self):
        pass


class Policy:
    """Returns `strategy`. `while_writing` (if set) is called with the number of the sample, counted
    from when the model starts writing a reply, and can change the strategy or anything else."""

    strategy, while_writing, agent, samples = Strategy.FULL_BURST, None, None, 0
    solo_token_ms = 16.0

    def __init__(self):
        self.token_ms = []  # what each sample was told about the agent's own token time

    def evaluate(self, metrics, recent_token_ms=None, **_):
        self.token_ms.append(recent_token_ms)
        if self.while_writing and self.agent._activity.endswith("writing"):
            self.samples += 1
            self.while_writing(self.samples)
        return PolicyDecision(self.strategy, "scripted", NormalizedPressure())

    def calibrate_solo_token_ms(self, ms):
        pass


class Scripted(TinyJarvisAgent):
    """The agent, with each reply's tokens taken from `script` in place of sampling."""

    script: deque

    def _ensure_llm_loaded(self):
        if self._model_loaded:
            return
        super()._ensure_llm_loaded()
        tokenizer, stream, queue = self._tokenizer, self._stream, []
        end, respond = next(iter(tokenizer.eos_token_ids)), stream.respond

        def sampler(logprobs):
            return mx.array([queue.pop(0)])

        def scripted_respond(max_tokens):
            reply = self.script.popleft() if self.script else "IDLE"
            queue[:] = tokenizer.encode(reply, add_special_tokens=False) + [end]
            return respond(max_tokens)

        stream.sampler, stream.respond = sampler, scripted_respond

    def history(self):
        return self._tokenizer.decode(self._stream.tokens[len(self._stream.sink) :])

    def kinds(self):
        return [event["kind"] for event in self.events]


@pytest.fixture
def make(tiny_llm, tmp_path):
    made = []

    def make(script=(), **options):
        screen, policy = Screen(), Policy()
        memory = MemoryFolder(tmp_path / "memory")
        env = AgentEnvironment(screen=screen, policy=policy, memory=memory, persist_history=False)
        options = dict(debug=True, with_llm=True, llm=tiny_llm, model_repo="test/tiny", sensor_interval_s=0.005, enforce_policy=True, chatty=False) | options
        agent = Scripted(env, hud_state_path=tmp_path / "state" / "hud_state.json", **options)
        agent.script, policy.agent = deque(script), agent
        made.append((agent, env))
        return agent, screen, policy

    yield make
    for agent, env in made:
        agent.close()
        env.close()


def test_tool_calls_are_parsed_from_the_templates_format():
    reply = "I will note this.\n\n" + call("write", path="now.md", text="line one\nline two") + "\n" + call("search", query="mlx")
    assert parse_calls(reply) == [("write", {"path": "now.md", "text": "line one\nline two"}), ("search", {"query": "mlx"})]
    assert spoken(reply) == "I will note this."
    assert parse_calls("<tool_call>\n<function=notify>\n<parameter=title>\nHi\n</parameter>\n") == [("notify", {"title": "Hi"})]
    assert parse_calls("IDLE") == [] and spoken("IDLE") == "IDLE"


def test_an_observation_reaches_the_log_and_the_model_which_keeps_notes_and_notifies(make, tmp_path):
    agent, screen, _ = make([
        call("write", path="now.md", text="Debugging an MLX thread error in FakeNotion.")
        + "\n" + call("notify", title="MLX thread error", body="MLX streams belong to one thread.", search_hint="mlx stream thread"),
        "IDLE",
        call("notify", title="Again", body="Too soon."),
    ])  # fmt: skip
    assert agent.budget == 16384
    screen.show("Debug Log — MLX Crash", "RuntimeError: There is no Stream(gpu, 1) in current thread.")
    agent.tick()
    agent.work()  # loads the model
    agent.work()  # feeds the observation and takes a background turn

    memory = agent.memory
    logs = list((memory.root / "log").rglob("*.md"))
    assert len(logs) == 1 and "Stream(gpu, 1)" in logs[0].read_text()  # written by the environment
    assert memory.read("now.md") == "Debugging an MLX thread error in FakeNotion."  # written by the model
    assert "notification: MLX thread error" in next((memory.root / "sent").glob("*.md")).read_text()

    # The background turn was taken back out of the stream: the view holds the observation and nothing else.
    history = agent.history()
    assert history.startswith("<|im_start|>user\n[OBS ") and history.count("<|im_start|>") == 1
    assert "Stream(gpu, 1)" in history and "[TICK" not in history and "tool_response" not in history
    assert [e["result"] for e in agent.events if e["kind"] == "tool"] == ["wrote now.md (45 bytes)", "Sent."]

    hud = json.loads((tmp_path / "state" / "hud_state.json").read_text())
    assert hud["mode"] == "llm" and hud["debug_mode"] is True
    agent.tick()
    hud = json.loads((tmp_path / "state" / "hud_state.json").read_text())
    assert hud["notification"]["title"] == "MLX thread error" and hud["notification"]["search_hint"] == "mlx stream thread"

    # In debug mode every step is in the trace file.
    trace = [json.loads(line) for line in (tmp_path / "state" / "trace.jsonl").read_text().splitlines()]
    assert [e["kind"] for e in trace if e["kind"] in ("obs", "loaded", "tick", "tool", "notify")] == [
        "obs", "loaded", "tick", "tool", "notify", "tool",
    ]  # fmt: skip

    # A second notification inside the interval is refused, and the model is told why.
    screen.show("Debug Log — MLX Crash", "Still stuck on the same error.")
    agent.think_interval_s = 0.0
    agent.tick()
    agent.work()
    assert agent.events[-2]["result"].startswith("Not sent: a notification went out")
    assert hud["notification"]["title"] == "MLX thread error"
    assert agent.history().count("[OBS ") == agent.history().count("<|im_start|>") == 2


def test_a_background_turn_omits_saved_notes_and_its_closing_line_goes_in_the_journal(make):
    now = [1_800_000_000.0]
    agent, screen, _ = make([
        call("write", path="now.md", text="Ordering the Results section of the Q3 report.")
        + "\n" + call("notify", title="Order", body="Lead with the biggest effect."),
        "Started the Results section of the Q3 report.\nNothing else to do.",
        call("write", path="journal/today.md", text="first"),
        call("write", path="journal/today.md", text="second", mode="replace"),
        "idle.",
    ], clock=lambda: now[0], think_interval_s=0.0)  # fmt: skip
    hhmm, day = time.strftime("%H:%M", time.localtime(now[0])), time.strftime("%Y-%m-%d", time.localtime(now[0]))
    agent.memory.write("topics/q3_report.md", "The Q3 ridership report.")
    screen.show("Q3 Report", "Results\nTODO: what order should these go in?")
    agent.tick()
    agent.work()  # loads
    agent.work()
    first = next(e for e in agent.events if e["kind"] == "tick")
    assert first["prompt"].startswith(f"[TICK {day} {hhmm}] The last 1 [OBS] message is new.\n")
    assert "Your notes as they stand" not in first["prompt"]
    assert "q3_report.md" not in first["prompt"]
    assert "`read` and `search`" in first["prompt"]
    assert "{" not in first["prompt"]
    # The instruction block itself lives in the system prompt now, fed once into the sink, because
    # re-feeding its ~472 tokens every turn was 58% of a turn's cost. The tick names the mode.
    assert "Follow **MODE new** from the system prompt" in first["prompt"]
    assert "End with one line for the journal" in agent.system_prompt()
    assert "End with one line for the journal" not in first["prompt"]
    journal = agent.memory.root / "journal" / f"{day}.md"
    assert journal.read_text() == f"- {hhmm} Started the Results section of the Q3 report.\n"  # the first line it closed with
    assert agent.events[-1] == agent.events[-1] | {"kind": "journal", "line": "Started the Results section of the Q3 report."}

    # Persistent memory survives but is not injected into the next turn.
    screen.show("Q3 Report", "Results\nBy weather.")
    agent.tick()
    agent.work()
    second = [e for e in agent.events if e["kind"] == "tick"][-1]["prompt"]
    assert "Ordering the Results section of the Q3 report." not in second  # a saved note
    assert "Started the Results section of the Q3 report." not in second  # its own journal line
    # What it already sent is the one piece of history that does come back, so it does not say the
    # same thing twice; it is listed under its own header and labelled as history, not as the screen.
    # (Decided 2026-12-02 when the commentary prompts were rewritten; this test predates that.)
    assert "Already sent (advance the reasoning or choose a different point):" in second
    assert "Order: Lead with the biggest effect." in second
    assert agent.memory.read("now.md") == "Ordering the Results section of the Q3 report."
    assert "tick" not in agent.history().lower() and "Ordering" not in agent.history()

    # A journal file is only ever added to, whatever mode the model asks for, and IDLE adds nothing.
    assert (agent.memory.root / "journal" / "today.md").read_text() == "first\nsecond\n"
    assert journal.read_text().count("\n") == 1 and agent.kinds().count("journal") == 1


def test_a_question_is_answered_with_search_and_the_sandbox_over_the_folder(make, tmp_path):
    agent, screen, _ = make([
        call("search", query="instant yield latency target"),
        call("python", code="hits = search('yield', k=3)\nprint(len(hits), Path('journal').is_dir())\nPath('scratch/n.txt').write_text('1')"),
        "The target is under 30 milliseconds.",
        "You are in FakeNotion.",
    ])  # fmt: skip
    agent.memory.write("journal/2026-11-28.md", "## 10:00 Spec\nTarget reaction latency for instant yield is under 30 milliseconds.")

    assert agent.query("What was the yield latency target?") == "The target is under 30 milliseconds."
    tools = [e for e in agent.events if e["kind"] == "tool"]
    assert tools[0]["name"] == "search" and "journal/2026-11-28.md:1" in tools[0]["result"] and "30 milliseconds" in tools[0]["result"]
    assert tools[1]["name"] == "python" and tools[1]["result"].splitlines()[0] == "1 True"  # the journal entry is the only passage
    assert (agent.memory.root / "scratch" / "n.txt").read_text() == "1"
    sent = next((agent.memory.root / "sent").glob("*.md")).read_text()
    assert "Q: What was the yield latency target?\nA: The target is under 30 milliseconds." in sent

    # The same through the files that `python -m core.agent --ask` uses.
    ask = tmp_path / "state" / "ask"
    ask.mkdir(exist_ok=True)
    (ask / "q1.question").write_text("Where am I?")
    agent.tick()
    agent.work()
    assert (ask / "q1.answer").read_text() == "You are in FakeNotion." and agent.answers["q1"] == "You are in FakeNotion."


def test_the_view_survives_a_restart_through_the_kv_file(make, tmp_path):
    first, screen, _ = make(["IDLE"])
    screen.show("Architecture Notes", "StreamingLLM keeps 4 attention sink tokens.")
    first.tick()
    first.work()
    first.work()
    context, history = first._stream.context, first.history()
    assert "attention sink tokens" in history
    first.close()  # saves the KV cache: the sink (system prompt and tools) and the window
    assert (tmp_path / "state" / "kv.safetensors").exists() and not first._model_loaded

    second, _, _ = make(["It was the architecture notes."])
    assert second.query("What was I reading?") == "It was the architecture notes."
    loaded = next(e for e in second.events if e["kind"] == "loaded")
    assert loaded["stream"] == "restored" and loaded["context"] == context and loaded["budget"] == 16384
    assert second.history().startswith(history)  # the new turn continues the old view


def test_a_notification_is_not_sent_twice_in_a_day(make):
    now = [time.time()]
    agent, screen, _ = make([
        call("notify", title="Database Lock Fix", body="Another process holds ridership_test.db open. Close it or use PRAGMA journal_mode=WAL."),
        "IDLE",
        call("notify", title="Database Lock", body="The lock is from another process holding ridership_test.db open. Close it or run PRAGMA journal_mode=WAL in sqlite3.")
        + "\n" + call("notify", title="Section order", body="Lead with weather, the largest effect, then week and station."),
    ], clock=lambda: now[0], think_interval_s=0.0, notify_interval_s=0.0)  # fmt: skip
    screen.show("Terminal", "sqlite3.OperationalError: database is locked")
    agent.tick()
    agent.work()  # loads
    agent.work()
    now[0] += 1800.0
    screen.show("Q3 Report", "Results\nTODO: what order should these go in?")
    agent.tick()
    agent.work()
    results = [e["result"] for e in agent.events if e["kind"] == "tool"]
    at = time.strftime("%H:%M", time.localtime(now[0] - 1800.0))
    assert results == ["Sent.", f"Not sent: you already told the user this at {at} (Database Lock Fix). Do not send it again.", "Sent."]
    assert [e["title"] for e in agent.events if e["kind"] == "notify"] == ["Database Lock Fix", "Section order"]


def test_a_notification_about_something_remembered_has_to_quote_what_search_found_in_the_log(make):
    now = [time.time()]
    agent, screen, _ = make([
        "IDLE",
        call("search", query="merge radius Tomás dedup_stations", k="8"),
        call("notify", title="Merge radius", body="Are you looking for the merge radius? It was 40 metres."),
        call("notify", title="Merge radius", body="The merge radius was 40 metres.", quote="what radius did Tomás say? 30? 40?"),
        call("notify", title="Merge radius", body="The merge radius was 99 metres.", quote="wants --merge-radius 99 (metres)"),
        call("notify", title="Merge radius", body="Tomás said 35 metres.", quote="dedup_stations.py wants\n`--merge-radius 35` (metres)"),
        "IDLE",
    ], clock=lambda: now[0], think_interval_s=0.0)  # fmt: skip
    screen.show("Team chat", "9:09  Tomás Ferreira: heads up: dedup_stations.py wants --merge-radius 35 (metres), not the default 50.")
    agent.tick()
    agent.work()  # loads
    agent.work()  # reads the message
    now[0] += 3600.0
    screen.show("Notes", "to check\n- what radius did Tomás say? 30? 40?")
    agent.tick()
    agent.work()

    tools = [e for e in agent.events if e["kind"] == "tool"]
    assert tools[0]["name"] == "search" and "--merge-radius 35" in tools[0]["result"]
    results = [e["result"] for e in tools[1:]]
    assert results[0].startswith("Not sent: this tells the user something from memory.")  # worded as a find, and no quote
    assert results[1].startswith("Not sent: those words are on the user's screen now")  # the user's own guess
    assert results[2].startswith("Not sent: those words are not in a passage under log/")  # nothing says 99
    assert results[3] == "Sent."
    sent = next((agent.memory.root / "sent").glob("*.md")).read_text()
    shown = re.search(r'notification: Merge radius\nTomás said 35 metres\.\nSeen in FakeNotion — Team chat (on \S+ )?at \d\d:\d\d: "(.*)"', sent)
    assert shown and shown[2] == "dedup_stations.py wants `--merge-radius 35` (metres)"  # on one line, as the model gave it

    # The agent's own notes are not evidence: a quote has to be from what was on the screen.
    agent.memory.write("topics/export.md", "Found: the export to use is trips_clean_v3.parquet (from notes).")
    agent.tools.found.clear()
    agent.tools.run("search", {"query": "which trips export to use"})
    assert any(h["path"] == "topics/export.md" for h in agent.tools.found)
    refused = agent.tools.run("notify", {"title": "Export", "body": "Use version 3.", "quote": "the export to use is trips_clean_v3.parquet"})
    assert refused.startswith("Not sent: those words are not in a passage under log/")

def test_a_background_turn_waits_while_paused_and_yields_to_a_question(make):
    agent, screen, policy = make(["word " * 40, "word " * 40, "Here is the answer."])
    screen.show("Notes", "Some notes.")
    agent.tick()
    agent.work()

    def pause_for_a_while(sample):  # paused from the 6th to the 12th sample taken while it writes
        policy.strategy = Strategy.PAUSE_WARM if 6 <= sample < 12 else Strategy.FULL_BURST

    policy.while_writing = pause_for_a_while
    agent.work()
    changes = [(e["was"][:2], e["now"][:2]) for e in agent.events if e["kind"] == "strategy"]
    assert changes == [("S0", "S2"), ("S2", "S0")] and "stopped" not in agent.kinds()
    assert [e["text"].count("word") for e in agent.events if e["kind"] == "says"] == [40]  # the reply was finished after the pause

    def ask_midway(sample):
        if sample == 6:
            agent.ask("What is the answer?")

    screen.show("Notes", "More notes.")
    agent.think_interval_s = 0.0
    agent.tick()
    policy.while_writing, policy.samples = ask_midway, 0
    agent.work()  # the background turn is cut short
    assert agent.events[-1] == agent.events[-1] | {"kind": "stopped", "why": "question"}
    assert agent.kinds().count("says") == 1 and "word" not in agent.history()  # what it had written was taken back
    policy.while_writing = None
    agent.work()  # and the question is answered next
    assert list(agent.answers.values()) == ["Here is the answer."]
    assert "More notes.<|im_end|>\n<|im_start|>user\n[ASK " in agent.history()  # the question follows the observation
    agent.work()  # the observation still gets its background turn
    assert agent.kinds().count("tick") == 3 and agent.history().endswith("Here is the answer.")


def test_an_unload_in_the_middle_of_a_turn_saves_the_view_and_reloading_restores_it(make, tmp_path):
    agent, screen, policy = make(["word " * 40, "IDLE"])
    screen.show("Notes", "Some notes.")
    agent.tick()
    agent.work()

    def evict_midway(sample):
        if sample == 6:
            policy.strategy = Strategy.EVICT_COLD

    policy.while_writing = evict_midway
    agent.work()
    assert agent.kinds()[-3:] == ["stopped", "saved", "unloaded"] and not agent._model_loaded
    assert (tmp_path / "state" / "kv.safetensors").exists()
    agent.work()
    assert not agent._model_loaded  # it stays unloaded for as long as the policy says so

    policy.while_writing, policy.strategy = None, Strategy.FULL_BURST
    agent.tick()
    agent.work()
    assert agent.events[-1]["kind"] == "loaded" and agent.events[-1]["stream"] == "restored"
    assert "Some notes." in agent.history() and "word" not in agent.history()  # the cut turn is not in the saved view

    screen.show("Notes", "Later notes.")
    agent.tick()
    agent.work()
    assert "Some notes.<|im_end|>\n<|im_start|>user\n[OBS " in agent.history()


def test_the_policy_is_told_when_the_gpu_time_in_a_sample_was_the_agents_own(make):
    agent, screen, policy = make(["IDLE"], think_interval_s=3600.0)
    screen.show("Notes", "Some notes.")
    agent.tick()
    agent.work()  # loads
    agent._last_think = agent.clock()
    agent.sensor_interval_s, before = 3600.0, len(policy.token_ms)  # no samples are taken while it works
    agent.work()  # reads the observation; no reply is due, so no token has been timed yet
    assert agent.kinds().count("tick") == 0 and len(policy.token_ms) == before
    agent.tick()
    agent.tick()
    assert policy.token_ms[-2:] == [policy.solo_token_ms, None]  # the model ran in the first sample only

    screen.show("Notes", "More notes.")
    agent.think_interval_s = 0.0
    agent.tick()
    agent.work()  # a background turn
    agent.tick()
    agent.tick()
    assert policy.token_ms[-2] == agent._last_tok_ms is not None and policy.token_ms[-1] is None


def test_a_screen_that_stops_changing_gets_one_turn_on_the_agents_own_clock(make):
    now = [1_800_000_000.0]  # a simulated time of day
    agent, screen, _ = make([call("notify", title="Order", body="Lead with the biggest effect."), "IDLE", "IDLE", "IDLE"], clock=lambda: now[0])
    stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(now[0]))
    screen.show("Q3 Report", "Results\nTODO: what order should these go in?")
    agent.tick()
    agent.work()  # loads
    agent.work()  # the usual turn for a new observation
    ticks = [e for e in agent.events if e["kind"] == "tick"]
    assert len(ticks) == 1 and ticks[0]["prompt"].startswith(f"[TICK {stamp}] The last 1 [OBS] message is new.\n")
    assert ticks[0]["sim"] == time.strftime("%H:%M:%S", time.localtime(now[0]))
    sent = agent.memory.root / "sent" / time.strftime("%Y-%m-%d.md", time.localtime(now[0]))
    assert f"## {stamp[-5:]} notification: Order" in sent.read_text()  # stamped with the agent's clock

    now[0] += 60.0
    agent.tick()
    agent.work()
    assert agent.kinds().count("tick") == 1  # nothing new, and not yet long enough to call it a stop

    now[0] += 150.0
    agent.tick()
    agent.work()
    prompt = [e for e in agent.events if e["kind"] == "tick"][-1]["prompt"]
    assert "Nothing on the screen has changed for 4 min" in prompt and "Still showing: FakeNotion: Q3 Report.\n" in prompt
    assert "Follow **MODE stalled** from the system prompt" in prompt
    assert "The user has stopped." in agent.system_prompt()  # moved to the sink, not dropped
    assert "Already sent (advance the reasoning or choose a different point):\n- " in prompt
    assert "Order: Lead with the biggest effect." in prompt

    now[0] += 900.0
    agent.tick()
    agent.work()
    assert agent.kinds().count("tick") == 2  # one turn for each stretch in which nothing changes

    screen.show("Q3 Report", "Results\nBy weather.")
    agent.tick()
    agent.work()
    assert agent.kinds().count("tick") == 3 and "The last 1 [OBS] message is new." in agent.events[-2]["prompt"]


def test_a_memory_trim_keeps_the_sink_and_2048_tokens_of_history(make):
    agent, _, policy = make()
    agent.tick()
    agent.work()  # loads
    stream = agent._stream
    sink = len(stream.sink)
    stream.feed("older " * 1500)
    stream.feed("newest " * 1500)
    assert stream.context > sink + 2048

    policy.strategy = Strategy.TRIM_MEMORY
    agent.tick()
    trimmed = agent.events[-1]
    assert trimmed["kind"] == "trimmed" and trimmed["now"] == stream.context and trimmed["sink"] == sink
    assert sink + 2048 - 256 < stream.context <= sink + 2048  # cuts are in blocks of 256
    start, end = stream.window[1]
    assert end - start == stream.context - sink and end == len(stream.tokens)  # what is kept is the newest history
    kept = agent._tokenizer.decode(stream.tokens[start:end])
    assert kept.count("newest") == 1500 and 0 < kept.count("older") < 1500

    policy.strategy = Strategy.FULL_BURST
    agent.tick()
    assert all(c.size == agent.budget for c in stream.windows)  # the window can grow back to its budget


def test_a_tool_error_names_files_the_way_the_model_knows_them(make):
    agent, _, _ = make()
    assert agent.tools.run("read", {"path": "topics/missing.md"}) == "FileNotFoundError: there is no topics/missing.md yet"
    assert str(agent.memory.root) not in agent.tools.run("python", {"code": "open('topics/missing.md')"})
    assert str(agent.memory.root) not in agent.tools.run("python", {"code": "os.getcwd()"})
    assert agent.tools.run("nope", {}) == "There is no tool named nope."


def test_an_answer_is_not_also_sent_as_a_notification(make):
    agent, _, _ = make([call("notify", title="Answer", body="It is 97%."), "It is 97%."])
    assert agent.query("How much?") == "It is 97%."
    assert "Not sent: the user asked you directly" in agent.history()
    assert [e["title"] for e in agent.events if e["kind"] == "notify"] == ["Answer"]  # the reply's own card


def test_without_a_model_the_environment_still_fills_the_folder(make):
    agent, screen, _ = make(with_llm=False)
    screen.show("Memory Budget", "24 Gated DeltaNet layers.")
    agent.tick()
    agent.work()
    assert "DeltaNet" in next((agent.memory.root / "log").rglob("*.md")).read_text()
    assert not agent._model_loaded and agent.query("anything?").startswith("(no model")


def test_a_question_dropped_in_the_ask_folder_is_answered_there(make, tmp_path):
    """The protocol the HUD's ask box uses, and `python -m core.agent --ask` with it.

    The asker writes `<id>.partial` and renames it to `<id>.question` so the agent never reads a
    half-written file; the agent answers into `<id>.answer` the same way. A question jumps ahead
    of background work, which is why the HUD can get an answer while the agent is mid-commentary.
    """
    agent, screen, _ = make(["Jarvis is watching FakeNotion."])
    state = agent.state_dir
    ask = state / "ask"
    ask.mkdir(parents=True, exist_ok=True)
    (ask / "abc123.partial").write_text("what am I working on?", encoding="utf-8")
    (ask / "abc123.partial").rename(ask / "abc123.question")

    agent.tick()  # picks the question up off disk
    agent.work()  # loads the model
    agent.work()  # answers it

    answer = ask / "abc123.answer"
    assert answer.is_file(), sorted(p.name for p in ask.iterdir())
    assert answer.read_text(encoding="utf-8") == "Jarvis is watching FakeNotion."
    assert not (ask / "abc123.question").exists()  # taken, not left to be answered twice
    assert agent.answers["abc123"] == "Jarvis is watching FakeNotion."

    # The HUD is told where to put one.
    snap = agent.tick()
    assert agent.build_hud_payload(snap)["ask_dir"] == str(state / "ask")
