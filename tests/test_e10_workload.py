"""Offline tests for paper E10 (experiments/paper_systems/workload.py and score_e10.py). No model is loaded: the
agent, its stream and bgagent's Runner are replaced by fakes that call `pace` the way the real ones do."""

import json
import time
from types import SimpleNamespace

import pytest

from experiments.paper_systems import score_e10
from experiments.paper_systems.workload import (
    MTEvalWorkload,
    WorkloadStop,
    cls_score,
    condition_flags,
    load_dialogues,
    load_filler,
    plan_mteval,
    select_dialogues,
    split_obs,
)


def chars4(s: str) -> int:
    return max(1, len(s) // 4)


def test_copies_match_the_benchmark_code():
    from experiments.benchmarks.streaming_suite.multiturn_bench import _cls_score, _mteval_filler, _split

    for gold, resp in [("medicine", "Medicine."), ("food", "Category: FOOD!"), ("art", "science"), ("music", "")]:
        assert cls_score(gold, resp) == _cls_score(gold, resp)
    for text in ["a" * 2500 + "\nshort line", "One. Two. " * 300, "x\n\ny"]:
        assert split_obs(text) == _split(text)
    assert load_filler() == _mteval_filler()


def test_condition_flags_match_run_suite():
    assert condition_flags("react_unbounded") == {"unbounded_kv": True, "with_memory_tools": False, "with_repl": False}
    assert condition_flags("full") == {"unbounded_kv": False, "with_memory_tools": True, "with_repl": True}
    assert condition_flags("no_repl") == {"unbounded_kv": False, "with_memory_tools": True, "with_repl": False}
    with pytest.raises(ValueError):
        condition_flags("tinyjarvis")


def test_plan_is_deterministic_and_spread_over_the_span():
    pool = load_dialogues(["cls"])
    assert len(pool) == 10
    sel = select_dialogues(pool, 7, 0)
    assert [d["id"] for _, _, d in sel] == [d["id"] for _, _, d in select_dialogues(pool, 7, 0)]
    assert len(sel) == 7 and sel == sorted(sel, key=lambda x: (x[0], x[1]))
    units = plan_mteval(sel, load_filler(), gap_tokens=3000, count_tokens=chars4, span_s=330.0)
    again = plan_mteval(sel, load_filler(), gap_tokens=3000, count_tokens=chars4, span_s=330.0)
    items = [it for u in units for it in u.items]
    assert [(it.kind, it.text, it.offset_s) for it in items] == [(it.kind, it.text, it.offset_s) for u in again for it in u.items]
    qs = [it for it in items if it.qid]
    assert len(qs) == 70 and len({q.qid for q in qs}) == 70 and all(q.gold for q in qs)
    offs = [it.offset_s for it in items]
    assert offs == sorted(offs) and offs[0] == 0.0 and offs[-1] < 330.0
    total = sum(it.tokens for it in items)
    assert abs(offs[-1] - 330.0 * (total - items[-1].tokens) / total) < 1e-6
    for u in units:  # every gap holds >= 3000 tokens of desktop activity before each later turn
        gap = 0
        for it in u.items:
            if it.kind == "obs":
                gap += it.tokens
            else:
                assert it.turn == 0 or gap >= 3000
                gap = 0
        assert u.items[0].kind == "turn" and u.items[0].qid is None  # turn 0: the label list, not scored


# ----------------------------------------------------------------------------- the driver, with fakes

class Stop(Exception):
    pass


class Unload(Exception):
    pass


class FakeRunner:
    """bgagent.Runner's surface used by the workload: pace (may raise Stop/Unload), tick, log."""

    def __init__(self, out):
        self.out = open(out, "w", buffering=1)
        self.t0 = time.monotonic()
        self.end = None
        self.policy = None
        self.mode = "unthrottled"
        self.strategy = None
        self.must_unload = False
        self.unloaded = False
        self.step_started = None
        self.last_tick = 0.0
        self.stream = None
        self.tokens = 0
        self.paced = 0

    def pace(self, tokens):
        self.paced += 1
        self.tokens += tokens
        if self.end is not None and time.monotonic() >= self.end:
            raise Stop
        if self.must_unload:
            raise Unload
        self.step_started = time.monotonic()

    def tick(self):
        self.last_tick = time.monotonic()

    def log(self, **kw):
        kw["t"] = round(time.monotonic() - self.t0, 4)
        kw["wall"] = time.time()
        self.out.write(json.dumps(kw) + "\n")


class FakeStream:
    def __init__(self):
        self.marks = self.rollbacks = 0
        self.context = 1

    def mark(self):
        self.marks += 1
        return self.marks

    def rollback(self, mark):
        self.rollbacks += 1


class FakeWorkload(MTEvalWorkload):
    """Model-free agent: a flush is one 64-token prefill step per observation; an answer is 5 decode steps."""

    def __init__(self, *args, unload_on_ask=(), wrong_turns=(), **kw):
        super().__init__(*args, **kw)
        self.unload_on_ask, self.wrong_turns = set(unload_on_ask), set(wrong_turns)
        self.asks = 0
        self.streams = []

    def load_weights(self):
        self.r.unloaded = False
        return 0.0

    def build_agent(self, unit, work):
        agent = SimpleNamespace(_stream=FakeStream(), inbox=0, unit=unit)
        self.streams.append(agent._stream)
        self.r.stream = agent._stream
        return agent, None, None

    def push_obs(self, agent, screen, clock, item):
        agent.inbox += len(split_obs(item.text))

    def flush(self, agent):
        while agent.inbox:
            self.pace(64)
            agent.inbox -= 1

    def ask(self, agent, text, task):
        self.asks += 1
        if self.asks in self.unload_on_ask:
            self.unload_on_ask.discard(self.asks)
            self.r.must_unload = True  # the policy asks for an unload in the middle of this answer
        self.pace(len(text) // 4)
        for _ in range(5):
            self.pace(1)
        turn = next(it for it in agent.unit.items if it.kind == "turn" and it.text == text)
        return ("wrong" if turn.turn in self.wrong_turns else f"It is {turn.gold}."), {"tool_calls": 0}

    def unload(self, agent):
        if agent is not None:
            agent._stream = None
        self.r.unloaded, self.r.must_unload = True, False
        self.unloads += 1
        self.r.log(kind="unloaded")

    def reload(self, agent):
        self.r.unloaded = False
        if agent is not None:
            agent._stream = FakeStream()
            self.streams.append(agent._stream)
        self.r.log(kind="reloaded", load_s=0.0, kv="restored")

    def close_agent(self, agent, work):
        self.r.stream = None


def _args(mode, **kw):
    a = dict(workload="mteval", mode=mode, wl_tasks="cls", wl_dialogues=2, wl_seed=0, wl_gap=300, wl_span=0.4,
             budget=16384, out="unused")
    a.update(kw)
    return SimpleNamespace(**a)


def _run(tmp_path, mode, *, end_after, **kw):
    out = tmp_path / f"agent_r0_{mode}.jsonl"
    r = FakeRunner(out)
    wl = FakeWorkload(r, _args(mode), stop_exc=Stop, unload_exc=Unload, condition="react_unbounded",
                      count_tokens=chars4, work_dir=tmp_path / "work", **kw)
    wl.plan()
    r.log(**wl.plan_record())
    r.end = time.monotonic() + end_after
    wl.stream()
    r.out.close()
    return wl, r, out


def test_driver_logs_every_question_and_retries_after_an_unload(tmp_path):
    wl, r, out = _run(tmp_path, "full", end_after=1.0, unload_on_ask=[3], wrong_turns=[2, 4])
    recs = [json.loads(x) for x in out.read_text().splitlines()]
    kinds = [x["kind"] for x in recs]
    assert kinds.count("question") == 20 and "workload_done" in kinds
    assert kinds.count("unloaded") == 1 and kinds.count("reloaded") == 1
    qs = [x for x in recs if x["kind"] == "question"]
    retried = [q for q in qs if q["retries"]]
    assert len(retried) == 1 and retried[0]["unloads"] == 1 and retried[0]["turn"] == 2  # ask 3 = turn 2 of dialogue 1
    assert sum(s.rollbacks for s in wl.streams) == 1  # the interrupted answer was rolled back before the unload
    for q in qs:
        assert q["answer_wall"] >= q["start_wall"] >= q["arrival_wall"] - 1e-6  # never before its arrival
        assert abs(q["latency_s"] - (q["wait_s"] + q["service_s"])) < 2e-3
        assert q["score"] == (0 if q["turn"] in (2, 4) else 1)
    # the stream ended before "stop", so the run idled until it came
    done = next(x for x in recs if x["kind"] == "workload_done")
    assert done["elapsed_s"] >= 0.3 and time.monotonic() >= r.end


def test_stop_mid_stream_leaves_questions_unanswered(tmp_path):
    wl, r, out = _run(tmp_path, "adaptive", end_after=0.15)
    recs = [json.loads(x) for x in out.read_text().splitlines()]
    kinds = [x["kind"] for x in recs]
    assert "workload_stopped" in kinds and "workload_done" not in kinds
    assert 0 < kinds.count("question") < 20


def test_stop_is_not_swallowed_by_tool_handlers():
    r = FakeRunner("/dev/null")
    wl = MTEvalWorkload(r, _args("full"), stop_exc=Stop, unload_exc=Unload, condition="full", count_tokens=chars4)
    r.end = time.monotonic() - 1
    try:
        try:
            wl.pace(1)
        except Exception:  # what core/agent/tools.py:Tools.run catches
            pytest.fail("a stop must pass through `except Exception`")
    except WorkloadStop:
        pass


# ----------------------------------------------------------------------------- the scorer

def test_score_e10_on_driver_logs(tmp_path):
    _run(tmp_path, "full", end_after=0.6, wrong_turns=[2, 4])  # 16/20 right
    _run(tmp_path, "adaptive", end_after=0.6, wrong_turns=[2, 4, 6, 8], unload_on_ask=[5])  # 12/20 right
    res = score_e10.report(tmp_path)
    t = res["table"]
    assert res["modes"] == ["full", "adaptive"]
    assert t["full"]["planned"] == 20 and t["full"]["answered"] == 20 and t["full"]["acc"] == 0.8
    assert t["adaptive"]["acc"] == 0.6 and t["adaptive"]["unloads"] == 1 and t["adaptive"]["question_retries"] == 1
    p = res["pairs"][0]
    assert (p["a"], p["b"]) == ("full", "adaptive") and p["n_acc"] == 20
    assert p["d_acc"] == -0.2 and p["a_right_b_wrong"] == 4 and p["b_right_a_wrong"] == 0
    assert p["d_acc_ci95"][0] <= -0.2 <= p["d_acc_ci95"][1]
    score_e10.print_report(res)


def test_score_e10_pairs_on_common_questions_and_counts_unanswered(tmp_path):
    def write(mode, answered):
        plan = {"kind": "workload_plan", "agent_mode": mode,
                "questions": [{"id": f"cls_1_t{i}", "task": "cls", "dialogue": 1, "turn": i, "arrival_offset_s": i}
                              for i in range(1, 5)]}
        rows = [plan] + [{"kind": "question", "id": f"cls_1_t{i}", "task": "cls", "dialogue": 1, "turn": i,
                          "resp": resp, "gold": "food", "latency_s": lat, "wait_s": 0.0, "service_s": lat}
                         for i, resp, lat in answered]
        (tmp_path / f"agent_r0_{mode}.jsonl").write_text("\n".join(json.dumps(x) for x in rows) + "\n{trunc")

    write("react", [(1, "food", 1.0), (2, "food", 2.0), (3, "art", 3.0), (4, "food", 4.0)])
    write("adaptive", [(1, "Food.", 5.0), (2, "no", 8.0)])  # stopped before t3 and t4
    res = score_e10.report(tmp_path)
    a = res["table"]["adaptive"]
    assert a["answered"] == 2 and a["coverage"] == 0.5 and a["acc"] == 0.5 and a["acc_all"] == 0.25
    assert a["latency_median_s"] == 6.5
    p = res["pairs"][0]
    assert (p["a"], p["b"]) == ("react", "adaptive") and p["n_acc"] == 2 and p["d_acc"] == -0.5
    assert p["d_latency_median_s"] == 5.0 and p["only_a_answered"] == 2 and p["only_b_answered"] == 0
    assert score_e10.pct([1, 2, 3, 4], 90) == pytest.approx(3.7)
