"""Offline tests for the paper-ablation harness pieces (no model loaded)."""

import re

from experiments.benchmarks.streaming_suite import ablation_name, summarize_feed_timing
from experiments.benchmarks.streaming_suite._env_compat import Observation, format_for_stream


def test_obs_header_matches_agent_parser():
    obs = Observation(ts=1_764_406_800.0, app_name="Crafter", bundle_id="b", window_id=1, window_title="Seed 1 — Step 3",
                      scraper="s", extraction_method="m", context_key="k", text="Step 3 | Action: NOOP" * 100)
    out = format_for_stream(obs, max_body_chars=50)
    header = out.splitlines()[0]
    # the regex TinyJarvisAgent._seen uses to find the window a logged passage came from
    assert re.match(r"\[OBS (\d{4}-\d\d-\d\d)T(\d\d:\d\d)\S*\] (.*)", header)
    assert out.splitlines()[1].endswith("…") and len(out.splitlines()[1]) <= 52


def test_summarize_feed_timing_splits_decode_and_prefill():
    rows = [[0.0, 0, 256, 200.0, 0], [0.3, 256, 1, 20.0, 256], [0.4, 257, 1, 30.0, 257], [0.5, 9000, 1, 40.0, 9000]]
    s = summarize_feed_timing(rows, bucket_tokens=8192)
    assert s["decode_tokens"] == 3 and s["prefill_tokens"] == 256
    assert s["decode_ms_median"] == 30.0 and s["prefill_tok_s"] == 1280.0
    assert [b["ctx_lo"] for b in s["decode_by_context"]] == [0, 8192]


def test_ablation_names():
    assert ablation_name(unbounded_kv=True, eff_mem=False, eff_repl=False) == "react_unbounded"
    assert ablation_name(unbounded_kv=True, eff_mem=True, eff_repl=True) == "full_unbounded"
    assert ablation_name(unbounded_kv=False, eff_mem=True, eff_repl=False) == "no_repl"
    assert ablation_name(unbounded_kv=False, eff_mem=False, eff_repl=False) == "kv_only"


def test_multiturn_scorers():
    from experiments.benchmarks.streaming_suite.multiturn_bench import _cls_score, _split, mab_score, oolong_score

    num = {"answer": "[261]", "answer_type": "ANSWER_TYPE.NUMERIC"}
    assert oolong_score(num, "Answer: 261")[0] == 1.0
    assert abs(oolong_score(num, "Answer: 259")[0] - 0.75 ** 2) < 1e-9
    cmp_ = {"answer": "['less common than']", "answer_type": "ANSWER_TYPE.COMPARISON"}
    assert oolong_score(cmp_, "Answer: True is less common than False")[0] == 1.0
    lab = {"answer": "['False']", "answer_type": "ANSWER_TYPE.LABEL"}
    assert oolong_score(lab, "Label: False")[0] == 1.0 and oolong_score(lab, "Label: True")[0] == 0.0
    assert mab_score("factconsolidation", "Answer: Ancient Greek.", ["Ancient Greek"]) == 1.0
    assert mab_score("in_context_learning", "label: 28", ["28"]) == 1.0
    assert mab_score("in_context_learning", "label: 2", ["28"]) == 0.0
    assert mab_score("detective_qa", '{"answer":"C. The Brandt couple"}', ["C. The Brandt couple"]) == 1.0
    assert _cls_score("medicine", "Medicine.") == 1
    parts = _split("a" * 2500 + "\nshort line")
    assert all(len(p) <= 950 for p in parts) and "".join(parts).replace("\n", "").count("a") == 2500


def test_tau2_server_scores_gold_and_empty():
    """τ²-airline via τ²'s own evaluator: gold actions (args as text, as the model writes them) score 1; an empty
    conversation fails tasks that need a DB change. Skipped when tau2-bench is not installed."""
    import json

    import pytest

    from experiments.benchmarks.streaming_suite.airline_bench import TAU2_DIR, Tau2Env

    if not (TAU2_DIR / ".venv" / "bin" / "python").is_file():
        pytest.skip("tau2-bench not installed")
    tasks = {t["id"]: t for t in json.loads((TAU2_DIR / "data/tau2/domains/airline/tasks.json").read_text())}
    env = Tau2Env()
    try:
        writes = {"book_reservation", "cancel_reservation", "update_reservation_flights", "update_reservation_baggages"}
        task = next(t for t in tasks.values() if {a["name"] for a in t["evaluation_criteria"]["actions"] or []} & writes)
        env(cmd="reset", task_id=task["id"])
        assert env(cmd="evaluate", termination="user_stop")["db"] == 0.0
        assert env(cmd="evaluate", termination="max_steps")["reward"] == 0.0
        for a in task["evaluation_criteria"]["actions"]:
            env(cmd="tool", name=a["name"], arguments={k: v if isinstance(v, str) else json.dumps(v)
                                                       for k, v in a["arguments"].items()})
        env(cmd="say", role="assistant", content=" ".join(task["evaluation_criteria"].get("communicate_info") or []))
        assert env(cmd="evaluate", termination="user_stop")["reward"] == 1.0
    finally:
        env.close()


def test_tau2_ext_units():
    from experiments.benchmarks.streaming_suite.paper_report import ext_units

    data = {"samples": [{"task_id": "0", "trivial": True, "reward": 1.0}, {"task_id": "7", "trivial": False, "reward": 0.0}]}
    assert ext_units("tau2", data) == {"0": ("trivial", 1.0), "7": ("non-trivial", 0.0)}
