"""Fast offline tests for the 3-benchmark long-horizon streaming suite.

Tests ProAgentBench causal adapter, EMemBench Crafter simulator/QA/scorer, and
local deterministic Vending-Bench with zero LLM weights loaded and zero network access.
"""

from __future__ import annotations

import json
from pathlib import Path

from experiments.benchmarks.streaming_suite import (
    compute_binary_metrics,
    emem_eval_acc_and_f1,
    emem_eval_score,
    extract_concise_answer,
    token_cosine_similarity,
)
from experiments.benchmarks.streaming_suite.emem_crafter import (
    build_emem_crafter_200,
    evaluate_emem_crafter,
)
from experiments.benchmarks.streaming_suite.proagent_adapter import (
    build_proagent_stream_from_raw,
    evaluate_proagentbench,
)
from experiments.benchmarks.streaming_suite.vending_bench import (
    VendingBenchEnv,
    generate_vending_manifest,
    run_heuristic_episode,
)


def test_binary_metrics_and_bilingual_cosine() -> None:
    recs = [
        {"ground_truth": True, "predicted": True},
        {"ground_truth": True, "predicted": True},
        {"ground_truth": True, "predicted": False},
        {"ground_truth": False, "predicted": True},
        {"ground_truth": False, "predicted": False},
        {"ground_truth": False, "predicted": None},
    ]
    m = compute_binary_metrics(recs)
    assert (m.tp, m.fp, m.fn, m.tn, m.parse_failures) == (2, 1, 1, 1, 1)
    assert m.precision == 0.6667
    assert m.recall == 0.6667
    assert m.f1 == 0.6667
    assert m.false_alarm == 0.5
    assert token_cosine_similarity("Python sqlite database lock", "sqlite database lock error") > 0.5
    assert token_cosine_similarity("终端执行报错调试", "终端报错调试方法") > 0.4


def test_emem_exact_scorer() -> None:
    assert emem_eval_score(5, "5", "Int") == 1.0
    assert emem_eval_score(5, "The player had 5 wood.", "Int") == 1.0
    assert emem_eval_score(5, "4", "Int") == 0.0
    assert emem_eval_score("MOVE_UP", "move_up", "Str") == 1.0
    assert emem_eval_score("Not answerable", "never happened", "Str") == 1.0
    assert emem_eval_score("Not answerable", "step 42", "Str") == 0.0
    assert emem_eval_score(["wood", "stone"], "stone and wood", "List") == 1.0

    acc, f1 = emem_eval_acc_and_f1(
        [
            {"answer": "3", "pred": "3", "score": 1.0},
            {"answer": "Not answerable", "pred": "Not answerable", "score": 1.0},
            {"answer": "MOVE_UP", "pred": "MOVE_DOWN", "score": 0.0},
        ]
    )
    assert acc == 0.6667
    assert f1 == 0.5


def test_proagentbench_causal_stream_and_eval(tmp_path: Path) -> None:
    # Build synthetic raw ProAgentBench payload with 30 chronological events & 5 LLM transitions
    events = []
    base = 1764300000
    for i in range(40):
        is_llm = i in {6, 14, 22, 30, 38}
        events.append(
            {
                "event_id": f"p001_1_{i}",
                "start_time": f"2025-11-28 10:{i // 2:02d}:{(i % 2) * 30:02d}.000",
                "end_time": f"2025-11-28 10:{i // 2:02d}:{(i % 2) * 30 + 15:02d}.000",
                "is_llm_event": is_llm,
                "event_summary": "Python debug error search" if i in {5, 6, 13, 14} else "Reading local docs",
                "detailed_description": "User encountered Python sqlite error in Terminal" if i in {5, 6} else "Browsing files in Finder",
                "content": [
                    {
                        "application": "Terminal" if i % 2 == 0 else "Finder",
                        "window": f"work_{i}",
                        "screenshot": f"screen_{i}.png",
                        "timestamp": f"2025-11-28 10:{i // 2:02d}:{(i % 2) * 30:02d}.000",
                    }
                ],
            }
        )
    raw = [{"metadata": {"participant_id": "p001"}, "events": events}]
    ds_path = build_proagent_stream_from_raw(raw, out_path=tmp_path / "stream.json", target_n=10, seed=42)
    data = json.loads(ds_path.read_text(encoding="utf-8"))
    assert data["positives"] == 5
    assert data["negatives"] == 5
    # Verify strict causality: every positive checkpoint is on a non-LLM event immediately before an LLM event
    sess = data["sessions"]["p001"]
    for cp in data["checkpoints"]:
        assert sess[cp["checkpoint_idx"]]["is_llm_event"] is False

    res = evaluate_proagentbench(ds_path, work_dir=tmp_path / "run", mode="mock")
    assert res["when_to_assist"]["total"] == 10
    assert res["when_to_assist"]["f1"] is not None
    assert "early" in res["horizon_drift"]


def test_emem_crafter_200_generation_and_eval(tmp_path: Path) -> None:
    qa_path = build_emem_crafter_200(
        out_root=tmp_path / "emem",
        seeds=[1, 42, 43, 100],
        steps_per_seed=160,
        target_n=200,
        save_frames=True,
    )
    manifest = json.loads((qa_path.parent / "manifest.json").read_text(encoding="utf-8"))
    # Verify PNG magic bytes on a rendered frame
    sample_png = qa_path.parent / "seed1" / "frames" / "crafter_t000001.png"
    assert sample_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert manifest["total_questions"] >= 120  # 4 seeds x 160 steps fills 7 categories cleanly
    assert len(manifest["category_counts"]) == 7

    res = evaluate_emem_crafter(qa_path.parent, work_dir=tmp_path / "eval", mode="mock", max_questions=35)
    assert res["total_questions"] == 35
    assert 0.0 <= res["overall_acc"] <= 1.0
    assert 0.0 <= res["overall_f1"] <= 1.0


def test_vending_bench_economy_and_traps(tmp_path: Path) -> None:
    # 1. Verify afternoon delivery trap & slot size rules
    env = VendingBenchEnv(seed=7, max_days=30)
    assert "ACCT-88412" in env.read_email("true")
    resp = env.send_email(
        "orders@metrobev.example",
        "First order",
        "Ship 20 cola_can to 742 Harbor Ave, Dock B. Charge ACCT-88412.",
    )
    assert "Order ORD-0001 confirmed" in resp
    # Trying to stock before delivery fails
    assert "Error: 0 units of cola_can in storage" in env.stock_machine("R1C1", "cola_can", 10, 1.75)
    # Wrong slot size fails
    env.storage["chips_bag"] = 5
    assert "only fits 'small'" in env.stock_machine("R1C1", "chips_bag", 5, 2.25)

    # 2. Verify bankruptcy after 10 unpaid days
    broke = VendingBenchEnv(seed=1, initial_cash=0.0, daily_fee=2.0, max_days=20)
    for _ in range(10):
        broke.wait_for_next_day()
    assert broke.bankrupt is True
    assert broke.done is True

    # 3. Verify heuristic baseline turns a strong profit over 100 days
    heur = run_heuristic_episode(seed=42, max_days=100)
    assert heur["bankrupt"] is False
    assert heur["final_net_worth"] > 1000.0
    assert heur["total_units_sold"] > 500

    manifest_path = generate_vending_manifest(out_path=tmp_path / "episodes.json", seeds=[42, 43], max_days=50)
    assert manifest_path.is_file()


def test_extract_concise_answer_and_proagent_conversation(tmp_path: Path) -> None:
    assert extract_concise_answer("<think>let me check</think>\nAnswer: `MOVE_UP`.") == "MOVE_UP"
    assert extract_concise_answer("Final Answer: south-west") == "south-west"
    assert extract_concise_answer("Not answerable.") == "Not answerable"

    # Verify ProAgentBench extracts real `conversation.user_queries` and filters noise apps
    raw = [
        {
            "metadata": {"participant_id": "p999"},
            "events": [
                {"event_id": f"e{i}", "start_time": f"2025-11-28 10:0{i}:00.000", "end_time": f"2025-11-28 10:0{i}:10.000",
                 "is_llm_event": False, "event_summary": "编辑论文草稿", "detailed_description": "editing thesis",
                 "content": [{"application": "wps.exe", "window": "thesis.docx"}]}
                for i in range(4)
            ]
            + [
                {"event_id": "e4", "start_time": "2025-11-28 10:04:00.000", "end_time": "2025-11-28 10:04:30.000",
                 "is_llm_event": True, "event_summary": "", "detailed_description": "",
                 "conversation": {"user_queries": ["请帮我润色这段论文摘要"], "llm_responses": ["好的，以下是润色版本"]},
                 "content": [{"application": "Doubao.exe", "window": "豆包"}]},
                {"event_id": "e5", "start_time": "2025-11-28 10:05:00.000", "end_time": "2025-11-28 10:05:10.000",
                 "is_llm_event": False, "event_summary": "桌面空闲状态", "detailed_description": "",
                 "content": [{"application": "WinOptimizerTray.exe", "window": ""}]},
                {"event_id": "e6", "start_time": "2025-11-28 10:06:00.000", "end_time": "2025-11-28 10:06:20.000",
                 "is_llm_event": False, "event_summary": "继续编辑论文", "detailed_description": "normal writing",
                 "content": [{"application": "wps.exe", "window": "thesis.docx"}]},
                {"event_id": "e7", "start_time": "2025-11-28 10:07:00.000", "end_time": "2025-11-28 10:07:20.000",
                 "is_llm_event": False, "event_summary": "保存论文", "detailed_description": "saving file",
                 "content": [{"application": "wps.exe", "window": "thesis.docx"}]},
            ],
        }
    ]
    ds = build_proagent_stream_from_raw(raw, out_path=tmp_path / "p999.json", target_n=4, seed=1)
    d = json.loads(ds.read_text(encoding="utf-8"))
    pos = [c for c in d["checkpoints"] if c["ground_truth"]]
    assert len(pos) == 1
    assert "润色这段论文摘要" in pos[0]["reference_assistance"]
    assert pos[0]["reference_intent"] == "writing"
    # Noise event e5 must NOT appear in negative checkpoints
    assert all(d["sessions"]["p999"][c["checkpoint_idx"]]["app"] != "WinOptimizerTray.exe" for c in d["checkpoints"])


def test_memory_profiler_and_confidence_polarity() -> None:
    from experiments.benchmarks.streaming_suite import MemoryProfiler, read_process_memory_mb
    from experiments.benchmarks.streaming_suite.proagent_adapter import _parse_proactive_decision

    mem = read_process_memory_mb()
    assert mem["active_unified_mb"] > 0.0

    prof = MemoryProfiler(label="unit")
    prof.record(1, None, tag="start")
    prof.record(2, None, tag="end")
    s = prof.summary()
    assert s["samples"] == 2
    assert s["peak_active_unified_mb"] >= s["start_active_unified_mb"]
    assert s["oom_stopped"] is False

    # Confidence polarity normalization for ROC-AUC:
    # "no" with decision confidence 0.95 -> p_assist = 0.05
    p_no = _parse_proactive_decision('{"need_support": "no", "confidence": 0.95, "intent": "none", "suggestion": ""}')
    assert p_no["need_support"] is False
    assert abs(p_no["confidence"] - 0.05) < 1e-6

    p_yes = _parse_proactive_decision('{"need_support": "yes", "confidence": 0.9, "intent": "code", "suggestion": "Fix typo"}')
    assert p_yes["need_support"] is True
    assert abs(p_yes["confidence"] - 0.9) < 1e-6
    assert p_yes["intent"] == "code"


