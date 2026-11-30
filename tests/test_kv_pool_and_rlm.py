"""Tests for GlobalKVPool (evict_main / cap_parallel / spill_main), batched subagents,
chronological search/timeline, and Seatbelt read-only CONTEXT_DIR mounting."""

from __future__ import annotations

from core.control import Strategy, get_spec
from core.harness.pool import GlobalKVPool, estimate_stream_geometry
from core.harness.streaming import StreamingLLM
from core.memory import FolderIndex, MemoryFolder
from core.sandbox import SandboxedRepl


def _prefilled_tiny_stream(tiny_llm, budget: int = 2048, n_turns: int = 18) -> StreamingLLM:
    model, tok = tiny_llm
    s = StreamingLLM(model, tok, "You are a concise assistant.", budget=budget)
    for i in range(n_turns):
        s.feed(f"Observation #{i}: " + ("alpha beta gamma delta epsilon " * 14))
    return s


def test_global_kv_pool_evict_main_shrinks_and_restores_ceiling(tiny_llm):
    s = _prefilled_tiny_stream(tiny_llm, budget=2048, n_turns=16)
    ctx_before = s.context
    assert ctx_before > 1200

    kv_per_tok, fixed = estimate_stream_geometry(s)
    # Pool sized tightly at ~1500 tokens equivalent so reserving 2 slots of 512 tokens forces eviction
    pool_mb = (1500 * kv_per_tok + fixed) / (1024**2)
    pool = GlobalKVPool(policy="evict_main", pool_mb=pool_mb, min_main_window=256)

    with pool.reserve(s, requested_slots=2, sub_budget_tokens=512) as res:
        assert res.policy == "evict_main"
        assert res.evicted_tokens > 0
        assert s.context < ctx_before
        assert res.granted_slots >= 1
        assert all(c.size < s.budget for c in s.windows)

    # After sub-agents exit, main's ceiling is restored to full budget so it can grow back
    assert all(c.size == s.budget for c in s.windows)
    s.feed("A new observation after the sub-agent finishes.")
    assert s.context > res.main_tokens_during


def test_global_kv_pool_cap_parallel_preserves_main_context(tiny_llm):
    s = _prefilled_tiny_stream(tiny_llm, budget=2048, n_turns=16)
    ctx_before = s.context
    kv_per_tok, fixed = estimate_stream_geometry(s)
    # Pool only has headroom for ~1 sub-agent slot beyond main's live context
    pool_mb = (ctx_before * kv_per_tok + fixed + (512 * kv_per_tok + fixed)) / (1024**2)
    pool = GlobalKVPool(policy="cap_parallel", pool_mb=pool_mb)

    with pool.reserve(s, requested_slots=4, sub_budget_tokens=512) as res:
        assert res.policy == "cap_parallel"
        assert res.evicted_tokens == 0
        assert s.context == ctx_before
        assert res.granted_slots == 1


def test_global_kv_pool_spill_main_frees_ram_and_restores_exact_state(tiny_llm, tmp_path):
    s = _prefilled_tiny_stream(tiny_llm, budget=2048, n_turns=14)
    ctx_before = s.context
    tokens_before = list(s.tokens)
    bytes_before = s.cache_bytes
    assert bytes_before > 0

    kv_per_tok, fixed = estimate_stream_geometry(s)
    pool_mb = (4 * (512 * kv_per_tok + fixed)) / (1024**2)
    pool = GlobalKVPool(policy="spill_main", pool_mb=pool_mb, spill_dir=tmp_path / "spill")

    with pool.reserve(s, requested_slots=4, sub_budget_tokens=512) as res:
        assert res.policy == "spill_main"
        assert res.granted_slots == 4
        assert res.main_tokens_during == 0
        assert s.cache_bytes == 0  # main KV fully offloaded to SSD during sub-agent burst

    # Exact main KV state restored after sub-agent exits
    assert s.context == ctx_before
    assert s.tokens == tokens_before
    assert s.cache_bytes > 0
    assert not list((tmp_path / "spill").glob("*.safetensors"))  # temp spill file cleaned up


def test_global_kv_pool_auto_policy_branches(tiny_llm, tmp_path):
    s = _prefilled_tiny_stream(tiny_llm, budget=2048, n_turns=14)
    ctx_before = s.context
    kv_per_tok, fixed = estimate_stream_geometry(s)
    slot_bytes = 512 * kv_per_tok + fixed
    main_bytes = s.cache_bytes

    # 1) Default policy is "auto"
    assert GlobalKVPool().policy == "auto"

    # 2) Single quick sub-call with >=1 slot headroom -> cap_parallel (0 ms, 0 eviction)
    pool_room = GlobalKVPool(
        pool_mb=(main_bytes + slot_bytes) / (1024**2),
        spill_dir=tmp_path / "spill1",
    )
    with pool_room.reserve(s, requested_slots=1, sub_budget_tokens=512, num_tasks=1) as res:
        assert res.policy == "auto"
        assert res.resolved_policy == "cap_parallel"
        assert res.evicted_tokens == 0
        assert res.granted_slots == 1

    # 3) Multi-batch burst (>=3 tasks) where spilling unlocks higher B -> spill_main (100% lossless)
    pool_burst = GlobalKVPool(
        pool_mb=(main_bytes + slot_bytes) / (1024**2),
        spill_dir=tmp_path / "spill2",
    )
    with pool_burst.reserve(s, requested_slots=4, sub_budget_tokens=512, num_tasks=8) as res:
        assert res.policy == "auto"
        assert res.resolved_policy == "spill_main"
        assert res.granted_slots >= 2
        assert s.cache_bytes == 0
    assert s.context == ctx_before
    assert s.cache_bytes > 0

    # 4) Single quick sub-call with ZERO headroom -> evict_main fallback (avoids SSD round-trip)
    pool_tight = GlobalKVPool(
        pool_mb=(ctx_before * kv_per_tok + fixed + slot_bytes // 4) / (1024**2),
        min_main_window=256,
        spill_dir=tmp_path / "spill3",
    )
    with pool_tight.reserve(s, requested_slots=1, sub_budget_tokens=512, num_tasks=1) as res:
        assert res.policy == "auto"
        assert res.resolved_policy == "evict_main"
        assert res.evicted_tokens > 0
        assert s.context < ctx_before
    assert all(c.size == s.budget for c in s.windows)


def test_chronological_search_and_timeline(tmp_path):
    folder = MemoryFolder(tmp_path / "memory")
    index = FolderIndex(folder, tmp_path / "index.db")
    folder.log_observation("[OBS 09:00] Slack — #ops\nPrimary Redis port is 6379.", ts=1_700_000_000.0)
    folder.log_observation("[OBS 11:00] Slack — #ops\nPrimary Redis port is 6480.", ts=1_700_007_200.0)

    hits = index.search("Primary Redis port", k=5, chronological=True)
    assert len(hits) == 2
    assert "6379" in hits[0]["text"]
    assert "6480" in hits[1]["text"]

    tl = index.timeline(limit=10)
    assert len(tl) == 2
    assert "09:00" in tl[0]["summary"] and "11:00" in tl[1]["summary"]
    index.close()


def test_sandbox_context_dir_readonly_and_batched_subagents_ipc(tmp_path):
    mem_dir = tmp_path / "memory"
    ctx_dir = tmp_path / "tmp_context"
    mem_dir.mkdir()
    ctx_dir.mkdir()
    (ctx_dir / "doc.txt").write_text("SECRET_NEEDLE_42")
    outside = tmp_path / "private.txt"
    outside.write_text("DO_NOT_READ")

    seen_calls = []

    def fake_subagents(tasks, max_tokens=300):
        seen_calls.append((len(tasks), max_tokens))
        return [f"ANS:{t['prompt']}:{len(t['context'])}" for t in tasks]

    repl = SandboxedRepl(
        mem_dir,
        handlers={
            "subagents": fake_subagents,
            "timeline": lambda limit=30: [{"path": "log/1.md", "summary": "ok"}],
        },
        extra_read_only=(ctx_dir,),
    )
    try:
        # 1. Read-only CONTEXT_DIR is readable
        out = repl.run("print((CONTEXT_DIR / 'doc.txt').read_text())")
        assert "SECRET_NEEDLE_42" in out

        # 2. Writing to CONTEXT_DIR is denied by macOS Seatbelt kernel sandbox
        out_w = repl.run("(CONTEXT_DIR / 'hack.txt').write_text('x')")
        assert "PermissionError" in out_w or "Operation not permitted" in out_w

        # 3. Reading outside both memory and CONTEXT_DIR is denied by kernel sandbox
        out_o = repl.run(f"open({str(outside)!r}).read()")
        assert "PermissionError" in out_o or "Operation not permitted" in out_o

        # 4. Batched subagents() & timeline() RPC work cleanly
        out_b = repl.run("print(subagents([('p1', 'abc'), ('p2', 'defgh')], max_tokens=64))")
        assert "ANS:p1:3" in out_b and "ANS:p2:5" in out_b
        assert seen_calls == [(2, 64)]
        assert "log/1.md" in repl.run("print(timeline(5))")
    finally:
        repl.close()


def test_strategy_max_subagent_parallel_scales_monotonically():
    assert get_spec(Strategy.FULL_BURST).max_subagent_parallel == 4
    assert get_spec(Strategy.ECO_CRUISE).max_subagent_parallel == 2
    assert get_spec(Strategy.PAUSE_WARM).max_subagent_parallel == 0
    assert get_spec(Strategy.TRIM_MEMORY).max_subagent_parallel == 0
    assert get_spec(Strategy.EVICT_COLD).max_subagent_parallel == 0
