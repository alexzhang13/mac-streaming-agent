import mlx.core as mx
import mlx.nn as nn
import pytest

from core.harness.streaming import SinkCache

ROPE = nn.RoPE(8)  # rotates the first 8 of the 16 key features, like a partial rotary embedding
RAW = mx.random.normal((1, 2, 5000, 16))  # every token's key before it is rotated


def feed(cache, start, n):
    """Feed tokens start..start+n the way an attention layer does. Returns (keys, token ids held)."""
    cache.evict_for_space(n)
    keys = ROPE(RAW[:, :, start : start + n, :], offset=cache.offset)
    ids = mx.broadcast_to(mx.arange(start, start + n).reshape(1, 1, n, 1), (1, 2, n, 1))
    keys, values = cache.update_and_fetch(keys, ids)
    return keys, values[0, 0, :, 0].tolist()


@pytest.mark.parametrize("chunk", [1, 7, 256])
def test_holds_the_sink_and_the_most_recent_tokens_at_their_cache_positions(chunk):
    keep, size, total = 10, 1024, RAW.shape[2]
    cache, seen = SinkCache(keep, size, ROPE), 0
    while seen < total:
        n = min(chunk, total - seen)
        keys, held = feed(cache, seen, n)
        seen += n

        sink, window = held[:keep], held[keep:]
        assert sink == list(range(min(keep, seen)))
        assert window == list(range(seen - len(window), seen))
        assert len(held) <= size
        assert len(held) == seen or len(held) > size - SinkCache.block
        assert cache.offset == len(held)

    # Each key is rotated to its index in the cache, wherever it was in the stream.
    expected = ROPE(RAW[:, :, mx.array(held), :])
    assert mx.allclose(keys, expected, atol=1e-3)


def test_rejects_more_tokens_than_the_window_holds():
    cache = SinkCache(keep=10, size=300, rope=ROPE)
    feed(cache, 0, 10)
    with pytest.raises(ValueError):
        cache.evict_for_space(291)


def test_does_not_evict_on_its_own():
    cache = SinkCache(keep=10, size=300, rope=ROPE)
    feed(cache, 0, 300)
    key = RAW[:, :, 300:301, :]
    with pytest.raises(ValueError):
        cache.update_and_fetch(key, key)


# The tests below run the whole harness on a tiny random model (see conftest.py).

TOOLS = [{"type": "function", "function": {"name": "notify", "description": "Tell the user.", "parameters": {}}}]


def greedy(logprobs):
    return mx.argmax(logprobs, axis=-1)


def stream(tiny_llm, prompt="You are a test.", budget=1024):
    from core.harness.streaming import StreamingLLM

    return StreamingLLM(*tiny_llm, prompt, budget=budget, sampler=greedy, tools=TOOLS)


def test_turns_can_be_fed_without_a_reply_and_tools_sit_in_the_sink(tiny_llm):
    llm = stream(tiny_llm)
    _, tokenizer = tiny_llm
    assert "<function=example_function_name>" in tokenizer.decode(llm.sink)  # the template's tool format
    llm.feed("[OBS 1] Notes")
    llm.feed("<tool_response>\nok\n</tool_response>")  # the template refuses to render this turn on its own
    assert tokenizer.decode(llm.tokens[len(llm.sink) :]) == (
        "<|im_start|>user\n[OBS 1] Notes<|im_end|>\n<|im_start|>user\n<tool_response>\nok\n</tool_response><|im_end|>\n"
    )
    "".join(llm.respond(max_tokens=4))
    llm.feed("next")
    history = tokenizer.decode(llm.tokens)
    assert history.count("<|im_start|>assistant\n") == 1 and history.endswith("<|im_end|>\n<|im_start|>user\nnext<|im_end|>\n")


def test_a_saved_stream_continues_exactly_where_it_stopped(tiny_llm, tmp_path):
    first, path = stream(tiny_llm), tmp_path / "kv.safetensors"
    for i in range(30):
        first.feed(f"[OBS {i}] the user is writing about topic number {i}. " * 3)
    "".join(first.respond(max_tokens=8))
    assert len(first.tokens) > first.budget >= first.context  # the window has already slid
    first.save(path, tag="tiny")

    second = stream(tiny_llm)
    assert second.restore(path, tag="tiny") == "restored"
    assert second.context == first.context and second.pending == first.pending
    assert second.tokens == first.tokens[: len(first.sink)] + first.tokens[-(first.context - len(first.sink)) :]
    assert "".join(second.reply("and then?", max_tokens=12)) == "".join(first.reply("and then?", max_tokens=12))


def test_a_saved_stream_is_replayed_under_a_new_prompt_and_dropped_for_another_model(tiny_llm, tmp_path):
    first, path = stream(tiny_llm), tmp_path / "kv.safetensors"
    for i in range(6):
        first.feed(f"[OBS {i}] the user is reading page {i}.")
    first.save(path, tag="tiny")
    window = first.tokens[len(first.sink) :]

    changed = stream(tiny_llm, prompt="You are a different test.")
    assert changed.restore(path, tag="tiny") == "replayed"
    assert changed.tokens == changed.sink + window

    other = stream(tiny_llm)
    assert other.restore(path, tag="another model") == "fresh" and other.context == 0
    assert other.restore(tmp_path / "missing.safetensors", tag="tiny") == "fresh"


def test_pace_runs_after_every_step_and_can_stop_a_reply(tiny_llm):
    llm, steps = stream(tiny_llm), []

    def pace(tokens):
        steps.append(tokens)
        if len(steps) == 6:
            raise InterruptedError

    llm.feed("hello")
    llm.pace = pace
    with pytest.raises(InterruptedError):
        "".join(llm.respond(max_tokens=50))
    assert steps[0] > 1 and steps[1:] == [1] * 5  # the reply's opening tokens in one step, then one at a time
    llm.pace = None
    llm.feed("still usable")  # the cut reply was closed, so the stream is still well formed
    assert tiny_llm[1].decode(llm.tokens).endswith("<|im_end|>\n<|im_start|>user\nstill usable<|im_end|>\n")


def test_a_turn_can_be_taken_back_as_if_the_model_had_never_read_it(tiny_llm):
    took, never = stream(tiny_llm), stream(tiny_llm)
    for llm in (took, never):
        llm.feed("[OBS 1] the user is writing the results section.")
    mark, context = took.mark(), took.context
    "".join(took.reply("[TICK] anything to do?", max_tokens=20))
    took.feed("<tool_response>\nok\n</tool_response>")
    "".join(took.respond(max_tokens=20))
    assert took.context > context
    took.rollback(mark)
    assert took.tokens == never.tokens and took.context == context and took.pending == never.pending
    assert took.fed > never.fed  # what was read is still counted
    # Attention and recurrent layers are both back where they were: the same reply, token for token.
    assert "".join(took.reply("and then?", max_tokens=12)) == "".join(never.reply("and then?", max_tokens=12))

    # A turn long enough to push old tokens out: they stay out, and what is left is the newest of what was there.
    for i in range(8):
        took.feed(f"[OBS {i}] the user is reading page {i} of the manual. " * 3)
    mark, context, before = took.mark(), took.context, list(took.tokens)
    took.feed("[TICK] " + "a long turn " * 150)
    took.rollback(mark)
    assert took.tokens == before and len(took.sink) < took.context < context
    start, end = took.window[1]
    assert end == len(took.tokens) and end - start == took.context - len(took.sink)
    took.feed("still usable")
    assert tiny_llm[1].decode(took.tokens).endswith("<|im_end|>\n<|im_start|>user\nstill usable<|im_end|>\n")


def test_ring_sink_cache_is_preallocated_and_zero_copy_on_eviction(tiny_llm):
    from core.harness.streaming import RingSinkCache, StreamingLLM

    llm = StreamingLLM(*tiny_llm, "Compact system prompt.", budget=1024, sampler=greedy, tools=TOOLS, use_ring=True)
    # Pre-allocated upfront: exact capacity == budget (includes sink + window)
    assert all(isinstance(c, RingSinkCache) for c in llm.windows)
    assert all(c.keys.shape[2] == 1024 and c.values.shape[2] == 1024 for c in llm.windows)
    initial_kv_bytes = sum(c.nbytes for c in llm.windows)
    assert initial_kv_bytes > 0

    for i in range(40):
        llm.feed(f"[OBS {i}] editing chapter {i} of the paper. " * 3)
    "".join(llm.respond(max_tokens=10))

    assert len(llm.tokens) > llm.budget
    assert llm.context == llm.budget
    # Attention KV ring buffers never grew or reallocated; eviction moved 0 bytes
    assert sum(c.nbytes for c in llm.windows) == initial_kv_bytes
    assert llm.data_movement_stats()["cum_evict_copy_gb"] == 0.0
    assert all(c.total_evict_bytes == 0 for c in llm.windows)


def test_ring_stream_matches_legacy_sink_cache_before_wrap_and_stays_exact(tiny_llm):
    from core.harness.streaming import StreamingLLM

    ring = StreamingLLM(*tiny_llm, "You are a test.", budget=1024, sampler=greedy, tools=TOOLS, use_ring=True)
    legacy = StreamingLLM(*tiny_llm, "You are a test.", budget=1024, sampler=greedy, tools=TOOLS, use_ring=False)

    for i in range(4):
        ring.feed(f"[OBS {i}] topic {i} details.")
        legacy.feed(f"[OBS {i}] topic {i} details.")
    assert "".join(ring.reply("summarize", max_tokens=16)) == "".join(legacy.reply("summarize", max_tokens=16))


@pytest.mark.parametrize("kv_mode", ["bf16", "q8", "q4"])
def test_specialized_8k_ring_flash_attention_parity(kv_mode):
    from core.harness.streaming import RingSinkCache

    budget, keep = 8192, 64
    rope = nn.RoPE(dims=64, traditional=False, base=1e7)
    cache = RingSinkCache(keep, budget, rope, n_kv_heads=4, head_dim=256, dtype=mx.bfloat16, kv_mode=kv_mode)
    assert cache.uses_specialized_metal

    mx.random.seed(42)
    # Fill sink + wrap cleanly across the end of the 8192-slot ring buffer
    k_sink = mx.random.normal((1, 4, keep, 256)).astype(mx.bfloat16)
    v_sink = mx.random.normal((1, 4, keep, 256)).astype(mx.bfloat16)
    cache.append_unrotated(k_sink, v_sink)

    # Fast-forward ring pointer near end of buffer so next append wraps around physical slot 8191 -> 64
    cache.ring_start = budget - 12
    cache.write_pos = budget - 12
    cache.offset = keep
    k_win = mx.random.normal((1, 4, 32, 256)).astype(mx.bfloat16)
    v_win = mx.random.normal((1, 4, 32, 256)).astype(mx.bfloat16)
    cache.append_unrotated(k_win, v_win)

    q_rot = rope(mx.random.normal((1, 16, 1, 256)).astype(mx.bfloat16), offset=cache.offset - 1)
    out = cache.attend(q_rot, scale=256.0**-0.5)
    mx.eval(out)

    k_ref = rope(mx.concatenate([k_sink, k_win], axis=2), offset=0)
    v_ref = mx.concatenate([v_sink, v_win], axis=2)
    ref = mx.fast.scaled_dot_product_attention(q_rot, k_ref, v_ref, scale=256.0**-0.5)
    mx.eval(ref)

    cos = float(
        mx.sum(ref.astype(mx.float32) * out.astype(mx.float32))
        / (mx.linalg.norm(ref.astype(mx.float32)) * mx.linalg.norm(out.astype(mx.float32)))
    )
    assert cos > (0.9999 if kv_mode != "q4" else 0.98)


@pytest.mark.parametrize("kv_mode", ["bf16", "q8", "q4"])
def test_fused_ring_fa_v3_parity_and_in_place_write(kv_mode):
    from core.harness.streaming import RingSinkCache

    budget, keep = 8192, 64
    rope = nn.RoPE(dims=64, traditional=False, base=1e7)
    q_norm = nn.RMSNorm(256, eps=1e-6)
    k_norm = nn.RMSNorm(256, eps=1e-6)
    mx.random.seed(123)
    q_norm.weight = mx.random.normal((256,)).astype(mx.bfloat16)
    k_norm.weight = mx.random.normal((256,)).astype(mx.bfloat16)

    cache = RingSinkCache(keep, budget, rope, n_kv_heads=4, head_dim=256, dtype=mx.bfloat16, kv_mode=kv_mode)
    k_sink = mx.random.normal((1, 4, keep, 256)).astype(mx.bfloat16)
    v_sink = mx.random.normal((1, 4, keep, 256)).astype(mx.bfloat16)
    cache.append_unrotated(k_sink, v_sink)

    # Position ring right before physical wrap so step 1 & step 2 straddle budget -> keep
    cache.ring_start = budget - 10
    cache.write_pos = budget - 10
    cache.offset = keep
    k_win = mx.random.normal((1, 4, 24, 256)).astype(mx.bfloat16)
    v_win = mx.random.normal((1, 4, 24, 256)).astype(mx.bfloat16)
    cache.append_unrotated(k_win, v_win)

    k_hist = mx.concatenate([k_sink, k_win], axis=2)
    v_hist = mx.concatenate([v_sink, v_win], axis=2)

    # Run 3 consecutive fused v3 decode steps so step 2 & 3 read back what step 1 & 2 wrote in-place!
    for _ in range(3):
        q_proj_out = mx.random.normal((1, 1, 16 * 256 * 2)).astype(mx.bfloat16)
        k_raw = mx.random.normal((1, 1, 4 * 256)).astype(mx.bfloat16)
        v_raw = mx.random.normal((1, 1, 4 * 256)).astype(mx.bfloat16)

        cache.evict_for_space(1)
        out = cache.append_and_attend_fused(
            q_proj_out, k_raw, v_raw, q_norm.weight, k_norm.weight, scale=256.0**-0.5, eps=1e-6
        )
        mx.eval(out)

        # Exact reference Qwen3NextAttention forward pass
        q_split, gate = mx.split(q_proj_out.reshape(1, 1, 16, -1), 2, axis=-1)
        gate = gate.reshape(1, 1, -1)
        q_ref = rope(q_norm(q_split).transpose(0, 2, 1, 3), offset=int(k_hist.shape[2]))
        k_new_norm = k_norm(k_raw.reshape(1, 1, 4, 256)).transpose(0, 2, 1, 3)
        v_new_t = v_raw.reshape(1, 1, 4, 256).transpose(0, 2, 1, 3)
        k_hist = mx.concatenate([k_hist, k_new_norm], axis=2)
        v_hist = mx.concatenate([v_hist, v_new_t], axis=2)
        k_ref = rope(k_hist, offset=0)
        ref = mx.fast.scaled_dot_product_attention(q_ref, k_ref, v_hist, scale=256.0**-0.5)
        ref = ref.transpose(0, 2, 1, 3).reshape(1, 1, -1) * mx.sigmoid(gate)
        mx.eval(ref)

        cos = float(
            mx.sum(ref.astype(mx.float32) * out.astype(mx.float32))
            / (mx.linalg.norm(ref.astype(mx.float32)) * mx.linalg.norm(out.astype(mx.float32)))
        )
        assert cos > (0.9999 if kv_mode != "q4" else 0.985), f"kv_mode={kv_mode} cos={cos}"


@pytest.mark.parametrize("kv_mode", ["bf16", "q8", "q4"])
def test_fused_ring_fa_v4_edge_cases_and_outlier_safety(kv_mode):
    """Verify 2-stage Ring-FA v4 across length=1, sink-fill, exact full-wrap, and high-magnitude V outliers."""
    from core.harness.streaming import RingSinkCache

    budget, keep = 8192, 64
    rope = nn.RoPE(dims=64, traditional=False, base=1e7)
    q_norm = nn.RMSNorm(256, eps=1e-6)
    k_norm = nn.RMSNorm(256, eps=1e-6)
    mx.random.seed(999)
    q_norm.weight = mx.ones((256,), dtype=mx.bfloat16)
    k_norm.weight = mx.ones((256,), dtype=mx.bfloat16)

    # Case 1: Brand-new cache (length=1, then length=2) — tests prev_len=0 & prev_len=1!
    cache = RingSinkCache(keep, budget, rope, n_kv_heads=4, head_dim=256, dtype=mx.bfloat16, kv_mode=kv_mode)
    k_hist, v_hist = None, None
    for step in range(3):
        q_proj_out = mx.random.normal((1, 1, 16 * 512)).astype(mx.bfloat16)
        k_raw = mx.random.normal((1, 1, 4 * 256)).astype(mx.bfloat16)
        # Inject large outlier scale (50x) on V to prove overflow-proof float32 accum + normalized fp16 partial_o!
        v_raw = (mx.random.normal((1, 1, 4 * 256)) * 50.0).astype(mx.bfloat16)
        cache.evict_for_space(1)
        out = cache.append_and_attend_fused(
            q_proj_out, k_raw, v_raw, q_norm.weight, k_norm.weight, scale=256.0**-0.5, eps=1e-6
        )
        mx.eval(out)
        assert not bool(mx.any(mx.isnan(out))) and not bool(mx.any(mx.isinf(out)))

        q_split, gate = mx.split(q_proj_out.reshape(1, 1, 16, -1), 2, axis=-1)
        gate = gate.reshape(1, 1, -1)
        q_ref = rope(q_norm(q_split).transpose(0, 2, 1, 3), offset=step)
        kn = k_norm(k_raw.reshape(1, 1, 4, 256)).transpose(0, 2, 1, 3)
        vn = v_raw.reshape(1, 1, 4, 256).transpose(0, 2, 1, 3)
        k_hist = kn if k_hist is None else mx.concatenate([k_hist, kn], axis=2)
        v_hist = vn if v_hist is None else mx.concatenate([v_hist, vn], axis=2)
        ref = mx.fast.scaled_dot_product_attention(q_ref, rope(k_hist, offset=0), v_hist, scale=256.0**-0.5)
        ref = ref.transpose(0, 2, 1, 3).reshape(1, 1, -1) * mx.sigmoid(gate)
        mx.eval(ref)
        cos = float(
            mx.sum(ref.astype(mx.float32) * out.astype(mx.float32))
            / (mx.linalg.norm(ref.astype(mx.float32)) * mx.linalg.norm(out.astype(mx.float32)))
        )
        assert cos > (0.9999 if kv_mode != "q4" else 0.985), f"step={step} kv_mode={kv_mode} cos={cos}"

    # Case 2: Exact full-capacity wrap-around (offset == budget, ring_start == keep, wpos == budget - 1)
    cache2 = RingSinkCache(keep, budget, rope, n_kv_heads=4, head_dim=256, dtype=mx.bfloat16, kv_mode=kv_mode)
    k_full = mx.random.normal((1, 4, budget, 256)).astype(mx.bfloat16)
    v_full = mx.random.normal((1, 4, budget, 256)).astype(mx.bfloat16)
    cache2.append_unrotated(k_full, v_full)
    assert cache2.offset == budget and cache2.ring_start == keep and cache2.write_pos == keep
    # Trigger 2 consecutive evict-and-decode steps across exact ring_start == keep boundary!
    k_log, v_log = k_full, v_full
    for _ in range(2):
        q_proj_out = mx.random.normal((1, 1, 16 * 512)).astype(mx.bfloat16)
        k_raw = mx.random.normal((1, 1, 4 * 256)).astype(mx.bfloat16)
        v_raw = mx.random.normal((1, 1, 4 * 256)).astype(mx.bfloat16)
        cache2.evict_for_space(1)
        out = cache2.append_and_attend_fused(
            q_proj_out, k_raw, v_raw, q_norm.weight, k_norm.weight, scale=256.0**-0.5, eps=1e-6
        )
        mx.eval(out)
        kn = k_norm(k_raw.reshape(1, 1, 4, 256)).transpose(0, 2, 1, 3)
        vn = v_raw.reshape(1, 1, 4, 256).transpose(0, 2, 1, 3)
        k_log = mx.concatenate([k_log[:, :, :keep, :], k_log[:, :, keep + 1 :, :], kn], axis=2)
        v_log = mx.concatenate([v_log[:, :, :keep, :], v_log[:, :, keep + 1 :, :], vn], axis=2)
        q_split, gate = mx.split(q_proj_out.reshape(1, 1, 16, -1), 2, axis=-1)
        gate = gate.reshape(1, 1, -1)
        q_ref = rope(q_norm(q_split).transpose(0, 2, 1, 3), offset=budget - 1)
        ref = mx.fast.scaled_dot_product_attention(q_ref, rope(k_log, offset=0), v_log, scale=256.0**-0.5)
        ref = ref.transpose(0, 2, 1, 3).reshape(1, 1, -1) * mx.sigmoid(gate)
        mx.eval(ref)
        cos = float(
            mx.sum(ref.astype(mx.float32) * out.astype(mx.float32))
            / (mx.linalg.norm(ref.astype(mx.float32)) * mx.linalg.norm(out.astype(mx.float32)))
        )
        assert cos > (0.9999 if kv_mode != "q4" else 0.985), f"wrap kv_mode={kv_mode} cos={cos}"





def test_replacing_the_sampler_turns_speculation_off_so_the_reply_is_the_one_it_draws(tiny_llm):
    """Speculation verifies drafts against `sampling`, never against `self.sampler`.

    So a sampler installed after construction would have been ignored while speculation stayed
    on, and the reply would quietly stop being the one that sampler draws. It broke the scripted
    agent tests by splicing draft tokens into their replies ("Q3" -> "pr3"). Replacing the
    sampler now turns speculation off unless it was asked for by name.
    """
    from core.harness.streaming import StreamingLLM

    model, tokenizer = tiny_llm
    llm = StreamingLLM(model, tokenizer, "You are a test.", budget=1024)
    assert llm.speculative  # on by default: no custom sampler, so the distribution is known

    queue = []

    def scripted(logprobs):
        return mx.array([queue.pop(0)])

    llm.sampler = scripted
    assert not llm.speculative and llm._spec is None

    end = next(iter(tokenizer.eos_token_ids))
    queue[:] = tokenizer.encode("Lead with the biggest effect.", add_special_tokens=False) + [end]
    llm.feed("[OBS 1] Results")
    assert "".join(llm.respond(max_tokens=64)) == "Lead with the biggest effect."
    assert not queue  # every token came from the script, none from a draft

    # Asked for by name, it is the caller's business and stays on.
    explicit = StreamingLLM(model, tokenizer, "You are a test.", budget=1024,
                            speculative=True, sampling={"temp": 0.0, "top_p": 0.0, "top_k": 0})
    explicit.sampler = scripted
    assert explicit.speculative


def test_a_stop_on_the_last_chunk_finishes_the_turn_instead_of_crashing(tiny_llm):
    """`pace` commits the chunk before it runs, so a stop on the final one leaves nothing to feed.

    `feed` finishes a stopped turn by running the leftover tokens; when the stop landed on the last
    chunk the leftover is empty, the chunk loop never runs, and `_feed` used to return an unbound
    `logits` -- UnboundLocalError escaping `feed` and killing the agent loop. With a 1 s screen poll
    most background turns are stopped by new observations, so this was reached often.
    """
    from core.harness.streaming import StreamingLLM

    model, tokenizer = tiny_llm
    llm = StreamingLLM(model, tokenizer, "You are a test.", budget=1024, sampler=greedy)

    class Stop(BaseException):
        pass

    # Stop after the chunk that carries the final token, which is what the agent's pacing does.
    total = len(llm._encode(llm.user_open + "a screenful of text" + llm.user_close))
    seen = 0

    def pace(n):
        nonlocal seen
        seen += n
        if seen >= total:
            raise Stop("new observations")

    llm.pace = pace
    before = llm.context
    with pytest.raises(Stop):  # the stop still reaches the caller; it is not swallowed
        llm.feed("a screenful of text")
    assert llm.context > before  # and the turn was left well formed, with its tokens committed

    # An empty feed is now answerable rather than fatal, from any caller.
    llm.pace = None
    assert llm._feed([]) is None


def test_restore_refuses_a_stale_window(tmp_path):
    """An old KV makes the agent answer about an earlier session, so it is discarded.

    Observed 2026-12-03: a 15 800-token cache from a run 40 minutes earlier had the agent
    notifying about a web page the user had long since closed.
    """
    import os
    import time as _time

    from core.harness.streaming import StreamingLLM

    path = tmp_path / "kv.safetensors"
    path.write_bytes(b"not a real cache")
    old = _time.time() - 3600
    os.utime(path, (old, old))

    stream = StreamingLLM.__new__(StreamingLLM)
    assert StreamingLLM.restore(stream, path, tag="m", max_age_s=900) == "stale"


def test_restore_without_a_max_age_still_reads_the_file(tmp_path):
    """The age check is opt-in: callers that do not pass one keep the old behaviour."""
    from core.harness.streaming import StreamingLLM

    path = tmp_path / "kv.safetensors"
    path.write_bytes(b"not a real cache")
    stream = StreamingLLM.__new__(StreamingLLM)
    # Unreadable as a cache, so "fresh" -- but it got past the age gate to find that out.
    assert StreamingLLM.restore(stream, path, tag="m") == "fresh"


def test_restore_of_a_missing_file_is_fresh_not_stale(tmp_path):
    from core.harness.streaming import StreamingLLM

    stream = StreamingLLM.__new__(StreamingLLM)
    assert StreamingLLM.restore(stream, tmp_path / "nope.safetensors", tag="m", max_age_s=900) == "fresh"
