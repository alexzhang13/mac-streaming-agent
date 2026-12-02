"""core/harness/speculative.py: exactness of the GDN rollback and of the speculative sampling rule."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.qwen3_5 import GatedDeltaNet

from core.harness import speculative as spec
from tests.test_fused_decode import _args


def _gdn():
    mx.random.seed(0)
    layer = GatedDeltaNet(_args())
    layer.set_dtype(mx.float32)
    layer.eval()
    mx.eval(layer.parameters())
    return layer


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")
@pytest.mark.parametrize("n_acc", [1, 3, 7])
def test_gdn_rewind_equals_feeding_the_accepted_prefix(n_acc):
    layer = _gdn()
    mx.random.seed(1)
    warm = mx.random.normal((1, 9, 2560)) * 0.5
    xs = mx.random.normal((1, 8, 2560)) * 0.5
    ref, cand = ArraysCache(size=2), ArraysCache(size=2)
    for c in (ref, cand):
        layer(warm, None, c)
    layer(xs[:, :n_acc], None, ref)  # ground truth: only the accepted prefix was ever fed
    spec._REC = []
    try:
        layer(xs, None, cand)  # verify pass over all 8 tokens, recorded
        recs = spec._REC
    finally:
        spec._REC = None
    assert len(recs) == 1

    class _L:  # minimal stand-in: no ring windows, one GDN record
        windows = []

    d = spec.SpecDecoder.__new__(spec.SpecDecoder)
    d.llm = _L()
    d._rewind(recs, n_acc, 8)
    mx.eval(ref.cache, cand.cache)
    assert mx.allclose(cand[0], ref[0], atol=1e-3, rtol=1e-3).item()  # M=1 vs M=8 projection rounding
    assert mx.abs(cand[1] - ref[1]).max().item() < 1e-4


def test_speculative_accept_preserves_the_target_distribution():
    """First emitted token after `next` must follow p0 exactly, whatever the (deterministic) draft."""
    mx.random.seed(0)
    p0 = mx.array([0.5, 0.3, 0.15, 0.05])
    p1 = mx.array([0.1, 0.2, 0.3, 0.4])
    tl = mx.log(mx.stack([p0, p1]))
    for draft_tok in (0, 3):
        counts = [0] * 4
        N = 6000
        for _ in range(N):
            n, nxt = spec.speculative_accept(tl, [9, draft_tok])
            first = draft_tok if n == 2 else nxt
            counts[first] += 1
        emp = [c / N for c in counts]
        for e, p in zip(emp, p0.tolist()):
            assert abs(e - p) < 0.025, (draft_tok, emp)


def test_prompt_lookup_drafts_the_continuation():
    look = spec.PromptLookup()
    look.extend([1, 2, 3, 4, 5, 6, 7, 9, 9, 2, 3, 4])
    assert look.draft(5, 3)[0] == [6, 7, 9]
    assert look.draft(42, 3) == ([], None)
    # copy pointer: hist[1] == 2, so the draft continues the source after it, without a lookup
    assert look.draft(2, 2, ptr=1) == ([3, 4], 2)


def test_target_logits_match_streaming_sampler():
    from mlx_lm.sample_utils import make_sampler

    mx.random.seed(3)
    lp = nn.log_softmax(mx.random.normal((1, 50)) * 3, axis=-1)
    tl = spec.target_logits(lp, 0.7, 0.8, 20)
    allowed = set(mx.where(mx.isfinite(tl[0]), mx.arange(50), -1).tolist()) - {-1}
    sampler = make_sampler(temp=0.7, top_p=0.8, top_k=20)
    seen = {sampler(lp).item() for _ in range(400)}
    assert seen <= allowed


def test_fast_top_p_top_k_equals_mlx_lm_chain():
    from mlx_lm.sample_utils import apply_top_k, apply_top_p

    mx.random.seed(5)
    for scale in (0.5, 2.0, 6.0):
        lp = nn.log_softmax(mx.random.normal((7, 3000)) * scale, axis=-1)
        ref = apply_top_k(apply_top_p(lp, 0.8), 20) * (1 / 0.7)
        got = spec.target_logits(lp, 0.7, 0.8, 20)
        assert (mx.isfinite(ref) == mx.isfinite(got)).all().item(), scale
        assert mx.allclose(mx.where(mx.isfinite(ref), ref, 0), mx.where(mx.isfinite(got), got, 0)).item()


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")
@pytest.mark.parametrize("kv_mode", ["q8", "bf16"])
@pytest.mark.parametrize("prefill,n,S", [(8192 + 300, 3, 17), (8192 + 300, 1, 64), (8192 - 10, 2, 17), (8192 - 40, 30, 33)])
def test_full_ring_rejection_restores_exactly_the_plain_window(kv_mode, prefill, n, S):
    """Verify S tokens, accept n: the ring must equal one that only ever received the n tokens."""
    from core.harness.streaming import RingSinkCache

    def ring():
        return RingSinkCache(4, 8192, None, n_kv_heads=4, head_dim=256, dtype=mx.bfloat16, kv_mode=kv_mode)

    mx.random.seed(7)
    data = (mx.random.normal((1, 4, prefill + S, 256)) * 0.5).astype(mx.bfloat16)
    junk = (mx.random.normal((1, 4, S, 256)) * 0.5).astype(mx.bfloat16)
    mx.eval(data, junk)
    a, b = ring(), ring()
    for c in (a, b):
        for i in range(0, prefill, 256):
            m = min(256, prefill - i)
            c.evict_for_space(m)
            c.append_unrotated(data[:, :, i : i + m], data[:, :, i : i + m])
        mx.eval(c.last_write_dep) if c.last_write_dep is not None else None
    # plain: only the n accepted tokens
    a.evict_for_space(n)
    a.append_unrotated(data[:, :, prefill : prefill + n], data[:, :, prefill : prefill + n])
    # speculative: S tokens (n accepted + S-n rejected junk), then rewind + restore
    kv = mx.concatenate([data[:, :, prefill : prefill + n], junk[:, :, : S - n]], axis=2)
    saved = spec.evict_and_snapshot([b], S)
    b.append_unrotated(kv, kv)
    spec.rewind_rings([b], S - n)
    spec.restore_evicted(saved, n, S)
    for c in (a, b):  # in-place ring writes are lazy: finish them before reading
        if c.last_write_dep is not None:
            mx.eval(c.last_write_dep)
    assert (a.offset, a.ring_start, a.write_pos) == (b.offset, b.ring_start, b.write_pos)
    ka, va = a.export_logical()
    kb, vb = b.export_logical()
    assert ka.shape == kb.shape
    assert mx.array_equal(ka, kb).item() and mx.array_equal(va, vb).item()


def _tiny_lm():
    from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs

    args = TextModelArgs(
        model_type="qwen3_5_text", hidden_size=256, intermediate_size=512, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64, rms_norm_eps=1e-6, vocab_size=97,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=64, linear_value_head_dim=64,
        linear_conv_kernel_dim=4, tie_word_embeddings=True, full_attention_interval=4,
        max_position_embeddings=4096,
        rope_parameters={"type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25},
    )
    mx.random.seed(3)
    m = TextModel(args)
    m.set_dtype(mx.float32)
    m.eval()
    mx.eval(m.parameters())
    return m


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")
@pytest.mark.parametrize("n_acc", [1, 3, 6, 7])
def test_draft_model_commit_equals_feeding_the_accepted_tokens(n_acc):
    """After a partial accept, the draft model must continue as if only the accepted tokens were fed."""
    m = _tiny_lm()
    stream = [int(t) for t in mx.random.randint(0, 97, (40,)).tolist()]
    dm = spec.DraftModel(m, n_sink=4, window=4096, thresh=0.0)
    d = dm.propose(stream, 5, 6)
    assert len(d) == 6
    accepted = ([5] + d)[:n_acc]
    dm.commit(accepted)
    nxt = 11
    got = dm.propose(stream + accepted, nxt, 4)
    ref = spec.DraftModel(m, n_sink=4, window=4096, thresh=0.0)
    want = ref.propose(stream + accepted, nxt, 4)
    assert got == want
    assert dm.kv[0].offset == ref.kv[0].offset
    for a, b in zip(dm.gdn, ref.gdn):
        assert (mx.abs(a[1] - b[1]).max() / mx.abs(b[1]).max()).item() < 1e-2  # chunked vs stepwise rounding


def test_draft_model_rebuilds_on_divergence():
    m = _tiny_lm()
    dm = spec.DraftModel(m, n_sink=4, window=16, thresh=0.0)
    s1 = list(range(30))
    dm.propose(s1, 1, 2)
    dm.commit([1])
    s2 = list(range(30, 60))  # a different stream (rollback / restore): must not reuse the cache
    dm.propose(s2, 2, 2)
    assert dm.toks == s2 and dm.kv[0].offset <= 4 + 16 + 1 + 2
