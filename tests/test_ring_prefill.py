"""Fused M5 neural-accelerator chunk-prefill attention over the ring vs. the materializing path."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest

from core.harness import streaming
from core.harness.ring_prefill import HKV, HQ, D, nax_available
from core.harness.streaming import RingSinkCache

pytestmark = pytest.mark.skipif(not nax_available(), reason="needs a GPU with neural accelerators (M5+)")


def _cache(kv_mode: str, cap: int, keep: int, prefill: int, seed: int):
    mx.random.seed(seed)
    rope = nn.RoPE(64, traditional=False, base=1e7)
    c = RingSinkCache(keep, cap, rope, n_kv_heads=HKV, head_dim=D, dtype=mx.bfloat16, kv_mode=kv_mode)
    written = 0
    while written < prefill:
        n = min(997, prefill - written, cap - keep)
        c.evict_for_space(n)
        c.append_unrotated(
            mx.random.normal((1, HKV, n, D)).astype(mx.bfloat16),
            (mx.random.normal((1, HKV, n, D)) * 2).astype(mx.bfloat16),
        )
        if c.last_write_dep is not None:
            mx.eval(c.last_write_dep)
            c.last_write_dep = None
        written += n
    return c, rope


def _chunk(c: RingSinkCache, rope, L: int):
    c.evict_for_space(L)
    q = rope(mx.random.normal((1, HQ, L, D)).astype(mx.bfloat16), offset=c.offset)
    c.append_unrotated(
        mx.random.normal((1, HKV, L, D)).astype(mx.bfloat16), mx.random.normal((1, HKV, L, D)).astype(mx.bfloat16)
    )
    return q


def _reference_f32(c: RingSinkCache, rope, q):
    if c.last_write_dep is not None:
        mx.eval(c.last_write_dep)
        c.last_write_dep = None
    k_un, v = c.export_logical()
    k = rope(k_un, offset=0)
    return mx.fast.scaled_dot_product_attention(
        q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32), scale=D**-0.5, mask="causal"
    )


@pytest.mark.parametrize("kv_mode", ["bf16", "q8", "q4"])
@pytest.mark.parametrize(
    "cap,keep,prefill,L",
    [
        (8192, 64, 8192 + 2500, 17),  # wrapped ring, odd chunk
        (8192, 64, 8192 + 2500, 300),  # wrapped, several query tiles, NS small
        (16384, 256, 3000, 64),  # partially filled, unwrapped
        (8192, 512, 100, 600),  # chunk starts inside the sink and crosses into the window
        (1000, 8, 5000, 33),  # non-specialized capacity (generic ring writes), many wraps
        (8192, 64, 0, 2),  # first chunk on an empty ring
    ],
)
def test_nax_prefill_matches_reference(kv_mode, cap, keep, prefill, L):
    c, rope = _cache(kv_mode, cap, keep, prefill, seed=cap + L)
    q = _chunk(c, rope, L)
    assert streaming.NAX_PREFILL_ENABLED
    out = c.attend(q, scale=D**-0.5, mask="causal")  # kernel path
    # The kernel consumed the in-place ring write's dependency token; evaluate it before anything
    # else reads the ring, or MLX may schedule those reads ahead of the write.
    mx.eval(out)
    assert out.shape == (1, HQ, L, D) and out.dtype == mx.bfloat16
    ref = _reference_f32(c, rope, q)
    err = mx.abs(out.astype(mx.float32) - ref)
    assert err.max().item() < 2e-2, err.max().item()
    assert err.mean().item() < 1e-3, err.mean().item()

    # and its error stays at the level of the old materializing path (both are ~1 bf16 ulp; the Q8
    # kernel's half-precision P o s^V product measured up to ~2x the old path's mean error)
    c.use_nax_prefill = False
    old = c.attend(q, scale=D**-0.5, mask="causal")
    old_err = mx.abs(old.astype(mx.float32) - ref).mean().item()
    assert err.mean().item() <= max(old_err * 2.5, 5e-4)


def test_explicit_mask_falls_back():
    c, rope = _cache("bf16", 8192, 64, 3000, seed=1)
    q = _chunk(c, rope, 16)
    mask = mx.ones((16, c.offset), dtype=mx.bool_)
    out = c.attend(q, scale=D**-0.5, mask=mask)  # array mask -> materializing path
    assert out.shape == (1, HQ, 16, D)


def test_no_extra_memory_on_kernel_path():
    c, rope = _cache("q8", 16384, 256, 16384 + 3000, seed=3)
    q = _chunk(c, rope, 64)
    mx.eval(c.attend(q, scale=D**-0.5, mask="causal"))
    q = _chunk(c, rope, 64)
    mx.clear_cache()
    base = mx.get_active_memory()
    mx.reset_peak_memory()
    mx.eval(c.attend(q, scale=D**-0.5, mask="causal"))
    extra_mib = (mx.get_peak_memory() - base) / 2**20
    assert extra_mib < 16, extra_mib  # the materializing path needs ~200 MiB here
