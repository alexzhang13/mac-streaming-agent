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
