import mlx.core as mx
import pytest

from core.harness.streaming import SinkCache


def feed(cache, start, n):
    """Feed n entries whose key is their position in the stream. Returns the positions held."""
    positions = mx.arange(start, start + n).reshape(1, 1, n, 1).astype(mx.float32)
    keys, values = cache.update_and_fetch(positions, -positions)
    assert mx.array_equal(keys, -values)
    return keys.reshape(-1).tolist()


@pytest.mark.parametrize("chunk", [1, 7, 256])
def test_holds_the_sink_and_the_most_recent_tokens(chunk):
    keep, size, total = 10, 1024, 5000
    cache, seen = SinkCache(keep, size), 0
    while seen < total:
        n = min(chunk, total - seen)
        held = feed(cache, seen, n)
        seen += n

        sink, window = held[:keep], held[keep:]
        assert sink == list(range(min(keep, seen)))
        assert window == list(range(seen - len(window), seen))
        assert len(held) <= size
        assert len(held) == seen or len(held) > size - SinkCache.block
        assert cache.offset == seen


def test_rejects_an_update_larger_than_the_window():
    cache = SinkCache(keep=10, size=300)
    feed(cache, 0, 10)
    with pytest.raises(ValueError):
        feed(cache, 10, 291)
