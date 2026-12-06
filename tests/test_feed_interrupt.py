"""Interrupted turn cleanup at chunk boundaries, with no model or GPU allocations."""
import pytest

from core.agent.loop import _Stop
from core.harness.streaming import SinkCache, StreamingLLM


@pytest.mark.parametrize("count,stop_after", [
    (7, 1),                    # final partial chunk
    (SinkCache.block, 1),      # final exact-size chunk
    (SinkCache.block + 7, 1),  # interrupted with a tail left to finish
    (SinkCache.block + 7, 2),  # final chunk of a multi-chunk prompt
    (SinkCache.block * 2, 2),  # final full chunk of a multi-chunk prompt
])
def test_feed_preserves_stop_and_never_replays_completed_tokens(count, stop_after):
    stream = StreamingLLM.__new__(StreamingLLM)
    stream.pending = [999]
    stream.tokens = [123]  # history before this feed must not be counted as new tokens
    stream.fed = 1
    stream.user_open = stream.user_close = ""
    stream._encode = lambda _: list(range(count - 1))
    stop = _Stop("new observations")
    pace_calls, feed_calls = [], []

    def pace(n):
        pace_calls.append(n)
        if len(pace_calls) == stop_after:
            raise stop

    def commit(tokens, input_embeddings=None):
        feed_calls.append(list(tokens))
        if not tokens:
            # Exercise the actual empty-input failure if cleanup incorrectly calls it.
            return StreamingLLM._feed(stream, tokens)
        for offset in range(0, len(tokens), SinkCache.block):
            chunk = tokens[offset:offset + SinkCache.block]
            stream.tokens.extend(chunk)
            stream.fed += len(chunk)
            if stream.pace:
                stream.pace(len(chunk))

    stream.pace = pace
    stream._feed = commit
    with pytest.raises(_Stop) as error:
        stream.feed("new observation")
    assert error.value is stop
    assert stream.pace is pace
    assert stream.pending == []
    assert stream.tokens == [123, 999, *range(count - 1)]
    assert stream.fed == count + 1
    assert all(feed_calls)  # no empty replay that could mask the original interrupt
    assert len(feed_calls) == (2 if stop_after * SinkCache.block < count else 1)
