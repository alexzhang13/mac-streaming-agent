"""StreamingLLM: a chat that runs indefinitely on a bounded KV cache.

The harness keeps the true history, every token the model has seen. The model only
attends to the system prompt (the attention sink) plus the most recent tokens. Older
tokens are evicted from the KV cache so it never holds more than `budget` tokens.

Positions are indices into the cache, not into the stream, as in the reference
implementation (github.com/mit-han-lab/streaming-llm).

One simplification for now: only attention layers have a KV cache to evict from.
Recurrent layers, such as the Gated DeltaNet layers in Qwen3.5, carry a fixed-size
state that still reflects evicted tokens.
"""

import mlx.core as mx
from mlx_lm.models.cache import KVCache, make_prompt_cache
from mlx_lm.sample_utils import make_sampler


class SinkCache:
    """KV cache for one attention layer.

    The first `keep` entries are permanent. The rest is a window of recent tokens,
    evicted oldest-first. `rope` is the layer's rotary embedding: keys arrive already
    rotated to their position, so when entries are evicted the keys behind them are
    rotated back to the positions they move to.
    """

    block = 256  # grow and evict this many entries at a time, so a token is one in-place write

    def __init__(self, keep: int, size: int, rope):
        self.keep, self.size, self.rope = keep, size, rope
        self.keys = self.values = None
        self.offset = 0  # entries in use; the model reads this as the position of the next token

    def evict_for_space(self, n: int):
        """Evict the oldest of the window so n more entries fit. Call before the model runs."""
        over = self.offset + n - self.size
        if over <= 0:
            return
        drop = min(-(-over // self.block) * self.block, self.offset - self.keep)
        if drop < over:
            raise ValueError(f"{n} tokens do not fit: size {self.size}, {self.keep} kept")
        keys, values = self.keys[..., : self.offset, :], self.values[..., : self.offset, :]
        # Shift each key as its own one-token sequence, from a contiguous copy. In MLX 0.32.5,
        # mx.fast.rope is wrong for a negative offset on a longer sequence and for a sliced input.
        window = mx.contiguous(keys[..., self.keep + drop :, :])
        moved = self.rope(mx.expand_dims(window, 3), offset=-drop).squeeze(3)
        self.keys = mx.concatenate([keys[..., : self.keep, :], moved], axis=2)
        self.values = mx.concatenate([values[..., : self.keep, :], values[..., self.keep + drop :, :]], axis=2)
        self.offset -= drop

    def update_and_fetch(self, keys, values):
        n = keys.shape[2]
        if self.offset + n > self.size:
            raise ValueError("The cache is full. Call evict_for_space before running the model.")
        if self.keys is None or self.offset + n > self.keys.shape[2]:
            self.keys, self.values = self._grow(self.keys, keys), self._grow(self.values, values)
        self.keys[..., self.offset : self.offset + n, :] = keys
        self.values[..., self.offset : self.offset + n, :] = values
        self.offset += n
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]

    def _grow(self, old, new):
        capacity = min(self.size, -(-(self.offset + new.shape[2]) // self.block) * self.block)
        spare = mx.zeros((*new.shape[:2], capacity - self.offset, new.shape[3]), new.dtype)
        return spare if old is None else mx.concatenate([old[..., : self.offset, :], spare], axis=2)

    @property
    def state(self):
        return self.keys, self.values

    @property
    def nbytes(self):
        return 0 if self.keys is None else self.keys.nbytes + self.values.nbytes


class StreamingLLM:
    """A chatbot over one endless token stream."""

    def __init__(self, model, tokenizer, system_prompt: str, budget: int = 8192, sampler=None):
        self.model, self.tokenizer, self.budget = model, tokenizer, budget
        self.sampler = sampler or make_sampler(temp=0.7, top_p=0.8, top_k=20)

        # Split the chat template into the pieces we append to the stream.
        system = {"role": "system", "content": system_prompt}
        user = {"role": "user", "content": "x"}
        with_system, without = self._render([system, user]), self._render([user])
        if not with_system.endswith(without):
            raise ValueError("The chat template does not put the system prompt first.")
        self.sink = self._encode(with_system[: -len(without)])
        closed = self._render([user, {"role": "assistant", "content": "REPLY"}], generate=False)
        self.closer = self._encode(closed.rpartition("REPLY")[2])  # what ends an assistant turn
        if budget < len(self.sink) + 2 * SinkCache.block:
            raise ValueError(f"budget {budget} is too small for a {len(self.sink)}-token system prompt")
        self.reset()

    def reset(self):
        """Start a new stream."""
        self.tokens = []  # the true history: every token the model has seen
        self.pending = list(self.sink)  # tokens to feed before the next user turn
        self.cache = [
            SinkCache(len(self.sink), self.budget, layer.self_attn.rope) if isinstance(c, KVCache) else c
            for layer, c in zip(self.model.layers, make_prompt_cache(self.model))
        ]
        self.windows = [c for c in self.cache if isinstance(c, SinkCache)]

    def reply(self, user_text: str, max_tokens: int = 1024):
        """Feed a user turn and yield the assistant's reply as it is generated."""
        turn = self._render([{"role": "user", "content": user_text}])
        logprobs = self._feed(self.pending + self._encode(turn))
        detokenizer = self.tokenizer.detokenizer
        try:
            for _ in range(max_tokens):
                token = self.sampler(logprobs).item()
                if token in self.tokenizer.eos_token_ids:
                    break
                logprobs = self._feed([token])
                detokenizer.add_token(token)
                if text := detokenizer.last_segment:
                    yield text
            detokenizer.finalize()
            if text := detokenizer.last_segment:
                yield text
        finally:
            self.pending = list(self.closer)  # holds even if the reply was cut short

    @property
    def window(self):
        """The ranges of the history the model can still attend to: sink, then recent."""
        total, held = len(self.tokens), self.context
        keep = min(len(self.sink), held)
        return [(0, keep), (total - (held - keep), total)]

    @property
    def context(self):
        """Tokens in the KV cache."""
        return self.windows[0].offset

    @property
    def cache_bytes(self):
        return sum(c.nbytes for c in self.cache)

    def _feed(self, tokens):
        """Run tokens through the model, adding them to the history and the cache."""
        for i in range(0, len(tokens), SinkCache.block):
            chunk = tokens[i : i + SinkCache.block]
            for cache in self.windows:
                cache.evict_for_space(len(chunk))
            logits = self.model(mx.array([chunk]), cache=self.cache)[:, -1, :]
            mx.eval(logits, [c.state for c in self.cache])
            self.tokens += chunk
        return logits - mx.logsumexp(logits, axis=-1, keepdims=True)

    def _render(self, messages, generate=True):
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=generate, enable_thinking=False
        )

    def _encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)
