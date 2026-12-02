"""Lossless prompt-lookup speculative decoding for StreamingLLM (ring KV + Qwen3.5 GatedDeltaNet).

The NAX ring-prefill kernels (`ring_prefill.py`) make one forward over L <= 16 tokens at a full 16K ring
cost ~1.2x a single decode step on the M5, so a drafted continuation is verified almost for free.

  * Draft: prompt lookup. The most recent 4-gram (else 3-gram) ending at the current token is looked
    up in an incremental index over the stream history; the tokens that followed it are the draft.
    No draft model, no extra weights.
  * Verify: one forward over [next, d1..dk] through the normal harness.
      - temp == 0: accept the longest prefix equal to the greedy predictions.
      - temp > 0: the target distribution is exactly StreamingLLM's sampler (top-p on the untempered
        log-probs, then top-k, then softmax(x / temp)). A deterministic draft token d is accepted with
        probability p(d); on rejection the token is drawn from p with d removed and renormalized, and
        after a fully accepted draft a bonus token is drawn from the last position. This is the
        standard speculative-sampling rule for a point-mass draft, so every emitted token has exactly
        the target distribution.
  * Rollback of rejected tokens without a second forward:
      - ring KV layers rewind offset / write_pos (slots are overwritten later);
      - GDN layers record their recurrence inputs during verify and, on a partial accept, replay the
        gated-delta recurrence for the accepted prefix only (no weights read) and slice the conv state.

Full ring: the verify evicts up to k+1 of the oldest tokens before writing. Their slots are copied out
first (a few KB per layer) and, for the tokens plain decoding would not yet have evicted, written back in
place after a rejection, with ring_start/offset restored, so the attention window is exactly the one
plain decoding would have.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
from mlx_lm.models import qwen3_5
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk
from mlx_lm.sample_utils import apply_top_k, apply_top_p

_REC: list | None = None  # while a list, GatedDeltaNet layers append their replay records here


def _gdn_call(self, inputs, mask=None, cache=None):
    """mlx_lm qwen3_5 GatedDeltaNet.__call__ (same math) plus optional recording for rollback."""
    B, S, _ = inputs.shape
    if getattr(self, "sharding_group", None) is not None:
        return _ORIG_GDN_CALL(self, inputs, mask, cache)
    qkv = self.in_proj_qkv(inputs)
    z = self.in_proj_z(inputs).reshape(B, S, self.num_v_heads, self.head_v_dim)
    b = self.in_proj_b(inputs)
    a = self.in_proj_a(inputs)
    if cache is not None and cache[0] is not None:
        conv_state = cache[0]
    else:
        conv_state = mx.zeros((B, self.conv_kernel_size - 1, self.conv_dim), dtype=inputs.dtype)
    if mask is not None:
        qkv = mx.where(mask[..., None], qkv, 0)
    conv_input = mx.concatenate([conv_state, qkv], axis=1)
    if cache is not None:
        n_keep = self.conv_kernel_size - 1
        if cache.lengths is not None:
            ends = mx.clip(cache.lengths, 0, S)
            positions = (ends[:, None] + mx.arange(n_keep))[..., None]
            cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
        else:
            cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
    conv_out = qwen3_5.nn.silu(self.conv1d(conv_input))
    q, k, v = [
        t.reshape(B, S, h, d)
        for t, h, d in zip(
            mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
            [self.num_k_heads, self.num_k_heads, self.num_v_heads],
            [self.head_k_dim, self.head_k_dim, self.head_v_dim],
        )
    ]
    state = cache[1] if cache else None
    q, k = normalize_qk(q, k, inv_scale=self.head_k_dim**-0.5, eps=1e-6)
    if _REC is not None and cache is not None:
        _REC.append((self, cache, q, k, v, a, b, state, conv_input))
    out, state = gated_delta_update(
        q, k, v, a, b, self.A_log, self.dt_bias, state, mask, use_kernel=not self.training
    )
    if cache is not None:
        cache[1] = state
        cache.advance(S)
    out = self.norm(out, z)
    return self.out_proj(out.reshape(B, S, -1))


_ORIG_GDN_CALL = qwen3_5.GatedDeltaNet.__call__
qwen3_5.GatedDeltaNet.__call__ = _gdn_call


class PromptLookup:
    """Incremental n-gram index: n-gram -> position just after its most recent occurrence."""

    def __init__(self, ns=(4, 3), max_hist: int = 1 << 17):
        self.ns, self.max_hist = ns, max_hist
        self.hist: list[int] = []
        self.idx: dict[int, dict] = {n: {} for n in ns}

    def extend(self, toks):
        for t in toks:
            self.hist.append(t)
            L = len(self.hist)
            for n in self.ns:
                if L >= n + 1:
                    self.idx[n][tuple(self.hist[L - n - 1 : L - 1])] = L - 1
        if len(self.hist) > self.max_hist:  # bound memory on endless streams: keep the recent half
            keep = self.hist[-self.max_hist // 2 :]
            self.hist, self.idx = [], {n: {} for n in self.ns}
            self.extend(keep)

    def draft(self, nxt: int, k: int, ptr: int | None = None) -> tuple[list[int], int | None]:
        """Draft up to k tokens after `nxt`. Returns (draft, source position of its first token).

        `ptr` is a copy pointer: the source position the previous accepted draft continues at. When the
        source token there equals `nxt`, the draft keeps following that source instead of re-looking up
        the n-gram, whose most recent occurrence may be an unrelated repeat (or the reply itself).
        """
        if ptr is not None and 0 <= ptr < len(self.hist) - 1 and self.hist[ptr] == nxt:
            d = self.hist[ptr + 1 : ptr + 1 + k]
            if d:
                return d, ptr + 1
        h = self.hist[-8:] + [nxt]
        for n in self.ns:
            if len(h) < n:
                continue
            p = self.idx[n].get(tuple(h[-n:]))
            if p is not None:
                d = self.hist[p : p + k]
                if d:
                    return d, p
        return [], None


def target_logits(logprobs: mx.array, temp: float, top_p: float, top_k: int) -> mx.array:
    """Logits whose softmax is exactly the distribution StreamingLLM's default sampler draws from.

    mlx_lm applies top-p (on the untempered probs) and then top-k. Both keep a prefix of the tokens sorted
    by probability, so with top_k > 0 the kept set lies inside the top-k: the top-p cut is computed on
    those k values (with the full-vocabulary mass) instead of sorting the whole vocabulary per row.
    """
    x = logprobs
    if top_k > 0 and 0 < top_p < 1.0 and top_k < x.shape[-1]:
        top = mx.sort(mx.topk(x, top_k, axis=-1), axis=-1)[..., ::-1]  # descending, [..., k]
        p = mx.exp(top.astype(mx.float32))
        total = mx.exp(mx.logsumexp(x.astype(mx.float32), axis=-1, keepdims=True))
        above = mx.cumsum(p, axis=-1) - p  # mass strictly above each of the top-k
        keep = above < top_p * total  # apply_top_p keeps a token iff the mass above it is < top_p * total
        thr = mx.min(mx.where(keep, top, mx.inf), axis=-1, keepdims=True)
        return mx.where(x < thr, -mx.inf, x) * (1.0 / temp)
    if 0 < top_p < 1.0:
        x = apply_top_p(x, top_p)
    if top_k > 0:
        x = apply_top_k(x, top_k)
    return x * (1.0 / temp)


_RESTORE_SRC = """
  // copy saved rows [H, R, W] back into ring slots: grid (W, R, H)
  const uint w = thread_position_in_grid.x, r = thread_position_in_grid.y, h = thread_position_in_grid.z;
  const int cap = params[0], W = params[1], R = params[2];
  const int slot = slots[r];
  device T* dst = const_cast<device T*>(buf) + ((size_t)h * cap + slot) * W + w;
  *dst = saved[((size_t)h * R + r) * W + w];
  if (w == 0 && r == 0 && h == 0) done[0] = 1;
"""


@lru_cache(maxsize=8)
def _restore_kernel():
    return mx.fast.metal_kernel(
        name="tinyjarvis_ring_restore_slots",
        input_names=["buf", "saved", "slots", "params"],
        output_names=["done"],
        source=_RESTORE_SRC,
    )


def _restore_rows(buf: mx.array, saved: mx.array, slots: list[int]) -> mx.array:
    """In place: buf[0, :, slots[i], :] = saved[0, :, i, :]. Returns the dependency token."""
    _, H, cap, W = buf.shape
    R = len(slots)
    (done,) = _restore_kernel()(
        inputs=[buf, mx.contiguous(saved), mx.array(slots, dtype=mx.int32), mx.array([cap, W, R], dtype=mx.int32)],
        template=[("T", buf.dtype)],
        grid=(W, R, H),
        threadgroup=(min(W, 256), 1, 1),
        output_shapes=[(1,)],
        output_dtypes=[mx.int32],
    )
    return done


def evict_and_snapshot(windows, S: int) -> list:
    """evict_for_space(S) on every ring, first copying out the slots of the tokens it evicts."""
    pre = [(c.offset, c.ring_start, min(c.size, c.capacity)) for c in windows]
    for c in windows:
        c.evict_for_space(S)
    saved = []
    for c, (off0, rs0, lim) in zip(windows, pre):
        over = max(0, off0 + S - lim)
        if over and c._has_storage():
            if c.last_write_dep is not None:
                mx.eval(c.last_write_dep)
                c.last_write_dep = None
            slots = [c.keep + ((rs0 - c.keep + i) % c.win_cap) for i in range(over)]
            idx = mx.array(slots, dtype=mx.int32)
            saved.append((c, off0, lim, over, slots, [mx.take(b, idx, axis=2) for b in c._kv_buffers()]))
    if saved:
        mx.eval([b for sv in saved for b in sv[5]])  # the copies must exist before the in-place writes
    return saved


def rewind_rings(windows, r: int) -> None:
    """Forget the last r written tokens (their slots are simply overwritten later)."""
    for c in windows:
        c.offset -= r
        c.write_pos = c.keep + ((c.write_pos - c.keep - r) % c.win_cap)


def restore_evicted(saved: list, n: int, S: int) -> None:
    """After accepting n of S tokens: un-evict what plain decoding of n tokens would still hold."""
    if n >= S or not saved:
        return
    deps = []
    for c, off0, lim, over, slots, bufs in saved:
        n_plain = max(0, off0 + n - lim)  # tokens plain decoding of n tokens evicts
        un = over - n_plain
        if un <= 0:
            continue
        if c.last_write_dep is not None:
            mx.eval(c.last_write_dep)
            c.last_write_dep = None
        for b, sv in zip(c._kv_buffers(), bufs):
            deps.append(_restore_rows(b, sv[:, :, n_plain:over], slots[n_plain:over]))
        c.ring_start = c.keep + ((c.ring_start - c.keep - un) % c.win_cap)
        c.offset += un
    mx.eval(deps)  # in-place restores complete before the ring is read again


def speculative_accept(tl: mx.array, S: list[int]) -> tuple[int, int]:
    """Speculative sampling for a point-mass draft.

    `tl[i]` are target logits for the token after S[i]; S = [next, d1..dk]. Draft token d_i is accepted
    with probability p_{i-1}(d_i); at the first rejection the replacement is drawn from p with d_i
    removed (the normalized residual max(p - q, 0) for a one-hot q); after a fully accepted draft a bonus
    token is drawn from the last row. Returns (accepted tokens of S including `next`, following token).
    """
    draft = S[1:]
    probs = mx.softmax(tl, axis=-1)
    pd = mx.take_along_axis(probs[:-1], mx.array(draft)[:, None], axis=-1)[:, 0]
    acc = (mx.random.uniform(shape=(len(draft),)) < pd).tolist()
    n = 1
    while n < len(S) and acc[n - 1]:
        n += 1
    row = tl[n - 1]
    if n < len(S):
        row = mx.where(mx.arange(row.shape[-1]) == S[n], -float("inf"), row)
    return n, int(mx.random.categorical(row).item())


class DraftModel:
    """A small same-tokenizer model that proposes drafts when prompt lookup has nothing to copy.

    Its state only has to be a good guess: the target verifies every draft, so whatever the draft
    holds never changes the output distribution. Hence the cheap choices:
      * stock mlx-lm caches (KVCache + GDN ArraysCache), no ring: attention rolls back with
        KVCache.trim, GDN state by keeping the (immutable) state arrays after every draft step;
      * a bounded window: once it holds more than 2 x `window` tokens it is rebuilt from the sink plus
        the last `window` tokens (one prefill of the small model, amortized over `window` tokens);
      * catch-up is lazy: ingesting the stream costs nothing until a reply needs a draft.
    Drafts are greedy (argmax), i.e. a point mass, which `speculative_accept` handles exactly.
    """

    def __init__(self, model, n_sink: int, window: int = 4096, thresh: float = 0.4):
        from mlx_lm.models.cache import make_prompt_cache

        self.model, self.n_sink, self.window, self.thresh = model, int(n_sink), int(window), float(thresh)
        self._make = lambda: make_prompt_cache(model)
        self.reset()

    def reset(self):
        from mlx_lm.models.cache import KVCache

        self.cache = self._make()
        self.kv = [c for c in self.cache if isinstance(c, KVCache)]
        self.gdn = [c for c in self.cache if not isinstance(c, KVCache)]
        self.toks: list[int] = []  # target-stream tokens this model has consumed (a prefix of them)

    def _fwd(self, toks: list[int]) -> mx.array:
        return self.model(mx.array([toks]), cache=self.cache)[0, -1]

    def _catch_up(self, stream: list[int]) -> list[int]:
        """Return the stream tokens still to feed, rebuilding the cache if it diverged or grew too long."""
        n = len(self.toks)
        stale = n > len(stream) or (n and stream[n - 1] != self.toks[-1])
        if stale or len(stream) - n > self.window or (self.kv and self.kv[0].offset > 2 * self.window):
            self.reset()
            if len(stream) > self.n_sink + self.window:  # sink + recent window only (positions restart)
                head = stream[: self.n_sink] + stream[-self.window : -1]
                for i in range(0, len(head), 512):
                    mx.eval(self._fwd(head[i : i + 512]))
                self.toks = list(stream[:-1])
        return stream[len(self.toks) :]

    def warm(self, stream: list[int]) -> None:
        """Consume the stream now (e.g. while idle) so the next reply's first draft has nothing to catch up."""
        todo = self._catch_up(stream)
        for i in range(0, len(todo), 512):
            mx.eval(self._fwd(todo[i : i + 512]))
        self.toks = list(stream)

    def propose(self, stream: list[int], nxt: int, k: int) -> list[int]:
        """Greedy draft of k tokens following stream + [nxt]. Call commit() after the target verified."""
        todo = self._catch_up(stream) + [nxt]
        while len(todo) > 512:
            mx.eval(self._fwd(todo[:512]))
            todo = todo[512:]
        self.toks = list(stream)
        logits = self._fwd(todo)
        outs, self._snap = [], []
        for i in range(k):
            if i:
                logits = self.model(mx.array([[outs[-1]]]), cache=self.cache)[0, -1]
            self._snap.append([(c[0], c[1]) for c in self.gdn])
            y = mx.argmax(logits)
            if self.thresh > 0:  # one sync per token: stop where the draft itself is unsure
                conf = mx.softmax(logits.astype(mx.float32))[y]
                mx.eval(y, conf)
                outs.append(int(y))
                if conf.item() < self.thresh:
                    break
            else:
                outs.append(int(y))
        self._k = len(outs)
        return outs

    def commit(self, accepted: list[int]):
        """The target accepted `accepted` = S[:n] of S = [nxt, d1..dk]; keep what the draft consumed of it."""
        used = min(len(accepted), self._k)  # the draft consumed nxt, d1..d_{k-1}
        for c in self.kv:
            c.trim(self._k - used)
        for c, (a, b) in zip(self.gdn, self._snap[used - 1]):
            c[0], c[1] = a, b
        self.toks += accepted[:used]


class SpecDecoder:
    """Drives one StreamingLLM reply with speculation. Requires ring KV (RingSinkCache) windows."""

    def __init__(self, llm, k: int = 63, temp: float = 0.0, top_p: float = 0.0, top_k: int = 0,
                 draft: DraftModel | None = None, kd: int = 8):
        from core.harness.streaming import RingSinkCache

        if not llm.use_ring or not all(isinstance(c, RingSinkCache) for c in llm.windows):
            raise ValueError("speculative decoding needs the ring KV cache")
        self.llm, self.k, self.k0 = llm, k, 16
        self.temp, self.top_p, self.top_k = temp, top_p, top_k
        self.look = PromptLookup()
        self.look.extend(llm.tokens)
        self.n_gdn = sum(1 for c in llm.cache if not hasattr(c, "keep"))
        self.stats = {"steps": 0, "verify": 0, "drafted": 0, "accepted": 0, "dm_verify": 0, "dm_drafted": 0, "dm_accepted": 0}
        self.dm, self.kd_max = draft, kd

    def sync(self):
        """Re-index if the stream was rolled back or changed outside this decoder."""
        toks = self.llm.tokens
        h = self.look.hist
        if len(h) > len(toks) or (h and toks[len(h) - 1] != h[-1]):
            self.look = PromptLookup()
            self.look.extend(toks)
        elif len(h) < len(toks):
            self.look.extend(toks[len(h) :])

    def _sample(self, lp_row: mx.array) -> int:
        if self.temp == 0:
            return int(mx.argmax(lp_row).item())
        return int(self.llm.sampler(lp_row[None]).item())  # the harness sampler: same distribution, compiled

    def _rewind(self, recs, n_acc: int, S: int):
        r = S - n_acc
        if r == 0:
            return
        rewind_rings(self.llm.windows, r)
        for layer, cache, q, k, v, a, b, state0, conv_input in recs:
            _, st = gated_delta_update(
                q[:, :n_acc], k[:, :n_acc], v[:, :n_acc], a[:, :n_acc], b[:, :n_acc],
                layer.A_log, layer.dt_bias, state0, None, use_kernel=True,
            )
            cache[1] = st
            cache[0] = mx.contiguous(conv_input[:, n_acc : n_acc + layer.conv_kernel_size - 1, :])

    def _verify(self, S: list[int]) -> tuple[int, int]:
        """Feed S = [next, d1..dk]; return (n accepted of S incl. next, the following token)."""
        global _REC
        llm = self.llm
        saved = evict_and_snapshot(llm.windows, len(S))
        _REC = []
        try:
            logits = llm.model(mx.array([S]), cache=llm.cache)[0].astype(mx.float32)
            recs = _REC
        finally:
            _REC = None
        if len(recs) != self.n_gdn:
            raise RuntimeError("GDN layers did not record (patched or fused layers?); cannot roll back")
        draft = S[1:]
        if self.temp == 0:
            preds = mx.argmax(logits, axis=-1).tolist()
            n = 1
            while n < len(S) and S[n] == preds[n - 1]:
                n += 1
            nxt = preds[n - 1]
        else:
            lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            n, nxt = speculative_accept(target_logits(lp, self.temp, self.top_p, self.top_k), S)
        self._rewind(recs, n, len(S))
        restore_evicted(saved, n, len(S))
        llm.tokens += S[:n]
        llm.fed += n
        if llm.pace:
            llm.pace(n)
        self.look.extend(S[:n])
        self.stats["verify"] += 1
        self.stats["drafted"] += len(draft)
        self.stats["accepted"] += n - 1
        return n, nxt

    def stream(self, first_logprobs: mx.array, max_tokens: int):
        """Yield reply tokens; `first_logprobs` are the log-probs after the prompt was fed."""
        self.sync()
        eos = set(self.llm.tokenizer.eos_token_ids)
        nxt = self._sample(first_logprobs.reshape(-1))
        # start at 16 (a 17-token verify costs ~1.2x a decode step) and double on full acceptance up to k
        emitted, k_cur, misses, pause, ptr = 0, min(self.k, self.k0), 0, 0, None
        kd = self.kd_max if self.dm is not None and self.dm.thresh > 0 else min(4, self.kd_max)
        dm_miss, dm_pause = 0, 0
        while True:
            yield nxt
            emitted += 1
            if nxt in eos or emitted >= max_tokens:
                return
            self.stats["steps"] += 1
            draft, src = self.look.draft(nxt, min(k_cur, max_tokens - emitted), ptr) if pause == 0 else ([], None)
            ptr = None
            from_dm = False
            if not draft and self.dm is not None and max_tokens - emitted > 1:
                if dm_pause == 0:
                    draft, from_dm = self.dm.propose(self.llm.tokens, nxt, min(kd, max_tokens - emitted)), True
                dm_pause = max(0, dm_pause - 1)
            for i, t in enumerate(draft):  # never feed an end-of-turn token (the closer adds it)
                if t in eos:
                    draft = draft[:i]
                    break
            pause = max(0, pause - 1)
            if not draft:
                lp = self.llm._feed([nxt])
                self.look.extend([nxt])
                nxt = self._sample(lp.reshape(-1))
                continue
            S = [nxt] + draft
            n, nxt_new = self._verify(S)
            if from_dm:  # draft model: short drafts, grow on full acceptance, back off after misses
                self.dm.commit(S[:n])
                self.stats["dm_verify"] += 1
                self.stats["dm_drafted"] += len(draft)
                self.stats["dm_accepted"] += n - 1
                if self.dm.thresh > 0:  # the draft's own confidence sets the length
                    kd = self.kd_max
                    dm_miss = dm_miss + 1 if n == 1 else 0
                    if dm_miss >= 3:
                        dm_pause, dm_miss = 4, 0
                elif n - 1 == len(draft):
                    kd, dm_miss = min(self.kd_max, kd + 2), 0
                else:
                    kd = max(2, min(kd, n + 1))
                    dm_miss = dm_miss + 1 if n == 1 else 0
                    if dm_miss >= 2:
                        dm_pause, dm_miss = 8, 0
                for t in S[1:n]:
                    yield t
                    emitted += 1
                    if t in eos or emitted >= max_tokens:
                        return
                nxt = nxt_new
                continue
            if n > 1:  # accepted d1..d_{n-1} = hist[src : src+n-1]; the source continues at src+n-1
                ptr = src + n - 1
            if n - 1 == len(draft):
                k_cur, misses = min(self.k, 2 * k_cur), 0
            elif n > 1:  # partial: the source matched for a while; stay long (a 17-token verify ~ 1.2x a step)
                k_cur, misses = min(self.k, max(self.k0, 2 * (n - 1))), 0
            else:  # nothing accepted: probe cheaply next time, pause after two misses
                k_cur = 2
                misses += 1
                if misses >= 2:
                    pause, misses, k_cur = 16, 0, 4
            for t in S[1:n]:
                yield t
                emitted += 1
                if t in eos or emitted >= max_tokens:
                    return
            nxt = nxt_new
