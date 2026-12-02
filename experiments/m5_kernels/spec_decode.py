"""Lossless greedy speculative decoding for StreamingLLM on Qwen3.5 (ring KV + GDN), draft-model free.

Why it pays here: with the NAX ring-prefill kernels, one forward over 16 tokens at a full 16K ring
costs ~1.2x a single decode step (verify_cost.py), so every accepted draft token is almost free.

  * Draft: prompt lookup. The longest recent n-gram (n = 4..3) ending at the current token is looked
    up in the stream history (sink + window + generated text); the tokens that followed it are the
    draft. No draft model, no extra weights, a few KB of index.
  * Verify: one forward over [next, d1..dk] through the normal harness (ring prefill kernels), all
    positions' logits; accept the longest prefix where the greedy prediction equals the draft.
  * Rollback of rejected tokens without a second forward:
      - ring KV layers: rewind offset / write_pos by the rejected count (the slots are simply
        overwritten later);
      - GDN layers: during verify each layer records its recurrence inputs (q, k, v, a, b), the
        state before the step and the conv input; on partial accept the recurrence is replayed for
        the accepted prefix only (no weights read; a few MB of state traffic) and the conv state is
        sliced from the recorded conv input.
  Greedy output is identical to plain greedy decoding up to floating-point differences between the
  L = 1 decode path and the L > 1 prefill path (both are checked against each other in the bench).

Caveat when the ring is full: the verify step evicts k+1 old tokens before writing; rejected tokens are
rewound but the evicted ones are gone, so the window is temporarily up to k tokens shorter than in
plain decoding (it refills on the following steps). Below the budget nothing is evicted.
"""

from __future__ import annotations

import time

import mlx.core as mx
from mlx_lm.models import qwen3_5
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk

from core.harness.streaming import RingSinkCache

_REC: list | None = None  # when a list, GDN layers append their replay records here


def _gdn_call(self, inputs, mask=None, cache=None):
    """mlx_lm GatedDeltaNet.__call__ (qwen3_5) plus optional recording of the recurrence inputs."""
    B, S, _ = inputs.shape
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
    n_keep = self.conv_kernel_size - 1
    if cache is not None:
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
    out, state = gated_delta_update(q, k, v, a, b, self.A_log, self.dt_bias, state, mask, use_kernel=not self.training)
    if cache is not None:
        cache[1] = state
        cache.advance(S)
    out = self.norm(out, z)
    return self.out_proj(out.reshape(B, S, -1))


qwen3_5.GatedDeltaNet.__call__ = _gdn_call  # identical math to mlx_lm's for unpadded input


class PromptLookup:
    """Incremental n-gram index over the token stream: n-gram -> position just after its last occurrence."""

    def __init__(self, ns=(4, 3)):
        self.ns, self.hist, self.idx = ns, [], {n: {} for n in ns}

    def extend(self, toks):
        for t in toks:
            self.hist.append(t)
            L = len(self.hist)
            for n in self.ns:
                if L >= n + 1:  # index the n-gram that ends one before the newest token -> its follower
                    self.idx[n][tuple(self.hist[L - n - 1 : L - 1])] = L - 1

    def draft(self, nxt, k):
        h = self.hist + [nxt]
        for n in self.ns:
            if len(h) < n:
                continue
            p = self.idx[n].get(tuple(h[-n:]))
            if p is not None:
                d = self.hist[p : p + k]
                if d:
                    return d
        return []


class SpecDecoder:
    def __init__(self, llm, k: int = 12):
        self.llm, self.k = llm, k
        self.look = PromptLookup()
        self.look.extend(llm.tokens)
        self.stats = {"steps": 0, "verify": 0, "drafted": 0, "accepted": 0}

    # ---- low-level helpers ----------------------------------------------------------------
    def _forward_all(self, toks):
        llm = self.llm
        for c in llm.windows:
            c.evict_for_space(len(toks))
        logits = llm.model(mx.array([toks]), cache=llm.cache)[0]
        return logits

    def _rewind(self, recs, n_acc, S):
        r = S - n_acc
        if r == 0:
            return
        for c in self.llm.windows:
            assert isinstance(c, RingSinkCache)
            c.offset -= r
            c.write_pos = c.keep + ((c.write_pos - c.keep - r) % c.win_cap)
        for layer, cache, q, k, v, a, b, state0, conv_input in recs:
            _, st = gated_delta_update(
                q[:, :n_acc], k[:, :n_acc], v[:, :n_acc], a[:, :n_acc], b[:, :n_acc],
                layer.A_log, layer.dt_bias, state0, None, use_kernel=True,
            )
            cache[1] = st
            cache[0] = mx.contiguous(conv_input[:, n_acc : n_acc + layer.conv_kernel_size - 1, :])

    # ---- generation ---------------------------------------------------------------------
    def generate(self, max_tokens: int, speculate: bool = True, record_margin: bool = False):
        """Greedy reply to what has been fed (feeds pending + opener first). Returns the token list.

        Adaptive draft length: after a fully accepted draft k doubles (up to self.k); after a partial
        one it becomes accepted + 1; two zero-accept verifies in a row pause drafting for 8 tokens, so a
        task with nothing to copy pays at most ~8% (the cost of verifying 2 tokens) on rare attempts.
        """
        global _REC
        llm = self.llm
        prompt = llm.pending + llm.opener
        llm.pending = []
        lp = llm._feed(prompt)
        self.look.extend(prompt)
        nxt = int(mx.argmax(lp).item())
        out = [nxt]
        t0 = time.perf_counter()
        eos = set(llm.tokenizer.eos_token_ids)
        self.margins = []
        k_cur, misses, pause = self.k, 0, 0
        while len(out) < max_tokens and nxt not in eos:
            self.stats["steps"] += 1
            draft = []
            if speculate and pause == 0:
                draft = self.look.draft(nxt, k_cur)
            pause = max(0, pause - 1)
            if not draft:
                lp = llm._feed([nxt])
                if record_margin:
                    top = mx.topk(lp.reshape(-1), 2).tolist()
                    self.margins.append(abs(top[1] - top[0]))
                self.look.extend([nxt])
                nxt = int(mx.argmax(lp).item())
                out.append(nxt)
                continue
            S = [nxt] + draft
            _REC = []
            try:
                logits = self._forward_all(S)
                preds = mx.argmax(logits, axis=-1)
                recs = _REC
            finally:
                _REC = None
            preds = preds.tolist()
            n = 1
            while n < len(S) and S[n] == preds[n - 1]:
                n += 1
            self._rewind(recs, n, len(S))
            # no sync here: the GDN replay is lazy and fuses into the next forward's graph
            llm.tokens += S[:n]
            llm.fed += n
            self.look.extend(S[:n])
            self.stats["verify"] += 1
            self.stats["drafted"] += len(draft)
            self.stats["accepted"] += n - 1
            if n - 1 == len(draft):
                k_cur, misses = min(self.k, 2 * k_cur), 0
            else:
                k_cur = max(1, n)
                misses = misses + 1 if n == 1 else 0
                if misses >= 2:
                    pause, misses, k_cur = 16, 0, self.k
            new = S[1:n] + [preds[n - 1]]
            for t in new:
                out.append(t)
                if t in eos or len(out) >= max_tokens:
                    break
            nxt = out[-1]
        self.decode_s = time.perf_counter() - t0
        llm.pending = list(llm.closer)
        return out
