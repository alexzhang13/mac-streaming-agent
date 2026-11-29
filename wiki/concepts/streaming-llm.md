---
title: StreamingLLM
type: concept
status: draft
updated: 2026-11-26
---

# StreamingLLM

The technique the agent is built around. Xiao et al., "Efficient Streaming Language Models with Attention Sinks", ICLR 2024. <https://openreview.net/forum?id=NG7sS51zVF>

The paper has not been read for this wiki yet. It is on the [reading list](../sources/reading-list.md). The authors' code has been read; see [StreamingLLM reference implementation](../sources/streaming-llm-repo.md).

## What we know

From the [proposal](../sources/tinyml-project-proposal.md).

- StreamingLLM uses a fixed KV cache size, so attention-cache use is bounded while the model runs forever.
- It can be supplemented with external tools and RAG to prevent stale context and to incorporate memory.
- The project's benchmarks run with StreamingLLM enabled, and KV size is one of the knobs the cost model changes.

From the [reference implementation](../sources/streaming-llm-repo.md).

- **The method.** Keep the KV entries of the first few tokens permanently, and keep a rolling window of the most recent tokens. Everything in between is evicted. The default is four initial tokens.
- **Positions.** Positional information is assigned by a token's index inside the cache, not its position in the original stream. Keys are stored unrotated and the rotary embedding is re-applied every step.
- **What it does not do.** It does not extend the context window or give the model long-term memory. The cache cannot be larger than the model's pre-training context length.
- **Models.** The code supports attention-only transformers (Llama, MPT, Falcon, GPT-NeoX).

## Our implementation compared with the reference

Our harness is `core/harness/streaming.py`. Compared on 2026-11-26 by reading both. The numbers are in [StreamingLLM harness on Qwen3.5-4B](../experiments/streaming-harness-qwen35-4b.md).

| Aspect | Reference | Ours | Lines up? |
| --- | --- | --- | --- |
| Cache policy | first `start_size` entries plus last `recent_size` | first `keep` entries plus a recent window, at most `budget` in total | Yes |
| Sink | first 4 tokens of the stream | the whole system prompt (11 tokens for `chatbot.md` on Qwen3.5) | Yes, by the user's choice (2026-11-26) |
| Eviction timing | `evict_for_space` before the model runs: per token (perplexity script), or once per turn with room for the whole reply (chat demo) | `evict_for_space` before the model runs, in blocks of 256 tokens | Yes. Context floats between `budget - 255` and `budget`. |
| Cut granularity | tokens, not messages | tokens, not messages | Yes |
| Positions | index in the cache, so never larger than the cache | index in the cache | Yes, since 2026-11-26. Reached a different way; see below. |
| Model | attention-only transformers | Qwen3.5-4B, where 24 of 32 layers are Gated DeltaNet | **No analogue** |

**Positions.** The first version of our harness used the token's position in the stream, which grows without bound. The user chose to match the reference (2026-11-26), and the harness now uses cache positions.

The two get there differently. The reference stores keys unrotated and applies the rotary embedding to the whole cache at every step. mlx-lm applies it before a key enters the cache (`models/qwen3_next.py`, `Qwen3NextAttention`), reading the cache's `offset` as the position. So `SinkCache.evict_for_space` rotates the surviving window keys back by the number of entries dropped and lowers `offset` by the same amount. The sink's keys never move. No change to mlx-lm's attention module was needed.

What this costs and buys, measured:

- With no eviction, logits are identical to mlx-lm's `KVCache`.
- Keys are bfloat16, and each surviving key is re-rotated once per eviction. At a budget of 8,192 that put the output three to four times above the rounding floor, against an independent implementation of cache positions (mean KL 0.0027 against a floor of 0.0007). The top token was the same in all 61 comparisons.
- Stream positions and cache positions were indistinguishable on streams of 6,000 and 24,000 tokens. The reason to prefer cache positions shows at length: placing the sink a million positions before the text moved the output about ten times the floor. An always-on stream reaches a million tokens. A cache position never exceeds the budget.

A lower-noise variant was considered and not built: leave the window alone, re-rotate the 11 sink keys forward from stored originals at each eviction, and rebase the window rarely. It was the independent implementation in the check above. It needs more code, and the simple version did not change a top token.

mlx-lm's own `RotatingKVCache` keeps stream positions, as our first version did. (read in mlx-lm 0.32.2)

**Gated DeltaNet layers.** Measured here: `make_cache()` for Qwen3.5-4B returns 8 `KVCache` and 24 `ArraysCache`. Only the 8 attention layers have keys and values to evict. The other 24 carry a fixed-size recurrent state that has seen every token. Memory is still bounded, but those layers are not windowed, and the reference code has nothing to say about them.

**What a long chat showed.** With a budget of 8,192 the context stayed at or under 8,192 through 18,600 tokens of history. The model recalled a code given early while it was still in the window, and said it had no such code once it was evicted. The KV cache was 0.30 GB.

## Unverified

Agent background knowledge of the paper. Check it against the paper when it is ingested.

- **The observation.** Models put a large share of attention on the first few tokens of a sequence regardless of their content. The paper calls these tokens attention sinks.
- **Why a plain sliding window fails.** Evicting the oldest tokens from the KV cache also evicts the sinks, and generation quality collapses.
- **Why cache positions matter.** The paper states that using positions within the cache is crucial to the method's performance.

"How to match the reference in MLX" was listed here as not tried. It has been built and checked; see the comparison above.

## What it means for this project

- **KV size is a memory knob.** The window length directly sets the KV cache's memory, which is why the proposal treats it as something the controller can change. See [Adaptive compute](../design/adaptive-compute.md).
- **Memory has to live elsewhere.** Evicted tokens are gone, so the agent needs durable notes and retrieval. See [Memory and retrieval](../design/memory-and-retrieval.md).

## Open questions

- Does the rounding from re-rotating keys accumulate over a very long stream? A key leaves the window after about `budget / 256` evictions, so the error per key should be bounded. The longest check was 24,000 tokens.
- Does output quality hold over a long stream? The checks compare logits with a second implementation. None measures quality.
- How much do the Gated DeltaNet layers retain from evicted tokens, and does a windowed attention cache next to an unwindowed recurrent state degrade over a long stream?
- Can the window be resized while the stream is running? Shrinking would drop the oldest entries. Growing cannot bring evicted tokens back.
- How do retrieved text and tool results enter the stream, and how quickly do they push out recent activity?

## Related

- [Agent harness](../design/agent-harness.md)
- [Inference runtime](../design/inference-runtime.md)
- [StreamingLLM harness on Qwen3.5-4B](../experiments/streaming-harness-qwen35-4b.md)
