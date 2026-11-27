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

Our harness is `core/harness/streaming.py`. Compared on 2026-11-26 by reading both.

| Aspect | Reference | Ours | Lines up? |
| --- | --- | --- | --- |
| Cache policy | first `start_size` entries plus last `recent_size` | first `keep` entries plus a recent window, at most `budget` in total | Yes |
| Sink | first 4 tokens of the stream | the whole system prompt (11 tokens for `chatbot.md` on Qwen3.5) | Yes, by the user's choice (2026-11-26) |
| Eviction timing | per token (perplexity script), or once per turn with room for the whole reply (chat demo) | in blocks of 256 tokens, when the cache is full | Yes. Context floats between `budget - 255` and `budget`. |
| Cut granularity | tokens, not messages | tokens, not messages | Yes |
| Positions | index in the cache, so never larger than the cache | position in the stream, which grows without bound | **No** |
| Model | attention-only transformers | Qwen3.5-4B, where 24 of 32 layers are Gated DeltaNet | **No analogue** |

**Positions.** This is the real divergence. In the reference the distance from the current token to the sink is at most the cache size. In ours it equals the length of the stream. Distances inside the recent window are the same in both, because rotary embeddings are relative. mlx-lm applies the rotary embedding before a key enters the cache (`models/qwen3_next.py`, `Qwen3NextAttention`), which is why the simple version keeps stream positions. mlx-lm's own `RotatingKVCache` behaves the same way as ours.

**Gated DeltaNet layers.** Measured here: `make_cache()` for Qwen3.5-4B returns 8 `KVCache` and 24 `ArraysCache`. Only the 8 attention layers have keys and values to evict. The other 24 carry a fixed-size recurrent state that has seen every token. Memory is still bounded, but those layers are not windowed, and the reference code has nothing to say about them.

## Unverified

Agent background knowledge of the paper. Check it against the paper when it is ingested.

- **The observation.** Models put a large share of attention on the first few tokens of a sequence regardless of their content. The paper calls these tokens attention sinks.
- **Why a plain sliding window fails.** Evicting the oldest tokens from the KV cache also evicts the sinks, and generation quality collapses.
- **Why cache positions matter.** The paper states that using positions within the cache is crucial to the method's performance.
- **How to match the reference in MLX.** A rotary embedding is a rotation, so cached keys could be rotated back by the number of evicted positions at eviction time, and the cache's offset reduced by the same amount. That would give cache-relative positions without replacing mlx-lm's attention module. Not tried.

## What it means for this project

- **KV size is a memory knob.** The window length directly sets the KV cache's memory, which is why the proposal treats it as something the controller can change. See [Adaptive compute](../design/adaptive-compute.md).
- **Memory has to live elsewhere.** Evicted tokens are gone, so the agent needs durable notes and retrieval. See [Memory and retrieval](../design/memory-and-retrieval.md).

## Open questions

- Does stream-position drift hurt in practice? Our longest run so far is about 8,500 tokens, which is too short to show it.
- How much do the Gated DeltaNet layers retain from evicted tokens, and does a windowed attention cache next to an unwindowed recurrent state degrade over a long stream?
- Can the window be resized while the stream is running? Shrinking would drop the oldest entries. Growing cannot bring evicted tokens back.
- How do retrieved text and tool results enter the stream, and how quickly do they push out recent activity?

## Related

- [Agent harness](../design/agent-harness.md)
- [Inference runtime](../design/inference-runtime.md)
