---
title: StreamingLLM reference implementation
type: source
status: draft
updated: 2026-11-26
---

# StreamingLLM reference implementation

**Repo:** <https://github.com/mit-han-lab/streaming-llm>, the authors' PyTorch code for the paper.

**Read at:** commit `2e5042606d69933d88fbf909bd77907456b9b4dd` (last push 2024-07-11), on 2026-11-26. The paper itself has still not been read for this wiki.

**Files read:** `streaming_llm/kv_cache.py`, `streaming_llm/enable_streaming_llm.py`, `streaming_llm/pos_shift/modify_llama.py`, `examples/run_streaming_llama.py`, `examples/eval_long_ppl.py`, and the README.

## What the code does

**Cache policy** (`kv_cache.py`, class `StartRecentKVCache`). The cache holds the first `start_size` entries and the last `recent_size` entries of every layer's keys and values. Everything in between is dropped. The default `start_size` is 4. The chat demo uses `start_size=4, recent_size=2000`.

**When it evicts.** There are two call patterns.

- The perplexity script (`eval_long_ppl.py`) feeds one token at a time and trims the cache back to `start_size + recent_size` after every token.
- The chat demo (`run_streaming_llama.py`) calls `evict_for_space` once before each turn. It frees room for the whole prompt plus `max_gen_len` (1000) tokens up front, and does not evict during the turn.

Both cut at token granularity. Neither aligns the cut to message boundaries.

**Positions** (`pos_shift/modify_llama.py`). The repo replaces the attention forward pass of each supported model. Keys are stored in the cache without the rotary embedding applied. On every step the rotary embedding is applied to all cached keys using their index in the cache (`torch.arange(kv_seq_len)`), and to the query using the position ids the model passes in. The code comments read "query pos is min(cache_size, idx)" and "key pos is the pos in cache".

The effect is that positions never exceed the cache size. The sink tokens always sit at positions 0 to 3 and the recent window always starts right after them, however long the stream has run.

**Supported models** (`enable_streaming_llm.py`). Llama, MPT, Falcon, and GPT-NeoX (Pythia). All are attention-only transformers. Any other model type raises an error.

**What it does not do** (README FAQ). The context window is not expanded and the model gets no long-term memory. The cache size cannot exceed the model's pre-training context length. The intended use is a model that runs continually on recent context, with a daily assistant given as the example.

## What this wiki takes from it

- The checked facts and the comparison with our harness, in [StreamingLLM](../concepts/streaming-llm.md).
