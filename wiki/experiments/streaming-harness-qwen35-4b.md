---
title: StreamingLLM harness on Qwen3.5-4B
type: experiment
status: draft
updated: 2026-11-26
---

# StreamingLLM harness on Qwen3.5-4B

First runs of `core/harness/streaming.py`, the two loaders in `core/runtime/loading.py`, and the chat TUI on the real model. The aim was to check that the code is correct and that memory stays bounded. It was not a benchmark: every speed below is a single run on a machine in daily use.

## Setup

- Machine: Apple M4 Pro, 24 GB, 14 cores, macOS 26.5.2. Same machine as the [Mac profiler sample](mac-profiler-sample.md).
- Model: `mlx-community/Qwen3.5-4B-MLX-4bit`, snapshot `32f3e8ecf65426fc3306969496342d504bfa13f3`. 4-bit affine quantization, group size 64. `model.safetensors` is 3,034,300,695 bytes.
- Software: MLX 0.32.5, mlx-lm 0.32.2, Textual 8.2.8, Python 3.15.2 under uv.
- What else was running: the laptop was on battery and in daily use, with Cursor and a second agent session active. The swap file was already heavily used that evening; see [Resource monitoring](../design/resource-monitoring.md).
- Commands: the checks were throwaway scripts in `/tmp/msa/`, run as `HF_HUB_OFFLINE=1 uv run python /tmp/msa/<script>.py` from the repo root. They are not in the repo, so these numbers cannot be reproduced from the repo alone. Each section names its script and says what it did.
- "Process" below is `core.monitor.process_bytes()`, the `ri_phys_footprint` field that Activity Monitor shows as Memory.

## The model

- `make_cache()` returns 32 caches: 8 `KVCache` for the attention layers and 24 `ArraysCache` for the Gated DeltaNet layers.
- Attention keys are bfloat16. Head dimension 256, 4 KV heads, rotary embedding on 64 of the 256 dimensions with base 1e7.
- The file holds 1,221 tensors. 924 of them, 2,367,118,848 bytes, are the text model. The other 297 are a vision tower that mlx-lm's text model does not use.
- With the prompt `You are a chatbot.`, the sink is 11 tokens.

## Loading

| Loader | Source | Time | Process after load |
| --- | --- | --- | --- |
| `download` (`mlx_lm.load`) | Hub, first time | 1190 s for the download | not recorded |
| `download` | local cache, first read | 24.9 s | 2.68 GB |
| `download` | local cache, warm | 1.0 s | 2.68 GB |
| `chunked` | local file through a stand-in for `HfFileSystem` | 1.8 s | 3.12 GB |

MLX active memory after either loader was 2.20 GB.

The first download failed after about 15 minutes with a "CAS Client Error" from the Hub's xet backend, and the partial data was discarded. The successful run set `HF_HUB_DISABLE_XET=1`, which gives resumable HTTP. The connection carried roughly 15 Mbps.

**Chunked loader** (`check_chunked.py`). The whole model was assembled from the local copy of the file through `load_chunked`, with `HfFileSystem` replaced by a class that reads the local file. So this exercised the loader's own code path, and not the network.

- 172 reads, the largest 16.0 MB, 2.65 GB in total. The 2.65 GB counts the vision-tower bytes that were read and dropped, because the stand-in reads sequentially.
- 924 progress calls, monotonic, ending at 2,367,118,848 of 2,367,118,848.
- All 924 parameters were identical to `mlx_lm.load` in name, shape, dtype, and value. Logits on 512 tokens were identical.
- The process was at 3.12 GB against 2.68 GB for `mlx_lm.load`. One run each, so the 0.4 GB gap is not established. `mlx_lm.load` memory-maps the file, and the chunked loader holds copies.

**Over the network** (`check_loader.py … remote 48000000`). The first 48 MB of the remote file, 5 tensors, came back identical to the local file. 26.2 s, 1.8 MB/s, process 0.33 GB. Reading the remote header took 4.2 s for 153,367 bytes.

Not done: a full chunked load over the network. It would fetch about 2.4 GB, roughly 25 minutes on this connection, and needs the user's agreement under D8.

## The MLX buffer cache

`check_memory.py` fed 12,000 tokens with a budget of 8,192, then decoded 300 tokens.

| Setting | Process | MLX buffer cache | Decode at about 7,950 tokens of context |
| --- | --- | --- | --- |
| Default, no limit | 12.45 GB | 9.59 GB | 70.7 tok/s |
| After `mx.clear_cache()` | 2.86 GB | 0 | |
| `mx.set_cache_limit(256 MB)` | 3.3 to 3.65 GB | at most 0.25 GB | 61.3 tok/s |
| `mx.clear_cache()` after every chunk | | | 61.7 tok/s |

MLX keeps freed buffers for reuse. With no limit, a stream of new-sized allocations grew the process by almost 10 GB that was not weights and not KV cache. This is what took an earlier check to 14 GB. `load_model` now sets the 256 MB limit. The cap cost about 13% of decode speed in this one comparison.

## Positions

Three checks on logits. KL is the mean KL divergence between next-token distributions, compared after each chunk.

**No eviction** (`check_positions.py`). `SinkCache` against mlx-lm's `KVCache` over 1,500 tokens: maximum logit difference 0.0.

**Rounding floor** (`check_large_positions.py`). The same tokens were run with every position shifted by a constant. Rotary embeddings are relative, so in exact arithmetic nothing changes. What is left is bfloat16 rounding.

| First position | Mean KL from position 0 |
| --- | --- |
| 8,192 | 0.00068 |
| 65,536 | 0.00069 |
| 262,144 | 0.00078 |
| 1,000,000 | 0.00060 |
| 4,000,000 | 0.00087 |
| 16,000,000 | 0.00249 |
| 100,000,000 | 0.01899 |

The floor is about 0.0007 and holds to a few million positions.

**Shifting keys on eviction** (`check_positions.py`). `SinkCache` rotates the window's keys back when it evicts. It was compared with an independent implementation of cache positions that leaves the window alone and re-rotates the sink from stored originals.

| Cache size | Stream | Mean KL | Same top token |
| --- | --- | --- | --- |
| 1,024 | 6,000 tokens | 0.00071 | 76 of 77 |
| 8,192 | 24,000 tokens | 0.00273 | 61 of 61 |

At 8,192 the shift costs three to four times the rounding floor. Each key is re-rotated once per eviction it survives, about 31 times at this size. The error did not change the top token. Prompt ingestion ran at 548 tok/s at size 8,192.

The earlier stream-position version differed from cache positions by a mean KL of 0.0010 and 0.00042 on the same two streams, which is at the floor. These streams are too short to show a difference between the two schemes.

**Distance to the sink** (`check_sink_gap2.py`). A sink was followed by the same tokens placed at a growing position gap, with a plain-text sink.

| Gap | Mean KL from gap 0 |
| --- | --- |
| 1 | 0.0005 |
| 8,192 | 0.0009 |
| 1,000,000 | 0.0084 |

A gap of a million positions moved the output about ten times the floor. With stream positions the gap is the length of the stream, so an always-on agent would reach this. With cache positions the gap is at most the budget. A first version of this check reported a mean of 0.10 at gap 1. That came from one chunk where two tokens were nearly tied, and the other chunks were at the floor.

## A long chat

`check_chat.py`, budget 8,192, greedy decoding, turns of about 1,536 tokens.

- Context never exceeded 8,192. It moved between about 7,950 and 8,147. All eight window caches agreed on the offset.
- A secret code given early was recalled at 6,268 tokens of history, before it was evicted. At 18,621 tokens of history the model answered that it had no access to any secret code. Recent turns were still remembered.
- KV cache 0.30 GB at full context. Process steady at about 3.3 GB. MLX peak 3.28 GB.
- A 1,536-token turn was ingested in about 2.9 s.
- Generation: 61.9 tok/s at full context, 67.9 tok/s after a reset.
- `reply` also worked when called from a second thread, as the TUI does.

## The TUI

`real_tui.py` drove `tui.chat.app.ChatApp` through Textual's test pilot, with `--budget 1024` so that eviction happens within three turns.

- Ready 1.1 s after start, from the warm cache.
- After three turns: history 1,088 tokens, context 832, 256 evicted, window `[(0, 11), (267, 1088)]`. The bar showed the sink and the recent window in green and the evicted span in grey.
- Sidebar: 2.91 GB RAM, 2.20 GB weights, 0.08 GB cache.
- New chat reset the history and the context to 0.

## MLX behaviors found on the way

In MLX 0.32.5, `mx.fast.rope` (behind `nn.RoPE`) gave wrong values in three cases. Each was found by comparing with the rotation computed directly.

- A negative offset on a sequence longer than one token.
- An input that is a slice of a larger array. `mx.contiguous` first fixes it.
- An array of per-batch offsets.

A scalar negative offset is correct when each key is its own one-token sequence on a contiguous array. `SinkCache.evict_for_space` relies on that.

## What this does not show

- Output quality. KL against a reference implementation says the arithmetic is right. It does not say a windowed model is a good agent.
- What the 24 Gated DeltaNet layers keep from evicted tokens. They are not windowed.
- Interference with foreground work. Nothing here was a controlled workload.
- Repeatable speeds. One run each, on battery, with other work going on.
