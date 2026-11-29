---
title: Memory and retrieval
type: design
status: draft
updated: 2026-11-29
---

# Memory and retrieval

This area is responsible for everything the agent knows outside its fixed StreamingLLM context window: the formatted true history \(\mathcal{H}\), coalesced chronological work sessions, durable notes, and how the RLM/RAG layer retrieves them.

## What we know

- MacJarvis retrieves observations in the background via **RLM** (a sandboxed Python REPL with access to a sub-agent tool as a function) plus a **RAG index** over its true history \(\mathcal{H}\). (user, 2026-11-29)
- The environment saves all captured observations (images via local OCR + app-specific text scrapers) into a formatted text database that RAG/retrievers index over. (user, 2026-11-29)
- In its basic form, the agent collects a RAG-indexed chronological summary of the user's work and history. (user, 2026-11-29; [proposal](../sources/tinyml-project-proposal.md))
- MemGPT and Recursive Language Models are the cited mechanisms in the [proposal](../sources/tinyml-project-proposal.md); both are on the [reading list](../sources/reading-list.md).

### What is built

`core/env/store.py` implements the local true-history database (`ObservationStore`, default `~/.macjarvis/history.db`, SQLite WAL mode):

- **`observations` + `observations_fts`:** Stores structured metadata, full text, delta text, dHash, timings, and estimated tokens, kept in sync with an `FTS5` (`porter unicode61`) BM25 index via SQLite triggers. Measured BM25 query latency is **0.07–0.55 ms**. ([Environment sensing benchmarks](../experiments/env-sensing-benchmarks.md))
- **`sessions`:** Coalesces contiguous ticks on the same `context_key` (gaps \(\le 45\text{ s}\)) into work intervals with dwell duration, so deduplicated ticks still produce accurate chronological timelines without bloating the observations table.
- **`observation_embeddings`:** Pre-provisioned table `(obs_id, model_name, dim, vector_blob, created_at)` ready for local dense vector embeddings alongside BM25.
- **`MacEnvironment.rlm_tools()`:** Exposes read-only Python helpers (`search_history`, `get_recent`, `get_timeline`, `get_observation`, `get_app_summary`, `db_stats`) ready to inject into the RLM sandboxed Python REPL.

## Unverified

- Why memory is required on top of StreamingLLM: StreamingLLM bounds memory by evicting old KV cache entries outside the attention sink and recent window, so durable facts must be stored and retrieved externally. See [StreamingLLM](../concepts/streaming-llm.md).

## Open questions

- Which local embedding model (e.g., MLX `bge-small` or `nomic-embed`) fits the memory budget for hybrid dense + BM25 RAG, and should embedding runs be deferred to idle periods?
- When does the agent write consolidated summaries (on session boundary, before KV eviction, or on an idle timer)?
- How does memory stay useful over weeks (hierarchical daily/weekly summaries and forgetting)?
- Should `~/.macjarvis/history.db` be encrypted at rest (beyond FileVault), and how does the user inspect and delete records from the menu bar UI?

## Related

- [Activity sensing](activity-sensing.md)
- [Environment sensing benchmarks](../experiments/env-sensing-benchmarks.md)
- [Agent harness](agent-harness.md)
- [Adaptive compute](adaptive-compute.md)
- [User interaction](user-interaction.md)
