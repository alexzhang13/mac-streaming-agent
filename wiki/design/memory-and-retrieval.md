---
title: Memory and retrieval
type: design
status: draft
updated: 2026-12-02
---

# Memory and retrieval

This area is responsible for everything the agent knows outside its fixed StreamingLLM context window: the formatted true history \(\mathcal{H}\), coalesced chronological work sessions, durable notes, and how the RLM/RAG layer retrieves them.

## What we know

- TinyJarvis retrieves observations in the background via **RLM** (a sandboxed Python REPL with access to a sub-agent tool as a function) plus a **RAG index** over its true history \(\mathcal{H}\). (user, 2026-11-29)
- The environment saves all captured observations (images via local OCR + app-specific text scrapers) into a formatted text database that RAG/retrievers index over. (user, 2026-11-29)
- In its basic form, the agent collects a RAG-indexed chronological summary of the user's work and history. (user, 2026-11-29; [proposal](../sources/tinyml-project-proposal.md))
- MemGPT and Recursive Language Models are the cited mechanisms in the [proposal](../sources/tinyml-project-proposal.md); both are on the [reading list](../sources/reading-list.md).

### What is built

`core/env/store.py` implements the local true-history database (`ObservationStore`, default `~/.tinyjarvis/history.db`, SQLite WAL mode):

- **`observations` + `observations_fts`:** Stores structured metadata, full text, delta text, dHash, timings, and estimated tokens, kept in sync with an `FTS5` (`porter unicode61`) BM25 index via SQLite triggers. Measured BM25 query latency is **0.07–0.55 ms**. ([Environment sensing benchmarks](../experiments/env-sensing-benchmarks.md))
- **`sessions`:** Coalesces contiguous ticks on the same `context_key` (gaps \(\le 45\text{ s}\)) into work intervals with dwell duration, so deduplicated ticks still produce accurate chronological timelines without bloating the observations table.
- **`observation_embeddings`:** Pre-provisioned table `(obs_id, model_name, dim, vector_blob, created_at)` ready for local dense vector embeddings alongside BM25.
- **`MacEnvironment.rlm_tools()`:** Exposes read-only Python helpers (`search_history`, `get_recent`, `get_timeline`, `get_observation`, `get_app_summary`, `db_stats`) ready to inject into the RLM sandboxed Python REPL.

### Memory controls and tool access checked 2026-12-02

Source inspection of `core/agent/tools.py` and `core/agent/loop.py` confirms the running LLM agent is wired to `search` over the memory index, `read` for files/directory listings, and `write` for its own notes. With the Python tool enabled, the sandbox also exposes `search()` and `timeline()`. The agent prompt explicitly instructs retrieval for remembered facts and questions that need it. Availability does not guarantee the model chooses the right retrieval on every turn.

At the initial 2026-12-02 inspection there was no reset control. Later that day, the user requested and we implemented a **Reset Context** button in the Context tab: it clears working model context and the saved resume KV file, while retaining durable notes, logs and indexes. It does not erase the memory folder or observation-history database. File previews remain read-only. A full persistent-memory wipe is still a separate, unimplemented operation. See [User interaction](user-interaction.md) for request/acknowledgement behavior. No real reset was performed during implementation.

Saved notes and history are no longer automatically inserted into background prompts (user request, implemented 2026-12-02). `read`/`search` remain available for relevant retrieval; no saved files were deleted. See [Agent harness](agent-harness.md).

### The memory folder

Specified by the user on 2026-11-29: one folder, always the same, holds everything persisted over time. It has a size cap. The environment updates it, the agent can modify it, the agent's code and sub-agents work over it, and RAG and BM25 are indexed over it. The user asked the agent to propose how it is organised. Built in `core/memory/` and `core/sandbox/` the same day and checked with unit tests; not yet used by the 4B.

**Layout** (the agent's proposal, to be confirmed by the user). The text is `core/prompts/memory_layout.md`, which is the folder's README and part of the system prompt. Default location `~/.tinyjarvis/memory`.

| Path | Written by | Holds |
| --- | --- | --- |
| `now.md` | agent | What the user is doing now and what is unresolved. Rewritten, under 30 lines. |
| `journal/YYYY-MM-DD.md` | agent, through the harness | The day in order, one `- HH:MM` line per change. The harness appends the line that closes a background turn; a write by the agent is always an append (D26). This is the chronological summary. |
| `topics/<name>.md` | agent | One note per project or problem that comes back. |
| `user.md` | agent | Lasting facts about the user. |
| `scratch/` | agent | Working files. |
| `log/YYYY-MM-DD/HH.md` | environment | Every observation as received. Read-only to the agent. |
| `sent/YYYY-MM-DD.md` | environment | Every notification sent and question answered. Read-only to the agent. |

**Cap.** 512 MB by default, which is the agent's placeholder. When a write would pass it, the oldest files under `log/` are deleted, then `scratch/`, down to 90%. If that is not enough, the agent's write is refused and it is told the folder is full. A single file from the write tool is at most 1 MB; from the sandbox, 16 MB.

**Search** (`core/memory/index.py`). A SQLite file outside the folder, derived from it.

- Files are split at blank lines into chunks of about 800 characters. Only changed files are read, and a file that only grew has just its new tail indexed.
- BM25 is SQLite FTS5 over the chunks. Any word of the query may match.
- Dense search compares a query vector with chunk vectors by cosine, over the newest 50,000 chunks at most.
- Hybrid merges the two rankings by reciprocal rank.
- **There is no embedding model.** Vectors are the mean of the loaded LLM's own token embeddings, projected to 256 numbers. That needs no download and no extra memory, and works only while the model is loaded; otherwise search is BM25. How much it adds over BM25 is not measured. A hashed-word embedder stands in when there is no model, in tests.

**Sandbox** (`core/sandbox/`). The `python` tool runs a persistent Python worker under `sandbox-exec` with a profile that denies everything by default.

- Allowed: reading the Python runtime and the folder, and writing the folder except `log/` and `sent/`.
- Refused by the kernel, each checked here on macOS 26.5.2: reading or writing any other file, the network and DNS, running another program, and forking.
- Enforced by the parent, by killing the worker: 20 s per call and 256 MB of memory.
- The worker has only the standard library. `search(query, k)` and `subagent(prompt, context)` are answered by the parent.
- Measured here: the worker starts in 32 ms and uses 9 MB. (`/tmp` probe script, 2026-11-29, M4 Pro)

## Unverified

- Why memory is required on top of StreamingLLM: StreamingLLM bounds memory by evicting old KV cache entries outside the attention sink and recent window, so durable facts must be stored and retrieved externally. See [StreamingLLM](../concepts/streaming-llm.md).

## Open questions

- Is dense search from the LLM's own token embeddings worth keeping? In the one [live run](../experiments/agent-live-run.md), planted facts in the top 3: BM25 5 of 5, dense 3 of 5, hybrid 4 of 5. Five facts, one run.
- Which local embedding model (e.g., MLX `bge-small` or `nomic-embed`) fits the memory budget for hybrid dense + BM25 RAG, and should embedding runs be deferred to idle periods?
- The observations are now stored twice: in `history.db` (D19) and in the folder's `log/`. The agent's tools read only the folder. Should `history.db` remain, or should its session and timeline queries move over the folder?
- `sandbox-exec` is marked deprecated by Apple, though it works on macOS 26.5.2. What replaces it if it is removed?
- Is the folder layout right? It is the agent's proposal.
- When does the agent write consolidated summaries (on session boundary, before KV eviction, or on an idle timer)?
- How does memory stay useful over weeks (hierarchical daily/weekly summaries and forgetting)?
- Should `~/.tinyjarvis/history.db` be encrypted at rest (beyond FileVault), and how does the user inspect and delete records from the menu bar UI?

## Related

- [Activity sensing](activity-sensing.md)
- [Environment sensing benchmarks](../experiments/env-sensing-benchmarks.md)
- [Agent harness](agent-harness.md)
- [Adaptive compute](adaptive-compute.md)
- [User interaction](user-interaction.md)
