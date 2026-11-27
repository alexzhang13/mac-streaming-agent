---
title: Memory and retrieval
type: design
status: stub
updated: 2026-11-26
---

# Memory and retrieval

This area is responsible for everything the agent knows that is not in its current context window: the notes it writes, the running summary, and how it finds them again.

## What we know

- The agent should be able to surface things it remembers. (user, 2026-11-26)
- The [proposal](../sources/tinyml-project-proposal.md) adds tools and RAG to StreamingLLM to prevent stale context and to incorporate memory.
- The agent gets tools to retrieve and store durable information on the system.
- The demo maintains a running summary of the user's work.
- MemGPT and Recursive Language Models are the cited mechanisms for managing long-running context. Neither has been read yet; both are on the [reading list](../sources/reading-list.md).

## Unverified

Why this area exists, from agent background knowledge of StreamingLLM. Check it when the paper is ingested.

StreamingLLM bounds memory by discarding old tokens. The model only attends to a few initial tokens and a window of recent ones, so anything older is lost unless the agent wrote it down. Memory is what turns a model that runs forever into an agent that remembers. See [StreamingLLM](../concepts/streaming-llm.md).

## Open questions

- What is the store? Candidates are plain markdown notes, a vector index, a structured log of events, or a combination.
- Retrieval needs embeddings or search. An embedding model is a second local model competing for the same compute, so its cost counts against the agent's budget.
- When does the agent write? Before tokens leave the window, on a schedule, or when it judges something worth keeping.
- When does it retrieve? On every step, on a tool call by the model, or when new activity resembles something stored.
- How does memory stay useful over weeks? It needs consolidation and some form of forgetting.
- The store holds a detailed record of the user's activity. Where does it live on disk, is it encrypted, and can the user inspect and delete it?
- Can expensive memory work, such as consolidation and indexing, be deferred to idle periods? See [Adaptive compute](adaptive-compute.md).

## Related

- [Agent harness](agent-harness.md)
- [Activity sensing](activity-sensing.md)
- [User interaction](user-interaction.md)
