---
title: Decisions
type: project
status: draft
updated: 2026-12-03
---

# Decisions

Choices that are settled, with the reason for each. Add new decisions at the bottom and give each the date it was made.

## Inherited from the proposal

These come from the [proposal](../sources/tinyml-project-proposal.md). They are the starting point, and none has been tested by an exploration step yet.

- **D1. Target platform is an Apple Silicon MacBook.** It is a common daily-use device, and Apple Silicon can run LLMs locally.
- **D2. The agent is fully local.** No user data goes to cloud APIs. Privacy is the motivation for the whole project.
- **D3. The agent is built around StreamingLLM.** It has a fixed KV cache size, so memory stays bounded while the agent runs indefinitely.
- **D4. Memory comes from tools and RAG on top of StreamingLLM.** The streaming window alone goes stale, so durable information is stored and retrieved outside it.
- **D5. Benchmarks use MLX-LM with quantized, instruction-tuned models.** The proposal names MLX-LM for the benchmarks. It mentions llama.cpp as related work only.
- **D6. Single device first.** Distributed inference is a stretch goal.

## Made during this project

- **D7. The wiki is the project knowledge base, and exploration goes one step at a time.** (user, 2026-11-26) Findings are recorded as we go so that later work can draw on them.
- **D8. Large allocations on this machine are dangerous and need an explicit yes.** (user, 2026-11-26) The Mac has 24 GB and was already swapping. One model check reached 14 GB, and overlapping copies showed up as roughly 30–60 GB under Cursor. Do not download, load, or duplicate that kind of work unless the user has agreed to that specific run. Stop a process that climbs past a few gigabytes.
- **D9. Python under uv, with MLX for inference.** (user, 2026-11-26) "uv for everything", on Apple Metal and MLX. The code uses mlx-lm. The user also named llama.cpp as a possible starting point for basic inference, and it has not been used; see [Inference runtime](../design/inference-runtime.md).
- **D10. Qwen3.5-4B is the starting model.** (user, 2026-11-26) The build in use is `mlx-community/Qwen3.5-4B-MLX-4bit`. The 4-bit build was the agent's pick.
- **D11. The first harness is StreamingLLM as a plain chatbot, with a true history and an 8K-token context.** (user, 2026-11-26) The system prompt is kept, and older prefixes are evicted. See [Agent harness](../design/agent-harness.md).
- **D12. Positions follow the cache, as in the reference implementation.** (user, 2026-11-26) Chosen after comparing our first version with the authors' code. See [StreamingLLM](../concepts/streaming-llm.md).
- **D13. Prompts go in `.md` files.** (user, 2026-11-26) They are in `core/prompts/`.
- **D14. Two ways to load a model: download then load, and download in small chunks while loading into RAM.** (user, 2026-11-26) Eventually the model itself should be able to load models. See [Inference runtime](../design/inference-runtime.md).
- **D15. `tui/chat/` is a temporary terminal chat that stores nothing.** (user, 2026-11-26) See [User interaction](../design/user-interaction.md).
- **D16. Main goal is TinyJarvis: StreamingLLM + RLM (sandboxed Python REPL w/ sub-agent function) + local RAG over true history \(\mathcal{H}\), menu bar icon, no web search.** (user, 2026-11-29) The agent may recommend searches to the user but never makes outbound web searches. See [Vision](vision.md).
- **D17. Environment sensing uses a compiled Swift `MacObserver` daemon paired with a Python `core/env/` pipeline.** (user, 2026-11-29) Zero extra Python wheel bloat, direct access to Apple `ScreenCaptureKit` and Neural Engine `Vision` OCR, and clean daemon recycling to reclaim Vision memory (~255 MB → ~4 MB) under pressure. See [Activity sensing](../design/activity-sensing.md) and `DESIGN_LOG.md`.
- **D18. Environment sensing degrades gracefully across macOS TCC permissions.** (user, 2026-11-29) Uses Accessibility when trusted, zero-popup process/git/lsof scrapers + dHash-gated local Vision OCR when Screen Recording is granted, and window metadata otherwise, without blocking on permission dialogs.
- **D19. True history \(\mathcal{H}\) is stored in local SQLite WAL with FTS5 BM25, coalesced `sessions`, and a vector-embedding-ready table (`observation_embeddings`).** (user, 2026-11-29) Keeps storage lightweight and immediately queryable by RLM REPL tools (`rlm_tools()`) with zero external DB services. See [Memory and retrieval](../design/memory-and-retrieval.md).
- **D20. The agent's sliding window is 16K tokens.** (user, 2026-11-29) The chat TUI keeps D11's 8K default.
- **D21. What persists between restarts is the active KV cache: the sink (the system prompt) and the ongoing window.** (user, 2026-11-29) Saved to a file and restored on load. See [Agent harness](../design/agent-harness.md).
- **D22. The agent's durable memory is one folder, always the same, with a size cap.** (user, 2026-11-29) The environment updates it and the agent can modify it. The agent works over it with a sandboxed coding environment and sub-agents, and with a RAG retriever and BM25 indexed over it. The layout is the agent's proposal. See [Memory and retrieval](../design/memory-and-retrieval.md).
- **D23. The agent can be queried, and it sends a notification every so often when it thinks that would help.** (user, 2026-11-29) For example diagnostics, plots, summaries, or what it thinks the user is looking for. Queries include what the user is doing. See [User interaction](../design/user-interaction.md).
- **D24. A memory trim keeps the sink plus 2,048 tokens of history.** (user, 2026-11-29) The policy's TRIM_MEMORY cut the KV cache to 2,048 tokens in all, which left at most 413 once the tools were in the 1,635-token sink. The user chose this over not trimming and over leaving it. See [Agent live runs with the 4B](../experiments/agent-live-run.md).
- **D25. What notifications are for.** (user, 2026-11-29) If the user is writing and stops, or is stuck on the structure, the agent notifies. If they are looking for something, it suggests looking it up at a certain website or in a certain application. If they are trying to remember something, it draws from memory and asks whether they are looking for X. The agent is tested on long streamed tasks, up to the 500K-token range. See [User interaction](../design/user-interaction.md) and [Agent harness](../design/agent-harness.md).
- **D26. A background turn is not kept in the stream; the tick carries the notes and the steps; the harness writes the journal.** (user, 2026-11-29) Chosen after the long-run pilot, in which the model copied its own earlier turns: it overwrote the journal 118 times, narrated in notifications, then stopped notifying, and never searched its memory. Each background turn is rolled back out of the KV cache when it ends, each tick message shows the notes as they stand and lists the steps for the situation, and the journal is appended by the harness from the model's closing line. Not yet shown to help: the rerun was stopped early. See [Agent harness](../design/agent-harness.md) and [the long run](../experiments/agent-long-run.md).
- **D27. The harness refuses a repeated notification, and a notification about something remembered has to quote the log.** (user, 2026-11-29) Chosen after a run in which the agent told the user a wrong number as found and sent one notification ten times. A notification sharing 60% of its words with one sent today is refused. One that says something was found in memory, or carries a `quote`, is sent only if the quoted words are in a passage under `log/` that `search` returned on that turn and were not on the screen in the last ten minutes; the user is shown the quote and the window and time it was seen in. The agent's own notes do not count as a source. See [Agent harness](../design/agent-harness.md).

- **D28. Keep the original Qwen3.5-4B MLX4-bit model as the current default.** (user,2026-12-03) After the9B cancellation and8-bit preflight/memory stop, the user chose to stay with `mlx-community/Qwen3.5-4B-MLX-4bit`. This is a model selection, not a claim that notification usefulness is solved. See [precision/policy pilot](../experiments/model-policy-precision.md).
