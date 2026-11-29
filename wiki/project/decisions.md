---
title: Decisions
type: project
status: draft
updated: 2026-11-26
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
- **D16. Main goal is MacJarvis: StreamingLLM + RLM (sandboxed Python REPL w/ sub-agent function) + local RAG over true history \(\mathcal{H}\), menu bar icon, no web search.** (user, 2026-11-29) The agent may recommend searches to the user but never makes outbound web searches. See [Vision](vision.md).
- **D17. Environment sensing uses a compiled Swift `MacObserver` daemon paired with a Python `core/env/` pipeline.** (user, 2026-11-29) Zero extra Python wheel bloat, direct access to Apple `ScreenCaptureKit` and Neural Engine `Vision` OCR, and clean daemon recycling to reclaim Vision memory (~255 MB → ~4 MB) under pressure. See [Activity sensing](../design/activity-sensing.md) and `DESIGN_LOG.md`.
- **D18. Environment sensing degrades gracefully across macOS TCC permissions.** (user, 2026-11-29) Uses Accessibility when trusted, zero-popup process/git/lsof scrapers + dHash-gated local Vision OCR when Screen Recording is granted, and window metadata otherwise, without blocking on permission dialogs.
- **D19. True history \(\mathcal{H}\) is stored in local SQLite WAL with FTS5 BM25, coalesced `sessions`, and a vector-embedding-ready table (`observation_embeddings`).** (user, 2026-11-29) Keeps storage lightweight and immediately queryable by RLM REPL tools (`rlm_tools()`) with zero external DB services. See [Memory and retrieval](../design/memory-and-retrieval.md).
