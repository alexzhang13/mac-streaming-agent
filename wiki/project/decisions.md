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
