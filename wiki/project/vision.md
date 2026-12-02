---
title: Vision
type: project
status: draft
updated: 2026-11-29
---

# Vision

The main goal of this project is to develop **TinyJarvis**, an always-on, fully local background assistant running on a consumer Apple Silicon Mac with infinite context via **StreamingLLM** plus background observation retrieval via **RLM** (a sandboxed Python REPL with access to a sub-agent tool as a function) and a **RAG index** over its **true history \(\mathcal{H}\)**. (user, 2026-11-29; originally scoped 2026-11-26)

## What TinyJarvis does

- **Continuous environment sensing:** Tracks the Mac's applications through both images (with cheap, local OCR) and structured text scrapers (Browser, Notion, IDE, Terminal, etc.), saving everything in a clean text format into a formatted local database for RAG / RLM retrieval. (user, 2026-11-29)
- **Chronological work history & summary:** In its basic form, tracks what the user has been doing over time and maintains a RAG-indexed, chronological summary of their work and history, assuming the agent mostly conditions on recent history and retrieves older context from \(\mathcal{H}\) on demand. (user, 2026-11-29; [proposal](../sources/tinyml-project-proposal.md))
- **Menu bar presence & proactive help:** Runs in the background with an icon on the top right of the menu bar that the user can open or minimize (like the Codex character). Sends small notifications if it thinks the user is confused about something, offers helpful links/memories or a question, and helps them figure out what they are trying to do. (user, 2026-11-26, 2026-11-29)
- **No web search tools:** For full privacy, TinyJarvis never makes outbound web searches. Instead, it may recommend things for the user to search online themselves. (user, 2026-11-29)

## What makes it different: it is adaptive

With its fixed context window, the local LLM dynamically sets constraints based on profiling the Mac's current workload. (user, 2026-11-26, 2026-11-29)

- It runs on spare compute. It tracks the Mac's processes and resource load and adjusts its own compute and memory use so that it does not interfere with the user's other processes.
- The user can ask it to be more powerful; otherwise it backs off.
- Being more powerful might also mean tracking more things or using higher-fidelity sensing presets. (user, 2026-11-26)

The [proposal](../sources/tinyml-project-proposal.md) states the same idea as a position: a consumer device running an agent is still a consumer device in use, and should not be treated as a dedicated processor for the agent.

## Hard constraints

1. **No interference with the user's other processes.** This is the constraint the user stressed most.
2. **Fully private.** Everything runs locally, no user data goes to cloud APIs, and the agent has no web-search tools. ([proposal](../sources/tinyml-project-proposal.md); user, 2026-11-29)
3. **Consumer Apple Silicon hardware.** The target is a MacBook in daily use, with unified memory shared between the model and every other app.

## Scope for now

We explore the design space step by step and record what we find. See the [Roadmap](roadmap.md).

Distributed inference across several devices is a stretch goal. See [Distributed inference](../design/distributed-inference.md).

## Related

- [Architecture](../design/architecture.md)
- [Open questions](open-questions.md)
- [Decisions](decisions.md)
